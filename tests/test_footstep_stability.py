"""Numerical failure injection and compatibility tests for Footstep Walk."""

import copy
import json
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import tyro
from test_footstep_v3_integration import _grounded_stand_states
from test_footstep_v3_integration import g1_cpu_bundle as g1_cpu_bundle  # noqa: PLC0414

from supermimic.config import StabilityCfg, TrainConfig
from supermimic.data.replay_buffer import ReplayBuffer, StartBatch
from supermimic.imagination.objective import gae_targets, policy_objective
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.imagination.rollout import imagine, soft_clamp_action
from supermimic.policy.nets import Critic, FootstepWalkPolicy, Policy
from supermimic.training.distributed import nonfinite_flag, safe_optimizer_step
from supermimic.training.loop import Trainer, _restore_resume_metadata
from supermimic.training.stability import StabilityError, StabilityGuard, atomic_save, rng_state
from supermimic.world_model.wm_trainer import WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg


def _linear(device="cpu"):
    torch.manual_seed(17)
    model = torch.nn.Linear(3, 1).to(device)
    return model, torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.005)


def _loss(model):
    return model(model.weight.new_ones(5, 3)).square().mean()


def _step(model, opt, guard, multiplier=1, **kw):
    return safe_optimizer_step(
        _loss(model) * multiplier, model, opt, 1.0, guard=guard, clip_value=0.1, name="actor", **kw
    )


def _snapshot(model, opt):
    return copy.deepcopy((model.state_dict(), opt.state_dict()))


def test_update_skip_and_first_diagnostic(tmp_path):
    guard = StabilityGuard(StabilityCfg(), "cpu", tmp_path, lambda: {"iteration": 12, "update": 3})
    model, opt = _linear()
    reference, reference_opt = _linear()
    _loss(reference).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(reference.parameters(), 0.1)
    reference_opt.step()
    assert _step(model, opt, guard) is not None
    expected = _snapshot(reference, reference_opt)
    torch.testing.assert_close(_snapshot(model, opt), expected, rtol=0, atol=0)
    assert (
        _step(
            model,
            opt,
            guard,
            float("nan"),
            batch={"x": torch.ones(3)},
            replay=(rng_state("cpu"), lambda: torch.ones(1)),
        )
        is None
    )
    torch.testing.assert_close(_snapshot(model, opt), expected, rtol=0, atol=0)
    hook = model.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
    assert _step(model, opt, guard) is None
    guard.success("wm", torch.tensor(0.0))
    with pytest.raises(StabilityError, match="gradient"):
        _step(model, opt, guard)
    torch.testing.assert_close(_snapshot(model, opt), expected, rtol=0, atol=0)
    hook.remove()
    _step(model, opt, guard)
    assert guard.streak["actor"] == 0
    d = tmp_path / "diagnostics"
    assert len(list(d.glob("*.pt"))) == 1
    payload = torch.load(next(d.glob("*.pt")), weights_only=False)
    assert "rng" in payload and "x" in payload["batch"]
    info = json.loads((d / "nonfinite_it00012_rank0.json").read_text())
    assert info["first"]["tensor"] == "loss" and info["eager"]["status"] == "not_reproduced"
    summaries = (d / "summary_rank0.jsonl").read_text().splitlines()
    assert len(summaries) == 2 and json.loads(summaries[-1])["gradient_layer"] == "weight"


def test_gradient_norm_overflow_and_corrupt_state():
    guard = StabilityGuard(StabilityCfg(), "cpu")
    model, opt = _linear()
    _step(model, opt, guard)
    before = _snapshot(model, opt)
    hook = model.weight.register_hook(lambda g: torch.full_like(g, 1e30))
    assert _step(model, opt, guard) is None
    hook.remove()
    torch.testing.assert_close(_snapshot(model, opt), before, atol=0, rtol=0)
    opt.state[model.weight]["exp_avg"][0, 0] = torch.nan
    with pytest.raises(StabilityError, match="model_or_optimizer"):
        _step(model, opt, guard)


def _add(buf):
    z = torch.zeros(1)
    buf.add(
        torch.arange(1),
        z[:, None],
        z[:, None],
        z[:, None],
        z[:, None],
        z,
        z,
        z.long(),
        z.long(),
        z.bool(),
        z.bool(),
    )


def _worker(rank, path, backend):
    device = "cpu"
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"
    dist.init_process_group(
        backend, init_method=path, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        model, opt = _linear(device)
        guard = StabilityGuard(StabilityCfg(), device)
        for value in (float("nan"), float("inf")):
            assert nonfinite_flag([model.weight.new_tensor([1.0, value, 0.0])], device)
        assert _step(model, opt, guard, rank + 1) is not None
        before = _snapshot(model, opt)
        assert _step(model, opt, guard, float("nan") if rank else 1) is None
        if rank:
            model.weight.register_hook(lambda g: torch.full_like(g, torch.inf))
        assert _step(model, opt, guard) is None
        with pytest.raises(StabilityError):
            _step(model, opt, guard)
        torch.testing.assert_close(_snapshot(model, opt), before, rtol=0, atol=0)
        other = model.weight.detach().clone()
        dist.broadcast(other, src=0)
        assert torch.equal(other, model.weight)
        buf = ReplayBuffer(1, 20, 1, 1, 1, "cpu")
        cpu_guard = StabilityGuard(StabilityCfg(), "cpu")
        if backend == "gloo":
            for _ in range(12 if rank else 13):
                _add(buf)
            assert not cpu_guard.replay_ready(buf, 12)
            _add(buf)
            assert cpu_guard.replay_ready(buf, 12)
            assert cpu_guard.empty_streak == 0 and cpu_guard.min_windows == 1
        raw = torch.full((2, 1, 2), float(rank * 6), device=device)
        mask = torch.tensor([[True], [rank == 0]], device=device)
        guard.actions(
            raw, soft_clamp_action(raw) * mask[..., None], mask, torch.ones(3, 1, device=device)
        )
        # Exercise the strided percentile subsample used by a full logging period.
        for _ in range(50):
            guard.actions(torch.full((100, 29), float(rank + 1), device=device))
        metrics = guard.log(None, 1)
        assert metrics["train/sim_action_abs_p999"] == 2
        assert metrics["policy/action_clamp_frac"] == pytest.approx(1 / 3)
        assert metrics["policy/action_raw_abs_max"] == 6
        assert metrics["health/nonfinite_actor"] == 3
        # One rank has no valid critic samples, the other has both. Gradients must
        # equal those of the global mean, even on the empty rank.
        model, opt = _linear(device)
        trainer = PolicyTrainer.__new__(PolicyTrainer)
        trainer.cfg = PolicyTrainerCfg()
        pred = model(torch.ones(2, 3, device=device)).flatten()
        valid = torch.full((2,), rank == 1, device=device)
        loss = trainer._critic_loss(pred, torch.zeros_like(pred), valid, 2)
        assert safe_optimizer_step(loss, model, opt, 1.0, guard=guard, name="critic") is not None
        reference, ref_opt = _linear(device)
        safe_optimizer_step(_loss(reference), reference, ref_opt, 1.0, name="critic")
        torch.testing.assert_close(model.weight, reference.weight)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs"),
        ),
    ],
)
def test_two_rank_faults(tmp_path, backend):
    torch.multiprocessing.spawn(_worker, args=((tmp_path / "init").as_uri(), backend), nprocs=2)


def test_replay_recovery_and_timeout(tmp_path):
    buf = ReplayBuffer(1, 20, 1, 1, 1, "cpu")
    guard = StabilityGuard(StabilityCfg(replay_empty_max_steps=2), "cpu", tmp_path)
    for _ in range(12):
        _add(buf)
    assert not guard.replay_ready(buf, 12)
    assert buf.window_stats(8).tolist() == [4, 12]
    _add(buf)
    assert guard.replay_ready(buf, 12)
    buf.sample_windows(5, 12)
    for _ in range(20):
        buf.end_episode(torch.arange(1))
        _add(buf)
    assert not guard.replay_ready(buf, 12)
    with pytest.raises(StabilityError, match="empty_windows"):
        guard.replay_ready(buf, 12)


def test_config_precedence_and_soft_clamp():
    cfg = tyro.cli(
        TrainConfig,
        args=[
            "--footstep-walk",
            "--stability.no-imag-action-soft-clamp",
            "--stability.no-imag-truncate",
            "--schedule.stop-at-iteration",
            "16000",
        ],
    )
    prior = asdict(StabilityCfg(imag_action_knee=4.0))
    _restore_resume_metadata(cfg, {"stability": prior}, cfg._cli_argv)
    assert not cfg.stability.imag_action_soft_clamp and not cfg.stability.imag_truncate
    assert cfg.stability.imag_action_knee == 4
    assert cfg.schedule.total_iterations == 60000 and cfg.schedule.stop_at_iteration == 16000
    assert not tyro.cli(
        TrainConfig, args=["--footstep-walk", "--stability.no-enabled"]
    ).stability.enabled
    x = torch.tensor([-5.0, 0.0, 4.0, 5.0, -6.0, 6.0, 1e30], requires_grad=True)
    y = soft_clamp_action(x)
    assert torch.equal(x[:4], y[:4]) and y.abs().max() <= 8 and y[4] == -y[5]
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad[:4] == 1).all()
    assert not torch.isfinite(soft_clamp_action(torch.tensor([torch.nan, torch.inf]))).any()


def test_gae_and_boundary_gradient():
    valid = torch.tensor([[True], [True], [False]])
    rewards = torch.tensor([[1.0], [2.0], [1000.0]], requires_grad=True)
    values = torch.tensor([[0.0], [1.0], [5.0], [1000.0]], requires_grad=True)
    survival = torch.tensor([[1.0], [1.0], [0.1], [0.1]], requires_grad=True)
    ro = SimpleNamespace(
        valid_mask=valid,
        rewards=rewards,
        survival=survival,
        bootstrap_mask=torch.tensor([[False], [False], [True], [False]]),
    )
    targets = gae_targets(rewards, torch.tensor([[0.0], [0.9], [0.0]]), values, 0.8, 0.5, valid)
    torch.testing.assert_close(targets, torch.tensor([[2.36], [2.4], [0.0]]))
    obj = policy_objective(ro, values, 0.8)
    assert obj.item() == pytest.approx(1 + 0.8 * 2 + 0.64 * 0.1 * 5)
    obj.backward()
    assert rewards.grad[-1] == values.grad[-1] == survival.grad[-1] == 0
    assert survival.grad[2].item() == pytest.approx(3.2)
    assert values.grad[2].item() == pytest.approx(0.064)


def _start(bundle):
    fk, q0, _, _, heads = bundle
    wm = WorldModel(WorldModelCfg(omni_walk=True, hidden=(32,)), heads, "cpu")
    s = _grounded_stand_states(fk, q0, 2)
    a = torch.zeros(2, 29)
    start = StartBatch(
        s,
        wm.spec.xi_offset[None].expand(2, -1),
        torch.zeros(2, dtype=torch.long),
        a,
        s.expand(15, -1, -1),
        a.expand(15, -1, -1),
    )
    return wm, start, q0


def test_trajectory_freeze_and_disabled_path(g1_cpu_bundle):
    from supermimic.imagination.compiled import ImagStep

    wm, start, q0 = _start(g1_cpu_bundle)
    policy = FootstepWalkPolicy()
    policy.forward = lambda obs, goals: torch.full((2, 29), 12.0, requires_grad=True)
    step = ImagStep(wm, q0, footstep_walk=True)
    original = step.step_footstep_closed_loop
    calls = []

    def terminate(*args, **kwargs):
        calls.append(args)
        output = list(original(*args, **kwargs))
        output[3] = torch.tensor([12.0, -12.0])
        return tuple(output)

    step.step_footstep_closed_loop = terminate
    ro = imagine(wm, policy, None, start, 4, step_fn=step, obs_noise=False)
    assert ro.valid_mask.sum(0).tolist() == [1, 4]
    assert ro.bootstrap_mask.long().argmax(0).tolist() == [1, 4]
    assert ro.raw_actions.max() == 12 and ro.actions.max() <= 8
    assert not ro.actions[1:, 0].any() and not ro.rewards[1:, 0].any()
    for t in (2, 3):
        assert torch.equal(ro.obs_hists[t, 0], ro.obs_hists[1, 0])
        assert torch.equal(ro.states[t, 0], ro.states[1, 0])
        for key, val in calls[t][6].items():
            assert torch.equal(val[0], calls[1][6][key][0])
    legacy = imagine(
        wm,
        policy,
        None,
        start,
        4,
        step_fn=step,
        obs_noise=False,
        stability=StabilityCfg(enabled=False),
    )
    assert (
        legacy.valid_mask is None and legacy.bootstrap_mask is None and legacy.raw_actions is None
    )
    assert (legacy.actions == 12).all()


def test_failed_critic_does_not_update_ema(g1_cpu_bundle):
    wm, start, q0 = _start(g1_cpu_bundle)
    cfg = TrainConfig(footstep_walk=True)
    cfg.critic.hidden = (32,)
    critic = Critic(cfg.critic, pcfg=cfg.policy)
    pt = PolicyTrainer(
        wm,
        Policy(cfg.policy),
        critic,
        None,
        PolicyTrainerCfg(
            footstep_walk=True, horizon=2, compile=None, critic_epochs=1, critic_minibatches=1
        ),
        default_joint_pos=q0,
    )
    param = next(critic.parameters())
    param.data.add_(1.0)
    before = copy.deepcopy(pt.target_critic.state_dict())
    param.register_hook(lambda g: torch.full_like(g, torch.inf))
    pt.update(SimpleNamespace(sample_starts=lambda *_: start), critic_only=True)
    assert pt.guard.streak["critic"] == 1
    torch.testing.assert_close(pt.target_critic.state_dict(), before, atol=0, rtol=0)
    assert not pt.critic_opt.state


def test_checkpoint_protection(tmp_path, monkeypatch):
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = TrainConfig(footstep_walk=True)
    trainer.device, trainer.log_dir, trainer.command = "cpu", tmp_path, SimpleNamespace()
    trainer.guard = StabilityGuard(trainer.cfg.stability, "cpu", tmp_path)
    trainer.is_main, trainer.iteration, trainer.num_updates = True, 1, 0
    model, opt = _linear()
    _step(model, opt, trainer.guard)
    trainer.wm = trainer.policy = trainer.critic = model
    trainer.amp_disc = trainer.amp_trainer = None
    trainer.wm_trainer = trainer.policy_trainer = SimpleNamespace(
        opt=opt, critic_opt=opt, target_critic=copy.deepcopy(model)
    )
    trainer.save()
    path = tmp_path / "ckpt_latest.pt"
    before = path.read_bytes()
    assert torch.load(path, weights_only=False)["config"]["stability"]["enabled"]
    for x in (
        next(trainer.policy_trainer.target_critic.parameters()),
        opt.state[model.weight]["exp_avg"],
        model.weight,
    ):
        v = x.detach().clone()
        x.data.fill_(torch.inf)
        with pytest.raises(StabilityError):
            trainer.save()
        x.data.copy_(v)
        assert path.read_bytes() == before

    def fail(*args):
        raise OSError("injected")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save({}, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("iteration", [4000, 8000])
def test_legacy_resume(iteration, g1_cpu_bundle):
    path = Path(f"logs/footstep_walk_gen2_2gpu/ckpt_{iteration:07d}.pt")
    if not path.exists():
        pytest.skip("original Gen2 checkpoints unavailable")
    cfg = TrainConfig(footstep_walk=True, device="cpu")
    cfg.wm_trainer.compile = cfg.policy_trainer.compile = None
    trainer = Trainer.__new__(Trainer)
    trainer.cfg, trainer.device, trainer.command = cfg, "cpu", SimpleNamespace()
    trainer.is_main = False
    _, q0, _, _, heads = g1_cpu_bundle
    trainer.wm = WorldModel(cfg.world_model, heads, "cpu")
    trainer.wm_trainer = WorldModelTrainer(trainer.wm, None, cfg.wm_trainer)
    trainer.policy = Policy(cfg.policy)
    trainer.critic = Critic(cfg.critic, pcfg=cfg.policy)
    trainer.policy_trainer = PolicyTrainer(
        trainer.wm, trainer.policy, trainer.critic, None, cfg.policy_trainer, default_joint_pos=q0
    )
    trainer.amp_trainer = trainer.amp_disc = None
    trainer.load(path)
    assert cfg.stability.enabled and cfg.gen2_mixed_cmd.enabled and trainer.iteration == iteration
    StabilityGuard(cfg.stability, "cpu").check("resume", trainer._training_state())


def test_empty_critic_minibatches_and_auxiliary_mask(g1_cpu_bundle, monkeypatch):
    wm, start, q0 = _start(g1_cpu_bundle)
    cfg = TrainConfig(footstep_walk=True)
    cfg.critic.hidden = (32,)
    pt = PolicyTrainer(
        wm,
        Policy(cfg.policy),
        Critic(cfg.critic, pcfg=cfg.policy),
        None,
        PolicyTrainerCfg(
            footstep_walk=True,
            horizon=3,
            compile=None,
            critic_epochs=1,
            critic_minibatches=6,
            obs_noise=False,
        ),
        default_joint_pos=q0,
    )
    real_step = pt.step_fn.step_footstep_closed_loop

    def die(*args, **kwargs):
        output = list(real_step(*args, **kwargs))
        output[3] = torch.full((2,), 12.0)
        return tuple(output)

    monkeypatch.setattr(pt.step_fn, "step_footstep_closed_loop", die)

    # Only the first two rows are valid. A large error on padding must have zero weight.
    def contact(obs):
        errors = obs.new_full((6, 6), 1000.0)
        errors[:2] = 1.0
        return errors

    pt.cfg.split_mu_prob = 0.0
    monkeypatch.setattr(pt.policy, "predict_contact_xi", contact)
    metrics = pt.update(SimpleNamespace(sample_starts=lambda *_: start))
    assert metrics["aux_contact_mse"] == pytest.approx(1.0)
    assert all(torch.isfinite(torch.tensor(list(metrics.values()))))
    assert all(state["step"] == 2 for state in pt.critic_opt.state.values())
    assert pt.guard.log(None, 0)["policy/imag_valid_horizon_mean"] == 1


@pytest.mark.parametrize("stage", ["simulation_input", "simulation_output"])
def test_abnormal_exit_skips_final_save(stage, tmp_path):
    trainer = Trainer.__new__(Trainer)
    trainer.writer = None
    trainer.cfg = TrainConfig(footstep_walk=True, device="cpu")
    trainer.guard = StabilityGuard(trainer.cfg.stability, "cpu", tmp_path)
    trainer.iteration = trainer.start_iteration = 0
    trainer.is_main = False
    trainer.amp_trainer = None
    trainer._apply_curriculum = trainer.apply_lr = lambda *_: None
    trainer.buffer = SimpleNamespace(pending_checks=[])
    trainer.recorder = SimpleNamespace(prev_s=torch.ones(1, 71), prev_xi=torch.ones(1, 41))
    trainer.act = lambda _: torch.tensor([torch.inf if stage == "simulation_input" else 1.0])
    calls = []

    def step(action):
        calls.append(action)
        return {}, torch.tensor([torch.nan]), torch.tensor([False]), torch.tensor([False]), {}

    trainer.env = SimpleNamespace(reset=lambda: ({}, None), step=step)
    trainer.save = lambda *_: pytest.fail("unexpected checkpoint")
    with pytest.raises(StabilityError, match=stage):
        trainer.run()
    assert len(calls) == int(stage == "simulation_output")
    assert (tmp_path / "diagnostics/nonfinite_it00000_rank0.pt").exists()


def test_gen2_validation_gate(tmp_path):
    from torch.utils.tensorboard import SummaryWriter

    from scripts.train.gate_footstep_stability import MAXIMUM, MINIMUM, validate

    run = tmp_path / "stable"
    with SummaryWriter(str(run / "tb")) as writer:
        for step in range(8050, 16001, 50):
            writer.add_scalar("curriculum/phase", 1 if step <= 15000 else 2, step)
            writer.add_scalar("time/hours", step / 3600, step)
            for tag, limit in MINIMUM.items():
                writer.add_scalar(tag, limit * 1.01, step)
            for tag, limit in MAXIMUM.items():
                # Phase 2 is evaluated separately from the original acceptance interval.
                writer.add_scalar(tag, limit * (0.9 if step <= 15000 else 1.2), step)
            for tag in (
                "health/skipped_updates",
                "replay/skipped_updates",
                "replay/empty_streak",
                "health/nonfinite_wm",
                "health/nonfinite_actor",
                "health/nonfinite_critic",
            ):
                writer.add_scalar(tag, 0, step)
    ck = {"iteration": 16000, "config": {"schedule": {"total_iterations": 60000}}}
    torch.save(ck, run / "ckpt_0016000.pt")
    assert validate(run, run)["passed"]
    (run / "diagnostics").mkdir()
    (run / "diagnostics/summary_rank1.jsonl").write_text("{}\n")
    assert not validate(run, run)["passed"]
