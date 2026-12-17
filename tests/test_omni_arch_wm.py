"""Unit tests for Pillar 1 (impl-arch): HybridPolicy, 170-D WorldModel, ckpt_latest warm-start surgery,
H=32 imagination BPTT + AuxContactHead, TrainConfig --omni-walk preset, and ONNX IR 9 export."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.objective import policy_objective
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.imagination.rollout import imagine
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.nets import (
    Critic,
    CriticCfg,
    HybridPolicy,
    Policy,
    PolicyCfg,
    warmstart_omni_from_mimic_ckpt,
)
from supermimic.world_model.heads import AnalyticHeads, flatten_history_term_major
from supermimic.world_model.state_spec import (
    OMNI_XI_DIM,
    OMNI_XI_OFFSET,
    OMNI_XI_SCALE,
    StateSpecCfg,
)
from supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg

MAIN_REPO = Path("/home/genghaoyang/devel/SuperMimic-Repro-Sim2Real")
CKPT_LATEST = MAIN_REPO / "logs/lafan1_paper_2gpu/ckpt_latest.pt"
LAFAN_NPZ = (
    Path(__file__).resolve().parents[1] / "data/npz/lafan1"
    if (Path(__file__).resolve().parents[1] / "data/npz/lafan1").exists()
    else MAIN_REPO / "data/npz/lafan1"
)


def _make_heads(device: str = "cpu") -> AnalyticHeads:
    m = load_g1_model()
    fk = G1Kinematics(m, device=device, dtype=torch.float32)
    rng = torch.as_tensor(m.jnt_range[1:], dtype=torch.float32, device=device)
    mid, half = rng.mean(-1), 0.5 * (rng[:, 1] - rng[:, 0])
    soft = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
    q0 = torch.as_tensor(m.qpos0[7:36], dtype=torch.float32, device=device)
    return AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, q0)


def test_backward_compatible_defaults():
    pc = PolicyCfg()
    cc = CriticCfg()
    wmc = WorldModelCfg()
    ssc = StateSpecCfg()
    ptc = PolicyTrainerCfg()
    tc = TrainConfig()
    assert not pc.omni_walk and pc.history == 10 and pc.goal_dim == 680
    assert not cc.omni_walk and cc.hidden == (256, 128) and cc.err_dim == 4 and cc.xi_dim == 33
    assert not wmc.omni_walk and not ssc.omni_walk and len(ssc.xi_offset) == 33
    assert not ptc.omni_walk and ptc.history == 10
    assert not tc.omni_walk and tc.warmstart_ckpt is None and tc.schedule.total_iterations == 320_000
    # Legacy Policy has no omni modules attached.
    p_leg = Policy(pc)
    assert not hasattr(p_leg, "history_adapter") and not hasattr(p_leg, "aux_contact_head")
    assert p_leg.decoder.mlp.net[0].in_features == 962


def test_hybrid_policy_and_critic_shapes_and_aux_isolation():
    p = HybridPolicy()
    c = Critic(CriticCfg(omni_walk=True))
    assert p.cfg.omni_walk and p.cfg.history == 15 and p.cfg.goal_dim == 692
    assert p.encoders["motion"].mlp.net[0].in_features == 680
    assert p.history_adapter.mlp.net[0].in_features == 1395
    assert p.aux_contact_head.in_features == 16 and p.aux_contact_head.out_features == 6
    assert p.decoder.mlp.net[0].in_features == 1455
    assert c.mlp.net[0].in_features == 812 and c.mlp.net[0].out_features == 512

    obs = torch.randn(8, 1395, requires_grad=True)
    goal = torch.randn(8, 692, requires_grad=True)
    act = p(obs, goal)
    assert act.shape == (8, 29)
    act.square().sum().backward()
    # AuxContactHead is completely isolated from forward() / ONNX execution path.
    assert p.aux_contact_head.weight.grad is None and p.aux_contact_head.bias.grad is None
    assert p.decoder.mlp.net[0].weight.grad is not None and p.decoder.mlp.net[0].weight.grad.abs().sum() > 0

    p.zero_grad(set_to_none=True)
    pred_xi = p.predict_contact_xi(obs.detach())
    assert pred_xi.shape == (8, 6)
    pred_xi.square().sum().backward()
    assert p.aux_contact_head.weight.grad is not None and p.aux_contact_head.weight.grad.abs().sum() > 0
    assert p.history_adapter.mlp.net[0].weight.grad is not None and p.history_adapter.mlp.net[0].weight.grad.abs().sum() > 0
    assert p.decoder.mlp.net[0].weight.grad is None

    val = c(torch.randn(8, 71), torch.randn(8, 692), torch.randn(8, 41), torch.randn(8, 8))
    assert val.shape == (8,)


@pytest.mark.skipif(not CKPT_LATEST.exists(), reason="needs logs/lafan1_paper_2gpu/ckpt_latest.pt")
def test_warmstart_from_ckpt_latest_exact_parity():
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cpu"
    ck = torch.load(CKPT_LATEST, map_location=dev, weights_only=False)
    heads = _make_heads(dev)

    orig_policy = Policy(PolicyCfg()).to(dev).eval()
    orig_policy.load_state_dict(ck["policy"])
    orig_wm = WorldModel(WorldModelCfg(), heads, dev).eval()
    orig_wm.load_state_dict(ck["wm"])

    omni_policy = HybridPolicy().to(dev).eval()
    omni_wm = WorldModel(WorldModelCfg(omni_walk=True), heads, dev).eval()
    info = warmstart_omni_from_mimic_ckpt(omni_policy, omni_wm, ck)
    assert info["policy_layers"] == len(ck["policy"]) and info["wm_layers"] == len(ck["wm"])

    g = torch.Generator().manual_seed(42)
    # 1. Back-filled 15-frame obs vs 10-frame obs with arbitrary non-zero c_cmd (12).
    # Note: for |a| in [16, 32), 1 IEEE-754 fp32 ULP is 2^-19 = 1.907e-6; use realistic obs scale (*0.15 -> <1e-6 abs)
    # AND verify <1e-12 algebraic identity in fp64 on large-magnitude inputs.
    o0 = torch.randn(1, 32, 93, generator=g) * 0.15
    obs_10_bf = flatten_history_term_major(o0.expand(10, 32, 93))
    obs_15_bf = flatten_history_term_major(o0.expand(15, 32, 93))
    g_kin = torch.randn(32, 680, generator=g) * 0.15
    c_cmd = torch.randn(32, 12, generator=g) * 1.5
    goal_692 = torch.cat([g_kin, c_cmd], dim=-1)
    with torch.no_grad():
        a_orig_bf = orig_policy(obs_10_bf, g_kin)
        a_omni_bf = omni_policy(obs_15_bf, goal_692)
    diff_bf = (a_omni_bf - a_orig_bf).abs().max().item()
    assert diff_bf < 1e-6, f"back-filled warm-start parity diff {diff_bf:.3e} >= 1e-6"

    # 2. Arbitrary oldest 5 frames (0..4) + matching newest 10 frames (5..14), checked in fp32 (<1e-6) and fp64 (<1e-12).
    hist_10 = torch.randn(10, 32, 93, generator=g) * 0.15
    oldest_5 = torch.randn(5, 32, 93, generator=g) * 3.0
    hist_15 = torch.cat([oldest_5, hist_10], dim=0)
    with torch.no_grad():
        a_orig_seq = orig_policy(flatten_history_term_major(hist_10), g_kin)
        a_omni_seq = omni_policy(flatten_history_term_major(hist_15), goal_692)
        a_orig_64 = orig_policy.double()(flatten_history_term_major(hist_10).double(), g_kin.double())
        a_omni_64 = omni_policy.double()(flatten_history_term_major(hist_15).double(), goal_692.double())
        orig_policy.float()
        omni_policy.float()
    diff_seq = (a_omni_seq - a_orig_seq).abs().max().item()
    diff_64 = (a_omni_64 - a_orig_64).abs().max().item()
    assert diff_seq < 1e-6, f"15-frame tail warm-start fp32 diff {diff_seq:.3e} >= 1e-6"
    assert diff_64 < 1e-12, f"15-frame tail warm-start fp64 diff {diff_64:.3e} >= 1e-12"

    # 3. WorldModel step & termination parity at nominal friction (mu=0.75) with arbitrary encoder bias & CoM.
    s = torch.randn(16, 71, generator=g) * 0.2
    s[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    act = torch.randn(16, 29, generator=g) * 0.3
    prev_act = torch.randn(16, 29, generator=g) * 0.5
    bias = torch.randn(16, 29, generator=g) * 0.005
    com = torch.randn(16, 3, generator=g) * 0.02
    xi_33 = torch.cat([torch.full((16, 1), 0.75), bias, com], dim=-1)
    xi_41 = torch.tensor(OMNI_XI_OFFSET, dtype=torch.float32).unsqueeze(0).repeat(16, 1)
    xi_41[:, 8:37] = bias
    xi_41[:, 37:40] = com
    with torch.no_grad():
        s_orig = orig_wm.step(s, act, xi_33)
        s_omni = omni_wm.step(s, act, xi_41, prev_action=prev_act)
    wm_diff = (s_omni - s_orig).abs().max().item()
    assert wm_diff < 1e-6, f"WorldModel warm-start parity diff {wm_diff:.3e} >= 1e-6"


@pytest.mark.skipif(not LAFAN_NPZ.exists(), reason="needs LAFAN1 npz")
def test_wm_170d_window_loss_and_h32_imagination_bptt():
    from supermimic.envs.mdp.motion_library import MotionLibrary, discover_npz

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    files = discover_npz(LAFAN_NPZ, names=["walk1_subject1"])
    heads = _make_heads(dev)
    lib = MotionLibrary([str(f) for f in files], TRACKED_BODIES, heads.default_joint_pos, device=dev)

    wm_cfg = WorldModelCfg(hidden=(256, 256), omni_walk=True)
    wm = WorldModel(wm_cfg, heads, dev)
    assert wm.spec.xi_dim == OMNI_XI_DIM and wm.dynamics.mlp.net[0].in_features == 170

    p_cfg = PolicyCfg(encoder_hidden=(256, 128), decoder_hidden=(256, 128), adapt_hidden=(128, 64), omni_walk=True)
    policy = HybridPolicy(p_cfg).to(dev)
    critic = Critic(CriticCfg(hidden=(128, 64), omni_walk=True), pcfg=p_cfg).to(dev)

    E, T = 8, 64
    buf = ReplayBuffer(E, T, 71, 29, OMNI_XI_DIM, dev, omni_walk=True)
    env_ids = torch.arange(E, device=dev)
    xi = torch.tensor(OMNI_XI_OFFSET, device=dev, dtype=torch.float32).unsqueeze(0).repeat(E, 1)
    xi[:, 0] = 0.35
    xi[:, 1] = 0.95
    for step in range(40):
        fr = torch.full((E,), step, dtype=torch.long, device=dev)
        qpos, qvel = lib.ref_qpos_qvel(fr)
        s = torch.cat([qpos, qvel], dim=-1) + 0.02 * torch.randn(E, 71, device=dev)
        s[:, 3:7] = s[:, 3:7] / s[:, 3:7].norm(dim=-1, keepdim=True)
        a_c = 0.2 * torch.randn(E, 29, device=dev)
        a_e = a_c + 0.05 * torch.randn(E, 29, device=dev)
        c_cmd = torch.zeros(E, 12, device=dev)
        c_cmd[:, 0] = 0.8  # vx* = 0.8 m/s
        c_cmd[:, 2] = 0.5  # wz* = 0.5 rad/s
        c_cmd[:, 3] = 0.8
        c_cmd[:, 5] = 0.5
        c_cmd[:, 10] = 1.0
        c_cmd[:, 11] = 1.0  # m_walk = 1
        r_ref = lib.ref(fr)
        buf.add(
            env_ids,
            s=s,
            a=a_c,
            a_exec=a_e,
            xi=xi,
            r=torch.zeros(E, device=dev),
            done=torch.zeros(E, device=dev),
            frame=fr,
            clip=torch.zeros(E, dtype=torch.long, device=dev),
            terminal=torch.zeros(E, dtype=torch.bool, device=dev),
            ep_start=torch.full((E,), step == 0, dtype=torch.bool, device=dev),
            ema_vel_err=0.05 * torch.randn(E, 3, device=dev),
            cmd_raw=c_cmd[:, :3],
            c_cmd=c_cmd,
            ref_root_pos=r_ref.root_pos_w,
            ref_root_quat=r_ref.root_quat_w,
        )

    # 1. k=8 autoregressive WorldModel window_loss & update.
    wm_tr = WorldModelTrainer(wm, lib, WMTrainerCfg(window=8, batches_per_update=2, batch_size=16, lr=1e-3, compile=None))
    w_batch = buf.sample_windows(16, 8)
    assert w_batch.a_exec_prev is not None and w_batch.a_exec_prev.shape == (16, 29)
    wm_metrics = wm_tr.update(buf)
    assert np.isfinite(wm_metrics["loss"]) and wm_metrics["grad_norm"] > 0.0
    # After 1 update DynamicsMLP last layer is non-zero, so prev_action & xi columns carry gradients.
    loss_wm, _ = wm_tr.loss_on(w_batch)
    wm.zero_grad(set_to_none=True)
    loss_wm.backward()
    w0_grad = wm.dynamics.mlp.net[0].weight.grad
    assert w0_grad is not None and torch.isfinite(w0_grad).all()
    assert w0_grad[:, 100:129].abs().sum() > 0, "prev_action columns received zero gradient"
    assert w0_grad[:, 129:170].abs().sum() > 0, "41-D xi columns received zero gradient"

    # 2. H=32 imagination rollout BPTT gradient verification.
    start = buf.sample_starts(16, 15)
    assert start.hist_states.shape == (15, 16, 71) and start.prev_prev_action is not None
    wm.requires_grad_(False)
    critic.requires_grad_(False)
    policy.zero_grad(set_to_none=True)
    ro = imagine(wm, policy, lib, start, horizon=32, future_frames=10, split_mu_prob=0.5)
    assert ro.states.shape == (33, 16, 71)
    assert ro.actions.shape == (32, 16, 29)
    assert ro.goals.shape == (33, 16, 692)
    assert ro.e_root.shape == (33, 16, 8)
    assert ro.obs_hists is not None and ro.obs_hists.shape == (32, 16, 1395)
    assert ro.xi_norms is not None and ro.xi_norms.shape == (33, 16, 41)

    feat_H = wm.spec.canonical(ro.states[-1])
    v_H = critic(feat_H, ro.goals[-1], ro.xi_norms[-1], ro.e_root[-1])
    J = policy_objective(ro, v_H, 0.99)
    (-J / 32.0).backward()
    dec_g = policy.decoder.mlp.net[0].weight.grad
    assert dec_g is not None and torch.isfinite(dec_g).all()
    assert dec_g[:, 0:32].abs().sum() > 0, "MotionEncoder z_kin path has zero gradient"
    assert dec_g[:, 32:44].abs().sum() > 0, "c_cmd direct skip path has zero gradient"
    assert dec_g[:, 44:60].abs().sum() > 0, "HistoryAdapter z_adapt path has zero gradient"
    assert dec_g[:, 60:1455].abs().sum() > 0, "15-frame obs_hist path has zero gradient"
    assert policy.aux_contact_head.weight.grad is None, "AuxContactHead must not receive BPTT rollout gradient"
    wm.requires_grad_(True)
    critic.requires_grad_(True)

    # 3. Full PolicyTrainer.update (BPTT + 0.1 * AuxContactHead MSE + 812-D Critic GAE update) & injected goal_rollout_fn.
    def custom_rollout_fn(st, H: int, K: int):
        ref71 = lib.ref71(st.frame)[None].expand(H + 1, st.state.shape[0], 71).clone()
        goals = torch.randn(H + 1, st.state.shape[0], 692, device=dev) * 0.1
        goals[..., 691] = 1.0
        return ref71, goals

    pt_cfg = PolicyTrainerCfg(horizon=32, batch_size=16, critic_epochs=2, critic_minibatches=2, compile=None, omni_walk=True)
    pt = PolicyTrainer(wm, policy, critic, lib, pt_cfg, goal_rollout_fn=custom_rollout_fn)
    pi_metrics = pt.update(buf)
    assert np.isfinite(pi_metrics["imag_objective"])
    assert "aux_contact_mse" in pi_metrics and np.isfinite(pi_metrics["aux_contact_mse"])
    assert np.isfinite(pi_metrics["critic_loss"])
    assert policy.aux_contact_head.weight.grad is not None and policy.aux_contact_head.weight.grad.abs().sum() > 0

    # 4. Verify torch.compile compatibility on both _loss_step_omni and ImagStep._step_omni when CUDA is present.
    if torch.cuda.is_available():
        import torch._inductor.config as ind_cfg

        from supermimic.imagination.compiled import ImagStep

        ind_cfg.compile_threads = 1
        wm.enable_compile("default")
        loss_c, _ = wm_tr.loss_on(w_batch)
        loss_c.backward()
        assert torch.isfinite(loss_c)
        wm.requires_grad_(False)
        comp_step = ImagStep(wm, heads.default_joint_pos, compile_mode="default", omni_walk=True)
        ro_c = imagine(wm, policy, lib, start, horizon=4, future_frames=10, step_fn=comp_step, split_mu_prob=0.5)
        ro_c.rewards.sum().backward()
        assert torch.isfinite(ro_c.rewards).all()
        wm.requires_grad_(True)


def test_omni_onnx_ir9_export_and_config(tmp_path):
    from supermimic.deploy import export as exp

    cfg = TrainConfig(run_name="omni_exp", log_root=tmp_path, omni_walk=True)
    cfg.policy.encoder_hidden = (256, 128)
    cfg.policy.decoder_hidden = (256, 128)
    cfg.policy.adapt_hidden = (128, 64)
    policy = HybridPolicy(cfg.policy).eval()

    ckpt_path = tmp_path / "omni_v1_test.pt"
    torch.save({"iteration": 100, "num_updates": 40, "policy": policy.state_dict(), "config": asdict(cfg)}, ckpt_path)

    tbl_path = tmp_path / "loco_v1_deploy_table.npz"
    np.savez(tbl_path, stand_ref_71=np.zeros(71, dtype=np.float32))

    out_root = tmp_path / "deploy_artifacts"
    res = exp.onnx(
        ckpts=(str(ckpt_path),),
        n_random=64,
        out_root=out_root,
        deploy_table=tbl_path,
        allow_reference_fallback=True,
    )
    tag = "omni_v1_test"
    assert res[tag]["ir_version"] == 9
    assert res[tag]["omni_walk"] is True
    assert res[tag]["random"]["max_abs_diff"] < 1e-5
    onnx_file = out_root / tag / "policy.onnx"
    assert onnx_file.exists()
    assert (out_root / tag / "loco_v1_deploy_table.npz").exists()
    m = onnx.load(str(onnx_file))
    onnx.checker.check_model(m)
    assert m.ir_version == 9

    if torch.cuda.is_available() and LAFAN_NPZ.exists():
        dcfg = exp.config(ckpts=(str(ckpt_path),), device="cuda:0", out_root=out_root, deploy_table=tbl_path)
        assert dcfg["omni_walk"] is True
        assert dcfg["obs_history"] == 15
        assert dcfg["goal_dim"] == 692
        saved_json = json.loads((out_root / tag / "deploy_config.json").read_text())
        assert saved_json["omni_walk"] is True and saved_json["obs_history"] == 15 and saved_json["goal_dim"] == 692


def test_train_config_omni_preset_and_curriculum_schedule():
    cfg = TrainConfig(omni_walk=True)
    assert cfg.env.omni_walk and cfg.env.obs_history == 15 and cfg.env.rough_flat
    assert cfg.env.waist_coupling and cfg.env.waist_roll_range == 0.72
    assert cfg.env.dr_waist_roll_damping == (0.0, 3.6)
    assert cfg.env.dr_waist_roll_friction == (0.0, 2.0)
    assert cfg.env.dr_kp_range == (0.85, 1.15)
    assert cfg.env.dr_torso_mass_add == (0.0, 1.8)
    assert cfg.env.dr_action_delay_substeps == 4
    assert cfg.env.imu_sat_prob == 0.75
    assert cfg.policy.history == 15 and cfg.policy.goal_dim == 692
    assert cfg.world_model.state_spec.omni_walk and len(cfg.world_model.state_spec.xi_offset) == 41
    assert tuple(cfg.world_model.state_spec.xi_scale) == OMNI_XI_SCALE
    assert cfg.env.curriculum_stages == (20_000, 30_000, 40_000)
    assert cfg.schedule.total_iterations == 55_000
    assert cfg.schedule.max_hours is None

    from supermimic.config import ScheduleCfg
    from supermimic.training.loop import Trainer

    cfg_ovr = TrainConfig(omni_walk=True, schedule=ScheduleCfg(total_iterations=93_000))
    assert cfg_ovr.schedule.total_iterations == 93_000

    dummy = object.__new__(Trainer)
    dummy.cfg = cfg
    assert dummy.curriculum_stage_at(0) == 1
    assert dummy.curriculum_stage_at(19_999) == 1
    assert dummy.curriculum_stage_at(20_000) == 2
    assert dummy.curriculum_stage_at(29_999) == 2
    assert dummy.curriculum_stage_at(30_000) == 3
    assert dummy.curriculum_stage_at(39_999) == 3
    assert dummy.curriculum_stage_at(40_000) == 4
