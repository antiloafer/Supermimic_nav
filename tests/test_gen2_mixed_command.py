"""Dedicated CPU test suite for M4-B Gen 2+ 70/20/10 mixed-command low-level finetuning wiring.

Covers:
  1. Strict default-OFF zero-diff behavior (TrainConfig, apply_footstep_walk_preset, FootstepWalkCommand
     zero extra state / 17-key plan / identical seeded behavior, loop.py no-op, tyro CLI defaults).
  2. Gen2MixedCmdCfg validation & compute_gen2_mixed_cmd_ratios: exact (0.70, 0.20, 0.10), sum == 1.0,
     Triple Anti-Collapse Lock #1 floor (boundary >= 0.20 across progress in [0, 1]), optional warmup ramp,
     and invalid ratio / missing sampler_ckpt rejection.
  3. Per-env 70/20/10 bucket distribution across N=1024 envs + EpisodePathTable memory decoupling (<= 64 MiB).
  4. Bucket 0 (70% learned path) with both real frozen M3 Sampler_1 v2 checkpoint
     (logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt) and tiny FootstepSamplerNet:
       - 100% B4 kinematic validity (bidirectional >= 0.15 m anti-crossover, <= 1.35 ellipsoid, T in [0.30, 0.55]),
       - phi > 0.65 (G1_RETARGET_PHI_MAX) bit-exact zero-drift lock on u_1,
       - MODE_DS_STOP L3 right-foot anchor on exit_ds=True (both Left-first and Right-first),
       - exact 17-key self.plan preservation & monotonic EpisodePathTable s_cursor advancement.
  5. Bucket 1 (20% boundary + bout+random): extreme valid kinematic boundaries without leg crossover
     (>= 0.15 m bidirectional, <= 1.35 ellipsoid) at elevated edge frequency vs baseline v3 bouts.
  6. Bucket 2 (10% retarget & emergency stop): elevated mid-swing retarget inside [0.20, 0.65] (zero
     mutation at phi > 0.65) and elevated closing/emergency stop frequency.
  7. loop.py wiring: load_frozen_footstep_sampler (eval + requires_grad=False), setup_gen2_mixed_cmd_on_command,
     Trainer._apply_curriculum, _log_gen2_mix_metrics, Trainer.save, and --resume metadata preservation.
  8. Pure-Python isolation of schedule.py (zero torch/mjlab/mujoco).
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from supermimic.config import Gen2MixedCmdCfg, TrainConfig
from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.envs.footstep_sampler import (
    _STANDARD_PLAN_KEYS,
    ELLIPSOID_LIMIT,
    GEN2_BUCKET_BOUNDARY_EXPLORE,
    GEN2_BUCKET_LEARNED_PATH,
    GEN2_BUCKET_RETARGET_STOP,
    MAX_LATERAL_REACH,
    MIN_ANTI_CROSSOVER_Y,
    MIN_LATERAL_CLEARANCE,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    NOMINAL_STANCE_WIDTH,
    RETARGET_PHI_MAX,
    STEP_DX_BACK_MAX,
    STEP_DX_FWD_MAX,
    STEP_DYAW_INWARD_MAX,
    STEP_DYAW_MAX,
    STEP_T_MAX,
    STEP_T_MIN,
    FootstepWalkCommand,
    FootstepWalkCommandCfg,
    build_sampler_obs_state_torch,
    sample_boundary_extreme_footstep,
    sample_bout_relative_footstep,
    sample_gait_bout,
)
from supermimic.envs.path_generator import (
    INVALID_EPISODE_ID,
    PATH_STRAIGHT,
    EpisodePathTable,
)
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.footstep_planner_net import FootstepSamplerNet, FootstepSamplerNetCfg
from supermimic.training.loop import (
    Trainer,
    _load_prior_resume_config,
    _log_gen2_mix_metrics,
    _restore_resume_metadata,
    load_frozen_footstep_sampler,
    setup_gen2_mixed_cmd_on_command,
)
from supermimic.training.schedule import (
    Gen2MixedCmdRatios,
    compute_gen2_mixed_cmd_ratios,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
M3_V2_CKPT = REPO_ROOT / "logs/footstep_sampler_rl_m3_v2/sampler_rl_best.pt"


def _make_mock_footstep_env(num_envs: int, *, step_dt: float = 0.02):
    """Minimal CPU mock ManagerBasedRlEnv + Entity supporting FootstepWalkCommand & Gen 2+ live poses."""
    import mujoco

    model = load_g1_model()
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    q0 = torch.tensor(
        [
            -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
            -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
            0.0, 0.0, 0.0,
            0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
            0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32,
    )
    fk = G1Kinematics(model, device="cpu")
    qpos0 = torch.zeros((1, 36), dtype=torch.float32)
    qpos0[0, 2] = 0.757
    qpos0[0, 3] = 1.0
    qpos0[0, 7:36] = q0
    with torch.no_grad():
        fk0 = fk(qpos0)
    # Match body_names ordering (mj_id 1..nbody-1 -> fk index 1..nbody-1).
    # G1Kinematics includes world body 0; mjlab robot.body_names excludes world body 0.
    pos_b = fk0["pos"][0, 1 : len(body_names) + 1].unsqueeze(0).expand(num_envs, -1, 3).clone()
    quat_b = fk0["quat"][0, 1 : len(body_names) + 1].unsqueeze(0).expand(num_envs, -1, 4).clone()

    limits = torch.stack([torch.full((29,), -2.5), torch.full((29,), 2.5)], dim=-1)
    limits = limits.unsqueeze(0).expand(num_envs, 29, 2).clone()

    data = SimpleNamespace(
        default_joint_pos=q0.unsqueeze(0).expand(num_envs, 29).clone(),
        soft_joint_pos_limits=limits,
        body_link_pos_w=pos_b,
        body_link_quat_w=quat_b,
        body_link_lin_vel_w=torch.zeros_like(pos_b),
        body_link_ang_vel_w=torch.zeros_like(pos_b),
        root_link_pos_w=pos_b[:, body_names.index("pelvis"), :].clone(),
        root_link_quat_w=quat_b[:, body_names.index("pelvis"), :].clone(),
        root_link_lin_vel_w=torch.zeros((num_envs, 3), dtype=torch.float32),
        root_link_ang_vel_b=torch.zeros((num_envs, 3), dtype=torch.float32),
    )

    class _FakeRobot:
        def __init__(self) -> None:
            self.body_names = body_names
            self.joint_names = list(G1_JOINT_NAMES)
            self.data = data

        def find_bodies(self, names, preserve_order: bool = True):
            return [self.body_names.index(nm) for nm in names], list(names)

        def write_joint_state_to_sim(self, joint_pos, joint_vel, env_ids=None) -> None:
            _ = (joint_pos, joint_vel, env_ids)

        def write_root_state_to_sim(self, root_state, env_ids=None) -> None:
            ids = torch.arange(num_envs) if env_ids is None else env_ids
            self.data.root_link_pos_w[ids] = root_state[:, 0:3]
            self.data.root_link_quat_w[ids] = root_state[:, 3:7]
            self.data.root_link_lin_vel_w[ids] = root_state[:, 7:10]

        def reset(self, env_ids=None) -> None:
            _ = env_ids

    robot = _FakeRobot()
    origins = torch.zeros((num_envs, 3), dtype=torch.float32)

    class _FakeScene:
        def __init__(self) -> None:
            self.env_origins = origins

        def __getitem__(self, key: str):
            assert key == "robot"
            return robot

    env = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        step_dt=step_dt,
        reset_buf=torch.zeros(num_envs, dtype=torch.bool),
        scene=_FakeScene(),
    )
    return env, robot


def _assert_b4_step_kinematics_valid(
    dx: torch.Tensor,
    dy: torch.Tensor,
    dpsi: torch.Tensor,
    sign_y: torch.Tensor,
    t_dur: torch.Tensor | None = None,
    *,
    tol: float = 1.0e-5,
) -> None:
    """Assert 100% bidirectional anti-crossover (>= 0.15 m), box bounds, ellipsoid (<= 1.35), and duration."""
    assert torch.isfinite(dx).all() and torch.isfinite(dy).all() and torch.isfinite(dpsi).all()
    assert float(dx.min()) >= STEP_DX_BACK_MAX - tol
    assert float(dx.max()) <= STEP_DX_FWD_MAX + tol

    lat = sign_y * dy
    assert float(lat.min()) >= MIN_LATERAL_CLEARANCE - tol, f"forward crossover: min lat={float(lat.min())}"
    assert float(lat.max()) <= MAX_LATERAL_REACH + tol

    yaw_s = sign_y * dpsi
    assert float(yaw_s.min()) >= STEP_DYAW_INWARD_MAX - tol
    assert float(yaw_s.max()) <= STEP_DYAW_MAX + tol

    # Reverse F_land anti-crossover check
    lat_rev = torch.cos(dpsi) * lat - sign_y * torch.sin(dpsi) * dx
    assert float(lat_rev.min()) >= MIN_ANTI_CROSSOVER_Y - tol, (
        f"reverse F_land crossover: min lat_rev={float(lat_rev.min())}"
    )

    # Coupled reachability ellipsoid check
    dx_lim = torch.where(dx >= 0.0, torch.full_like(dx, STEP_DX_FWD_MAX), torch.full_like(dx, -STEP_DX_BACK_MAX))
    ell = (dx / dx_lim) ** 2 + ((lat - NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
    assert float(ell.max()) <= ELLIPSOID_LIMIT + 2.0e-5, f"ellipsoid violation: max ell={float(ell.max())}"

    if t_dur is not None:
        assert torch.isfinite(t_dur).all()
        assert float(t_dur.min()) >= STEP_T_MIN - tol
        assert float(t_dur.max()) <= STEP_T_MAX + tol


def _extract_rel_step(
    p_ref: torch.Tensor,
    psi_ref: torch.Tensor,
    p_tgt: torch.Tensor,
    psi_tgt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    diff = p_tgt[:, :2] - p_ref[:, :2]
    c = torch.cos(psi_ref)
    s = torch.sin(psi_ref)
    dx = c * diff[:, 0] + s * diff[:, 1]
    dy = -s * diff[:, 0] + c * diff[:, 1]
    dpsi = torch.atan2(torch.sin(psi_tgt - psi_ref), torch.cos(psi_tgt - psi_ref))
    return dx, dy, dpsi


def _make_tiny_sampler(*, use_contact_xi: bool = False) -> FootstepSamplerNet:
    cfg = FootstepSamplerNetCfg(
        use_contact_xi=use_contact_xi,
        obs_hidden_dim=16,
        path_conv_channels=8,
        path_hidden_dim=16,
        tube_hidden_dim=8,
        trunk_hidden_dims=(32,),
    )
    net = FootstepSamplerNet(cfg)
    net.eval()
    return net


# --------------------------------------------------------------------------- 1. Default-OFF zero-diff behavior


def test_default_off_zero_diff_config_preset_and_command():
    # TrainConfig defaults strictly OFF
    base_cfg = TrainConfig()
    assert base_cfg.gen2_mixed_cmd.enabled is False
    assert base_cfg.gen2_mixed_cmd.sampler_ckpt is None
    assert base_cfg.gen2_mixed_cmd.learned_path_ratio == pytest.approx(0.70)
    assert base_cfg.gen2_mixed_cmd.boundary_explore_ratio == pytest.approx(0.20)
    assert base_cfg.gen2_mixed_cmd.retarget_stop_ratio == pytest.approx(0.10)
    assert base_cfg.gen2_mixed_cmd.min_boundary_explore_ratio == pytest.approx(0.20)

    # apply_footstep_walk_preset leaves gen2_mixed_cmd OFF
    fs_cfg = TrainConfig(footstep_walk=True)
    assert fs_cfg.gen2_mixed_cmd.enabled is False
    fs_cfg.apply_footstep_walk_preset()
    assert fs_cfg.gen2_mixed_cmd.enabled is False

    # FootstepWalkCommand with default cfg allocates ZERO Gen 2+ tensors and preserves 17-key plan
    env, _ = _make_mock_footstep_env(16)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(), env)  # type: ignore[arg-type]
    assert cmd.gen2_enabled is False
    assert cmd.env_cmd_bucket is None
    assert cmd.path_episode_id is None
    assert cmd.path_s_cursor is None
    assert cmd._gen2_path_table is None
    assert cmd._gen2_path_gen is None
    assert cmd._gen2_sampler is None
    assert cmd.gen2_mix_metrics() == {}
    assert tuple(cmd.plan.keys()) == _STANDARD_PLAN_KEYS
    assert len(cmd.plan) == 17

    # setup_gen2_mixed_cmd_on_command is a strict no-op when disabled
    assert setup_gen2_mixed_cmd_on_command(cmd, Gen2MixedCmdCfg(), device="cpu") is None
    assert cmd.gen2_enabled is False

    # Running reset + ticks keeps 17 keys and leaves Gen 2+ untouched
    torch.manual_seed(1234)
    cmd.reset()
    for _ in range(10):
        cmd.compute(0.02)
    assert cmd.gen2_enabled is False
    assert len(cmd.plan) == 17
    assert cmd.gen2_mix_metrics() == {}

    # Seeded bit-exact determinism with default OFF
    env2, _ = _make_mock_footstep_env(16)
    cmd2 = FootstepWalkCommand(FootstepWalkCommandCfg(), env2)  # type: ignore[arg-type]
    torch.manual_seed(1234)
    cmd2.reset()
    for _ in range(10):
        cmd2.compute(0.02)
    for k in _STANDARD_PLAN_KEYS:
        assert torch.equal(cmd.plan[k], cmd2.plan[k]), f"default-OFF plan[{k}] diverged!"


# --------------------------------------------------------------------------- 2. Ratio scheduler & anti-collapse floor


def test_gen2_mixed_cmd_ratios_scheduler_and_anti_collapse_floor():
    cfg = Gen2MixedCmdCfg()
    for p in (0.0, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0):
        r = compute_gen2_mixed_cmd_ratios(p, cfg)
        assert isinstance(r, Gen2MixedCmdRatios)
        assert r.learned_path_ratio == pytest.approx(0.70, abs=1e-12)
        assert r.boundary_explore_ratio == pytest.approx(0.20, abs=1e-12)
        assert r.retarget_stop_ratio == pytest.approx(0.10, abs=1e-12)
        assert r.learned_path_ratio + r.boundary_explore_ratio + r.retarget_stop_ratio == pytest.approx(1.0, abs=1e-12)
        assert r.boundary_explore_ratio >= cfg.min_boundary_explore_ratio - 1e-12
        assert r.ramp_alpha == pytest.approx(1.0)

    # Optional warmup ramp: learned ramps 0 -> 0.70 while boundary NEVER drops below 0.20
    cfg_ramp = Gen2MixedCmdCfg(ramp_iters=1000)
    r0 = compute_gen2_mixed_cmd_ratios(0.0, cfg_ramp, iteration=0, total_iterations=10_000)
    r_mid = compute_gen2_mixed_cmd_ratios(0.05, cfg_ramp, iteration=500, total_iterations=10_000)
    r_done = compute_gen2_mixed_cmd_ratios(0.10, cfg_ramp, iteration=1000, total_iterations=10_000)
    r_end = compute_gen2_mixed_cmd_ratios(1.0, cfg_ramp, iteration=10_000, total_iterations=10_000)

    assert r0.learned_path_ratio == pytest.approx(0.0, abs=1e-12)
    assert r0.boundary_explore_ratio == pytest.approx(0.90, abs=1e-12)
    assert r0.retarget_stop_ratio == pytest.approx(0.10, abs=1e-12)

    assert r_mid.learned_path_ratio == pytest.approx(0.35, abs=1e-6)
    assert r_mid.boundary_explore_ratio == pytest.approx(0.55, abs=1e-6)
    assert r_mid.retarget_stop_ratio == pytest.approx(0.10, abs=1e-12)

    for rr in (r0, r_mid, r_done, r_end):
        assert rr.learned_path_ratio + rr.boundary_explore_ratio + rr.retarget_stop_ratio == pytest.approx(1.0, abs=1e-12)
        assert rr.boundary_explore_ratio >= cfg_ramp.min_boundary_explore_ratio - 1e-12

    assert r_done.learned_path_ratio == pytest.approx(0.70, abs=1e-12)
    assert r_end.boundary_explore_ratio == pytest.approx(0.20, abs=1e-12)

    # Invalid ratio & config rejection
    with pytest.raises(ValueError, match="sampler_ckpt"):
        Gen2MixedCmdCfg(enabled=True, sampler_ckpt=None)
    with pytest.raises(ValueError, match="footstep_walk"):
        TrainConfig(gen2_mixed_cmd=Gen2MixedCmdCfg(enabled=True, sampler_ckpt="dummy.pt"))
    with pytest.raises(ValueError, match="sum to 1.0"):
        Gen2MixedCmdCfg(learned_path_ratio=0.70, boundary_explore_ratio=0.25, retarget_stop_ratio=0.10)
    with pytest.raises(ValueError, match="min_boundary_explore_ratio"):
        Gen2MixedCmdCfg(
            learned_path_ratio=0.80,
            boundary_explore_ratio=0.10,
            retarget_stop_ratio=0.10,
            min_boundary_explore_ratio=0.20,
        )
    with pytest.raises(ValueError, match="anti-collapse floor"):
        Gen2MixedCmdCfg(min_boundary_explore_ratio=0.0)
    with pytest.raises(ValueError, match="must be in"):
        Gen2MixedCmdCfg(learned_path_ratio=-0.10, boundary_explore_ratio=1.0, retarget_stop_ratio=0.10)
    with pytest.raises(ValueError, match="finite"):
        compute_gen2_mixed_cmd_ratios(float("nan"), cfg)

    # Post-mutation guard in compute_gen2_mixed_cmd_ratios
    mut_cfg = Gen2MixedCmdCfg()
    mut_cfg.boundary_explore_ratio = 0.05
    mut_cfg.learned_path_ratio = 0.85
    with pytest.raises(ValueError, match="min_boundary_explore_ratio"):
        compute_gen2_mixed_cmd_ratios(1.0, mut_cfg)


# --------------------------------------------------------------------------- 3. 70/20/10 bucket distribution & memory


def test_per_env_70_20_10_bucket_distribution_and_path_table_decoupling():
    torch.manual_seed(7)
    n_envs = 1024
    env, _ = _make_mock_footstep_env(n_envs)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(ds_spawn_prob=0.0), env)  # type: ignore[arg-type]
    tiny_net = _make_tiny_sampler(use_contact_xi=False)
    cfg = Gen2MixedCmdCfg(path_table_capacity=2048, deterministic_sampler=True)
    cmd.configure_gen2_mixed_cmd(tiny_net, cfg)
    cmd.reset()

    assert cmd.gen2_enabled is True
    assert cmd.env_cmd_bucket is not None and cmd.env_cmd_bucket.shape == (n_envs,)
    assert set(cmd.plan.keys()) == set(_STANDARD_PLAN_KEYS) and len(cmd.plan) == 17

    b = cmd.env_cmd_bucket
    frac_l = float((b == GEN2_BUCKET_LEARNED_PATH).float().mean().item())
    frac_b = float((b == GEN2_BUCKET_BOUNDARY_EXPLORE).float().mean().item())
    frac_r = float((b == GEN2_BUCKET_RETARGET_STOP).float().mean().item())
    assert frac_l + frac_b + frac_r == pytest.approx(1.0, abs=1e-6)
    assert 0.65 <= frac_l <= 0.75, f"expected ~0.70 learned, got {frac_l:.3f}"
    assert 0.15 <= frac_b <= 0.25, f"expected ~0.20 boundary, got {frac_b:.3f}"
    assert 0.06 <= frac_r <= 0.14, f"expected ~0.10 retarget_stop, got {frac_r:.3f}"

    # EpisodePathTable holds compact int32/float32 index decoupled from self.plan (<= 64 MiB at 4096x1000)
    assert cmd.path_episode_id is not None and cmd.path_episode_id.dtype == torch.int32
    assert cmd.path_s_cursor is not None and cmd.path_s_cursor.dtype == torch.float32
    assert "path_episode_id" not in cmd.plan and "path_s_cursor" not in cmd.plan
    assert bool((cmd.path_episode_id[b == GEN2_BUCKET_LEARNED_PATH] >= 0).all().item())
    assert bool((cmd.path_episode_id[b != GEN2_BUCKET_LEARNED_PATH] == INVALID_EPISODE_ID).all().item())

    default_tbl = EpisodePathTable(capacity_episodes=16384, num_knots=32, max_obstacles=6, num_envs=4096)
    assert default_tbl.total_memory_bytes(num_envs=4096, replay_capacity=1000) <= 64 * 1024 * 1024

    # set_gen2_mix_ratios rejects violations of anti-collapse floor
    with pytest.raises(ValueError, match="min_boundary_explore_ratio"):
        cmd.set_gen2_mix_ratios(0.85, 0.05, 0.10)
    cmd.set_gen2_mix_ratios(0.60, 0.30, 0.10)
    metrics = cmd.gen2_mix_metrics()
    assert metrics["ratio_learned_target"] == pytest.approx(0.60)
    assert metrics["ratio_boundary_target"] == pytest.approx(0.30)
    assert metrics["valid_path_frac"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- 4. Bucket 0 (Learned Path): real M3 ckpt,
#                                                                               phi>0.65 lock & DS-stop L3 anchor


def test_bucket0_learned_path_real_m3_sampler_kinematics_phi_lock_and_ds_exit():
    torch.manual_seed(19)
    n_envs = 32
    env, robot = _make_mock_footstep_env(n_envs)
    cmd = FootstepWalkCommand(
        FootstepWalkCommandCfg(ds_spawn_prob=0.0, initial_step_scale=1.0),
        env,  # type: ignore[arg-type]
    )

    if M3_V2_CKPT.is_file():
        sampler = load_frozen_footstep_sampler(M3_V2_CKPT, device="cpu")
    else:
        sampler = _make_tiny_sampler(use_contact_xi=True)
        sampler.requires_grad_(False)

    assert sampler.training is False
    assert all(not p.requires_grad for p in sampler.parameters())

    cfg = Gen2MixedCmdCfg(
        learned_path_ratio=0.70,
        boundary_explore_ratio=0.20,
        retarget_stop_ratio=0.10,
        replan_period_s=0.08,
        deterministic_sampler=True,
        path_table_capacity=256,
    )
    cmd.configure_gen2_mixed_cmd(sampler, cfg)
    cmd.set_curriculum(step_scale=1.0, retarget_prob=0.15)
    cmd.reset()

    # Force all 32 envs into Bucket 0 with fresh straight paths to thoroughly exercise learned-path stepping.
    all_ids = torch.arange(n_envs, dtype=torch.long)
    cmd._gen2_env_bucket[:] = GEN2_BUCKET_LEARNED_PATH
    p_l, _, _, psi_l, p_r, _, _, psi_r = cmd._live_sole_poses_local_w()
    p_l[:, 2] = 0.0
    p_r[:, 2] = 0.0
    cmd._gen2_path_gen.sample_episodes(
        all_ids,
        0.5 * (p_l[:, :2] + p_r[:, :2]),
        0.5 * (psi_l + psi_r),
        family_ids=PATH_STRAIGHT,
        difficulty=1.0,
        obstacle_prob=0.5,
    )
    cmd._gen2_replan_timer.zero_()
    cmd._replan_learned_path_envs(all_ids, p_l=p_l, psi_l=psi_l, p_r=p_r, psi_r=psi_r, dt_f=0.02)
    assert len(cmd.plan) == 17

    # Step 25 ticks (0.50 s -> covers multiple 0.08 s replans AND touchdown transition at phi >= 1.0)
    for tick in range(25):
        # Slowly translate robot along +X so s_cursor advances along straight path
        robot.data.body_link_pos_w[:, :, 0] += 0.012
        robot.data.root_link_pos_w[:, 0] += 0.012
        cmd.compute(0.02)
        assert len(cmd.plan) == 17

        sw_mask = cmd.plan["mode"] != MODE_DS_STOP
        if bool(sw_mask.any().item()):
            sw_l = cmd.plan["mode"][sw_mask] == MODE_LEFT_SWING
            sign_y = torch.where(sw_l, 1.0, -1.0)
            dx1, dy1, dpsi1 = _extract_rel_step(
                cmd.plan["p0_w"][sw_mask],
                cmd.plan["psi0_w"][sw_mask],
                cmd.plan["p1_w"][sw_mask],
                cmd.plan["psi1_w"][sw_mask],
            )
            _assert_b4_step_kinematics_valid(dx1, dy1, dpsi1, sign_y, cmd.plan["t1_dur"][sw_mask])

            # Check u_2 kinematics for non-closing-stop swing rows
            open_u2 = sw_mask & (cmd.plan["stop_flag_1"] <= 0.5)
            if bool(open_u2.any().item()):
                sw2_l = ~(cmd.plan["mode"][open_u2] == MODE_LEFT_SWING)
                sign_y2 = torch.where(sw2_l, 1.0, -1.0)
                dx2, dy2, dpsi2 = _extract_rel_step(
                    cmd.plan["p1_w"][open_u2],
                    cmd.plan["psi1_w"][open_u2],
                    cmd.plan["p2_w"][open_u2],
                    cmd.plan["psi2_w"][open_u2],
                )
                _assert_b4_step_kinematics_valid(dx2, dy2, dpsi2, sign_y2, cmd.plan["t2_dur"][open_u2])

    assert cmd.path_s_cursor is not None and float(cmd.path_s_cursor.mean().item()) > 0.15
    assert cmd.gen2_mix_metrics()["replan_count"] > n_envs * 4

    # --- Hard Invariant A: phi > 0.65 (G1_RETARGET_PHI_MAX) bit-exact zero-drift lock on u_1 ---
    cmd.plan["mode"][:] = torch.where(all_ids % 2 == 0, MODE_LEFT_SWING, MODE_RIGHT_SWING)
    cmd.plan["phi"][:] = RETARGET_PHI_MAX + 0.12  # 0.77 > 0.65!
    cmd.plan["t1_dur"][:] = 0.44
    cmd.plan["stop_flag_1"][:] = 0.0
    p_l, _, _, psi_l, p_r, _, _, psi_r = cmd._live_sole_poses_local_w()
    p_l[:, 2] = 0.0
    p_r[:, 2] = 0.0
    is_l = cmd.plan["mode"] == MODE_LEFT_SWING
    sign_y_l = torch.where(is_l, 1.0, -1.0)
    cmd.plan["p0_w"][:] = torch.where(is_l[:, None], p_r, p_l)
    cmd.plan["psi0_w"][:] = torch.where(is_l, psi_r, psi_l)
    # Set distinctive non-trivial u_1 target to verify exact 0.0 drift
    cmd.plan["p1_w"][:, 0] = cmd.plan["p0_w"][:, 0] + 0.19
    cmd.plan["p1_w"][:, 1] = cmd.plan["p0_w"][:, 1] + sign_y_l * 0.27
    cmd.plan["p1_w"][:, 2] = 0.0
    cmd.plan["psi1_w"][:] = cmd.plan["psi0_w"] + sign_y_l * 0.11

    p0_before = cmd.plan["p0_w"].clone()
    psi0_before = cmd.plan["psi0_w"].clone()
    p1_before = cmd.plan["p1_w"].clone()
    psi1_before = cmd.plan["psi1_w"].clone()
    t1_before = cmd.plan["t1_dur"].clone()
    sf1_before = cmd.plan["stop_flag_1"].clone()
    phi_before = cmd.plan["phi"].clone()

    locks_before = cmd.gen2_mix_metrics()["u1_lock_count"]
    cmd._replan_learned_path_envs(all_ids, p_l=p_l, psi_l=psi_l, p_r=p_r, psi_r=psi_r, dt_f=0.02)

    assert torch.equal(cmd.plan["p0_w"], p0_before)
    assert torch.equal(cmd.plan["psi0_w"], psi0_before)
    assert torch.equal(cmd.plan["p1_w"], p1_before), "u_1 position drifted at phi > 0.65!"
    assert torch.equal(cmd.plan["psi1_w"], psi1_before), "u_1 yaw drifted at phi > 0.65!"
    assert torch.equal(cmd.plan["t1_dur"], t1_before), "t1_dur drifted at phi > 0.65!"
    assert torch.equal(cmd.plan["stop_flag_1"], sf1_before), "stop_flag_1 drifted at phi > 0.65!"
    assert torch.equal(cmd.plan["phi"], phi_before)
    assert cmd.gen2_mix_metrics()["u1_lock_count"] == locks_before + n_envs

    # --- Hard Invariant B: MODE_DS_STOP L3 right-foot anchor (exit_ds=True) ---
    # Use a deterministic stub sampler that predicts stop=0 and explicit Left-first vs Right-first
    class _StubDSSampler:
        num_waypoints = 10
        num_obs_slots = 6
        use_contact_xi = False

        def __init__(self, first_left: bool) -> None:
            self.first_left = first_left

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def requires_grad_(self, _flag: bool):
            return self

        def predict(self, obs_state, path_waypoints, obs_tubes, **_kw):
            bsz = obs_state.shape[0]
            dev = obs_state.device
            s0 = 1.0 if self.first_left else -1.0
            steps = torch.zeros((bsz, 3, 4, 4), device=dev, dtype=torch.float32)
            steps[:, :, 0, 0] = 0.20
            steps[:, :, 0, 1] = s0 * 0.24
            steps[:, :, 0, 2] = 0.0
            steps[:, :, 0, 3] = 0.40
            steps[:, :, 1, 0] = 0.20
            steps[:, :, 1, 1] = -s0 * 0.24
            steps[:, :, 1, 2] = 0.0
            steps[:, :, 1, 3] = 0.40
            return SimpleNamespace(
                steps_raw=steps,
                stop_flags=torch.zeros((bsz, 3, 4), device=dev, dtype=torch.float32),
                pi_logits=torch.tensor([[2.0, 0.0, 0.0]], device=dev).expand(bsz, 3),
                pi_probs=torch.tensor([[0.8, 0.1, 0.1]], device=dev).expand(bsz, 3),
                first_swing_is_left=torch.full((bsz,), self.first_left, dtype=torch.bool, device=dev),
                u1_locked=torch.zeros((bsz,), dtype=torch.bool, device=dev),
            )

    # Distinct asymmetric L/R poses so anchoring on Right vs Left foot is unambiguously testable!
    p_l_asym = torch.tensor([[0.05, 0.14, 0.0]]).expand(n_envs, 3).clone()
    psi_l_asym = torch.full((n_envs,), 0.15)
    p_r_asym = torch.tensor([[-0.03, -0.11, 0.0]]).expand(n_envs, 3).clone()
    psi_r_asym = torch.full((n_envs,), -0.08)

    for first_left, expected_mode, exp_p0, exp_psi0, exp_sign in (
        (True, MODE_LEFT_SWING, p_r_asym, psi_r_asym, 1.0),
        (False, MODE_RIGHT_SWING, p_l_asym, psi_l_asym, -1.0),
    ):
        cmd._gen2_sampler = _StubDSSampler(first_left=first_left)
        cmd.plan["mode"][:] = MODE_DS_STOP
        cmd.plan["p0_w"][:] = p_l_asym
        cmd.plan["psi0_w"][:] = psi_l_asym
        cmd.plan["p1_w"][:] = p_r_asym
        cmd.plan["psi1_w"][:] = psi_r_asym
        cmd.plan["phi"][:] = 1.0
        cmd.plan["stop_flag_1"][:] = 1.0
        cmd.plan["stop_flag_2"][:] = 1.0

        exits_before = cmd.gen2_mix_metrics()["ds_exit_count"]
        cmd._replan_learned_path_envs(
            all_ids, p_l=p_l_asym, psi_l=psi_l_asym, p_r=p_r_asym, psi_r=psi_r_asym, dt_f=0.02
        )
        assert bool((cmd.plan["mode"] == expected_mode).all().item())
        assert bool((cmd.plan["phi"] == 0.0).all().item())
        torch.testing.assert_close(cmd.plan["p0_w"], exp_p0, atol=1e-6, rtol=0)
        torch.testing.assert_close(cmd.plan["psi0_w"], exp_psi0, atol=1e-6, rtol=0)
        dx1, dy1, dpsi1 = _extract_rel_step(
            cmd.plan["p0_w"], cmd.plan["psi0_w"], cmd.plan["p1_w"], cmd.plan["psi1_w"]
        )
        torch.testing.assert_close(dx1, torch.full((n_envs,), 0.20), atol=1e-4, rtol=0)
        torch.testing.assert_close(dy1, torch.full((n_envs,), exp_sign * 0.24), atol=1e-4, rtol=0)
        torch.testing.assert_close(dpsi1, torch.zeros((n_envs,)), atol=1e-4, rtol=0)
        assert cmd.gen2_mix_metrics()["ds_exit_count"] == exits_before + n_envs


# --------------------------------------------------------------------------- 5. Bucket 1 (Boundary Exploration)


def test_bucket1_boundary_extreme_steps_valid_and_hit_edges():
    torch.manual_seed(29)
    n = 2048
    sw_l = (torch.arange(n) % 2) == 0
    sign_y = torch.where(sw_l, 1.0, -1.0)

    dx, dy, dz, dpsi, t_dur = sample_boundary_extreme_footstep(sw_l, step_scale=1.0)
    assert torch.allclose(dz, torch.zeros_like(dz))
    _assert_b4_step_kinematics_valid(dx, dy, dpsi, sign_y, t_dur)

    # Compare edge coverage vs baseline v3 bout sampler
    bt, _, bc = sample_gait_bout(n, torch.device("cpu"))
    dx_v3, dy_v3, _, dpsi_v3 = sample_bout_relative_footstep(sw_l, bt, bc, step_scale=1.0)

    lat = sign_y * dy
    lat_v3 = sign_y * dy_v3
    dx_lim = torch.where(dx >= 0.0, torch.full_like(dx, STEP_DX_FWD_MAX), torch.full_like(dx, -STEP_DX_BACK_MAX))
    ell = (dx / dx_lim) ** 2 + ((lat - NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
    dx_lim_v3 = torch.where(
        dx_v3 >= 0.0, torch.full_like(dx_v3, STEP_DX_FWD_MAX), torch.full_like(dx_v3, -STEP_DX_BACK_MAX)
    )
    ell_v3 = (dx_v3 / dx_lim_v3) ** 2 + ((lat_v3 - NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi_v3 / 0.52) ** 2

    # All key kinematic edges are actively exercised
    assert float((dx > 0.31).float().mean().item()) > 0.15
    assert float((dx < -0.17).float().mean().item()) > 0.10
    assert float((lat > 0.31).float().mean().item()) > 0.12
    assert float((lat < 0.18).float().mean().item()) > 0.10
    assert float((dpsi.abs() > 0.34).float().mean().item()) > 0.08
    assert float((t_dur <= 0.34).float().mean().item()) > 0.25
    assert float((t_dur >= 0.50).float().mean().item()) > 0.04
    assert float(ell.mean().item()) > float(ell_v3.mean().item()) + 0.15

    # End-to-end inside FootstepWalkCommand Bucket 1 across step transitions
    env, _ = _make_mock_footstep_env(256)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(ds_spawn_prob=0.0, initial_step_scale=1.0), env)  # type: ignore[arg-type]
    cfg = Gen2MixedCmdCfg(
        learned_path_ratio=0.0,
        boundary_explore_ratio=0.90,
        retarget_stop_ratio=0.10,
        boundary_extreme_prob=0.80,
        path_table_capacity=64,
    )
    cmd.configure_gen2_mixed_cmd(_make_tiny_sampler(), cfg)
    cmd.set_curriculum(step_scale=1.0, retarget_prob=0.0)
    cmd.reset()
    cmd._gen2_env_bucket[:] = GEN2_BUCKET_BOUNDARY_EXPLORE
    for _ in range(30):
        cmd.compute(0.02)
        sw = cmd.plan["mode"] != MODE_DS_STOP
        if bool(sw.any().item()):
            sw_l_c = cmd.plan["mode"][sw] == MODE_LEFT_SWING
            sy = torch.where(sw_l_c, 1.0, -1.0)
            dx_c, dy_c, dpsi_c = _extract_rel_step(
                cmd.plan["p0_w"][sw], cmd.plan["psi0_w"][sw], cmd.plan["p1_w"][sw], cmd.plan["psi1_w"][sw]
            )
            _assert_b4_step_kinematics_valid(dx_c, dy_c, dpsi_c, sy, cmd.plan["t1_dur"][sw])
    assert cmd.gen2_mix_metrics()["boundary_extreme_steps"] > 100


# --------------------------------------------------------------------------- 6. Bucket 2 (Retarget & Emergency Stop)


def test_bucket2_elevated_retarget_and_emergency_stop_with_phi_lock():
    torch.manual_seed(43)
    n_envs = 512
    env, _ = _make_mock_footstep_env(n_envs)
    cmd = FootstepWalkCommand(
        FootstepWalkCommandCfg(ds_spawn_prob=0.0, initial_step_scale=1.0),
        env,  # type: ignore[arg-type]
    )
    cfg = Gen2MixedCmdCfg(
        learned_path_ratio=0.0,
        boundary_explore_ratio=0.50,
        retarget_stop_ratio=0.50,
        retarget_bucket_retarget_prob=0.70,
        retarget_bucket_stop_prob=0.45,
        boundary_extreme_prob=0.0,
        path_table_capacity=64,
    )
    cmd.configure_gen2_mixed_cmd(_make_tiny_sampler(), cfg)
    cmd.set_curriculum(step_scale=1.0, retarget_prob=0.05)
    cmd.reset()

    # Exact 50/50 split: first 256 envs in Bucket 1 (baseline), last 256 envs in Bucket 2 (retarget+stop)
    cmd._gen2_env_bucket[:256] = GEN2_BUCKET_BOUNDARY_EXPLORE
    cmd._gen2_env_bucket[256:] = GEN2_BUCKET_RETARGET_STOP
    cmd.plan["mode"][:] = MODE_LEFT_SWING
    cmd.plan["phi"][:] = 0.0
    cmd.plan["t1_dur"][:] = 0.40
    cmd.plan["stop_flag_1"][:] = 0.0
    cmd.plan["stop_flag_2"][:] = 0.0
    cmd.plan["retarget_done"][:] = False

    b1_ret_hits = 0
    b2_ret_hits = 0
    b1_stop2_hits = 0
    b2_stop2_hits = 0
    for _ in range(50):
        prev_ret = cmd.plan["retarget_done"].clone()
        prev_phi = cmd.plan["phi"].clone()
        prev_p1 = cmd.plan["p1_w"].clone()
        prev_mode = cmd.plan["mode"].clone()
        prev_sf2 = cmd.plan["stop_flag_2"].clone()
        cmd.compute(0.02)

        # Verify phi > 0.65 hardware lock NEVER mutates u_1 in Bucket 2!
        locked_still_sw = (
            (prev_mode != MODE_DS_STOP)
            & (cmd.plan["mode"] == prev_mode)
            & (prev_phi > RETARGET_PHI_MAX)
            & (cmd.plan["phi"] > prev_phi)
        )
        if bool(locked_still_sw.any().item()):
            assert torch.equal(cmd.plan["p1_w"][locked_still_sw], prev_p1[locked_still_sw]), (
                "Bucket 2 mutated u_1 when phi > 0.65!"
            )

        new_ret = (~prev_ret) & cmd.plan["retarget_done"]
        b1_ret_hits += int(new_ret[:256].sum().item())
        b2_ret_hits += int(new_ret[256:].sum().item())

        new_stop2 = (prev_sf2 <= 0.5) & (cmd.plan["stop_flag_2"] > 0.5)
        b1_stop2_hits += int(new_stop2[:256].sum().item())
        b2_stop2_hits += int(new_stop2[256:].sum().item())

    # Bucket 2 retarget rate and stop rate must be dramatically elevated over Bucket 1!
    assert b2_ret_hits > 4 * max(b1_ret_hits, 1), f"expected b2 retarget >> b1: b2={b2_ret_hits}, b1={b1_ret_hits}"
    assert b2_stop2_hits > 1.8 * max(b1_stop2_hits, 1), (
        f"expected b2 emergency stop > b1: b2={b2_stop2_hits}, b1={b1_stop2_hits}"
    )
    assert cmd.gen2_mix_metrics()["retarget_bucket_triggers"] == float(b2_ret_hits)


# --------------------------------------------------------------------------- 7. loop.py wiring, logging, resume & tyro


def test_loop_helper_wiring_curriculum_telemetry_resume_and_tyro(tmp_path: Path):
    import tyro

    # Prepare checkpoint path (real M3 v2 ckpt if present, else save a tiny checkpoint)
    if M3_V2_CKPT.is_file():
        ckpt_path = M3_V2_CKPT
    else:
        ckpt_path = tmp_path / "tiny_sampler.pt"
        _make_tiny_sampler(use_contact_xi=True).save_checkpoint(ckpt_path)

    # Missing checkpoint fails cleanly
    with pytest.raises(FileNotFoundError):
        load_frozen_footstep_sampler(tmp_path / "missing_sampler.pt", device="cpu")

    # load_frozen_footstep_sampler sets eval() and freezes all parameters
    frozen = load_frozen_footstep_sampler(ckpt_path, device="cpu")
    assert frozen.training is False
    assert all(not p.requires_grad for p in frozen.parameters())

    # setup_gen2_mixed_cmd_on_command wires command cleanly
    env, _ = _make_mock_footstep_env(64)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(), env)  # type: ignore[arg-type]
    g2_cfg = Gen2MixedCmdCfg(
        enabled=True,
        sampler_ckpt=str(ckpt_path),
        ramp_iters=1000,
        path_table_capacity=128,
        deterministic_sampler=True,
    )
    wired_net = setup_gen2_mixed_cmd_on_command(cmd, g2_cfg, device="cpu")
    assert wired_net is not None
    assert wired_net.training is False
    assert all(not p.requires_grad for p in wired_net.parameters())
    assert cmd.gen2_enabled is True
    cmd.reset()

    # Trainer._apply_curriculum updates Gen 2+ ratios on command and honors ramp + floor
    tr = object.__new__(Trainer)
    tr.cfg = TrainConfig(footstep_walk=True, gen2_mixed_cmd=g2_cfg)
    tr.cfg.schedule.total_iterations = 10_000
    tr.env = env
    tr.command = cmd
    tr.amp_disc = None
    tr.is_main = False
    tr._curriculum_stage = 0
    tr._footstep_schedule = None
    tr._gen2_sampler = wired_net
    tr._gen2_ratios = None
    tr.policy_trainer = SimpleNamespace(set_curriculum=lambda *a, **kw: None)

    tr._apply_curriculum(iteration=0)
    assert tr._gen2_ratios is not None
    assert tr._gen2_ratios.learned_path_ratio == pytest.approx(0.0, abs=1e-12)
    assert tr._gen2_ratios.boundary_explore_ratio == pytest.approx(0.90, abs=1e-12)
    assert cmd._gen2_ratio_learned == pytest.approx(0.0, abs=1e-12)

    tr._apply_curriculum(iteration=500)
    assert tr._gen2_ratios.learned_path_ratio == pytest.approx(0.35, abs=1e-6)
    assert tr._gen2_ratios.boundary_explore_ratio == pytest.approx(0.55, abs=1e-6)
    assert cmd._gen2_ratio_learned == pytest.approx(0.35, abs=1e-6)

    tr._apply_curriculum(iteration=10_000)
    assert tr._gen2_ratios.learned_path_ratio == pytest.approx(0.70, abs=1e-12)
    assert tr._gen2_ratios.boundary_explore_ratio == pytest.approx(0.20, abs=1e-12)
    assert cmd._gen2_ratio_boundary >= g2_cfg.min_boundary_explore_ratio - 1e-12

    # Telemetry logging writes finite gen2/* scalars
    scalars: dict[str, float] = {}
    writer_stub = SimpleNamespace(add_scalar=lambda tag, val, step: scalars.__setitem__(tag, float(val)))
    _log_gen2_mix_metrics(writer_stub, tr._gen2_ratios, cmd, step=100)  # type: ignore[arg-type]
    for req_key in (
        "gen2/ratio_learned",
        "gen2/ratio_boundary",
        "gen2/ratio_retarget_stop",
        "gen2/ramp_alpha",
        "gen2/frac_learned_active",
        "gen2/frac_boundary_active",
        "gen2/frac_retarget_active",
        "gen2/replan_count",
        "gen2/valid_path_frac",
    ):
        assert req_key in scalars and math.isfinite(scalars[req_key]), f"missing/non-finite {req_key}"

    # Trainer.save & --resume preservation (and explicit --gen2-mixed-cmd.no-enabled override)
    tr.is_main = True
    tr.log_dir = tmp_path
    tr.iteration = 500
    tr.num_updates = 200
    tr.wm = torch.nn.Linear(2, 2)
    tr.policy = torch.nn.Linear(2, 2)
    tr.critic = torch.nn.Linear(2, 1)
    tr.wm_trainer = SimpleNamespace(opt=torch.optim.Adam(tr.wm.parameters(), lr=1e-4))
    tr.policy_trainer = SimpleNamespace(
        opt=torch.optim.Adam(tr.policy.parameters(), lr=1e-4),
        critic_opt=torch.optim.Adam(tr.critic.parameters(), lr=1e-4),
        target_critic=torch.nn.Linear(2, 1),
    )
    tr.amp_trainer = None
    tr.reward_cfg = None
    tr.save("gen2_ckpt.pt")

    prior = _load_prior_resume_config(tmp_path / "gen2_ckpt.pt", tmp_path / "other_log", peek_ckpt=True)
    assert prior is not None and "gen2_mixed_cmd" in prior

    cfg_res = TrainConfig(footstep_walk=True)
    assert cfg_res.gen2_mixed_cmd.enabled is False
    restored = _restore_resume_metadata(cfg_res, prior, argv=["--footstep-walk", "--resume", "gen2_ckpt.pt"])
    assert cfg_res.gen2_mixed_cmd.enabled is True
    assert cfg_res.gen2_mixed_cmd.sampler_ckpt == str(ckpt_path)
    assert cfg_res.gen2_mixed_cmd.ramp_iters == 1000
    assert any("gen2_mixed_cmd.enabled" in r for r in restored)

    cfg_off_ovr = TrainConfig(footstep_walk=True)
    _restore_resume_metadata(
        cfg_off_ovr,
        prior,
        argv=["--footstep-walk", "--resume", "gen2_ckpt.pt", "--gen2-mixed-cmd.no-enabled"],
    )
    assert cfg_off_ovr.gen2_mixed_cmd.enabled is False

    # tyro CLI round-trip (default OFF + opt-in ON)
    cfg_cli_off = tyro.cli(TrainConfig, args=["--footstep-walk"])
    assert cfg_cli_off.gen2_mixed_cmd.enabled is False
    cfg_cli_on = tyro.cli(
        TrainConfig,
        args=[
            "--footstep-walk",
            "--gen2-mixed-cmd.enabled",
            "--gen2-mixed-cmd.sampler-ckpt",
            str(ckpt_path),
            "--gen2-mixed-cmd.ramp-iters",
            "500",
        ],
    )
    assert cfg_cli_on.gen2_mixed_cmd.enabled is True
    assert cfg_cli_on.gen2_mixed_cmd.sampler_ckpt == str(ckpt_path)
    assert cfg_cli_on.gen2_mixed_cmd.ramp_iters == 500


# --------------------------------------------------------------------------- 8. obs_state builder & zero-dep isolation


def test_build_sampler_obs_state_contract_and_schedule_isolation():
    # Verify 34-D & 40-D obs_state shape, upright proj_grav = [0, 0, -1], and DS-stop F_L convention
    b = 4
    p_l = torch.tensor([[0.0, 0.12, 0.0]]).expand(b, 3).clone()
    p_r = torch.tensor([[0.0, -0.12, 0.0]]).expand(b, 3).clone()
    psi_l = torch.zeros(b)
    psi_r = torch.zeros(b)
    p_pel = torch.tensor([[0.0, 0.0, 0.757]]).expand(b, 3).clone()
    q_pel = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(b, 4).clone()
    v_pel = torch.zeros(b, 3)
    w_pel = torch.zeros(b, 3)
    mode = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_LEFT_SWING])
    phi = torch.tensor([0.25, 0.50, 1.0, 0.75])
    t1 = torch.full((b,), 0.40)
    p0 = torch.where((mode == MODE_LEFT_SWING)[:, None], p_r, p_l)
    p1 = torch.where((mode == MODE_LEFT_SWING)[:, None], p_l, p_r)
    psi1 = torch.zeros(b)

    obs34 = build_sampler_obs_state_torch(
        mode=mode,
        phi=phi,
        t1_dur=t1,
        p0_w=p0,
        p1_w=p1,
        psi1_w=psi1,
        p_l=p_l,
        psi_l=psi_l,
        p_r=p_r,
        psi_r=psi_r,
        p_pel_loc=p_pel,
        q_pel_w=q_pel,
        v_pel_w=v_pel,
        ang_vel_b=w_pel,
        use_contact_xi=False,
    )
    assert obs34.shape == (b, 34) and torch.isfinite(obs34).all()
    torch.testing.assert_close(obs34[:, 28:31], torch.tensor([[0.0, 0.0, -1.0]]).expand(b, 3), atol=1e-6, rtol=0)
    # DS-stop (row 2): F_stance is Left foot, Right foot stored in sw_pose [6:11] -> y = -0.24
    assert obs34[2, 7].item() == pytest.approx(-0.24, abs=1e-6)
    assert obs34[2, 15].item() == pytest.approx(-0.24, abs=1e-6)

    obs40 = build_sampler_obs_state_torch(
        mode=mode,
        phi=phi,
        t1_dur=t1,
        p0_w=p0,
        p1_w=p1,
        psi1_w=psi1,
        p_l=p_l,
        psi_l=psi_l,
        p_r=p_r,
        psi_r=psi_r,
        p_pel_loc=p_pel,
        q_pel_w=q_pel,
        v_pel_w=v_pel,
        ang_vel_b=w_pel,
        xi_contact=torch.full((b, 6), 0.25),
        use_contact_xi=True,
    )
    assert obs40.shape == (b, 40)
    torch.testing.assert_close(obs40[:, :34], obs34, atol=0, rtol=0)
    torch.testing.assert_close(obs40[:, 34:40], torch.full((b, 6), 0.25), atol=0, rtol=0)

    # Zero-dependency isolation subprocess check:
    # - schedule.py & planner: zero torch, mjlab, mujoco
    # - policy.footstep_planner_net, world_model.landability, data.step_outcome_buffer: zero mjlab, mujoco
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import supermimic.training.schedule as sch; "
                "import supermimic.planner as pl; "
                "assert not any(m in sys.modules for m in ('torch', 'mjlab', 'mujoco')); "
                "r = sch.compute_gen2_mixed_cmd_ratios(0.5); "
                "assert abs(r.learned_path_ratio - 0.70) < 1e-12; "
                "assert pl.G1_RETARGET_PHI_MAX == 0.65; "
                "import supermimic.policy.footstep_planner_net; "
                "import supermimic.world_model.landability; "
                "import supermimic.data.step_outcome_buffer; "
                "assert not any(m in sys.modules for m in ('mjlab', 'mujoco'))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"isolation subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_gen2_partial_env_update_eviction_recovery_and_push_timer_reset():
    torch.manual_seed(77)
    n_envs = 16
    env, _ = _make_mock_footstep_env(n_envs)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(ds_spawn_prob=0.0, initial_step_scale=1.0), env)  # type: ignore[arg-type]
    cfg = Gen2MixedCmdCfg(
        learned_path_ratio=0.70,
        boundary_explore_ratio=0.20,
        retarget_stop_ratio=0.10,
        replan_period_s=0.08,
        deterministic_sampler=True,
        path_table_capacity=8,  # intentionally smaller than n_envs to force ring eviction!
    )
    cmd.configure_gen2_mixed_cmd(_make_tiny_sampler(), cfg)
    cmd.reset()
    assert len(cmd.plan) == 17

    # Force all envs into Bucket 0; partial update on subset [0, 3, 7] leaves untouched envs unchanged
    cmd._gen2_env_bucket[:] = GEN2_BUCKET_LEARNED_PATH
    untouched = torch.tensor([1, 2, 4, 5, 6], dtype=torch.long)
    subset = torch.tensor([0, 3, 7], dtype=torch.long)
    phi_before_untouched = cmd.plan["phi"][untouched].clone()

    for _ in range(5):
        cmd.compute(0.02, env_ids=subset)
    assert torch.equal(cmd.plan["phi"][untouched], phi_before_untouched)
    assert cmd.path_episode_id is not None
    # Evicted rows in subset were transparently reallocated and are now valid!
    assert bool(cmd._gen2_path_table.is_valid(cmd.path_episode_id[subset]).all().item())
    assert len(cmd.plan) == 17

    # replan_on_push resets _gen2_replan_timer on pushed envs only
    assert cmd._gen2_replan_timer is not None
    cmd._gen2_replan_timer[:] = 0.06
    cmd.replan_on_push(subset)
    assert torch.allclose(cmd._gen2_replan_timer[subset], torch.zeros(3))
    assert torch.allclose(cmd._gen2_replan_timer[untouched], torch.full((5,), 0.06))

