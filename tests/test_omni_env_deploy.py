"""Unit & GPU integration tests for Pillar 3 (V1 Omnidirectional Agile Walking):
  1. Foot ``condim=6`` elliptic friction cone + MuJoCo roughness/patch helpers;
  2. ``SpatialFootTribology`` (uniform, 2D tile grid, adversarial split-mu, coupled torsion) + ``foot_contact_impedance``;
  3. 41-D ``SimContext`` (``OMNI_XI_DIM=41``, ``OMNI_ENC_BIAS_SLICE``, backward-compatible ``XI_DIM=33``);
  4. Reconciled ``omni_walk`` differentiable rewards (``sole_points_fk``, dual-scale vel, causal EMA drift,
     anisotropic style, slip/clearance/stand, ``action_acc_l2``, command-relative ``yaw_err_hinge`` + 3-axis
     ``gyro_sat_hinge``, ``unitree_hip_roll_effort=88 Nm``) with finite non-zero gradients wrt state & action,
     plus live ``ManagerBasedRlEnv`` <-> ``tracking_reward_terms`` fp32 parity;
  5. Unitree ``wireless_remote[4:24]`` ``remote_axes``, neutral-stick gate, and ``Pi_F`` command filter;
  6. ``DeployCore`` ``history=15`` (1395-D) & ``goal=692-D`` continuous velocity mode, ``0.8 s`` stop ramp,
     and ``3.0 rad/s`` ``0.20 s`` world-vertical yaw spin-out safety abort.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

REPO_WORKTREE = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("/home/genghaoyang/devel/SuperMimic-Repro-Sim2Real")
LAFAN_NPZ = MAIN_REPO / "data/npz/lafan1"
if not LAFAN_NPZ.exists():
    LAFAN_NPZ = REPO_WORKTREE / "data/npz/lafan1"

sys.path.insert(0, str(REPO_WORKTREE / "scripts/deploy"))
import g1_common as gc  # noqa: E402

from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model  # noqa: E402
from supermimic.deploy.core import (  # noqa: E402
    OMNI_GOAL_DIM,
    OMNI_HISTORY,
    DeployConfig,
    DeployCore,
    OmniVelGoalSource,
    SafetyCfg,
    VelCommandFilterDeploy,
    project_feasible_vel_np,
)
from supermimic.envs.mdp.rewards import (  # noqa: E402
    SOLE_OFFSETS,
    TrackingRewardCfg,
    compute_omni_vel_error_vec,
    joint_torque_constants,
    leg_joint_vel_hinge_spec,
    sole_points_fk,
    tracking_reward_terms,
    update_ema_vel_err,
)
from supermimic.envs.rough_tribology import (  # noqa: E402
    FOOT_GEOM_REGEX,
    apply_foot_elliptic_condim6,
    build_flat_roughness_terrain_cfg,
)
from supermimic.envs.sim_context import (  # noqa: E402
    OMNI_ENC_BIAS_SLICE,
    OMNI_XI_DIM,
    OMNI_XI_OFFSET,
    OMNI_XI_SCALE,
    XI_DIM,
    SimContext,
)
from supermimic.envs.tracking_env_cfg import TRACKED_BODIES, SuperMimicEnvCfgArgs, make_env, make_env_cfg  # noqa: E402
from supermimic.kinematics.g1_fk import G1Kinematics  # noqa: E402


# ----------------------------------------------------------------------------- 1. Condim=6 Elliptic Cone & Terrain Cfg


def test_condim6_elliptic_cone_and_roughness_helpers():
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    spec = get_g1_robot_cfg().spec_fn()
    apply_foot_elliptic_condim6(spec, FOOT_GEOM_REGEX, impratio=5.0)
    m = spec.compile()
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert abs(float(m.opt.impratio) - 5.0) < 1e-6

    foot_condims = []
    for g in range(m.ngeom):
        nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").split("/")[-1]
        if nm.startswith(("left_foot", "right_foot")) and nm.endswith("_collision"):
            foot_condims.append(int(m.geom_condim[g]))
    assert len(foot_condims) == 14
    assert all(c == 6 for c in foot_condims)

    # Verify deploy-side MuJoCo roughness & spatial friction patcher on G1 MjSpec:
    for prof in ("uniform_4mm", "uniform_8mm", "seams_6mm"):
        s2 = get_g1_robot_cfg().spec_fn()
        gc.apply_mjcf_roughness_and_condim6(s2, roughness=prof, enable_condim6=True, seed=7)
        m2 = s2.compile()
        assert m2.nhfield == 1
        d2 = mujoco.MjData(m2)
        d2.qpos[2] = 0.76 + 0.009
        mujoco.mj_forward(m2, d2)
        patcher = gc.StepFrictionPatcher(m2, mode="split_025_120")
        # Place left ankle at +y (1.20) and right ankle at -y (0.25):
        d2.xpos[patcher.left_body, :2] = [0.0, 0.12]
        d2.xpos[patcher.right_body, :2] = [0.0, -0.12]
        mu_l, mu_r = patcher.step(d2)
        assert abs(mu_l - 1.20) < 1e-6 and abs(mu_r - 0.25) < 1e-6
        assert abs(float(m2.geom_friction[patcher.left_geoms[0], 1]) - 0.025 * 1.20) < 1e-6
        assert abs(float(m2.geom_friction[patcher.right_geoms[0], 1]) - 0.025 * 0.25) < 1e-6

    tcfg = build_flat_roughness_terrain_cfg(max_roughness_m=0.008)
    assert tcfg.terrain_type == "generator"
    subs = tcfg.terrain_generator.sub_terrains
    assert set(subs) == {"flat", "uniform_rough", "perlin_rough", "tile_seams"}
    assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-6
    assert abs(subs["tile_seams"].origin_z_offset - 0.009) < 1e-9


# ----------------------------------------------------------------------------- 2. SimContext Constants & Env Config


def test_sim_context_constants_and_backward_compat_cfg():
    assert XI_DIM == 33
    assert OMNI_XI_DIM == 41
    assert OMNI_ENC_BIAS_SLICE == slice(8, 37)
    assert len(OMNI_XI_OFFSET) == 41 and len(OMNI_XI_SCALE) == 41
    assert all(s > 0.0 for s in OMNI_XI_SCALE)

    # Default omni_walk=False leaves legacy config untouched:
    legacy = make_env_cfg(SuperMimicEnvCfgArgs(npz_files=["dummy.npz"]))
    assert legacy.observations["policy"].history_length == 10
    assert legacy.sim.nconmax == 35 and legacy.sim.njmax == 250
    assert legacy.scene.terrain.terrain_type == "plane"
    assert "foot_friction" in legacy.events and "foot_tribology" not in legacy.events

    # omni_walk=True + rough_flat=True configures 15-frame history, condim=6, SpatialFootTribology, nconmax=80, njmax=384, ccd_iterations=50:
    omni = make_env_cfg(SuperMimicEnvCfgArgs(npz_files=["dummy.npz"], omni_walk=True, rough_flat=True))
    assert omni.observations["policy"].history_length == 15
    assert omni.sim.nconmax == 80 and omni.sim.njmax == 384 and omni.sim.mujoco.ccd_iterations == 50
    assert omni.scene.terrain.terrain_type == "generator"
    assert "foot_tribology" in omni.events and "foot_impedance" in omni.events and "roughness_z_clearance" in omni.events
    assert "omni_lin_vel" in omni.rewards and "yaw_err_hinge" in omni.rewards and "gyro_sat_hinge" in omni.rewards


# ----------------------------------------------------------------------------- 3. Differentiable Rewards & Sole FK


def test_sole_points_fk_lever_arm_transport():
    # Pure pitch omega_y = 2.0 rad/s about heel contact point (-0.04, 0, -0.035):
    # If heel is stationary on the ground, v_ankle = -omega x r_heel => heel velocity MUST be exact 0,
    # while toe (+0.12, 0, -0.035, dx=+0.16 from heel) moves purely vertically with vz = -omega_y * 0.16 = -0.32 m/s!
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    p_ank = torch.tensor([[0.04, 0.10, 0.035]], dtype=torch.float64)
    omega = torch.tensor([[0.0, 2.0, 0.0]], dtype=torch.float64)
    r_heel = torch.tensor([SOLE_OFFSETS[0]], dtype=torch.float64)
    v_ank = -torch.cross(omega, r_heel, dim=-1)

    s_pos, s_vel = sole_points_fk(p_ank, q_id, v_ank, omega)
    assert s_pos.shape == (1, 3, 3) and s_vel.shape == (1, 3, 3)
    assert torch.allclose(s_pos[0, 0], torch.tensor([0.0, 0.10, 0.0], dtype=torch.float64), atol=1e-9)
    assert torch.allclose(s_vel[0, 0], torch.zeros(3, dtype=torch.float64), atol=1e-9)  # heel stationary -> zero slip!
    assert abs(s_vel[0, 2, 0].item()) < 1e-9  # zero horizontal toe slip during pure pitch rock!
    assert abs(s_vel[0, 2, 2].item() - (-0.32)) < 1e-9


def test_reconciled_omni_rewards_and_gradients():
    assert TRACKED_BODIES[3] == "left_ankle_roll_link" and TRACKED_BODIES[6] == "right_ankle_roll_link"

    # Verify Unitree 88 Nm hip-roll effort override:
    names = list(G1_JOINT_NAMES)
    hr_l = names.index("left_hip_roll_joint")
    pd_mjlab = joint_torque_constants((("waist_pitch_joint", 2.0),), 0.1, "cpu", unitree_hip_roll_effort=False)
    pd_unitree = joint_torque_constants((("waist_pitch_joint", 2.0),), 0.1, "cpu", unitree_hip_roll_effort=True)
    assert pd_mjlab["effort"][hr_l].item() > 100.0
    assert abs(pd_unitree["effort"][hr_l].item() - 88.0) < 1e-6

    leg_ids, leg_thrs = leg_joint_vel_hinge_spec(vel_frac=0.70, knee_cap=12.0)
    assert len(leg_ids) == 12 and len(leg_thrs) == 12
    assert abs(leg_thrs[names.index("left_knee_joint")] - 12.0) < 1e-6

    # Differentiate full omni_walk reward through G1Kinematics wrt 71-D state `s` and 29-D `action`:
    fk = G1Kinematics(load_g1_model(), device="cpu", dtype=torch.float64)
    tracked_idx = fk.body_indices(TRACKED_BODIES)
    anchor_idx = TRACKED_BODIES.index("torso_link")

    n = 4
    s = torch.zeros((n, 71), dtype=torch.float64)
    s[:, 2] = 0.75
    s[:, 3] = 1.0  # w=1 unit quat
    s[:, 36] = torch.tensor([0.8, 0.2, 0.0, 1.1], dtype=torch.float64)  # vx_w
    s[:, 37] = torch.tensor([0.1, -0.3, 0.02, 0.0], dtype=torch.float64)  # vy_w
    # Row 0: commanded turn wz=1.4 == wz*=1.4 (inside thr=0.60 -> yaw_err_hinge MUST be 0!)
    # Row 1: uncommanded yaw spike wz=1.5 vs wz*=0.0 (exceeds 0.60 -> penalized!)
    # Row 2: quiet stand (m_walk=0) with small residual motion
    # Row 3: extreme gyro spin |w_b,x|=9.0 > 7.5 -> gyro_sat_hinge active!
    s[:, 41] = torch.tensor([1.4, 1.5, 0.1, 0.5], dtype=torch.float64)
    s[3, 39] = 9.0
    s[:, 42:71] = 0.2
    s[0, 42 + names.index("left_knee_joint")] = 15.0  # > 12 rad/s knee hinge active
    s.requires_grad_(True)

    action = torch.full((n, 29), 0.3, dtype=torch.float64, requires_grad=True)
    prev_action = torch.zeros((n, 29), dtype=torch.float64)
    prev_prev_action = torch.full((n, 29), -0.1, dtype=torch.float64)

    ref_s = s.detach().clone()
    ref_s[:, 3] = 1.0
    ref_s[:, 4:7] = 0.0
    ref_out = fk(ref_s[:, :36], ref_s[:, 36:])
    rob_out = fk(s[:, :36], s[:, 36:])

    cmd_vel = torch.tensor(
        [[1.0, 0.0, 1.4], [0.5, -0.2, 0.0], [0.0, 0.0, 0.0], [1.1, 0.0, 0.5]],
        dtype=torch.float64,
    )
    walk_mask = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    ev = compute_omni_vel_error_vec(s[:, 3:7], s[:, 36:39], s[:, 39:42], cmd_vel)
    ema = update_ema_vel_err(torch.zeros_like(ev), ev, alpha=0.08)

    cfg = TrackingRewardCfg(
        omni_walk=True,
        w_body_pos=0.6,
        w_body_ori=0.5,
        w_body_lin_vel=0.4,
        w_body_ang_vel=0.3,
        w_root_pos=0.0,
        w_root_ori=0.0,
        w_action_rate=-0.12,
        w_action_acc=-0.05,
        w_tilt_hinge=-15.0,
        tilt_hinge_knee=0.12,
        w_joint_torque=-0.02,
        w_joint_vel_hinge=-0.05,
        joint_vel_hinge_ids=leg_ids,
        joint_vel_hinge_thrs=leg_thrs,
    )
    pd64 = {k: v.double() for k, v in pd_unitree.items()}
    soft_lim = torch.tensor([[-1.5, 1.5]] * 29, dtype=torch.float64)

    terms = tracking_reward_terms(
        robot_body_pos_w=rob_out["pos"][:, tracked_idx],
        robot_body_quat_w=rob_out["quat"][:, tracked_idx],
        robot_body_lin_vel_w=rob_out["lin_vel"][:, tracked_idx],
        robot_body_ang_vel_w=rob_out["ang_vel"][:, tracked_idx],
        ref_body_pos_w=ref_out["pos"][:, tracked_idx],
        ref_body_quat_w=ref_out["quat"][:, tracked_idx],
        ref_body_lin_vel_w=ref_out["lin_vel"][:, tracked_idx],
        ref_body_ang_vel_w=ref_out["ang_vel"][:, tracked_idx],
        anchor_index=anchor_idx,
        action=action,
        prev_action=prev_action,
        joint_pos=s[:, 7:36],
        soft_limits=soft_lim,
        cfg=cfg,
        robot_root_quat_w=s[:, 3:7],
        ref_root_quat_w=ref_s[:, 3:7],
        pd=pd64,
        joint_vel=s[:, 42:71],
        root_ang_vel_b=s[:, 39:42],
        cmd_vel=cmd_vel,
        walk_mask=walk_mask,
        ema_vel_err=ema,
        prev_prev_action=prev_prev_action,
        roughness_amp=0.006,
        root_lin_vel_w=s[:, 36:39],
    )

    # Check global XY/yaw disabled and command-relative yaw hinge behavior:
    assert (terms["motion_global_root_pos"] == 0.0).all() and (terms["motion_global_root_ori"] == 0.0).all()
    assert abs(terms["yaw_err_hinge"][0].item()) == 0.0  # commanded turn wz=1.4 == wz*=1.4 NOT penalized!
    assert terms["yaw_err_hinge"][1].item() < 0.0  # uncommanded yaw spike wz=1.5 vs 0.0 IS penalized!
    assert abs(terms["gyro_sat_hinge"][0].item()) == 0.0 and terms["gyro_sat_hinge"][3].item() < 0.0
    assert terms["omni_stand"][2].item() < 0.0 and abs(terms["omni_stand"][0].item()) == 0.0
    assert (terms["action_acc_l2"] < 0.0).all()
    assert (terms["omni_vel_win"][:3] < 0.0).all() and abs(terms["omni_vel_win"][3].item()) == 0.0

    terms["total"].sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert action.grad is not None and torch.isfinite(action.grad).all()
    assert s.grad[:, 36:42].abs().sum() > 0.0  # non-zero velocity & yaw-rate gradients
    assert s.grad[:, 7:36].abs().sum() > 0.0  # non-zero FK / sole slip / clearance gradients
    assert action.grad.abs().sum() > 0.0  # non-zero action smoothness & torque gradients


# ----------------------------------------------------------------------------- 4. Live GPU Env Tribology, 41-D Xi & Parity


@pytest.mark.skipif(not torch.cuda.is_available() or not LAFAN_NPZ.exists(), reason="needs CUDA + LAFAN1 npz")
def test_gpu_env_rough_tribology_xi41_and_reward_parity():
    from supermimic.envs.mdp.motion_library import discover_npz

    files = discover_npz(LAFAN_NPZ, names=["walk1_subject1"])
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(f) for f in files],
        num_envs=16,
        omni_walk=True,
        rough_flat=True,
        max_roughness_m=0.008,
        dr_kp_range=(0.85, 1.15),
        dr_torso_mass_add=(0.0, 1.8),
        dr_action_delay_substeps=4,
        record_transitions=False,
        seed=42,
    )
    env = make_env(args, device="cuda:0")
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (16, 1395)  # 15 * 93 term-major
        assert env.sim.mj_model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        assert abs(float(env.sim.mj_model.opt.impratio) - 5.0) < 1e-6

        trib = env._sm_tribology
        # Force deterministic test across all 3 spatial tribology modes:
        trib.mode[:4] = 0  # uniform
        trib.mode[4:10] = 1  # 2D tiles
        trib.mode[10:] = 2  # split-mu boundary
        trib.split_normal[10:] = torch.tensor([0.0, 1.0], device=env.device)  # split along y = 0
        trib.split_offset[10:] = 0.0
        trib.mu_high[10:] = 1.22
        trib.mu_low[10:] = 0.22
        trib._update_from_foot_poses(torch.arange(16, device=env.device))

        # Check tile determinism: stepping from tile A -> tile B -> tile A reproduces exact mu:
        xy_a = torch.zeros((6, 2), device=env.device)
        xy_b = torch.full((6, 2), 2.3, device=env.device)
        mu_a1 = trib.evaluate_mu_at_local_xy(xy_a, slice(4, 10))
        mu_b = trib.evaluate_mu_at_local_xy(xy_b, slice(4, 10))
        mu_a2 = trib.evaluate_mu_at_local_xy(xy_a, slice(4, 10))
        assert torch.allclose(mu_a1, mu_a2)
        assert not torch.allclose(mu_a1, mu_b)

        # Check split-mu: left foot (+y -> >= 0 -> mu_low=0.22), right foot (-y -> < 0 -> mu_high=1.22)
        xy_pos_y = torch.tensor([[0.0, 0.12]] * 6, device=env.device)
        xy_neg_y = torch.tensor([[0.0, -0.12]] * 6, device=env.device)
        assert torch.allclose(trib.evaluate_mu_at_local_xy(xy_pos_y, slice(10, 16)), torch.full((6,), 0.22, device=env.device))
        assert torch.allclose(trib.evaluate_mu_at_local_xy(xy_neg_y, slice(10, 16)), torch.full((6,), 1.22, device=env.device))

        # Coupled torsional friction check:
        assert torch.allclose(trib.mu_torsion_L, trib.r_eff_L * trib.mu_slide_L)
        assert torch.allclose(trib.mu_torsion_R, trib.r_eff_R * trib.mu_slide_R)

        # SimContext 33-D backward compat vs 41-D omni_walk:
        ctx33 = SimContext(env, omni_walk=False).read()
        ctx41 = SimContext(env, omni_walk=True).read()
        assert ctx33.shape == (16, 33)
        assert ctx41.shape == (16, 41)
        assert torch.allclose(ctx41[:, OMNI_ENC_BIAS_SLICE], ctx33[:, 1:30])
        assert torch.allclose(ctx41[:, 37:40], ctx33[:, 30:33])
        assert ((ctx41[:, 4] >= 0.010) & (ctx41[:, 4] <= 0.035)).all()  # solref_tc
        assert ((ctx41[:, 5] >= 0.0) & (ctx41[:, 5] <= 0.008 + 1e-6)).all()  # roughness_amp
        assert ((ctx41[:, 6] >= 0.84) & (ctx41[:, 6] <= 1.16)).all()  # kp_scale
        assert ((ctx41[:, 7] >= 0.0) & (ctx41[:, 7] <= 1.0)).all()  # delay_norm
        assert ((ctx41[:, 40] >= -1e-4) & (ctx41[:, 40] <= 1.81)).all()  # torso_mass_add

        # Step env and verify exact < 2e-5 fp32 reward parity between ManagerBasedRlEnv and cached tracking_reward_terms:
        for _ in range(4):
            act = 0.25 * torch.randn((16, 29), device=env.device)
            obs, rew, _, _, _ = env.step(act)
        cached_total = env._sm_omni_reward_tracker._cached_terms["total"]
        assert torch.max(torch.abs(rew - cached_total)).item() < 1e-5
    finally:
        env.close()


# ----------------------------------------------------------------------------- 5. Remote Sticks, Pi_F Cone & DeployCore


def test_remote_axes_and_passive_pi_f_cone():
    wr = bytearray(40)
    gc.pack_remote_axes(wr, lx=-0.5, rx=-0.75, ry=0.1, l2=0.0, ly=0.8)
    ax = gc.remote_axes(wr)
    assert abs(ax["lx"] - (-0.5)) < 1e-6 and abs(ax["rx"] - (-0.75)) < 1e-6 and abs(ax["ly"] - 0.8) < 1e-6
    ok, mdef = gc.sticks_neutral(wr, deadzone=0.08)
    assert not ok and abs(mdef - 0.8) < 1e-6

    wr_zero = bytearray(40)
    gc.pack_remote_axes(wr_zero, lx=0.03, rx=-0.04, ly=0.05)
    ok0, _ = gc.sticks_neutral(wr_zero, deadzone=0.08)
    assert ok0
    assert np.allclose(gc.raw_vel_from_sticks(wr_zero, deadzone=0.08), np.zeros(3))

    # Exhaustively verify Pi_F passive mu_min=0.25 friction-cone acceleration bound (< 2.45 m/s^2):
    rng = np.random.default_rng(123)
    raw_samples = rng.uniform(-4.0, 4.0, size=(2000, 3))
    flt = VelCommandFilterDeploy(dt=0.02, wn=6.0)
    max_a_tot = 0.0
    for c_raw in raw_samples:
        p = project_feasible_vel_np(c_raw)
        assert -0.80 - 1e-9 <= p[0] <= 1.40 + 1e-9
        assert -0.60 - 1e-9 <= p[1] <= 0.60 + 1e-9
        assert -1.60 - 1e-9 <= p[2] <= 1.60 + 1e-9
        assert math.hypot(p[0], p[1]) * abs(p[2]) <= 1.20 + 1e-7

        c_cmd = flt.step(c_raw)
        v_t, dv_t = c_cmd[0:3], c_cmd[6:9]
        a_slew = math.hypot(dv_t[0], dv_t[1])
        a_cent = math.hypot(v_t[0], v_t[1]) * abs(v_t[2])
        assert a_slew <= 1.50 + 1e-6
        assert a_cent <= 1.20 + 1e-6
        max_a_tot = max(max_a_tot, math.hypot(a_slew, a_cent))
    assert max_a_tot <= 1.93 < 0.25 * 9.81  # strictly inside mu=0.25 Coulomb cone!

    # Verify causal 5-step preview v*_{t+5} equals 5 actual filter steps under constant c_raw:
    flt.reset()
    target = np.array([1.1, -0.3, 0.8])
    c0 = flt.step(target)
    preview_t5 = c0[3:6].copy()
    for _ in range(5):
        c_step = flt.step(target)
    assert np.allclose(preview_t5, c_step[0:3], atol=1e-9)

    # Verify Schmitt stand-lock hysteresis (10 steps to latch stand_locked, smooth decel to m_walk=0, immediate exit):
    for _ in range(9):
        cs = flt.step(np.zeros(3))
        assert not flt.stand_locked and cs[11] == 1.0
    cs10 = flt.step(np.zeros(3))
    assert flt.stand_locked  # latches on exact 10th quiet step!
    for _ in range(25):
        cs_settle = flt.step(np.zeros(3))
    assert cs_settle[11] == 0.0  # m_walk=0 once filtered velocity decelerates into quiet stand
    assert flt.step(np.array([0.08, 0.0, 0.0]))[11] == 0.0  # below 0.10 exit threshold -> stays locked!
    assert flt.step(np.array([0.12, 0.0, 0.0]))[11] == 1.0  # exceeds 0.10 -> immediate exit!


def test_deploy_core_history15_vel_mode_and_spinout_guard(tmp_path: Path):
    cfg_dict = {
        "joint_names": list(G1_JOINT_NAMES),
        "default_joint_pos": [0.0] * 29,
        "action_scale": [0.25] * 29,
        "kp": [80.0] * 29,
        "kd": [2.0] * 29,
        "effort_limit": [88.0] * 29,
        "joint_lower": [-2.5] * 29,
        "joint_upper": [2.5] * 29,
        "velocity_limit": [20.0] * 29,
        "obs_history": 15,
        "goal_dim": 692,
        "omni_walk": True,
    }
    cfg_path = tmp_path / "deploy_config.json"
    cfg_path.write_text(json.dumps(cfg_dict))
    dc = DeployConfig.load(cfg_path)
    assert dc.omni_walk and dc.obs_history == OMNI_HISTORY == 15 and dc.goal_dim == OMNI_GOAL_DIM == 692

    # Save a synthetic loco_v1_deploy_table.npz and load via OmniVelGoalSource:
    ref_71 = np.zeros((30, 71), dtype=np.float32)
    ref_71[:, 2] = 0.757
    ref_71[:, 3] = 1.0
    ref_71[:, 36] = 0.8
    stand_71 = ref_71[0].copy()
    stand_71[36:] = 0.0
    tab_path = tmp_path / "loco_v1_deploy_table.npz"
    np.savez(
        tab_path,
        ref_71=ref_71,
        cmd_vel_ref=np.tile(np.array([[0.8, 0.0, 0.0]], dtype=np.float32), (30, 1)),
        gait_phase=np.linspace(0.0, 2.0 * math.pi, 30, dtype=np.float32),
        stand_ref_71=stand_71,
    )
    src = OmniVelGoalSource.load(tab_path, dc)

    seen_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def dummy_policy(obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        seen_shapes.append((obs.shape, goal.shape))
        return np.zeros(29, dtype=np.float64)

    core = DeployCore(dc, dummy_policy, src, SafetyCfg(max_yaw_err=3.0, max_yaw_err_s=0.20))
    q = np.zeros(29)
    dq = np.zeros(29)
    quat = np.array([1.0, 0.0, 0.0, 0.0])

    # Standby (advance=False) -> zero velocity, done=False:
    r_sb = core.step(q, dq, np.zeros(3), quat, advance=False, cmd_vel=np.array([1.0, 0.0, 0.0]))
    assert seen_shapes[-1] == ((1395,), (692,))
    assert not r_sb.done and r_sb.abort is None and np.allclose(r_sb.cmd_vel, 0.0)

    # Active walking (advance=True) -> velocity ramps up, done=False:
    for _ in range(15):
        r_walk = core.step(q, dq, np.array([0.0, 0.0, 0.4]), quat, advance=True, cmd_vel=np.array([1.0, -0.2, 0.4]))
        assert r_walk.abort is None and not r_walk.done
    assert r_walk.cmd_vel[0] > 0.3

    # Request 0.8 s (40-step) smooth ramp-to-stand ([R1+Y]):
    src.request_stop_ramp(0.8)
    done_seen = False
    for _ in range(60):
        r_stop = core.step(q, dq, np.zeros(3), quat, advance=True, cmd_vel=np.array([1.0, 0.0, 0.0]))
        if r_stop.done:
            done_seen = True
            break
    assert done_seen and np.linalg.norm(r_stop.cmd_vel) < 1e-3

    # Verify 3.0 rad/s sustained 0.20 s (10 ticks) world-vertical yaw spin-out safety abort:
    core.reset()
    for step_i in range(9):
        res = core.step(q, dq, np.array([0.0, 0.0, 4.2]), quat, advance=True, cmd_vel=np.zeros(3))
        assert res.abort is None, f"aborted early at step {step_i}"
    res10 = core.step(q, dq, np.array([0.0, 0.0, 4.2]), quat, advance=True, cmd_vel=np.zeros(3))
    assert res10.abort is not None and "spin-out yaw divergence" in res10.abort

    # CLI smoke check on g1_runner_bridge.py, g1_runner.py, and sim2sim.py --help:
    for rel, expected in (
        ("scripts/deploy/bridge/g1_runner_bridge.py", ("--mode {clip,vel}", "--forecast-horizon-s")),
        ("scripts/deploy/g1_runner.py", ("--mode {clip,vel}", "--stop-ramp-s")),
        ("scripts/deploy/sim2sim.py", ("--roughness", "--friction-patches")),
    ):
        out = subprocess.run(
            [sys.executable, str(REPO_WORKTREE / rel), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        for tok in expected:
            assert tok in out.stdout, (rel, tok)
