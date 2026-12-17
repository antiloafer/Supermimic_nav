"""CPU-only unit & integration test suite for Discrete 17-D ``footstep_walk``.

Covers:
  1. Locked canonical 17-D ``g_step`` contract (``SOLE_CENTER_OFFSET``, ``heading_yaw``, ``e_mode``,
     ``u_1``, ``[sin(pi*phi), cos(pi*phi), T_rem]``, ``u_2``, ``DS-stop`` invariants, SE(2) invariance).
  2. Smooth C^infinity autograd Jacobians of ``build_footstep_goal_tensor`` across all modes and across
     the ``+-pi`` yaw branch cut (zero ``wrap_to_pi`` discontinuity).
  3. Procedural 2-step sequence sampler, zero leg crossover, ``T_k in [0.30, 0.55] s``, mid-swing
     ``phi <= 0.65`` re-targeting within shrinking reachability box, strict ``phi > 0.70`` hardware freeze,
     and transitions into/out of staggered ``DS-stop`` stances over ``H = 36`` (``0.72 s``).
  4. All 23 differentiable ``FOOTSTEP_WALK_REWARD_NAMES`` in ``rewards.py`` & ``AnalyticHeads``:
     soft sole contact, phase-gated ``w_land(phi) = sigmoid((phi-0.90)/0.03)`` tri-scale Gaussian +
     smooth-Charbonnier landing XY/Z/chordal-yaw gradients (non-vanishing at 5 mm, smooth 0 at 0 mm),
     sinusoidal 6.5 cm swing clearance, soft-touchdown vertical impact, 3-point stance slip, free-flight,
     pelvis-yaw, leg-posture, and symmetric scaled DS-stop.
  5. 84-D privileged ``e_step_priv`` & non-zero terminal Twin Critic gradients ``grad_{s_H} V_psi`` wrt world
     foot XY/Z, yaw, CoM velocity, and phase-interpolated DCM Capture Point residual ``xi_dcm_xy - xi*(phi)``.
  6. ``FootstepWalkPolicy``, ``TrainConfig(footstep_walk=True)``, ``load_policy_from_checkpoint``,
     ``warmstart_wm_from_mimic_ckpt`` (133->170 surgery), Tier-B ``warmstart_footstep_from_free_walk_ckpt``
     (``FreeWalkPolicy`` 1414->1428 Layer-0 surgery + 170-D WM + ``AMPDiscriminator`` + real ``free_walk_v2``
     checkpoint smoke test), and end-to-end CPU ``WorldModelTrainer`` + ``AMPTrainer`` + ``imagine(H=36)`` +
     ``PolicyTrainer`` update with frozen ``AMPDiscriminator``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_footstep_walk_reward_cfg
from supermimic.envs.footstep_sampler import (
    FOOTSTEP_CMD_DIM,
    FOOTSTEP_CMD_SCALE,
    FOOTSTEP_HORIZON_DEFAULT,
    FOOTSTEP_PRIV_ERR_DIM,
    MIN_LATERAL_CLEARANCE,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    NOMINAL_STANCE_WIDTH,
    SOLE_CENTER_OFFSET,
    STEP_T_MAX,
    STEP_T_MIN,
    V_SWING_MAX,
    FootstepStepTargets,
    build_footstep_goal_tensor,
    compute_e_step_priv,
    encode_g_step_torch,
    fk_sole_centers_and_yaw,
    init_plan_state_from_robot_state,
    maybe_retarget_mid_swing,
    rollout_footstep_horizon,
    sample_relative_footstep,
)
from supermimic.envs.mdp.rewards import (
    FOOTSTEP_WALK_REWARD_NAMES,
    joint_torque_constants,
    sole_points_fk,
)
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.eval.benchmark import load_policy_from_checkpoint
from supermimic.imagination.compiled import ImagStep
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.imagination.rollout import apply_footstep_push_update, imagine
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.kinematics.rotations import heading_yaw, quat_from_rotvec, quat_mul, quat_normalize
from supermimic.policy.amp import (
    AMP_FEAT_DIM,
    AMPCfg,
    AMPDiscriminator,
    AMPExpertBuffer,
    AMPTrainer,
)
from supermimic.policy.nets import (
    Critic,
    CriticCfg,
    FootstepWalkPolicy,
    FreeWalkPolicy,
    PolicyCfg,
    warmstart_footstep_from_free_walk_ckpt,
    warmstart_wm_from_mimic_ckpt,
)
from supermimic.training.schedule import FootstepCurriculumCfg, footstep_walk_curriculum_at
from supermimic.world_model.heads import (
    AnalyticHeads,
    ReferenceFrame,
    analytic_observation,
    flatten_history_term_major,
)
from supermimic.world_model.state_spec import StateSpecCfg
from supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg


@pytest.fixture(scope="module")
def cpu_fk_and_heads():
    fk = G1Kinematics(load_g1_model(), device="cpu")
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
    soft = torch.stack([torch.full((29,), -2.0), torch.full((29,), 2.0)], dim=-1)
    soft[[18, 25], 1] = 1.30
    args = SuperMimicEnvCfgArgs(footstep_walk=True, joint_torque_weight=-0.02, joint_vel_hinge_weight=-0.05)
    rcfg = make_default_footstep_walk_reward_cfg(args)
    pd = joint_torque_constants(
        (("waist_roll_joint", 2.0), ("waist_pitch_joint", 2.0), ("left_knee_joint", 1.0), ("right_knee_joint", 1.0)),
        0.1,
        device="cpu",
        unitree_hip_roll_effort=True,
    )
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, q0, rcfg, pd=pd)
    return fk, q0, soft, rcfg, heads


def _sample_states(q0: torch.Tensor, batch: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    s = torch.zeros(batch, 71, dtype=torch.float32)
    s[:, 0:2] = (torch.rand(batch, 2, generator=g) - 0.5) * 2.0
    s[:, 2] = 0.757 + (torch.rand(batch, generator=g) - 0.5) * 0.04
    rv = (torch.rand(batch, 3, generator=g) - 0.5) * torch.tensor([0.20, 0.20, 6.0])
    s[:, 3:7] = quat_from_rotvec(rv)
    s[:, 7:36] = q0[None, :] + (torch.rand(batch, 29, generator=g) - 0.5) * 0.30
    s[:, 36:39] = (torch.rand(batch, 3, generator=g) - 0.5) * 0.8
    s[:, 39:42] = (torch.rand(batch, 3, generator=g) - 0.5) * 1.0
    s[:, 42:71] = (torch.rand(batch, 29, generator=g) - 0.5) * 1.5
    return s


# --------------------------------------------------------------------------- 1. Canonical 17-D g_step & SE(2) parity


def test_canonical_contract_fk_sole_center_and_se2_invariance(cpu_fk_and_heads):
    fk, q0, _, _, _ = cpu_fk_and_heads
    assert FOOTSTEP_CMD_DIM == 17
    assert FOOTSTEP_PRIV_ERR_DIM == 84
    assert FOOTSTEP_HORIZON_DEFAULT == 36
    assert SOLE_CENTER_OFFSET == (0.04, 0.0, -0.035)
    assert FOOTSTEP_CMD_SCALE == (
        1.0, 1.0, 1.0,
        0.5, 0.5, 0.25, 1.0, 1.0,
        1.0, 1.0, 0.5,
        0.5, 0.5, 0.25, 1.0, 1.0, 1.0,
    )

    s = _sample_states(q0, batch=24, seed=11)
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(s, fk)

    # Cross-check against sole_points_fk index 1 (center) and rotations.heading_yaw
    fk_out = fk(s[:, :36], s[:, 36:])
    l_idx = fk.body_index("left_ankle_roll_link")
    r_idx = fk.body_index("right_ankle_roll_link")
    sp_l, _ = sole_points_fk(
        fk_out["pos"][:, l_idx], fk_out["quat"][:, l_idx], fk_out["lin_vel"][:, l_idx], fk_out["ang_vel"][:, l_idx]
    )
    sp_r, _ = sole_points_fk(
        fk_out["pos"][:, r_idx], fk_out["quat"][:, r_idx], fk_out["lin_vel"][:, r_idx], fk_out["ang_vel"][:, r_idx]
    )
    torch.testing.assert_close(p_l, sp_l[:, 1, :], atol=1e-6, rtol=0)
    torch.testing.assert_close(p_r, sp_r[:, 1, :], atol=1e-6, rtol=0)
    torch.testing.assert_close(psi_l, heading_yaw(quat_normalize(fk_out["quat"][:, l_idx])), atol=1e-6, rtol=0)
    torch.testing.assert_close(psi_r, heading_yaw(quat_normalize(fk_out["quat"][:, r_idx])), atol=1e-6, rtol=0)

    # Test all 3 modes: 0..7 = Left swing, 8..15 = Right swing, 16..23 = DS-stop
    mode = torch.tensor([MODE_LEFT_SWING] * 8 + [MODE_RIGHT_SWING] * 8 + [MODE_DS_STOP] * 8, dtype=torch.long)
    p0_w = torch.where((mode == MODE_LEFT_SWING)[:, None], p_r, p_l).clone()
    psi0_w = torch.where(mode == MODE_LEFT_SWING, psi_r, psi_l).clone()
    p1_w = p0_w + torch.tensor([0.25, 0.24, 0.0])
    psi1_w = psi0_w + 0.30
    p2_w = p1_w + torch.tensor([0.22, -0.24, 0.0])
    psi2_w = psi1_w - 0.15
    phi = torch.linspace(0.0, 0.95, 24)
    t_rem = (1.0 - phi) * 0.42
    stop_flag_2 = torch.tensor([0.0] * 12 + [1.0] * 12)
    t2_dur = torch.full((24,), 0.42)

    st = FootstepStepTargets(mode, p0_w, psi0_w, p1_w, psi1_w, phi, t_rem, p2_w, psi2_w, stop_flag_2, t2_dur)
    g = build_footstep_goal_tensor(s, st, fk)
    assert g.shape == (24, 17) and torch.isfinite(g).all()

    # DS-stop invariants (indices 16..23): e_mode=[0,0,1], timing=[sin(pi)=0, cos(pi)=-1, 0], u_2=[0, 0.24, 0, 1, 0, 1]
    torch.testing.assert_close(g[16:, 0:3], torch.tensor([[0.0, 0.0, 1.0]]).expand(8, 3), atol=1e-6, rtol=0)
    torch.testing.assert_close(g[16:, 8:11], torch.tensor([[0.0, -1.0, 0.0]]).expand(8, 3), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        g[16:, 11:17], torch.tensor([[0.0, 0.24, 0.0, 1.0, 0.0, 1.0]]).expand(8, 6), atol=1e-6, rtol=0
    )

    # Exact SE(2) invariance: translate robot + plan by (+3.7, -2.1) and rotate about world Z by +1.23 rad
    alpha = 1.23
    ca, sa = math.cos(alpha), math.sin(alpha)
    q_rot = torch.tensor([math.cos(0.5 * alpha), 0.0, 0.0, math.sin(0.5 * alpha)], dtype=torch.float32).expand(24, 4)
    shift = torch.tensor([3.7, -2.1, 0.0])

    def rot_xy(v3):
        x = ca * v3[:, 0] - sa * v3[:, 1]
        y = sa * v3[:, 0] + ca * v3[:, 1]
        return torch.stack([x, y, v3[:, 2]], dim=-1) + shift

    s_se2 = s.clone()
    s_se2[:, 0:3] = rot_xy(s[:, 0:3])
    s_se2[:, 3:7] = quat_mul(q_rot, s[:, 3:7])
    s_se2[:, 36:39] = rot_xy(s[:, 36:39]) - shift

    st_se2 = FootstepStepTargets(
        mode=mode,
        p0_w=rot_xy(p0_w),
        psi0_w=psi0_w + alpha,
        p1_w=rot_xy(p1_w),
        psi1_w=psi1_w + alpha,
        phi=phi,
        t_rem=t_rem,
        p2_w=rot_xy(p2_w),
        psi2_w=psi2_w + alpha,
        stop_flag_2=stop_flag_2,
        t2_dur=t2_dur,
    )
    g_se2 = build_footstep_goal_tensor(s_se2, st_se2, fk)
    torch.testing.assert_close(g, g_se2, atol=2e-5, rtol=0)

    e_priv = compute_e_step_priv(s, st, fk)
    assert e_priv.shape == (24, 84) and torch.isfinite(e_priv).all()
    e_priv_se2 = compute_e_step_priv(s_se2, st_se2, fk)
    torch.testing.assert_close(e_priv, e_priv_se2, atol=2e-5, rtol=0)


def test_g_step_smooth_c_infinity_jacobians_across_pi_branch_cut(cpu_fk_and_heads):
    fk, q0, _, _, _ = cpu_fk_and_heads
    # Place robot near yaw = +pi and -pi (right on the atan2 / wrap_to_pi branch cut!)
    yaws = torch.tensor([math.pi - 1.0e-5, -math.pi + 1.0e-5, math.pi, 0.0])
    s = _sample_states(q0, batch=4, seed=3)
    s[:, 3:7] = quat_from_rotvec(torch.stack([torch.zeros(4), torch.zeros(4), yaws], dim=-1))
    s.requires_grad_(True)

    st = FootstepStepTargets(
        mode=torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_DS_STOP]),
        p0_w=torch.zeros(4, 3),
        psi0_w=torch.full((4,), math.pi),
        p1_w=torch.tensor([[0.25, 0.24, 0.0]] * 4),
        psi1_w=torch.full((4,), -math.pi + 0.1),
        phi=torch.tensor([0.3, 0.5, 0.8, 1.0]),
        t_rem=torch.tensor([0.3, 0.2, 0.08, 0.0]),
        p2_w=torch.tensor([[0.50, 0.0, 0.0]] * 4),
        psi2_w=torch.zeros(4),
        stop_flag_2=torch.tensor([0.0, 0.0, 1.0, 1.0]),
        t2_dur=torch.full((4,), 0.42),
    )
    g = build_footstep_goal_tensor(s, st, fk)
    # Near +pi vs -pi with identical joints/root_pos -> g_step[0] and g_step[2] must match continuously
    s_pair = s[0:1].detach().clone()
    s_pair2 = s_pair.clone()
    s_pair2[:, 3:7] = quat_from_rotvec(torch.tensor([[0.0, 0.0, -math.pi + 1.0e-5]]))
    st0_slice = FootstepStepTargets(*(None if x is None else x[0:1] for x in dataclasses.astuple(st)))
    g_pos_pi = build_footstep_goal_tensor(s_pair, st0_slice, fk)
    g_neg_pi = build_footstep_goal_tensor(s_pair2, st0_slice, fk)
    assert float((g_pos_pi - g_neg_pi).abs().max()) < 5e-5

    # Verify finite non-zero autograd Jacobian wrt root_pos, root_quat, and stance leg joints
    loss = (g[:, 3:8] * torch.tensor([1.3, -0.7, 0.9, 1.1, -0.8])).sum()
    (grad_s,) = torch.autograd.grad(loss, s)
    assert torch.isfinite(grad_s).all()
    assert float(grad_s[:, 0:3].abs().max()) > 0.5, "expected non-zero gradient wrt root_pos"
    assert float(grad_s[:, 3:7].abs().max()) > 0.1, "expected non-zero gradient wrt root_quat across +-pi"
    # Row 0 is Left swing -> Right leg (indices 13..18 in state = joints 6..11) is stance -> non-zero grad!
    assert float(grad_s[0, 13:19].abs().max()) > 0.05
    # Row 1 is Right swing -> Left leg (indices 7..12 in state = joints 0..5) is stance -> non-zero grad!
    assert float(grad_s[1, 7:13].abs().max()) > 0.05


# --------------------------------------------------------------------------- 2. Sampler, phi > 0.70 freeze & horizon


def test_sampler_no_crossover_mid_swing_freeze_and_ds_transitions(cpu_fk_and_heads):
    fk, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(42)
    n = 4096
    sw_l = torch.arange(n) < (n // 2)
    _dx, dy, dz, dpsi = sample_relative_footstep(sw_l, step_scale=1.0)
    assert (dy[: n // 2] >= MIN_LATERAL_CLEARANCE - 1e-6).all(), "Left swing crossed over Right stance!"
    assert (dy[n // 2 :] <= -MIN_LATERAL_CLEARANCE + 1e-6).all(), "Right swing crossed over Left stance!"
    assert torch.allclose(dz, torch.zeros_like(dz))
    assert float(dpsi.abs().max()) <= 0.45 + 1e-6

    # Strict hardware target lock test: phi <= 0.65 MAY retarget inside reach box; phi > 0.70 MUST stay frozen!
    m = 512
    mode = torch.where(torch.arange(m) % 2 == 0, MODE_LEFT_SWING, MODE_RIGHT_SWING)
    phi_hi = 0.701 + 0.29 * torch.rand(m)  # all > 0.70!
    t1_dur = torch.full((m,), 0.42)
    p0_w = torch.zeros(m, 3)
    psi0_w = torch.zeros(m)
    sign_y = torch.where(mode == MODE_LEFT_SWING, 1.0, -1.0)
    p1_w = torch.stack([torch.full((m,), 0.20), sign_y * NOMINAL_STANCE_WIDTH, torch.zeros(m)], dim=-1)
    psi1_w = torch.full((m,), 0.10)
    p2_w = torch.stack([torch.full((m,), 0.40), torch.zeros(m), torch.zeros(m)], dim=-1)
    psi2_w = torch.zeros(m)
    sf2 = torch.zeros(m)

    p1_frz, psi1_frz, p2_frz, psi2_frz = maybe_retarget_mid_swing(
        mode, phi_hi, t1_dur, p0_w, psi0_w, p1_w, psi1_w, p2_w, psi2_w, sf2,
        retarget_mask=torch.ones(m, dtype=torch.bool), step_scale=1.0,
    )
    assert torch.equal(p1_frz, p1_w) and torch.equal(psi1_frz, psi1_w), "u_1 mutated at phi > 0.70!"
    assert torch.equal(p2_frz, p2_w) and torch.equal(psi2_frz, psi2_w)

    # At phi <= 0.65, re-targeting changes u_1 while respecting ||u1_new - p_swing||_xy <= v_max*(1-phi)*T_1
    phi_lo = torch.full((m,), 0.40)
    p_sw_curr = p1_w.clone()
    p1_ret, _psi1_ret, _, _ = maybe_retarget_mid_swing(
        mode, phi_lo, t1_dur, p0_w, psi0_w, p1_w, psi1_w, p2_w, psi2_w, sf2,
        p_swing_curr_w=p_sw_curr, retarget_mask=torch.ones(m, dtype=torch.bool), step_scale=1.0,
    )
    assert float((p1_ret - p1_w).abs().max()) > 0.01, "expected active mid-swing retargeting for phi <= 0.65"
    max_allowed = V_SWING_MAX * (1.0 - 0.40) * 0.42 + 1e-5
    dist_sw = torch.norm(p1_ret[:, :2] - p_sw_curr[:, :2], dim=-1)
    assert float(dist_sw.max()) <= max_allowed, (float(dist_sw.max()), max_allowed)
    # Still crossover-free!
    assert (sign_y * (p1_ret[:, 1] - p0_w[:, 1]) >= MIN_LATERAL_CLEARANCE - 1e-5).all()

    # Audit §6 / P0 #5 regression: long step dx=0.38, dy=0.24, phi=0.20, T_1=0.42, step_scale=1.0 with
    # p_sw_curr near swing start (previously masked by p_sw_curr=p1_w.clone() and collapsed to <= 0.1763 m!).
    phi_early = torch.full((m,), 0.20)
    p1_long = torch.stack([torch.full((m,), 0.38), sign_y * 0.24, torch.zeros(m)], dim=-1)
    p2_long = torch.stack([torch.full((m,), 0.76), torch.zeros(m), torch.zeros(m)], dim=-1)
    alpha_early = 0.5 - 0.5 * math.cos(math.pi * 0.20)  # 0.09549 -> x ≈ 0.0363 m (+0.14 = 0.1763 m)
    p_sw_early = torch.stack([torch.full((m,), alpha_early * 0.38), sign_y * 0.24, torch.zeros(m)], dim=-1)
    raw_rad_early = V_SWING_MAX * (1.0 - 0.20) * 0.42  # 0.3696 m
    for p_sw_arg in (p_sw_early, None):
        p1_long_ret, _, _, _ = maybe_retarget_mid_swing(
            mode, phi_early, t1_dur, p0_w, psi0_w, p1_long, torch.zeros(m), p2_long, psi2_w, sf2,
            p_swing_curr_w=p_sw_arg, retarget_mask=torch.ones(m, dtype=torch.bool), step_scale=1.0,
        )
        new_dx = p1_long_ret[:, 0] - p0_w[:, 0]
        # Must NOT collapse below 0.1763 m; mean stays close to original 0.38 m (bounded by 0.14 m pert around p1_w)
        assert float(new_dx.min()) >= 0.38 - 0.14 - 1e-4, f"retarget collapsed long step: min dx={float(new_dx.min())}"
        assert float(new_dx.mean()) > 0.30, f"retarget mean collapsed: {float(new_dx.mean())}"
        assert float((new_dx > 0.1763).float().mean()) == 1.0
        assert float(torch.norm(p1_long_ret[:, :2] - p_sw_early[:, :2], dim=-1).max()) <= raw_rad_early + 1e-5
        assert float(torch.norm(p1_long_ret[:, :2] - p1_long[:, :2], dim=-1).max()) <= 0.14 + 1e-5

    # Rollout H=36 (0.72 s) horizon and verify transitions both into and out of DS-stop
    s0 = _sample_states(q0, batch=128, seed=9)
    plan0 = init_plan_state_from_robot_state(s0, fk, step_scale=1.0, ds_prob=0.25)
    assert float(plan0["t1_dur"].min()) >= STEP_T_MIN - 1e-6
    assert float(plan0["t1_dur"].max()) <= STEP_T_MAX + 1e-6
    plan0["ds_hold_rem"] = torch.where(plan0["mode"] == MODE_DS_STOP, torch.full((128,), 0.20), plan0["ds_hold_rem"])
    ht = rollout_footstep_horizon(s0, plan0, horizon=36, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.35)
    assert ht.mode.shape == (37, 128)
    # Check both transitions INTO DS-stop and OUT of DS-stop occurred across the 128 trajectories
    entered_ds = (ht.mode[:-1] != MODE_DS_STOP) & (ht.mode[1:] == MODE_DS_STOP)
    exited_ds = (ht.mode[:-1] == MODE_DS_STOP) & (ht.mode[1:] != MODE_DS_STOP)
    assert bool(entered_ds.any()), "expected swing -> DS-stop transitions inside H=36 rollout"
    assert bool(exited_ds.any()), "expected DS-stop -> swing transitions inside H=36 rollout"


# --------------------------------------------------------------------------- 3. Differentiable 23-term rewards


def test_footstep_walk_rewards_and_charbonnier_gradients(cpu_fk_and_heads):
    fk, q0, _, _rcfg, heads = cpu_fk_and_heads
    assert len(FOOTSTEP_WALK_REWARD_NAMES) == 23

    # Build grounded state and perturb by 5 mm in XY on swing foot to verify non-vanishing Charbonnier gradient!
    s_exact = torch.zeros(2, 71)
    s_exact[:, 2] = 0.757
    s_exact[:, 3] = 1.0
    s_exact[:, 7:36] = q0[None, :]
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(s_exact, fk)
    # Shift root z so soles sit right on z = 0
    s_exact[:, 2] -= p_l[:, 2]
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(s_exact, fk)

    s_test = s_exact.clone()
    s_test[1, 0] += 0.005  # 5 mm X offset on row 1; 0 mm exact hit on row 0
    s_test.requires_grad_(True)
    a = torch.full((2, 29), 0.15, requires_grad=True)
    a_prev = torch.zeros(2, 29)
    a_pp = torch.zeros(2, 29)

    terms = heads.footstep_walk_reward(
        s_test,
        a,
        a_prev,
        mode=torch.tensor([MODE_LEFT_SWING, MODE_LEFT_SWING]),
        p0_w=p_r.detach(),
        psi0_w=psi_r.detach(),
        p1_w=p_l.detach(),
        psi1_w=psi_l.detach(),
        phi=torch.tensor([0.95, 0.95]),
        p2_w=(p_l.detach() + torch.tensor([0.20, -0.24, 0.0])),
        stop_flag_2=torch.tensor([0.0, 1.0]),
        t2_dur=torch.tensor([0.42, 0.42]),
        prev_prev_action=a_pp,
        roughness_amp=0.0,
    )
    assert set(terms.keys()) == {*FOOTSTEP_WALK_REWARD_NAMES, "total"}
    torch.testing.assert_close(terms["total"], sum(terms[k] for k in FOOTSTEP_WALK_REWARD_NAMES))
    assert terms["footstep_landing_xy"][0].item() > terms["footstep_landing_xy"][1].item()

    (g_xy,) = torch.autograd.grad(terms["footstep_landing_xy"].sum(), s_test, retain_graph=True)
    assert torch.isfinite(g_xy).all()
    # Row 0 (0 mm error): C^infinity smooth maximum -> gradient == 0
    assert float(g_xy[0, 0].abs()) < 1e-6
    # Row 1 (+5 mm X overshoot): strong negative restoring gradient pushing X back toward 0!
    assert float(g_xy[1, 0]) < -0.15, f"Charbonnier gradient too weak at 5 mm: {float(g_xy[1, 0])}"

    # Verify total reward backpropagates finite non-zero gradients to both state and action
    g_s, g_a = torch.autograd.grad(terms["total"].sum(), (s_test, a))
    assert torch.isfinite(g_s).all() and torch.isfinite(g_a).all()
    assert float(g_s.abs().max()) > 0.1 and float(g_a.abs().max()) > 1e-4

    # Verify sinusoidal 6.5 cm clearance penalty activates at mid-swing (phi = 0.5) when foot drags at z = 0
    terms_mid = heads.footstep_walk_reward(
        s_exact,
        torch.zeros(2, 29),
        a_prev,
        mode=torch.tensor([MODE_LEFT_SWING, MODE_DS_STOP]),
        p0_w=p_r.detach(),
        psi0_w=psi_r.detach(),
        p1_w=p_l.detach(),
        psi1_w=psi_l.detach(),
        phi=torch.tensor([0.50, 1.0]),
    )
    assert float(terms_mid["footstep_swing_clearance"][0]) < -1e-3, "mid-swing ground drag must be penalized"
    assert float(terms_mid["footstep_swing_clearance"][1]) == 0.0, "DS-stop must have zero swing-clearance penalty"


# --------------------------------------------------------------------------- 4. 84-D e_step_priv & Critic DCM gradients


def test_critic_nonzero_world_foot_and_dcm_gradients(cpu_fk_and_heads):
    fk, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(7)
    pcfg = PolicyCfg(footstep_walk=True)
    ccfg = CriticCfg(footstep_walk=True)
    assert pcfg.goal_dim == 17 and pcfg.history == 15
    assert ccfg.err_dim == 84 and ccfg.xi_dim == 41
    assert ccfg.hidden == (1024, 512, 256)
    assert ccfg.twin is True and ccfg.use_layernorm is True and ccfg.ema_tau == pytest.approx(0.01)
    critic = Critic(ccfg, pcfg=pcfg)
    assert critic.mlp.net[0].in_features == 71 + 17 + 41 + 84  # 213
    assert critic.mlp2 is not None and critic.mlp2.net[0].in_features == 213

    from supermimic.world_model.state_spec import StateSpec

    spec = StateSpec(StateSpecCfg(omni_walk=True), device="cpu")
    s_H = _sample_states(q0, batch=8, seed=21)
    s_H.requires_grad_(True)
    xi_norm = torch.zeros(8, 41)

    st_H = FootstepStepTargets(
        mode=torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_LEFT_SWING] * 2),
        p0_w=torch.zeros(8, 3),
        psi0_w=torch.zeros(8),
        p1_w=torch.tensor([[0.28, 0.24, 0.0]] * 8),
        psi1_w=torch.full((8,), 0.20),
        phi=torch.full((8,), 0.85),
        t_rem=torch.full((8,), 0.06),
        p2_w=torch.tensor([[0.52, 0.0, 0.0]] * 8),
        psi2_w=torch.zeros(8),
        stop_flag_2=torch.tensor([0.0, 1.0, 1.0, 0.0] * 2),
        t2_dur=torch.full((8,), 0.42),
    )

    feat_H = spec.canonical(s_H)
    g_H = build_footstep_goal_tensor(s_H, st_H, fk)
    e_H = compute_e_step_priv(s_H, st_H, fk, stand_pelvis_z=0.757)
    assert e_H.shape == (8, 84)

    v_H = critic(feat_H, g_H, xi_norm, e_H)
    (grad_sH,) = torch.autograd.grad(v_H.sum(), s_H, retain_graph=True)
    assert torch.isfinite(grad_sH).all()
    # CRITICAL CHECK: canonical(s_H) alone has ZERO gradient wrt world root XY s_H[:, 0:2]!
    # With e_step_priv + g_H, Critic MUST pass non-zero gradients wrt world XY, CoM velocity (DCM), and leg joints!
    (grad_canon_only,) = torch.autograd.grad(feat_H.sum(), s_H, retain_graph=False)
    assert float(grad_canon_only[:, 0:2].abs().max()) == 0.0
    assert float(grad_sH[:, 0:2].abs().max()) > 1e-4, "Critic failed to pass world XY foot/DCM gradient!"
    assert float(grad_sH[:, 36:38].abs().max()) > 1e-4, "Critic failed to pass CoM/DCM velocity gradient!"
    assert float(grad_sH[:, 7:19].abs().max()) > 1e-4, "Critic failed to pass leg joint FK gradient!"


# --------------------------------------------------------------------------- 5. Policy, warm-start & E2E CPU trainers


def test_footstep_policy_warmstart_and_cpu_imagination_trainer_e2e(tmp_path: Path, cpu_fk_and_heads):
    fk, q0, _, _, heads = cpu_fk_and_heads
    torch.manual_seed(0)

    # 1. Config, Policy & checkpoint round-trip via load_policy_from_checkpoint
    tcfg = TrainConfig(footstep_walk=True)
    assert tcfg.footstep_walk and tcfg.policy.footstep_walk and tcfg.critic.footstep_walk
    assert tcfg.policy.goal_dim == 17 and tcfg.policy.history == 15
    assert tcfg.policy_trainer.horizon == 36 and tcfg.world_model.omni_walk is True
    assert tcfg.footstep_curriculum.enable_push is False
    assert tcfg.env.free_push_enabled is False
    assert tcfg.policy_trainer.push_dv_xy_max == 0.0
    assert tcfg.schedule.lr_decay_fraction == pytest.approx(0.95)

    sched0 = footstep_walk_curriculum_at(0, 60_000, FootstepCurriculumCfg())
    sched_mid = footstep_walk_curriculum_at(36_000, 60_000, FootstepCurriculumCfg())
    sched_end = footstep_walk_curriculum_at(60_000, 60_000, FootstepCurriculumCfg())
    assert sched0.phase == 1 and sched0.retarget_prob == 0.0 and sched0.step_scale == pytest.approx(0.45)
    assert sched_mid.phase == 3 and sched_mid.w_amp == pytest.approx(0.15) and sched_mid.step_scale == pytest.approx(1.0)
    # External push is OFF by default in FootstepCurriculumCfg
    assert sched_end.retarget_prob == pytest.approx(0.25)
    assert sched_end.push_scale == 0.0 and sched_end.imag_push_prob == 0.0
    # Opting into enable_push=True ramps to 0.85 by u=0.72 and stays constant through u=1.0
    sched_push_72 = footstep_walk_curriculum_at(43_200, 60_000, FootstepCurriculumCfg(enable_push=True))
    sched_push_end = footstep_walk_curriculum_at(60_000, 60_000, FootstepCurriculumCfg(enable_push=True))
    assert sched_push_72.push_scale == pytest.approx(0.85)
    assert sched_push_end.push_scale == pytest.approx(0.85)

    policy = FootstepWalkPolicy()
    assert policy.decoder.mlp.net[0].in_features == 17 + 16 + 1395  # 1428
    ckpt_file = tmp_path / "footstep_ckpt.pt"
    torch.save({"iteration": 5, "policy": policy.state_dict(), "config": dataclasses.asdict(tcfg)}, ckpt_file)
    loaded_pol, _loaded_cfg = load_policy_from_checkpoint(ckpt_file, device="cpu")
    assert loaded_pol.cfg.footstep_walk is True and loaded_pol.cfg.goal_dim == 17
    obs_rnd = torch.randn(4, 1395)
    goal_rnd = torch.randn(4, 17)
    with torch.no_grad():
        torch.testing.assert_close(policy.eval()(obs_rnd, goal_rnd), loaded_pol(obs_rnd, goal_rnd), atol=1e-6, rtol=0)

    # 2. Synthetic 133-D -> 170-D WorldModel warm-start surgery on CPU
    wm_133 = WorldModel(WorldModelCfg(omni_walk=False, state_spec=StateSpecCfg(omni_walk=False)), heads, "cpu")
    with torch.no_grad():
        for p in wm_133.parameters():
            p.normal_(0.0, 0.02)
    wm_170 = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    ws_info = warmstart_wm_from_mimic_ckpt(wm_170, {"wm": wm_133.state_dict()})
    assert ws_info["wm_layers"] > 0

    s_chk = _sample_states(q0, batch=6, seed=5)
    a_chk = torch.randn(6, 29) * 0.1
    mu = torch.linspace(0.25, 1.30, 6).unsqueeze(-1)
    bias = torch.randn(6, 29) * 0.005
    com = torch.randn(6, 3) * 0.01
    xi_33 = torch.cat([mu, bias, com], dim=-1)
    xi_41 = wm_170.spec.xi_offset[None].expand(6, -1).clone()
    xi_41[:, 0:1] = mu
    xi_41[:, 1:2] = mu
    xi_41[:, 8:37] = bias
    xi_41[:, 37:40] = com
    with torch.no_grad():
        torch.testing.assert_close(
            wm_133.step(s_chk, a_chk, xi_33),
            wm_170.step(s_chk, a_chk, xi_41, prev_action=torch.randn(6, 29)),
            atol=1e-5,
            rtol=0,
        )

    # 3. Populate CPU ReplayBuffer with footstep synth_state & run full WM + AMP + PolicyTrainer (H=36) update
    E, T = 4, 48
    buf = ReplayBuffer(E, T, 71, 29, 41, device="cpu", footstep_walk=True)
    ids = torch.arange(E)
    s_cur = _sample_states(q0, batch=E, seed=99)
    plan = init_plan_state_from_robot_state(s_cur, fk, step_scale=0.8, ds_prob=0.25)
    xi_row = wm_170.spec.xi_offset[None].expand(E, -1).clone()
    for step_t in range(32):
        a_clean = torch.randn(E, 29) * 0.05
        buf.add(
            ids,
            s=s_cur,
            a=a_clean,
            a_exec=a_clean,
            xi=xi_row,
            r=torch.zeros(E),
            done=torch.zeros(E),
            frame=torch.full((E,), step_t, dtype=torch.long),
            clip=torch.zeros(E, dtype=torch.long),
            terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.full((E,), step_t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(E, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(E, 4),
            extra_state=plan,
        )
        with torch.no_grad():
            s_cur = wm_170.step(s_cur, a_clean, xi_row, prev_action=a_clean)

    wm_trainer = WorldModelTrainer(
        wm_170, lib=None, cfg=WMTrainerCfg(window=4, batch_size=16, batches_per_update=2, compile=None)
    )
    m_wm = wm_trainer.update(buf)
    assert all(np.isfinite(v) for v in m_wm.values()), m_wm

    amp_cfg = AMPCfg(batch_size=16, batches_per_update=2)
    amp_disc = AMPDiscriminator(amp_cfg)
    amp_exp = AMPExpertBuffer(
        device="cpu",
        phi_t=torch.randn(64, AMP_FEAT_DIM),
        phi_tp1=torch.randn(64, AMP_FEAT_DIM),
    )
    amp_trainer = AMPTrainer(amp_disc, amp_exp, amp_cfg)

    def _fk_ankle_z(states: torch.Tensor) -> torch.Tensor:
        b = wm_170.heads.robot_bodies(states)
        al, ar = int(wm_170.heads.ankle_indices[0]), int(wm_170.heads.ankle_indices[1])
        return torch.stack([b["pos"][..., al, 2], b["pos"][..., ar, 2]], dim=-1)

    m_amp = amp_trainer.update(buf, _fk_ankle_z, q0)
    assert all(np.isfinite(v) for v in m_amp.values()), m_amp

    critic = Critic(CriticCfg(footstep_walk=True), pcfg=policy.cfg)
    pi_trainer = PolicyTrainer(
        wm_170,
        policy,
        critic,
        lib=None,
        cfg=PolicyTrainerCfg(
            footstep_walk=True,
            horizon=36,
            batch_size=8,
            compile=None,
            critic_epochs=2,
            critic_minibatches=2,
        ),
        default_joint_pos=q0,
        amp_disc=amp_disc,
    )
    assert pi_trainer.cfg.horizon == 36 and pi_trainer.cfg.history == 15

    # Test direct imagine(H=36) output shapes & dual impulse perturbation
    start = buf.sample_starts(8, 15)
    assert start.synth_state is not None and "p1_w" in start.synth_state
    ro = imagine(
        wm_170,
        policy,
        None,
        start,
        horizon=36,
        obs_noise=False,
        footstep_walk=True,
        default_joint_pos=q0,
        amp_disc=amp_disc,
        w_amp=0.5,
        imag_push_prob=1.0,
        push_scale=0.8,
        step_scale=0.9,
        retarget_prob=0.2,
    )
    assert ro.states.shape == (37, 8, 71)
    assert ro.actions.shape == (36, 8, 29)
    assert ro.goals.shape == (37, 8, 17)
    assert ro.e_root.shape == (37, 8, 84)
    assert ro.obs_hists is not None and ro.obs_hists.shape == (36, 8, 1395)
    assert "amp_style" in ro.reward_terms and ro.reward_terms["amp_style"] > 0.0

    # Snapshot AMP discriminator weights -> must remain strictly frozen during PolicyTrainer.update!
    amp_before = {k: v.detach().clone() for k, v in amp_disc.state_dict().items()}
    pi_trainer.set_curriculum(w_amp=0.6, push_scale=0.5, imag_push_prob=0.25, step_scale=0.85, retarget_prob=0.20)
    m_pi = pi_trainer.update(buf)
    assert all(np.isfinite(v) for v in m_pi.values()), m_pi
    assert m_pi["policy_grad_norm"] > 0.0
    assert "aux_contact_mse" in m_pi and np.isfinite(m_pi["aux_contact_mse"])
    assert "imag_r/footstep_landing_xy" in m_pi and "imag_r/footstep_stance_slip" in m_pi
    for k, v0 in amp_before.items():
        assert torch.equal(amp_disc.state_dict()[k], v0), f"AMP disc param {k} mutated during PolicyTrainer.update!"


# --------------------------------------------------------------------------- 6. Tier-B Free-Walk V2 Warm-Start


def test_tier_b_warmstart_synthetic_parity_and_step1_bptt_grad(cpu_fk_and_heads):
    fk, q0, _, _, heads = cpu_fk_and_heads
    torch.manual_seed(123)

    # 1. Config & Policy validation checks
    with pytest.raises(ValueError, match="warmstart_free_ckpt and warmstart_wm_ckpt"):
        TrainConfig(
            footstep_walk=True,
            warmstart_free_ckpt=Path("logs/free_v2.pt"),
            warmstart_wm_ckpt=Path("logs/mimic.pt"),
        )
    with pytest.raises(ValueError, match="requires footstep_walk=True"):
        TrainConfig(warmstart_free_ckpt=Path("logs/free_v2.pt"))
    with pytest.raises(ValueError, match="requires footstep_walk=True"):
        TrainConfig(free_walk=True, warmstart_free_ckpt=Path("logs/free_v2.pt"))
    with pytest.raises(ValueError, match="footstep_walk == True"):
        warmstart_footstep_from_free_walk_ckpt(FreeWalkPolicy(), None, {"policy": {}})

    # Also verify shortened Tier-B Phase-1 curriculum boundary (0.15 * 60_000 = 9_000 steps)
    tier_b_cur = FootstepCurriculumCfg(phase1_end=0.15)
    assert footstep_walk_curriculum_at(8_999, 60_000, tier_b_cur).phase == 1
    assert footstep_walk_curriculum_at(9_001, 60_000, tier_b_cur).phase == 2
    assert footstep_walk_curriculum_at(36_000, 60_000, tier_b_cur).phase == 3

    # 2. Construct randomized non-trivial FreeWalkPolicy + 170-D WorldModel + AMPDiscriminator
    free_pol = FreeWalkPolicy()
    wm_src = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    amp_src = AMPDiscriminator()
    with torch.no_grad():
        for p in free_pol.parameters():
            p.normal_(0.0, 0.04)
        free_pol.decoder.scale.fill_(0.27)
        for p in wm_src.parameters():
            p.normal_(0.0, 0.02)
        for p in amp_src.parameters():
            p.normal_(0.0, 0.05)
    # Populate non-trivial spectral_norm _u/_v buffers via a train-mode forward pass
    _ = amp_src.train()(torch.randn(8, AMP_FEAT_DIM), torch.randn(8, AMP_FEAT_DIM))
    amp_src.eval()

    ckpt = {
        "policy": free_pol.state_dict(),
        "wm": wm_src.state_dict(),
        "amp": amp_src.state_dict(),
    }

    fs_pol = FootstepWalkPolicy()
    wm_dst = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    amp_dst = AMPDiscriminator()
    ws_info = warmstart_footstep_from_free_walk_ckpt(fs_pol, wm_dst, ckpt, amp_disc=amp_dst)

    assert ws_info["policy_layers"] > 0
    assert ws_info["wm_layers"] == len(wm_src.state_dict())
    assert ws_info["amp_layers"] == len(amp_src.state_dict())

    # Verify cmd_scale (17,) preserved while decoder.scale & Layer-0 surgery match exact specification
    expected_cmd_scale = 1.0 / torch.tensor(FOOTSTEP_CMD_SCALE, dtype=torch.float32)
    torch.testing.assert_close(fs_pol.cmd_scale, expected_cmd_scale, atol=0, rtol=0)
    torch.testing.assert_close(fs_pol.decoder.scale, free_pol.decoder.scale, atol=0, rtol=0)
    w0 = fs_pol.decoder.mlp.net[0].weight
    assert w0.shape == (2048, 1428)
    assert torch.equal(w0[:, :17], torch.zeros(2048, 17))
    assert torch.equal(w0[:, 17:], free_pol.decoder.mlp.net[0].weight[:, 3:])

    # 3. Step-0 output parity (< 1e-6) across random obs_hist and arbitrary non-zero 17-D g_step
    obs_hist = torch.randn(32, 1395)
    g_step_any = torch.randn(32, 17) * 2.5
    with torch.no_grad():
        fs_pol.eval()
        free_pol.eval()
        a_fs = fs_pol(obs_hist, g_step_any)
        a_fw = free_pol(obs_hist, torch.zeros(32, 3))
        z_fs = fs_pol.history_adapter(obs_hist * fs_pol.decoder.scale)
        z_fw = free_pol.history_adapter(obs_hist * free_pol.decoder.scale)
        xi_fs = fs_pol.predict_contact_xi(obs_hist)
        xi_fw = free_pol.predict_contact_xi(obs_hist)
        assert float((a_fs - a_fw).abs().max()) < 1e-6
        assert float((z_fs - z_fw).abs().max()) < 1e-6
        assert float((xi_fs - xi_fw).abs().max()) < 1e-6

        # 170 -> 170 WorldModel parity (< 1e-6)
        s_chk = _sample_states(q0, batch=12, seed=31)
        a_chk = torch.randn(12, 29) * 0.1
        pa_chk = torch.randn(12, 29) * 0.1
        xi_41 = wm_src.spec.xi_offset[None].expand(12, -1).clone()
        s_next_dst = wm_dst.eval().step(s_chk, a_chk, xi_41, prev_action=pa_chk)
        s_next_src = wm_src.eval().step(s_chk, a_chk, xi_41, prev_action=pa_chk)
        assert float((s_next_dst - s_next_src).abs().max()) < 1e-6
        ref_chk = ReferenceFrame(
            None,
            None,
            None,
            None,
            torch.tensor([[0.0, 0.0, 0.757]]).expand(12, 3),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(12, 4),
        )
        dhat_dst = wm_dst.termination_logits(s_chk, ref_chk)
        dhat_src = wm_src.termination_logits(s_chk, ref_chk)
        assert float((dhat_dst - dhat_src).abs().max()) < 1e-6

        # AMPDiscriminator 1:1 parity (< 1e-6) + graceful skip on incompatible architecture
        phi_t = torch.randn(16, AMP_FEAT_DIM)
        phi_tp1 = torch.randn(16, AMP_FEAT_DIM)
        assert float((amp_dst.eval()(phi_t, phi_tp1) - amp_src.eval()(phi_t, phi_tp1)).abs().max()) < 1e-6

    amp_incompatible = AMPDiscriminator(AMPCfg(hidden=(64, 32)))
    ws_skip = warmstart_footstep_from_free_walk_ckpt(FootstepWalkPolicy(), None, ckpt, amp_disc=amp_incompatible)
    assert ws_skip["amp_layers"] == 0

    # 4. Verify non-zero gradient & weight update into decoder.mlp.net[0].weight[:, :17] on the VERY FIRST BPTT step!
    E, T = 4, 32
    buf = ReplayBuffer(E, T, 71, 29, 41, device="cpu", footstep_walk=True)
    ids = torch.arange(E)
    s_cur = _sample_states(q0, batch=E, seed=77)
    plan = init_plan_state_from_robot_state(s_cur, fk, step_scale=0.9, ds_prob=0.0)
    xi_row = wm_dst.spec.xi_offset[None].expand(E, -1).clone()
    for step_t in range(24):
        a_clean = torch.randn(E, 29) * 0.05
        buf.add(
            ids,
            s=s_cur,
            a=a_clean,
            a_exec=a_clean,
            xi=xi_row,
            r=torch.zeros(E),
            done=torch.zeros(E),
            frame=torch.full((E,), step_t, dtype=torch.long),
            clip=torch.zeros(E, dtype=torch.long),
            terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.full((E,), step_t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(E, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(E, 4),
            extra_state=plan,
        )
        with torch.no_grad():
            s_cur = wm_dst.step(s_cur, a_clean, xi_row, prev_action=a_clean)

    fs_pol.train()
    start = buf.sample_starts(4, 15)
    ro = imagine(
        wm_dst,
        fs_pol,
        None,
        start,
        horizon=8,
        obs_noise=False,
        footstep_walk=True,
        default_joint_pos=q0,
        amp_disc=amp_dst,
        w_amp=0.2,
    )
    fs_pol.zero_grad(set_to_none=True)
    (-ro.rewards.sum()).backward()
    g_cmd_cols = fs_pol.decoder.mlp.net[0].weight.grad[:, :17]
    assert g_cmd_cols is not None and torch.isfinite(g_cmd_cols).all()
    assert float(g_cmd_cols.abs().max()) > 1e-6, "expected non-zero step-1 BPTT gradient on w_new[:, :17]!"
    fs_pol.zero_grad(set_to_none=True)

    critic = Critic(CriticCfg(footstep_walk=True), pcfg=fs_pol.cfg)
    pi_trainer = PolicyTrainer(
        wm_dst,
        fs_pol,
        critic,
        lib=None,
        cfg=PolicyTrainerCfg(
            footstep_walk=True,
            horizon=12,
            batch_size=4,
            compile=None,
            critic_epochs=1,
            critic_minibatches=1,
        ),
        default_joint_pos=q0,
        amp_disc=amp_dst,
    )
    m_pi = pi_trainer.update(buf)
    assert all(np.isfinite(v) for v in m_pi.values()), m_pi
    assert float(fs_pol.decoder.mlp.net[0].weight[:, :17].detach().abs().max().item()) > 1e-6, (
        "decoder.mlp.net[0].weight[:, :17] remained zero after first PolicyTrainer.update!"
    )


_REAL_FREE_V2_CKPT = (
    Path("logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt")
    if Path("logs/free_walk_v2_alternate_2gpu/ckpt_latest.pt").exists()
    else Path("logs/free_walk_v2_2gpu/ckpt_latest.pt")
)


@pytest.mark.skipif(not _REAL_FREE_V2_CKPT.exists(), reason="real free_walk_v2 checkpoint not found on disk")
def test_tier_b_warmstart_real_free_walk_v2_ckpt_smoke(cpu_fk_and_heads):
    fk, q0, _, _, heads = cpu_fk_and_heads
    torch.manual_seed(2026)

    ck = torch.load(_REAL_FREE_V2_CKPT, map_location="cpu", weights_only=False)
    free_pol, _ = load_policy_from_checkpoint(_REAL_FREE_V2_CKPT, device="cpu")
    assert free_pol.cfg.free_walk is True and free_pol.cfg.cmd_dim == 3

    wm_ref = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    wm_ref.load_state_dict(ck["wm"])
    amp_ref = AMPDiscriminator()
    amp_ref.load_state_dict(ck["amp"])

    fs_pol = FootstepWalkPolicy()
    wm_dst = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    amp_dst = AMPDiscriminator()
    ws_info = warmstart_footstep_from_free_walk_ckpt(fs_pol, wm_dst, ck, amp_disc=amp_dst)

    assert ws_info["policy_layers"] > 0
    assert ws_info["wm_layers"] == len(ck["wm"])
    assert ws_info["amp_layers"] == len(ck["amp"])

    # Step-0 parity (< 1e-6) between real FreeWalkPolicy(obs, zeros(3)) and warm-started FootstepWalkPolicy(obs, g_step)
    s_batch = _sample_states(q0, batch=32, seed=17)
    plan = init_plan_state_from_robot_state(s_batch, fk, step_scale=1.0, ds_prob=0.25)
    ht = rollout_footstep_horizon(s_batch, plan, horizon=1, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.0)
    g_step = build_footstep_goal_tensor(s_batch, ht.at(0), fk)
    xi_41 = wm_ref.spec.xi_offset[None].expand(32, -1).clone()
    obs_frames = torch.stack(
        [
            analytic_observation(_sample_states(q0, batch=32, seed=100 + h), torch.randn(32, 29) * 0.15, xi_41, q0)
            for h in range(15)
        ],
        dim=0,
    )
    obs_hist = flatten_history_term_major(obs_frames)

    with torch.no_grad():
        fs_pol.eval()
        free_pol.eval()
        a_fs = fs_pol(obs_hist, g_step)
        a_fw = free_pol(obs_hist, torch.zeros(32, 3))
        z_fs = fs_pol.history_adapter(obs_hist * fs_pol.decoder.scale)
        z_fw = free_pol.history_adapter(obs_hist * free_pol.decoder.scale)
        xi_fs = fs_pol.predict_contact_xi(obs_hist)
        xi_fw = free_pol.predict_contact_xi(obs_hist)
        assert float((a_fs - a_fw).abs().max()) < 1e-6
        assert float((z_fs - z_fw).abs().max()) < 1e-6
        assert float((xi_fs - xi_fw).abs().max()) < 1e-6

        a_chk = torch.randn(32, 29) * 0.1
        s_next_dst = wm_dst.eval().step(s_batch, a_chk, xi_41, prev_action=a_chk)
        s_next_ref = wm_ref.eval().step(s_batch, a_chk, xi_41, prev_action=a_chk)
        assert float((s_next_dst - s_next_ref).abs().max()) < 1e-6
        ref_chk = ReferenceFrame(
            None,
            None,
            None,
            None,
            torch.tensor([[0.0, 0.0, 0.757]]).expand(32, 3),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(32, 4),
        )
        assert float((wm_dst.termination_logits(s_batch, ref_chk) - wm_ref.termination_logits(s_batch, ref_chk)).abs().max()) < 1e-6

        phi_t = torch.randn(32, AMP_FEAT_DIM)
        phi_tp1 = torch.randn(32, AMP_FEAT_DIM)
        assert float((amp_dst.eval()(phi_t, phi_tp1) - amp_ref.eval()(phi_t, phi_tp1)).abs().max()) < 1e-6


# --------------------------------------------------------------------------- 7. Single-FK ankle_poses parity & ImagStep


def test_single_fk_ankle_poses_parity_and_imagstep_call_count(cpu_fk_and_heads, monkeypatch):
    fk, q0, _, _, heads = cpu_fk_and_heads
    torch.manual_seed(314)

    with pytest.raises(ValueError, match="fk must be provided"):
        fk_sole_centers_and_yaw(torch.zeros(2, 71), None, ankle_poses=None)

    s1 = _sample_states(q0, batch=16, seed=55).requires_grad_(True)
    s2 = s1.detach().clone().requires_grad_(True)

    plan = init_plan_state_from_robot_state(s1.detach(), fk, step_scale=1.0, ds_prob=0.25)
    ht = rollout_footstep_horizon(s1.detach(), plan, horizon=2, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.2)
    st0 = ht.at(0)
    st1 = ht.at(1)

    # Path A: standalone FK calls
    p_l_a, psi_l_a, p_r_a, psi_r_a = fk_sole_centers_and_yaw(s1, fk)
    g_a = build_footstep_goal_tensor(s1, st0, fk)
    e_a = heads.footstep_error_features(s1, st0, stand_pelvis_z=0.757)
    loss_a = (g_a * 0.7).sum() + (e_a * -1.3).sum()
    (grad_a,) = torch.autograd.grad(loss_a, s1)

    # Path B: single robot_bodies(s2) + ankle_poses / bodies reuse (zero redundant FK calls!)
    bodies = heads.robot_bodies(s2)
    al, ar = int(heads.ankle_indices[0]), int(heads.ankle_indices[1])
    ankle_poses = (
        bodies["pos"][..., al, :],
        bodies["quat"][..., al, :],
        bodies["pos"][..., ar, :],
        bodies["quat"][..., ar, :],
    )
    ankle_lin_vels = (
        bodies["lin_vel"][..., al, :],
        bodies["lin_vel"][..., ar, :],
    )
    ankle_ang_vels = (
        bodies["ang_vel"][..., al, :],
        bodies["ang_vel"][..., ar, :],
    )
    p_l_b, psi_l_b, p_r_b, psi_r_b = fk_sole_centers_and_yaw(s2, None, ankle_poses=ankle_poses)
    g_b = build_footstep_goal_tensor(s2, st0, None, ankle_poses=ankle_poses)
    e_b = heads.footstep_error_features(s2, st0, stand_pelvis_z=0.757, bodies=bodies)
    e_b_direct = compute_e_step_priv(
        s2,
        st0,
        None,
        stand_pelvis_z=0.757,
        ankle_poses=ankle_poses,
        ankle_lin_vels=ankle_lin_vels,
        ankle_ang_vels=ankle_ang_vels,
    )
    loss_b = (g_b * 0.7).sum() + (e_b * -1.3).sum()
    (grad_b,) = torch.autograd.grad(loss_b, s2)

    assert float((p_l_a - p_l_b).detach().abs().max().item()) < 1e-6
    assert float((psi_l_a - psi_l_b).detach().abs().max().item()) < 1e-6
    assert float((p_r_a - p_r_b).detach().abs().max().item()) < 1e-6
    assert float((psi_r_a - psi_r_b).detach().abs().max().item()) < 1e-6
    assert float((g_a - g_b).detach().abs().max().item()) < 1e-6
    assert float((e_a - e_b).detach().abs().max().item()) < 1e-6
    assert float((e_a - e_b_direct).detach().abs().max().item()) < 1e-6
    torch.testing.assert_close(grad_a, grad_b, atol=2e-5, rtol=1e-5)

    # Verify ImagStep._step_footstep_walk invokes G1Kinematics.__call__ EXACTLY ONCE per step (down from 3x)
    wm = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    istep = ImagStep(wm, q0, compile_mode=None, footstep_walk=True, stand_pelvis_z=0.757)
    orig_fk_call = G1Kinematics.__call__
    fk_call_count = 0

    def _counted_fk_call(self_fk, *args, **kwargs):
        nonlocal fk_call_count
        fk_call_count += 1
        return orig_fk_call(self_fk, *args, **kwargs)

    monkeypatch.setattr(G1Kinematics, "__call__", _counted_fk_call)
    a_t = torch.randn(16, 29) * 0.1
    xi_41 = wm.spec.xi_offset[None].expand(16, -1).clone()
    out_step = istep(
        s1.detach(),
        a_t,
        a_t,
        xi_41,
        a_prev_prev=a_t,
        step_targets_t=st0,
        step_targets_next=st1,
    )
    assert fk_call_count == 1, f"expected exactly 1 FK call inside ImagStep._step_footstep_walk, got {fk_call_count}"
    assert out_step[5].shape == (16, 17) and out_step[6].shape == (16, 84)


def test_footstep_push_update_forward_backward_parity_and_imagine_fk_count(cpu_fk_and_heads, monkeypatch):
    fk, q0, _, _, heads = cpu_fk_and_heads
    torch.manual_seed(2027)

    n = 24
    stand_z = 0.757
    inv_omega_0 = 1.0 / math.sqrt(9.81 / stand_z)
    xi = torch.zeros(n, 41)
    xi[:, 8:37] = torch.randn(n, 29) * 0.005

    s_base = _sample_states(q0, batch=n, seed=61)
    a_base = torch.randn(n, 29) * 0.2
    plan = init_plan_state_from_robot_state(s_base, fk, step_scale=1.0, ds_prob=0.25)
    ht = rollout_footstep_horizon(s_base, plan, horizon=2, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.2)
    st_next = ht.at(1)

    # Construct non-trivial velocity impulse d_s modifying ONLY root_lin_vel_w[:, 36:38] and root_ang_vel_b[:, 39:42]
    d_s = torch.zeros(n, 71)
    mask = (torch.arange(n) % 2 == 0).unsqueeze(-1)
    raw_push = torch.zeros(n, 71)
    raw_push[:, 36:38] = torch.randn(n, 2) * 0.9
    raw_push[:, 39:42] = torch.randn(n, 3) * 1.1
    d_s = torch.where(mask, raw_push, d_s)

    # Path A: Full-FK recomputation on pushed state (reference baseline)
    s_ref = s_base.clone().requires_grad_(True)
    a_ref = a_base.clone().requires_grad_(True)
    s_pushed_ref = s_ref + d_s
    obs_pushed_ref = analytic_observation(s_pushed_ref, a_ref, xi, q0)
    g_pushed_ref = build_footstep_goal_tensor(s_pushed_ref, st_next, fk)
    e_pushed_ref = heads.footstep_error_features(s_pushed_ref, st_next, stand_pelvis_z=stand_z)

    w_s = torch.randn(n, 71)
    w_o = torch.randn(n, 93)
    w_g = torch.randn(n, 17)
    w_e = torch.randn(n, 84)
    loss_ref = (
        (s_pushed_ref * w_s).sum()
        + (obs_pushed_ref * w_o).sum()
        + (g_pushed_ref * w_g).sum()
        + (e_pushed_ref * w_e).sum()
    )
    gs_ref, ga_ref = torch.autograd.grad(loss_ref, (s_ref, a_ref))

    # Path B: Analytic O(n) apply_footstep_push_update (zero extra FK calls!)
    s_opt = s_base.clone().requires_grad_(True)
    a_opt = a_base.clone().requires_grad_(True)
    al, ar = int(heads.ankle_indices[0]), int(heads.ankle_indices[1])
    b_opt = heads.robot_bodies(s_opt)
    ankle_poses_opt = (
        b_opt["pos"][..., al, :],
        b_opt["quat"][..., al, :],
        b_opt["pos"][..., ar, :],
        b_opt["quat"][..., ar, :],
    )
    obs_pre = analytic_observation(s_opt, a_opt, xi, q0)
    g_pre = build_footstep_goal_tensor(s_opt, st_next, None, ankle_poses=ankle_poses_opt)
    e_pre = heads.footstep_error_features(s_opt, st_next, stand_pelvis_z=stand_z, bodies=b_opt)
    s_pushed_opt, obs_pushed_opt, g_pushed_opt, e_pushed_opt = apply_footstep_push_update(
        s_opt,
        obs_pre,
        g_pre,
        e_pre,
        d_s,
        st_next,
        inv_omega_0,
        ankle_pos=(b_opt["pos"][..., al, :], b_opt["pos"][..., ar, :]),
        ankle_quat=(b_opt["quat"][..., al, :], b_opt["quat"][..., ar, :]),
    )
    loss_opt = (
        (s_pushed_opt * w_s).sum()
        + (obs_pushed_opt * w_o).sum()
        + (g_pushed_opt * w_g).sum()
        + (e_pushed_opt * w_e).sum()
    )
    gs_opt, ga_opt = torch.autograd.grad(loss_opt, (s_opt, a_opt))

    assert float((s_pushed_opt - s_pushed_ref).detach().abs().max().item()) < 1e-6
    assert float((obs_pushed_opt - obs_pushed_ref).detach().abs().max().item()) < 1e-6
    assert float((g_pushed_opt - g_pushed_ref).detach().abs().max().item()) < 1e-6
    assert float((e_pushed_opt - e_pushed_ref).detach().abs().max().item()) < 1e-6
    torch.testing.assert_close(gs_opt, gs_ref, atol=2e-5, rtol=1e-5)
    assert float((ga_opt - ga_ref).detach().abs().max().item()) < 1e-6

    # Also verify full imagine(H=10, imag_push_prob=1.0, push_scale=0.85, use_amp=True) runs EXACTLY (1 + H) FK calls!
    wm = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    policy = FootstepWalkPolicy()
    amp_disc = AMPDiscriminator()
    E, T = 4, 24
    buf = ReplayBuffer(E, T, 71, 29, 41, device="cpu", footstep_walk=True)
    ids = torch.arange(E)
    s_cur = _sample_states(q0, batch=E, seed=91)
    plan_b = init_plan_state_from_robot_state(s_cur, fk, step_scale=1.0, ds_prob=0.2)
    xi_row = wm.spec.xi_offset[None].expand(E, -1).clone()
    for step_t in range(18):
        a_c = torch.randn(E, 29) * 0.05
        buf.add(
            ids,
            s=s_cur,
            a=a_c,
            a_exec=a_c,
            xi=xi_row,
            r=torch.zeros(E),
            done=torch.zeros(E),
            frame=torch.full((E,), step_t, dtype=torch.long),
            clip=torch.zeros(E, dtype=torch.long),
            terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.full((E,), step_t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(E, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(E, 4),
            extra_state=plan_b,
        )
    start = buf.sample_starts(4, 15)

    orig_fk_call = G1Kinematics.__call__
    fk_calls = 0

    def _count_fk(self_fk, *args, **kwargs):
        nonlocal fk_calls
        fk_calls += 1
        return orig_fk_call(self_fk, *args, **kwargs)

    monkeypatch.setattr(G1Kinematics, "__call__", _count_fk)
    H_test = 10
    ro = imagine(
        wm,
        policy,
        None,
        start,
        horizon=H_test,
        obs_noise=True,
        footstep_walk=True,
        default_joint_pos=q0,
        amp_disc=amp_disc,
        w_amp=0.2,
        imag_push_prob=1.0,
        push_scale=0.85,
        step_scale=1.0,
        retarget_prob=0.25,
    )
    assert fk_calls == 1 + H_test, f"expected 1 + H = {1 + H_test} total FK calls in imagine(), got {fk_calls}"
    assert ro.goals.shape == (H_test + 1, 4, 17) and ro.e_root.shape == (H_test + 1, 4, 84)


# --------------------------------------------------------------------------- 8. Reset FK, re-anchoring, stop_flag_1 & TD metrics


def _make_fake_footstep_env(
    num_envs: int,
    q0_29: torch.Tensor,
    *,
    env_origins: torch.Tensor | None = None,
    locked_joint_ids: tuple[int, ...] = (),
    soft_limits: torch.Tensor | None = None,
    step_dt: float = 0.02,
):
    """Build a minimal CPU mock ``ManagerBasedRlEnv`` + ``Entity`` for ``FootstepWalkCommand`` unit tests.

    Intentionally does NOT update ``body_link_pos_w`` / ``body_link_quat_w`` inside ``write_*_state_to_sim``
    so tests faithfully reproduce ``mjlab``'s pre-``sim.forward()`` stale body pose window during ``_reset_idx()``.
    """
    from types import SimpleNamespace

    import mujoco

    from supermimic.data.motion_convert import G1_JOINT_NAMES

    model = load_g1_model()
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    if locked_joint_ids:
        active_ids = [i for i in range(29) if i not in set(locked_joint_ids)]
        joint_names = [G1_JOINT_NAMES[i] for i in active_ids]
        q_default = q0_29[active_ids].clone()
    else:
        joint_names = list(G1_JOINT_NAMES)
        q_default = q0_29.clone()
    nj = len(joint_names)

    if soft_limits is None:
        limits_1 = torch.stack([torch.full((nj,), -2.5), torch.full((nj,), 2.5)], dim=-1)
    else:
        limits_1 = soft_limits.clone()
    limits = limits_1.unsqueeze(0).expand(num_envs, nj, 2).clone()

    # Deliberately poisoned stale xpos/xquat (+42 m, -37 m, yaw = +pi/2)
    stale_pos = torch.tensor([42.0, -37.0, 1.5], dtype=torch.float32).view(1, 1, 3).expand(num_envs, len(body_names), 3).clone()
    stale_quat = torch.tensor([math.cos(0.25 * math.pi), 0.0, 0.0, math.sin(0.25 * math.pi)], dtype=torch.float32)
    stale_quat = stale_quat.view(1, 1, 4).expand(num_envs, len(body_names), 4).clone()

    data = SimpleNamespace(
        default_joint_pos=q_default.unsqueeze(0).expand(num_envs, nj).clone(),
        soft_joint_pos_limits=limits,
        body_link_pos_w=stale_pos,
        body_link_quat_w=stale_quat,
    )
    written: dict[str, torch.Tensor] = {}

    class _FakeRobot:
        def __init__(self):
            self.body_names = body_names
            self.joint_names = joint_names
            self.data = data
            self.reset_calls: list[torch.Tensor] = []

        def find_bodies(self, names, preserve_order: bool = True):
            idxs = [self.body_names.index(nm) for nm in names]
            return idxs, list(names)

        def write_joint_state_to_sim(self, joint_pos, joint_vel, env_ids=None):
            written["joint_pos"] = joint_pos.detach().clone()
            written["joint_vel"] = joint_vel.detach().clone()
            written["joint_env_ids"] = env_ids.detach().clone()

        def write_root_state_to_sim(self, root_state, env_ids=None):
            written["root_state"] = root_state.detach().clone()
            written["root_env_ids"] = env_ids.detach().clone()

        def reset(self, env_ids=None):
            self.reset_calls.append(env_ids.detach().clone())

    robot = _FakeRobot()
    origins = torch.zeros(num_envs, 3, dtype=torch.float32) if env_origins is None else env_origins.clone()

    class _FakeScene:
        def __init__(self):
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
    return env, robot, written, model


def _mj_forward_sole_poses_local(
    model,
    root_state: torch.Tensor,
    joint_pos: torch.Tensor,
    origins: torch.Tensor,
    locked_joint_ids: tuple[int, ...] = (),
):
    """Ground-truth ``mujoco.mj_forward`` local ankle & sole poses for the written reset states."""
    import mujoco

    from supermimic.envs.footstep_sampler import sole_center_and_heading_from_ankle

    mj_data = mujoco.MjData(model)
    l_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    active_ids = [i for i in range(29) if i not in set(locked_joint_ids)]

    m = root_state.shape[0]
    pos_l = torch.zeros(m, 3, dtype=torch.float32)
    quat_l = torch.zeros(m, 4, dtype=torch.float32)
    pos_r = torch.zeros(m, 3, dtype=torch.float32)
    quat_r = torch.zeros(m, 4, dtype=torch.float32)
    for i in range(m):
        mj_data.qpos[:] = 0.0
        mj_data.qpos[0:3] = (root_state[i, 0:3] - origins[i]).numpy()
        mj_data.qpos[3:7] = root_state[i, 3:7].numpy()
        if locked_joint_ids:
            for k, slot in enumerate(active_ids):
                mj_data.qpos[7 + slot] = float(joint_pos[i, k])
        else:
            mj_data.qpos[7:36] = joint_pos[i].numpy()
        mujoco.mj_forward(model, mj_data)
        pos_l[i] = torch.from_numpy(mj_data.xpos[l_bid].astype(np.float32))
        quat_l[i] = torch.from_numpy(mj_data.xquat[l_bid].astype(np.float32))
        pos_r[i] = torch.from_numpy(mj_data.xpos[r_bid].astype(np.float32))
        quat_r[i] = torch.from_numpy(mj_data.xquat[r_bid].astype(np.float32))

    p_l, _, _, psi_l = sole_center_and_heading_from_ankle(pos_l, quat_l)
    p_r, _, _, psi_r = sole_center_and_heading_from_ankle(pos_r, quat_r)
    return pos_l, quat_l, pos_r, quat_r, p_l, psi_l, p_r, psi_r


def _wrap_diff_abs(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs()


def test_resample_command_fk_ignores_stale_sim_bodies_and_handles_variants(cpu_fk_and_heads):
    from supermimic.envs.footstep_sampler import FootstepWalkCommand, FootstepWalkCommandCfg
    from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

    _, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(101)

    # 1. Unlocked 29-DoF with stale (+42, -37) m & pi/2 yaw body poses, large env_origins,
    #    random_heading_reset, reset_z_offset, full 6-DoF pose_range, and tight joint clipping.
    n = 6
    origins = torch.tensor(
        [
            [12.0, -8.0, 0.0],
            [-25.0, 19.5, 0.2],
            [0.0, 0.0, 0.0],
            [33.0, 41.0, -0.1],
            [-14.5, -22.0, 0.05],
            [7.25, 3.75, 0.0],
        ],
        dtype=torch.float32,
    )
    tight_limits = torch.stack([q0 - 0.08, q0 + 0.08], dim=-1)
    env, robot, written, model = _make_fake_footstep_env(
        n, q0, env_origins=origins, soft_limits=tight_limits
    )
    cfg = FootstepWalkCommandCfg(
        pose_range={
            "x": (-0.25, 0.25),
            "y": (-0.25, 0.25),
            "z": (-0.03, 0.03),
            "roll": (-0.12, 0.12),
            "pitch": (-0.12, 0.12),
            "yaw": (-0.40, 0.40),
        },
        velocity_range={"x": (-0.1, 0.1), "yaw": (-0.2, 0.2)},
        joint_position_range=(-0.35, 0.35),
        reset_z_offset=0.018,
        random_heading_reset=True,
        ds_spawn_prob=0.35,
    )
    cmd = FootstepWalkCommand(cfg, env)  # type: ignore[arg-type]

    all_ids = torch.arange(n, dtype=torch.long)
    cmd.reset(all_ids)
    # Confirm clipping actually fired on written joints
    assert (written["joint_pos"] >= tight_limits[:, 0] - 1e-6).all()
    assert (written["joint_pos"] <= tight_limits[:, 1] + 1e-6).all()
    assert (
        ((written["joint_pos"] - tight_limits[:, 0]).abs() < 1e-6)
        | ((written["joint_pos"] - tight_limits[:, 1]).abs() < 1e-6)
    ).any(), "expected tight soft_joint_pos_limits to trigger clipping"

    pos_l, quat_l, pos_r, quat_r, p_l, psi_l, p_r, psi_r = _mj_forward_sole_poses_local(
        model, written["root_state"], written["joint_pos"], origins
    )
    is_l_sw = cmd.plan["mode"] == MODE_LEFT_SWING
    is_ds = cmd.plan["mode"] == MODE_DS_STOP
    exp_p0 = torch.where(is_l_sw.unsqueeze(-1), p_r, p_l).clone()
    exp_p0[:, 2] = 0.0
    exp_psi0 = torch.where(is_l_sw, psi_r, psi_l)

    torch.testing.assert_close(cmd.plan["p0_w"], exp_p0, atol=1e-5, rtol=0)
    assert float(_wrap_diff_abs(cmd.plan["psi0_w"], exp_psi0).max()) < 1e-5
    assert torch.all(cmd.plan["p0_w"][:, 2] == 0.0)
    assert torch.all(cmd.plan["p1_w"][:, 2] == 0.0)
    assert torch.all(cmd.plan["p2_w"][:, 2] == 0.0)
    assert torch.equal(cmd.plan["stop_flag_1"], is_ds.to(torch.float32))
    assert (cmd.plan["stop_flag_2"][is_ds] == 1.0).all()
    if bool(is_ds.any()):
        exp_p1_ds = p_r[is_ds].clone()
        exp_p1_ds[:, 2] = 0.0
        torch.testing.assert_close(cmd.plan["p1_w"][is_ds], exp_p1_ds, atol=1e-5, rtol=0)
        assert float(_wrap_diff_abs(cmd.plan["psi1_w"][is_ds], psi_r[is_ds]).max()) < 1e-5

    # Simulate post-reset sim.forward(): stance sole error collapses to ~0 (not ~42 m / pi/2!)
    robot.data.body_link_pos_w[:, cmd.left_ankle_idx, :] = pos_l + origins
    robot.data.body_link_quat_w[:, cmd.left_ankle_idx, :] = quat_l
    robot.data.body_link_pos_w[:, cmd.right_ankle_idx, :] = pos_r + origins
    robot.data.body_link_quat_w[:, cmd.right_ankle_idx, :] = quat_r
    cmd._update_metrics()
    if bool(is_ds.any()):
        assert float(cmd.metrics["error_foot_xy"][is_ds].max()) < 1e-5
        assert float(cmd.metrics["error_foot_yaw"][is_ds].max()) < 1e-5

    # 2. Partial env_ids reset with newly poisoned stale body poses + empty env_ids no-op
    cmd.metrics["error_td_xy"].fill_(0.123)
    cmd.metrics["error_td_yaw"].fill_(0.456)
    cmd.metrics["error_td_valid"].fill_(1.0)
    robot.data.body_link_pos_w.fill_(-99.0)
    robot.data.body_link_quat_w[:] = torch.tensor([0.0, 0.0, 0.0, 1.0])

    snap_plan = {k: v.clone() for k, v in cmd.plan.items()}
    snap_metrics = {k: v.clone() for k, v in cmd.metrics.items()}
    cmd._resample_command(torch.empty(0, dtype=torch.long))
    for k, expected in snap_plan.items():
        assert torch.equal(cmd.plan[k], expected)

    sub_ids = torch.tensor([1, 4], dtype=torch.long)
    keep_ids = torch.tensor([0, 2, 3, 5], dtype=torch.long)
    cmd._resample_command(sub_ids)

    for k in snap_plan:
        assert torch.equal(cmd.plan[k][keep_ids], snap_plan[k][keep_ids]), f"untouched env mutated in plan[{k}]"
    for k in ("error_td_xy", "error_td_yaw", "error_td_valid"):
        assert torch.equal(cmd.metrics[k][keep_ids], snap_metrics[k][keep_ids])
        assert torch.all(cmd.metrics[k][sub_ids] == 0.0)

    _, _, _, _, p_l_s, psi_l_s, p_r_s, psi_r_s = _mj_forward_sole_poses_local(
        model, written["root_state"], written["joint_pos"], origins[sub_ids]
    )
    sub_l_sw = cmd.plan["mode"][sub_ids] == MODE_LEFT_SWING
    exp_p0_s = torch.where(sub_l_sw.unsqueeze(-1), p_r_s, p_l_s).clone()
    exp_p0_s[:, 2] = 0.0
    exp_psi0_s = torch.where(sub_l_sw, psi_r_s, psi_l_s)
    torch.testing.assert_close(cmd.plan["p0_w"][sub_ids], exp_p0_s, atol=1e-5, rtol=0)
    assert float(_wrap_diff_abs(cmd.plan["psi0_w"][sub_ids], exp_psi0_s).max()) < 1e-5

    # 3. 27-DoF waist-locked entity (_locked / _slots handling) & random_heading_reset=False
    active_ids = [i for i in range(29) if i not in set(LOCKED_JOINT_IDS)]
    tight_27 = torch.stack([q0[active_ids] - 0.06, q0[active_ids] + 0.06], dim=-1)
    env_lw, _, written_lw, _ = _make_fake_footstep_env(
        4,
        q0,
        env_origins=origins[:4],
        locked_joint_ids=LOCKED_JOINT_IDS,
        soft_limits=tight_27,
    )
    cfg_lw = FootstepWalkCommandCfg(
        locked_joint_ids=LOCKED_JOINT_IDS,
        random_heading_reset=False,
        joint_position_range=(-0.25, 0.25),
        reset_z_offset=0.01,
        ds_spawn_prob=0.5,
    )
    cmd_lw = FootstepWalkCommand(cfg_lw, env_lw)  # type: ignore[arg-type]
    cmd_lw.reset(torch.arange(4, dtype=torch.long))
    assert written_lw["joint_pos"].shape == (4, 27)
    torch.testing.assert_close(
        heading_yaw(written_lw["root_state"][:, 3:7]), torch.zeros(4), atol=1e-6, rtol=0
    )
    _, _, _, _, p_l_lw, psi_l_lw, p_r_lw, psi_r_lw = _mj_forward_sole_poses_local(
        model, written_lw["root_state"], written_lw["joint_pos"], origins[:4], locked_joint_ids=LOCKED_JOINT_IDS
    )
    lw_l_sw = cmd_lw.plan["mode"] == MODE_LEFT_SWING
    exp_p0_lw = torch.where(lw_l_sw.unsqueeze(-1), p_r_lw, p_l_lw).clone()
    exp_p0_lw[:, 2] = 0.0
    exp_psi0_lw = torch.where(lw_l_sw, psi_r_lw, psi_l_lw)
    torch.testing.assert_close(cmd_lw.plan["p0_w"], exp_p0_lw, atol=1e-5, rtol=0)
    assert float(_wrap_diff_abs(cmd_lw.plan["psi0_w"], exp_psi0_lw).max()) < 1e-5


def test_touchdown_reanchoring_se2_invariance_and_open_loop_preservation():
    from supermimic.envs.footstep_sampler import (
        MAX_LATERAL_REACH,
        STEP_DX_BACK_MAX,
        STEP_DX_FWD_MAX,
        _advance_plan_one_tick,
        apply_world_rel_step,
    )

    def _rel_se2(p_ref, psi_ref, p_tgt, psi_tgt):
        c, s = torch.cos(psi_ref), torch.sin(psi_ref)
        d = p_tgt - p_ref
        rx = c * d[:, 0] + s * d[:, 1]
        ry = -s * d[:, 0] + c * d[:, 1]
        dpsi = torch.atan2(torch.sin(psi_tgt - psi_ref), torch.cos(psi_tgt - psi_ref))
        return torch.stack([rx, ry, d[:, 2], dpsi], dim=-1)

    floor_z = 0.12
    # Rows: 0=cont L->R, 1=cont R->L, 2=enter_ds from L_sw, 3=enter_ds from R_sw, 4=exit_ds
    mode = torch.tensor(
        [MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP],
        dtype=torch.long,
    )
    p0_w = torch.tensor(
        [
            [0.0, 0.0, floor_z],
            [1.0, -0.5, floor_z],
            [-0.4, 0.8, floor_z],
            [2.0, 1.0, floor_z],
            [0.5, -1.2, floor_z],
        ],
        dtype=torch.float32,
    )
    # Include angles right near the +-pi branch cut
    psi0_w = torch.tensor([math.pi - 0.12, -math.pi + 0.15, 0.7, -math.pi + 0.05, math.pi - 0.04], dtype=torch.float32)
    dx1 = torch.tensor([0.24, 0.20, 0.04, -0.05, 0.02], dtype=torch.float32)
    dy1 = torch.tensor([0.25, -0.23, 0.24, -0.24, -0.24], dtype=torch.float32)
    dpsi1 = torch.tensor([0.22, -0.18, 0.05, -0.04, 0.03], dtype=torch.float32)
    p1_w, psi1_w = apply_world_rel_step(p0_w, psi0_w, dx1, dy1, torch.zeros(5), dpsi1)

    dx2 = torch.tensor([0.18, -0.10, 0.0, 0.0, 0.0], dtype=torch.float32)
    dy2 = torch.tensor([-0.26, 0.27, 0.0, 0.0, NOMINAL_STANCE_WIDTH], dtype=torch.float32)
    dpsi2 = torch.tensor([-0.19, 0.25, 0.0, 0.0, 0.0], dtype=torch.float32)
    p2_w, psi2_w = apply_world_rel_step(p1_w, psi1_w, dx2, dy2, torch.zeros(5), dpsi2)

    plan = {
        "mode": mode,
        "p0_w": p0_w,
        "psi0_w": psi0_w,
        "p1_w": p1_w,
        "psi1_w": psi1_w,
        "p2_w": p2_w,
        "psi2_w": psi2_w,
        "phi": torch.tensor([0.96, 0.96, 0.96, 0.96, 1.0], dtype=torch.float32),
        "t1_dur": torch.full((5,), 0.40, dtype=torch.float32),
        "t2_dur": torch.full((5,), 0.44, dtype=torch.float32),
        "stop_flag_1": torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        "stop_flag_2": torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32),
        "ds_hold_rem": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.01], dtype=torch.float32),
        "retarget_done": torch.zeros(5, dtype=torch.bool),
    }

    # Large live slip & non-floor live sole z (should NOT leak into plan z!)
    p_l_live = torch.tensor(
        [
            [0.33, 0.19, 0.03],
            [1.12, -0.44, -0.02],
            [-0.18, 1.15, 0.04],
            [2.14, 0.89, 0.01],
            [0.67, -1.03, 0.05],
        ],
        dtype=torch.float32,
    )
    psi_l_live = torch.tensor([-math.pi + 0.09, math.pi - 0.21, 0.98, math.pi - 0.11, -math.pi + 0.18], dtype=torch.float32)
    p_r_live = torch.tensor(
        [
            [0.05, -0.07, 0.02],
            [0.74, -0.18, 0.06],
            [-0.25, 0.72, -0.01],
            [1.91, 1.29, 0.03],
            [0.41, -0.82, -0.04],
        ],
        dtype=torch.float32,
    )
    psi_r_live = torch.tensor([math.pi - 0.25, math.pi - 0.06, 0.55, -math.pi + 0.22, -math.pi + 0.07], dtype=torch.float32)

    # Partial live kwargs must raise ValueError
    with pytest.raises(ValueError, match="either all be provided or all be None"):
        _advance_plan_one_tick(plan, 0.02, p_l_curr_w=p_l_live)

    # Compare against open-loop advancement with identical RNG seed
    torch.manual_seed(777)
    nxt_ol = _advance_plan_one_tick(plan, 0.02, step_scale=1.0, retarget_prob=0.0, stop_trans_prob=0.0)
    torch.manual_seed(777)
    nxt_cl = _advance_plan_one_tick(
        plan,
        0.02,
        step_scale=1.0,
        retarget_prob=0.0,
        stop_trans_prob=0.0,
        p_l_curr_w=p_l_live,
        psi_l_curr_w=psi_l_live,
        p_r_curr_w=p_r_live,
        psi_r_curr_w=psi_r_live,
    )

    # Open-loop keeps exact p0 <- p1, p1 <- p2 on cont_step
    torch.testing.assert_close(nxt_ol["p0_w"][:2], p1_w[:2], atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_ol["p1_w"][:2], p2_w[:2], atol=1e-6, rtol=0)

    # Closed-loop cont_step (rows 0, 1): aligns to live landed stance sole, preserves floor_z, preserves relative u_1 & u_2!
    assert nxt_cl["mode"][0].item() == MODE_RIGHT_SWING
    assert nxt_cl["mode"][1].item() == MODE_LEFT_SWING
    torch.testing.assert_close(nxt_cl["p0_w"][0, :2], p_l_live[0, :2], atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_cl["p0_w"][1, :2], p_r_live[1, :2], atol=1e-6, rtol=0)
    assert float(_wrap_diff_abs(nxt_cl["psi0_w"][0], psi_l_live[0])) < 1e-6
    assert float(_wrap_diff_abs(nxt_cl["psi0_w"][1], psi_r_live[1])) < 1e-6
    torch.testing.assert_close(nxt_cl["p0_w"][:2, 2], torch.full((2,), floor_z), atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_cl["p1_w"][:2, 2], torch.full((2,), floor_z), atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_cl["p2_w"][:2, 2], torch.full((2,), floor_z), atol=1e-6, rtol=0)

    old_u2_rel = _rel_se2(p1_w[:2], psi1_w[:2], p2_w[:2], psi2_w[:2])
    new_u1_rel = _rel_se2(nxt_cl["p0_w"][:2], nxt_cl["psi0_w"][:2], nxt_cl["p1_w"][:2], nxt_cl["psi1_w"][:2])
    torch.testing.assert_close(new_u1_rel, old_u2_rel, atol=1e-5, rtol=0)
    ol_u2_rel = _rel_se2(nxt_ol["p1_w"][:2], nxt_ol["psi1_w"][:2], nxt_ol["p2_w"][:2], nxt_ol["psi2_w"][:2])
    cl_u2_rel = _rel_se2(nxt_cl["p1_w"][:2], nxt_cl["psi1_w"][:2], nxt_cl["p2_w"][:2], nxt_cl["psi2_w"][:2])
    torch.testing.assert_close(cl_u2_rel, ol_u2_rel, atol=1e-5, rtol=0)

    # Closed-loop enter_ds (rows 2, 3, Audit §6 / P0 #6): dual foot anchoring — BOTH L = live L and R = live R,
    # preserving floor_z on both soles and canonical p2_ds so neither planted foot is dragged laterally.
    assert (nxt_cl["mode"][2:4] == MODE_DS_STOP).all()
    torch.testing.assert_close(nxt_cl["p0_w"][2:4, :2], p_l_live[2:4, :2], atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_cl["p1_w"][2:4, :2], p_r_live[2:4, :2], atol=1e-6, rtol=0)
    assert float(_wrap_diff_abs(nxt_cl["psi0_w"][2:4], psi_l_live[2:4]).max()) < 1e-6
    assert float(_wrap_diff_abs(nxt_cl["psi1_w"][2:4], psi_r_live[2:4]).max()) < 1e-6
    torch.testing.assert_close(nxt_cl["p0_w"][2:4, 2], torch.full((2,), floor_z), atol=1e-6, rtol=0)
    torch.testing.assert_close(nxt_cl["p1_w"][2:4, 2], torch.full((2,), floor_z), atol=1e-6, rtol=0)
    cl_ds_u2 = _rel_se2(nxt_cl["p1_w"][2:4], nxt_cl["psi1_w"][2:4], nxt_cl["p2_w"][2:4], nxt_cl["psi2_w"][2:4])
    torch.testing.assert_close(
        cl_ds_u2, torch.tensor([[0.0, NOMINAL_STANCE_WIDTH, 0.0, 0.0]]).expand(2, 4), atol=1e-5, rtol=0
    )

    # Closed-loop exit_ds (row 4): anchors stance to live R (if L_swing) or live L (if R_swing), preserves floor_z & rel u1/u2
    assert nxt_cl["mode"][4].item() == nxt_ol["mode"][4].item()
    ex_l_sw = nxt_cl["mode"][4].item() == MODE_LEFT_SWING
    exp_st_xy = p_r_live[4, :2] if ex_l_sw else p_l_live[4, :2]
    exp_st_psi = psi_r_live[4] if ex_l_sw else psi_l_live[4]
    torch.testing.assert_close(nxt_cl["p0_w"][4, :2], exp_st_xy, atol=1e-6, rtol=0)
    assert float(_wrap_diff_abs(nxt_cl["psi0_w"][4], exp_st_psi)) < 1e-6
    assert nxt_cl["p0_w"][4, 2].item() == pytest.approx(floor_z, abs=1e-6)
    torch.testing.assert_close(
        _rel_se2(nxt_cl["p0_w"][4:5], nxt_cl["psi0_w"][4:5], nxt_cl["p1_w"][4:5], nxt_cl["psi1_w"][4:5]),
        _rel_se2(nxt_ol["p0_w"][4:5], nxt_ol["psi0_w"][4:5], nxt_ol["p1_w"][4:5], nxt_ol["psi1_w"][4:5]),
        atol=1e-5,
        rtol=0,
    )

    # Non-transition ticks: live sole offset MUST NOT mutate p0/p1/p2 (including phi > 0.70 lock with retarget_prob=1.0)
    mid_plan = {k: v.clone() for k, v in plan.items()}
    mid_plan["phi"] = torch.tensor([0.40, 0.75, 0.82, 0.90, 1.0], dtype=torch.float32)
    mid_plan["ds_hold_rem"] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.50], dtype=torch.float32)
    nxt_mid = _advance_plan_one_tick(
        mid_plan,
        0.02,
        step_scale=1.0,
        retarget_prob=1.0,
        p_l_curr_w=p_l_live + 5.0,
        psi_l_curr_w=psi_l_live + 1.2,
        p_r_curr_w=p_r_live - 3.0,
        psi_r_curr_w=psi_r_live - 0.9,
    )
    for idx in (1, 2, 3, 4):  # phi > 0.70 swing rows and non-exiting DS row
        assert torch.equal(nxt_mid["p0_w"][idx], mid_plan["p0_w"][idx])
        assert torch.equal(nxt_mid["psi0_w"][idx], mid_plan["psi0_w"][idx])
        assert torch.equal(nxt_mid["p1_w"][idx], mid_plan["p1_w"][idx])
        assert torch.equal(nxt_mid["psi1_w"][idx], mid_plan["psi1_w"][idx])
        assert torch.equal(nxt_mid["p2_w"][idx], mid_plan["p2_w"][idx])
        assert torch.equal(nxt_mid["psi2_w"][idx], mid_plan["psi2_w"][idx])
    # With retarget_prob=0.0, phi=0.40 row is also strictly untouched
    nxt_mid_noret = _advance_plan_one_tick(
        mid_plan,
        0.02,
        step_scale=1.0,
        retarget_prob=0.0,
        p_l_curr_w=p_l_live + 5.0,
        psi_l_curr_w=psi_l_live + 1.2,
        p_r_curr_w=p_r_live - 3.0,
        psi_r_curr_w=psi_r_live - 0.9,
    )
    for k in ("p0_w", "psi0_w", "p1_w", "psi1_w", "p2_w", "psi2_w"):
        assert torch.equal(nxt_mid_noret[k], mid_plan[k])

    # Multi-step drift test (10 consecutive steps with systematic slip per touchdown):
    # open-loop accumulates drift > 0.35 m; closed-loop keeps stance error == 0 and u_1 strictly feasible.
    torch.manual_seed(2028)
    p0_init = torch.zeros(1, 3)
    psi0_init = torch.zeros(1)
    p1_init, psi1_init = apply_world_rel_step(p0_init, psi0_init, torch.tensor([0.20]), torch.tensor([0.24]), torch.zeros(1), torch.zeros(1))
    p2_init, psi2_init = apply_world_rel_step(p1_init, psi1_init, torch.tensor([0.20]), torch.tensor([-0.24]), torch.zeros(1), torch.zeros(1))
    base = {
        "mode": torch.tensor([MODE_LEFT_SWING]),
        "p0_w": p0_init,
        "psi0_w": psi0_init,
        "p1_w": p1_init,
        "psi1_w": psi1_init,
        "p2_w": p2_init,
        "psi2_w": psi2_init,
        "phi": torch.tensor([0.0]),
        "t1_dur": torch.tensor([0.30]),
        "t2_dur": torch.tensor([0.30]),
        "stop_flag_1": torch.tensor([0.0]),
        "stop_flag_2": torch.tensor([0.0]),
        "ds_hold_rem": torch.tensor([0.0]),
        "retarget_done": torch.tensor([False]),
    }
    pl_cl = {k: v.clone() for k, v in base.items()}
    pl_ol = {k: v.clone() for k, v in base.items()}
    slip_xy = torch.tensor([[0.04, -0.02, 0.0]])
    slip_yaw = torch.tensor([0.05])
    # Robot lands with a constant slip offset relative to the current command's p1_w on each step
    live_l = torch.tensor([[0.0, 0.24, 0.0]])
    live_psi_l = torch.zeros(1)
    live_r = torch.zeros(1, 3)
    live_psi_r = torch.zeros(1)
    ol_foot_l, ol_foot_r = live_l.clone(), live_r.clone()
    for _ in range(10):
        # Advance 15 ticks (T=0.30 s @ dt=0.02)
        for tick in range(15):
            if tick == 14:
                if pl_cl["mode"].item() == MODE_LEFT_SWING:
                    live_l = pl_cl["p1_w"] + slip_xy
                    live_psi_l = pl_cl["psi1_w"] + slip_yaw
                    ol_foot_l = ol_foot_l + (pl_ol["p1_w"] - pl_ol["p0_w"]) + slip_xy
                else:
                    live_r = pl_cl["p1_w"] + slip_xy
                    live_psi_r = pl_cl["psi1_w"] + slip_yaw
                    ol_foot_r = ol_foot_r + (pl_ol["p1_w"] - pl_ol["p0_w"]) + slip_xy
            pl_cl = _advance_plan_one_tick(
                pl_cl, 0.02, step_scale=1.0, stop_trans_prob=0.0,
                p_l_curr_w=live_l, psi_l_curr_w=live_psi_l, p_r_curr_w=live_r, psi_r_curr_w=live_psi_r,
            )
            pl_cl["t2_dur"].fill_(0.30)
            pl_ol = _advance_plan_one_tick(pl_ol, 0.02, step_scale=1.0, stop_trans_prob=0.0)
            pl_ol["t2_dur"].fill_(0.30)
        st_live = live_r if pl_cl["mode"].item() == MODE_LEFT_SWING else live_l
        assert float(torch.norm(pl_cl["p0_w"][0, :2] - st_live[0, :2])) < 1e-5
        rel = _rel_se2(pl_cl["p0_w"], pl_cl["psi0_w"], pl_cl["p1_w"], pl_cl["psi1_w"])[0]
        assert STEP_DX_BACK_MAX - 1e-5 <= rel[0].item() <= STEP_DX_FWD_MAX + 1e-5
        sign = 1.0 if pl_cl["mode"].item() == MODE_LEFT_SWING else -1.0
        assert MIN_LATERAL_CLEARANCE - 1e-5 <= sign * rel[1].item() <= MAX_LATERAL_REACH + 1e-5

    ol_st = ol_foot_r if pl_ol["mode"].item() == MODE_LEFT_SWING else ol_foot_l
    assert float(torch.norm(pl_ol["p0_w"][0, :2] - ol_st[0, :2])) > 0.35


def test_stop_flag_1_executes_closing_step_before_ds_stop_and_legacy_compat(cpu_fk_and_heads):
    from supermimic.envs.footstep_sampler import (
        _advance_plan_one_tick,
        apply_world_rel_step,
        compute_target_capture_point_xy,
    )

    fk, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(512)

    # Row 0: Left swing, Row 1: Right swing; both start with stop_flag_1=0, stop_flag_2=1
    mode0 = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING], dtype=torch.long)
    p0 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]], dtype=torch.float32)
    psi0 = torch.tensor([0.2, -0.4], dtype=torch.float32)
    p1, psi1 = apply_world_rel_step(
        p0, psi0, torch.tensor([0.32, 0.30]), torch.tensor([0.24, -0.24]), torch.zeros(2), torch.tensor([0.1, -0.1])
    )
    # Step 2 is the staggered closing stop
    p2_close, psi2_close = apply_world_rel_step(
        p1, psi1, torch.tensor([0.04, -0.03]), torch.tensor([-0.24, 0.24]), torch.zeros(2), torch.tensor([0.03, -0.02])
    )
    plan = {
        "mode": mode0.clone(),
        "p0_w": p0.clone(),
        "psi0_w": psi0.clone(),
        "p1_w": p1.clone(),
        "psi1_w": psi1.clone(),
        "p2_w": p2_close.clone(),
        "psi2_w": psi2_close.clone(),
        "phi": torch.zeros(2),
        "t1_dur": torch.full((2,), 0.30),  # 15 ticks at dt=0.02
        "t2_dur": torch.full((2,), 0.36),  # 18 ticks at dt=0.02
        "stop_flag_1": torch.zeros(2),
        "stop_flag_2": torch.ones(2),
        "ds_hold_rem": torch.zeros(2),
        "retarget_done": torch.zeros(2, dtype=torch.bool),
    }

    # Ticks 1..14: still executing Step 1
    for _ in range(14):
        plan = _advance_plan_one_tick(plan, 0.02, step_scale=1.0, stop_trans_prob=0.0)
        assert torch.equal(plan["mode"], mode0)
        assert torch.equal(plan["stop_flag_1"], torch.zeros(2))
        assert torch.equal(plan["stop_flag_2"], torch.ones(2))

    # Tick 15: Step 1 lands -> MUST execute closing Step 2 (NOT jump straight into DS-stop!)
    plan = _advance_plan_one_tick(plan, 0.02, step_scale=1.0, stop_trans_prob=0.0)
    exp_mode2 = torch.tensor([MODE_RIGHT_SWING, MODE_LEFT_SWING], dtype=torch.long)
    assert torch.equal(plan["mode"], exp_mode2), "off-by-one bug: skipped closing stop step into DS-stop!"
    assert torch.equal(plan["stop_flag_1"], torch.ones(2))
    assert torch.equal(plan["stop_flag_2"], torch.ones(2))
    torch.testing.assert_close(plan["p0_w"], p1, atol=1e-6, rtol=0)
    torch.testing.assert_close(plan["p1_w"], p2_close, atol=1e-6, rtol=0)
    assert float(_wrap_diff_abs(plan["psi1_w"], psi2_close).max()) < 1e-6
    # Canonical stop lookahead anchors p2 to planted stance foot p0 and t2_dur = STEP_T_MIN
    torch.testing.assert_close(plan["p2_w"], plan["p0_w"], atol=1e-6, rtol=0)
    torch.testing.assert_close(plan["psi2_w"], plan["psi0_w"], atol=1e-6, rtol=0)
    torch.testing.assert_close(plan["t2_dur"], torch.full((2,), STEP_T_MIN), atol=1e-6, rtol=0)

    # Audit §6 / P0 #8: closing step (stop_flag_1 == 1) targets exact dual-foot midpoint -> 0.0 cm jump into DS-stop!
    omega_0 = math.sqrt(9.81 / 0.757)
    mid = 0.5 * (plan["p0_w"][:, :2] + plan["p1_w"][:, :2])
    p_cap_close = compute_target_capture_point_xy(
        plan["mode"],
        plan["p0_w"],
        plan["p1_w"],
        plan["p2_w"],
        plan["stop_flag_2"],
        plan["t2_dur"],
        omega_0,
        stop_flag_1=plan["stop_flag_1"],
    )
    torch.testing.assert_close(p_cap_close, mid, atol=1e-6, rtol=0)
    # Zero discontinuity against DS-stop DCM target with the same planted feet
    p_cap_ds = compute_target_capture_point_xy(
        torch.full((2,), MODE_DS_STOP, dtype=torch.long),
        plan["p0_w"],
        plan["p1_w"],
        plan["p2_w"],
        plan["stop_flag_2"],
        plan["t2_dur"],
        omega_0,
        stop_flag_1=plan["stop_flag_1"],
    )
    torch.testing.assert_close(p_cap_close, p_cap_ds, atol=1e-6, rtol=0)
    # Legacy call omitting stop_flag_1 still computes pre-closing decay formula cleanly
    p_cap_legacy = compute_target_capture_point_xy(
        plan["mode"], plan["p0_w"], plan["p1_w"], plan["p2_w"], plan["stop_flag_2"], plan["t2_dur"], omega_0
    )
    decay = math.exp(-omega_0 * STEP_T_MIN)
    torch.testing.assert_close(p_cap_legacy, plan["p1_w"][:, :2] + decay * (mid - plan["p1_w"][:, :2]), atol=1e-6, rtol=0)
    g = encode_g_step_torch(
        plan["mode"], plan["p0_w"], plan["psi0_w"], plan["p1_w"], plan["psi1_w"],
        plan["phi"], (1.0 - plan["phi"]) * plan["t1_dur"],
        plan["p2_w"], plan["psi2_w"], plan["stop_flag_2"],
    )
    assert g.shape == (2, 17) and torch.equal(g[:, 16], torch.ones(2))

    # Ticks 16..32 (17 ticks): still executing Step 2 closing stop
    for _ in range(17):
        plan = _advance_plan_one_tick(plan, 0.02, step_scale=1.0, stop_trans_prob=0.0)
        assert torch.equal(plan["mode"], exp_mode2)
        assert torch.equal(plan["stop_flag_1"], torch.ones(2))

    # Tick 33 (18th tick of T2=0.36 s): Step 2 lands -> NOW enters DS-stop with canonical (L=p0, R=p1)
    plan = _advance_plan_one_tick(plan, 0.02, step_scale=1.0, stop_trans_prob=0.0)
    assert (plan["mode"] == MODE_DS_STOP).all()
    assert torch.equal(plan["stop_flag_1"], torch.ones(2))
    assert torch.equal(plan["stop_flag_2"], torch.ones(2))
    assert torch.equal(plan["phi"], torch.ones(2))
    # Row 0 was R_swing -> L is p1 (old stance), R is p2_close (landed swing)
    torch.testing.assert_close(plan["p0_w"][0], p1[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(plan["p1_w"][0], p2_close[0], atol=1e-6, rtol=0)
    # Row 1 was L_swing -> L is p2_close (landed swing), R is p1 (old stance)
    torch.testing.assert_close(plan["p0_w"][1], p2_close[1], atol=1e-6, rtol=0)
    torch.testing.assert_close(plan["p1_w"][1], p1[1], atol=1e-6, rtol=0)

    # Exiting DS-stop resets stop_flag_1 to 0.0
    plan["ds_hold_rem"].fill_(0.01)
    plan = _advance_plan_one_tick(plan, 0.02, step_scale=1.0)
    assert (plan["mode"] != MODE_DS_STOP).all()
    assert torch.equal(plan["stop_flag_1"], torch.zeros(2))

    # Mid-swing retargeting during closing stop keeps u_1 in closing-stop box, (p2, psi2) == (p0, psi0), stop_flag_2 == 1
    m = 64
    r_mode = torch.where(torch.arange(m) % 2 == 0, MODE_LEFT_SWING, MODE_RIGHT_SWING)
    r_sign = torch.where(r_mode == MODE_LEFT_SWING, 1.0, -1.0)
    r_p0 = torch.zeros(m, 3)
    r_psi0 = torch.zeros(m)
    r_p1 = torch.stack([torch.zeros(m), r_sign * NOMINAL_STANCE_WIDTH, torch.zeros(m)], dim=-1)
    r_psi1 = torch.zeros(m)
    p1_r, psi1_r, p2_r, psi2_r = maybe_retarget_mid_swing(
        r_mode,
        torch.full((m,), 0.40),
        torch.full((m,), 0.40),
        r_p0,
        r_psi0,
        r_p1,
        r_psi1,
        r_p0.clone(),
        r_psi0.clone(),
        torch.ones(m),
        p_swing_curr_w=r_p1.clone(),
        retarget_mask=torch.ones(m, dtype=torch.bool),
        step_scale=0.8,
        stop_flag_1=torch.ones(m),
    )
    assert float(p1_r[:, 0].abs().max()) <= 0.08 * 0.8 + 1e-6
    assert float((r_sign * p1_r[:, 1]).min()) >= 0.22 - 1e-6
    assert float((r_sign * p1_r[:, 1]).max()) <= 0.26 + 1e-6
    assert float(psi1_r.abs().max()) <= 0.08 + 1e-6
    torch.testing.assert_close(p2_r, r_p0, atol=1e-6, rtol=0)
    torch.testing.assert_close(psi2_r, r_psi0, atol=1e-6, rtol=0)

    # Backward compatibility: legacy dict omitting stop_flag_1 works in _advance_plan_one_tick & rollout_footstep_horizon
    legacy = {
        "mode": torch.tensor([MODE_LEFT_SWING, MODE_DS_STOP], dtype=torch.long),
        "p0_w": p0.clone(),
        "psi0_w": psi0.clone(),
        "p1_w": p1.clone(),
        "psi1_w": psi1.clone(),
        "p2_w": p2_close.clone(),
        "psi2_w": psi2_close.clone(),
        "phi": torch.tensor([0.98, 1.0]),
        "t1_dur": torch.full((2,), 0.30),
        "t2_dur": torch.full((2,), 0.30),
        "stop_flag_2": torch.ones(2),
        "ds_hold_rem": torch.tensor([0.0, 0.50]),
        "retarget_done": torch.zeros(2, dtype=torch.bool),
    }
    assert "stop_flag_1" not in legacy
    leg_nxt = _advance_plan_one_tick(legacy, 0.02, step_scale=1.0, stop_trans_prob=0.0)
    assert "stop_flag_1" in leg_nxt
    assert leg_nxt["mode"][0].item() == MODE_RIGHT_SWING and leg_nxt["stop_flag_1"][0].item() == 1.0
    assert leg_nxt["mode"][1].item() == MODE_DS_STOP

    s0 = _sample_states(q0, batch=2, seed=13)
    ht = rollout_footstep_horizon(s0, legacy, horizon=20, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.0)
    assert ht.mode[0, 0].item() == MODE_LEFT_SWING
    assert ht.mode[1, 0].item() == MODE_RIGHT_SWING  # executed closing step first!
    assert ht.mode[16, 0].item() == MODE_DS_STOP  # entered DS-stop once closing step landed!

    # ReplayBuffer round-trip preserves stop_flag_1 float32 (n,) in StartBatch.synth_state
    buf = ReplayBuffer(2, 20, 71, 29, 41, device="cpu", footstep_walk=True)
    plan_rb = init_plan_state_from_robot_state(s0, fk, step_scale=1.0, ds_prob=0.0)
    plan_rb["stop_flag_1"] = torch.tensor([0.0, 1.0], dtype=torch.float32)
    for t in range(18):
        buf.add(
            torch.arange(2),
            s=s0,
            a=torch.zeros(2, 29),
            a_exec=torch.zeros(2, 29),
            xi=torch.zeros(2, 41),
            r=torch.zeros(2),
            done=torch.zeros(2),
            frame=torch.full((2,), t, dtype=torch.long),
            clip=torch.zeros(2, dtype=torch.long),
            terminal=torch.zeros(2, dtype=torch.bool),
            ep_start=torch.full((2,), t == 0, dtype=torch.bool),
            ref_root_pos=torch.tensor([[0.0, 0.0, 0.757]]).expand(2, 3),
            ref_root_quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4),
            extra_state=plan_rb,
        )
    start = buf.sample_starts(4, 15)
    assert start.synth_state is not None and "stop_flag_1" in start.synth_state
    assert start.synth_state["stop_flag_1"].shape == (4,)
    assert start.synth_state["stop_flag_1"].dtype == torch.float32
    assert set(start.synth_state["stop_flag_1"].tolist()) <= {0.0, 1.0}


def test_touchdown_metrics_latching_reset_and_loop_logging(cpu_fk_and_heads):
    from supermimic.envs.footstep_sampler import FootstepWalkCommand, FootstepWalkCommandCfg
    from supermimic.training.loop import _log_footstep_metrics

    _, q0, _, _, _ = cpu_fk_and_heads
    n = 4
    dt = 0.02
    env, robot, _, _ = _make_fake_footstep_env(n, q0, step_dt=dt)
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(ds_spawn_prob=0.0), env)  # type: ignore[arg-type]
    cmd.reset(torch.arange(n, dtype=torch.long))

    expected_keys = {"error_foot_xy", "error_foot_yaw", "error_td_xy", "error_td_yaw", "error_td_valid", "step_scale"}
    assert expected_keys <= set(cmd.metrics.keys())
    for k in expected_keys:
        assert cmd.metrics[k].shape == (n,) and cmd.metrics[k].dtype == torch.float32
        assert torch.isfinite(cmd.metrics[k]).all()
    for k in ("error_td_xy", "error_td_yaw", "error_td_valid"):
        assert torch.all(cmd.metrics[k] == 0.0)

    def _set_sole_pose(env_i: int, foot: str, p_sole_xyz: tuple[float, float, float], yaw: float) -> None:
        q = torch.tensor([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=torch.float32)
        off = torch.tensor(SOLE_CENTER_OFFSET, dtype=torch.float32)
        c, s = math.cos(yaw), math.sin(yaw)
        rot_off = torch.tensor([c * off[0] - s * off[1], s * off[0] + c * off[1], off[2]], dtype=torch.float32)
        b_idx = cmd.left_ankle_idx if foot == "L" else cmd.right_ankle_idx
        robot.data.body_link_pos_w[env_i, b_idx] = torch.tensor(p_sole_xyz, dtype=torch.float32) - rot_off
        robot.data.body_link_quat_w[env_i, b_idx] = q

    # Env 0: fast T=0.30 s L_swing (lands on tick 15), psi1 near -pi to verify wrapped yaw error
    # Env 1: fast T=0.30 s R_swing, reset_buf[1]=True on tick 15 -> must NOT latch or advance
    # Env 2: DS_stop -> never latches
    # Env 3: slower T=0.50 s L_swing -> lands later via partial env_ids
    cmd.plan["mode"] = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_LEFT_SWING], dtype=torch.long)
    cmd.plan["p0_w"] = torch.zeros(n, 3)
    cmd.plan["psi0_w"] = torch.zeros(n)
    cmd.plan["p1_w"] = torch.tensor(
        [[0.25, 0.24, 0.0], [0.20, -0.24, 0.0], [0.0, -0.24, 0.0], [0.30, 0.24, 0.0]],
        dtype=torch.float32,
    )
    cmd.plan["psi1_w"] = torch.tensor([-math.pi + 0.07, 0.10, 0.0, 0.25], dtype=torch.float32)
    cmd.plan["p2_w"] = torch.tensor(
        [[0.45, 0.0, 0.0], [0.40, 0.0, 0.0], [0.0, 0.0, 0.0], [0.55, 0.0, 0.0]],
        dtype=torch.float32,
    )
    cmd.plan["psi2_w"] = torch.zeros(n)
    cmd.plan["phi"] = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    cmd.plan["t1_dur"] = torch.tensor([0.30, 0.30, 0.42, 0.50], dtype=torch.float32)
    cmd.plan["t2_dur"] = torch.full((n,), 0.42, dtype=torch.float32)
    cmd.plan["stop_flag_1"] = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    cmd.plan["stop_flag_2"] = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    cmd.plan["ds_hold_rem"] = torch.tensor([0.0, 0.0, 5.0, 0.0], dtype=torch.float32)
    cmd.plan["retarget_done"] = torch.zeros(n, dtype=torch.bool)

    for i in range(n):
        _set_sole_pose(i, "L", (0.0, 0.24, 0.0), 0.0)
        _set_sole_pose(i, "R", (0.0, 0.0, 0.0), 0.0)

    # Ticks 1..14: no touchdown yet
    for _ in range(14):
        cmd.compute(dt)
        assert torch.all(cmd.metrics["error_td_valid"] == 0.0)

    # Tick 15: place live swing soles at exact known errors; mark env 1 resetting
    _set_sole_pose(0, "L", (0.25 + 0.06, 0.24 - 0.08, 0.0), math.pi - 0.05)  # xy=0.10, yaw=0.12 across +-pi
    _set_sole_pose(1, "R", (0.20 + 0.03, -0.24 + 0.04, 0.0), 0.30)  # xy=0.05, yaw=0.20 (masked by reset_buf)
    phi_env1_before = cmd.plan["phi"][1].item()
    env.reset_buf[1] = True
    cmd.compute(dt)
    env.reset_buf[1] = False

    # Env 0 transitioned & re-anchored to live L sole, yet latched pre-transition TD error!
    assert cmd.plan["mode"][0].item() == MODE_RIGHT_SWING
    torch.testing.assert_close(cmd.plan["p0_w"][0, :2], torch.tensor([0.31, 0.16]), atol=1e-5, rtol=0)
    assert cmd.metrics["error_td_valid"][0].item() == 1.0
    assert cmd.metrics["error_td_xy"][0].item() == pytest.approx(0.10, abs=1e-5)
    assert cmd.metrics["error_td_yaw"][0].item() == pytest.approx(0.12, abs=1e-5)
    # Env 1 blocked by active = ~reset_buf
    assert cmd.metrics["error_td_valid"][1].item() == 0.0
    assert cmd.metrics["error_td_xy"][1].item() == 0.0
    assert cmd.plan["phi"][1].item() == pytest.approx(phi_env1_before, abs=1e-7)
    # Envs 2 (DS) and 3 (mid-swing) untouched
    assert cmd.metrics["error_td_valid"][2].item() == 0.0
    assert cmd.metrics["error_td_valid"][3].item() == 0.0

    # Tick 16 (non-touchdown for env 0 with moved feet): env 0 keeps latched values
    _set_sole_pose(0, "L", (2.0, -3.0, 0.0), 1.0)
    _set_sole_pose(0, "R", (2.0, -3.2, 0.0), 1.0)
    cmd.compute(dt)
    assert cmd.metrics["error_td_valid"][0].item() == 1.0
    assert cmd.metrics["error_td_xy"][0].item() == pytest.approx(0.10, abs=1e-5)
    assert cmd.metrics["error_td_yaw"][0].item() == pytest.approx(0.12, abs=1e-5)
    # Env 1 now active (reset_buf cleared) and lands on tick 16!
    assert cmd.metrics["error_td_valid"][1].item() == 1.0
    assert cmd.metrics["error_td_xy"][1].item() == pytest.approx(0.05, abs=1e-5)
    assert cmd.metrics["error_td_yaw"][1].item() == pytest.approx(0.20, abs=1e-5)

    # Partial env_ids update for env 3 at touchdown
    cmd.plan["phi"][3] = 0.99
    _set_sole_pose(3, "L", (0.30, 0.24 + 0.07, 0.0), 0.25 - 0.09)
    cmd._update_command(torch.tensor([3], dtype=torch.long))
    assert cmd.metrics["error_td_valid"][3].item() == 1.0
    assert cmd.metrics["error_td_xy"][3].item() == pytest.approx(0.07, abs=1e-5)
    assert cmd.metrics["error_td_yaw"][3].item() == pytest.approx(0.09, abs=1e-5)
    assert cmd.metrics["error_td_xy"][0].item() == pytest.approx(0.10, abs=1e-5)

    # Partial reset clears only specified env_ids & CommandTerm.reset returns finite extras
    cmd._resample_command(torch.tensor([0], dtype=torch.long))
    assert cmd.metrics["error_td_valid"][0].item() == 0.0
    assert cmd.metrics["error_td_xy"][0].item() == 0.0
    assert cmd.metrics["error_td_yaw"][0].item() == 0.0
    assert cmd.metrics["error_td_valid"][3].item() == 1.0
    extras = cmd.reset(torch.tensor([3], dtype=torch.long))
    assert all(math.isfinite(v) for v in extras.values()), extras
    assert cmd.metrics["error_td_valid"][3].item() == 0.0
    assert cmd.metrics["error_td_xy"][3].item() == 0.0
    assert cmd.metrics["error_td_valid"][1].item() == 1.0

    # TensorBoard logging helper (_log_footstep_metrics)
    class _StubWriter:
        def __init__(self):
            self.scalars: dict[str, tuple[float, int]] = {}

        def add_scalar(self, tag: str, value: float, step: int) -> None:
            self.scalars[tag] = (float(value), int(step))

    # Case A: no valid touchdown yet -> all-phase mean/median/p90 logged, touchdown keys omitted
    w_empty = _StubWriter()
    xy_all = torch.tensor([0.0, 0.1, 0.2, 0.3, 1.0], dtype=torch.float32)
    yaw_all = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.50], dtype=torch.float16)
    _log_footstep_metrics(
        w_empty,  # type: ignore[arg-type]
        {
            "error_foot_xy": xy_all,
            "error_foot_yaw": yaw_all,
            "error_td_xy": torch.tensor([float("nan"), 9.0, 9.0, 9.0, 9.0]),
            "error_td_yaw": torch.tensor([float("inf"), 9.0, 9.0, 9.0, 9.0]),
            "error_td_valid": torch.zeros(5),
        },
        step=42,
    )
    assert set(w_empty.scalars.keys()) == {
        "footstep/error_foot_xy",
        "footstep/error_foot_xy_median",
        "footstep/error_foot_xy_p90",
        "footstep/error_foot_yaw",
        "footstep/error_foot_yaw_median",
        "footstep/error_foot_yaw_p90",
    }
    assert w_empty.scalars["footstep/error_foot_xy"] == (pytest.approx(float(xy_all.mean()), abs=1e-6), 42)
    assert w_empty.scalars["footstep/error_foot_xy_median"][0] == pytest.approx(0.2, abs=1e-6)
    assert w_empty.scalars["footstep/error_foot_xy_p90"][0] == pytest.approx(
        float(torch.quantile(xy_all, 0.9)), abs=1e-6
    )
    assert w_empty.scalars["footstep/error_foot_yaw_p90"][0] == pytest.approx(
        float(torch.quantile(yaw_all.float(), 0.9)), abs=1e-5
    )

    # Case B: mixed valid mask with NaN/Inf in invalid slots, NaN in one valid slot, NaN in error_td_valid
    w_mix = _StubWriter()
    td_xy = torch.tensor([0.10, 999.0, 0.20, float("nan"), 0.50, float("inf")], dtype=torch.float32)
    td_yaw = torch.tensor([0.02, -5.0, 0.04, 0.06, 0.14, float("nan")], dtype=torch.float16)
    td_valid = torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, float("nan")], dtype=torch.float32)
    _log_footstep_metrics(
        w_mix,  # type: ignore[arg-type]
        {"error_td_xy": td_xy, "error_td_yaw": td_yaw, "error_td_valid": td_valid},
        step=99,
    )
    exp_xy = torch.tensor([0.10, 0.20, 0.50], dtype=torch.float32)
    exp_yaw = torch.tensor([0.02, 0.04, 0.06, 0.14], dtype=torch.float16).float()
    assert all(math.isfinite(v) for v, _ in w_mix.scalars.values())
    assert w_mix.scalars["footstep/error_td_xy"] == (pytest.approx(float(exp_xy.mean()), abs=1e-6), 99)
    assert w_mix.scalars["footstep/error_td_xy_median"][0] == pytest.approx(0.20, abs=1e-6)
    assert w_mix.scalars["footstep/error_td_xy_p90"][0] == pytest.approx(float(torch.quantile(exp_xy, 0.9)), abs=1e-6)
    assert w_mix.scalars["footstep/error_td_yaw"][0] == pytest.approx(float(exp_yaw.mean()), abs=1e-5)
    assert w_mix.scalars["footstep/error_td_yaw_median"][0] == pytest.approx(
        float(torch.quantile(exp_yaw, 0.5)), abs=1e-5
    )
    assert w_mix.scalars["footstep/error_td_yaw_p90"][0] == pytest.approx(
        float(torch.quantile(exp_yaw, 0.9)), abs=1e-5
    )

    # Case C: empty tensors & missing error_td_valid fallback
    w_fb = _StubWriter()
    _log_footstep_metrics(
        w_fb,  # type: ignore[arg-type]
        {
            "error_foot_xy": torch.empty(0),
            "error_td_xy": torch.tensor([float("nan"), 0.30]),
            "error_td_yaw": torch.tensor([float("nan"), float("inf")]),
        },
        step=7,
    )
    assert set(w_fb.scalars.keys()) == {
        "footstep/error_td_xy",
        "footstep/error_td_xy_median",
        "footstep/error_td_xy_p90",
    }
    assert w_fb.scalars["footstep/error_td_xy"][0] == pytest.approx(0.30, abs=1e-6)


def test_compute_dt_zero_and_per_env_tensor_dt_handling(cpu_fk_and_heads, monkeypatch):
    from supermimic.envs.footstep_sampler import (
        FootstepWalkCommand,
        FootstepWalkCommandCfg,
        _advance_plan_one_tick,
    )

    _, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(909)
    n = 6
    step_dt = 0.02
    env, robot, _, _ = _make_fake_footstep_env(n, q0, step_dt=step_dt)
    cmd = FootstepWalkCommand(
        FootstepWalkCommandCfg(ds_spawn_prob=0.0, initial_retarget_prob=0.5),
        env,  # type: ignore[arg-type]
    )

    def _set_sole_xy(env_i: int, foot: str, x: float, y: float) -> None:
        b_idx = cmd.left_ankle_idx if foot == "L" else cmd.right_ankle_idx
        off = torch.tensor(SOLE_CENTER_OFFSET, dtype=torch.float32)
        robot.data.body_link_pos_w[env_i, b_idx] = torch.tensor([x, y, 0.0], dtype=torch.float32) - off
        robot.data.body_link_quat_w[env_i, b_idx] = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    # 1. Pre-reset compute(dt=0.0, env_ids=subset): super().compute resamples subset (time_left == 0),
    #    and _update_command(subset) must NOT advance phi from 0.0 (swing) or 1.0 (DS).
    subset_init = torch.tensor([1, 4], dtype=torch.long)
    cmd.compute(0.0, env_ids=subset_init)
    assert torch.all(cmd.plan["phi"][subset_init] == 0.0)
    assert torch.all(cmd.command_counter[subset_init] == 1)
    assert torch.all(cmd.command_counter[torch.tensor([0, 2, 3, 5])] == 0)
    assert cmd._compute_dt is None

    # Full reset + adversarial state: landing-ready phi=1.0, mid-swing phi=0.40 w/ aggressive retarget, expiring DS
    all_ids = torch.arange(n, dtype=torch.long)
    cmd.reset(all_ids)
    cmd.retarget_prob = 5.0  # forces trig=True whenever in_win is evaluated
    cmd.plan["mode"] = torch.tensor(
        [MODE_LEFT_SWING, MODE_LEFT_SWING, MODE_DS_STOP, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_DS_STOP],
        dtype=torch.long,
    )
    cmd.plan["p0_w"] = torch.zeros(n, 3)
    cmd.plan["psi0_w"] = torch.zeros(n)
    cmd.plan["p1_w"] = torch.tensor(
        [
            [0.25, 0.24, 0.0],
            [0.22, 0.24, 0.0],
            [0.0, -0.24, 0.0],
            [0.20, -0.24, 0.0],
            [0.26, 0.24, 0.0],
            [0.0, -0.24, 0.0],
        ],
        dtype=torch.float32,
    )
    cmd.plan["psi1_w"] = torch.zeros(n)
    cmd.plan["p2_w"] = torch.tensor(
        [
            [0.45, 0.0, 0.0],
            [0.42, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.40, 0.0, 0.0],
            [0.46, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cmd.plan["psi2_w"] = torch.zeros(n)
    cmd.plan["phi"] = torch.tensor([1.0, 0.40, 1.0, 0.99, 0.30, 1.0], dtype=torch.float32)
    cmd.plan["t1_dur"] = torch.full((n,), 0.40, dtype=torch.float32)
    cmd.plan["t2_dur"] = torch.full((n,), 0.40, dtype=torch.float32)
    cmd.plan["stop_flag_1"] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    cmd.plan["stop_flag_2"] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=torch.float32)
    cmd.plan["ds_hold_rem"] = torch.tensor([0.0, 0.0, -0.05, 0.0, 0.0, 0.50], dtype=torch.float32)
    cmd.plan["retarget_done"] = torch.zeros(n, dtype=torch.bool)
    for i in range(n):
        _set_sole_xy(i, "L", 0.25 + 0.03 * i, 0.24)
        _set_sole_xy(i, "R", 0.20, -0.24 + 0.02 * i)
    cmd.metrics["error_foot_xy"].fill_(-1.0)
    cmd.metrics["error_foot_yaw"].fill_(-1.0)

    snap_plan = {k: v.clone() for k, v in cmd.plan.items()}
    snap_td = {k: cmd.metrics[k].clone() for k in ("error_td_xy", "error_td_yaw", "error_td_valid")}

    # 2. Full, partial, env_ids=None, negative, NaN scalar dt and 0-D / (1,) zero tensor dt:
    #    plan & error_td_* stay bit-exact while _update_metrics() refreshes error_foot_xy/yaw!
    for dt_zero, eids in (
        (0.0, all_ids),
        (0.0, torch.tensor([0, 2, 3], dtype=torch.long)),
        (0.0, None),
        (-0.02, None),
        (float("nan"), None),
        (torch.tensor(0.0), None),
        (torch.tensor([0.0]), None),
    ):
        cmd.time_left.fill_(1.0e6)
        cmd.metrics["error_foot_xy"].fill_(-1.0)
        cmd.compute(dt_zero, env_ids=eids)
        assert cmd._compute_dt is None
        # _update_metrics() ran and computed accurate post-forward error_foot_xy
        assert cmd.metrics["error_foot_xy"][0].item() == pytest.approx(0.0, abs=1e-6)
        assert cmd.metrics["error_foot_xy"][1].item() == pytest.approx(0.06, abs=1e-6)
        assert cmd.metrics["error_foot_xy"][3].item() == pytest.approx(0.06, abs=1e-6)
        for k, expected in snap_plan.items():
            assert torch.equal(cmd.plan[k], expected), f"plan[{k}] mutated for dt={dt_zero}, env_ids={eids}"
        for k, expected in snap_td.items():
            assert torch.equal(cmd.metrics[k], expected), f"metrics[{k}] mutated for dt={dt_zero}, env_ids={eids}"

    # 3. Mixed 1-D command_dt tensor (auto-reset path) combined with reset_buf & zero Tensor.item() syncs:
    #    env 0: dt=0.0 (phi=1.0 -> MUST stay unchanged, no TD latch)
    #    env 1: dt=0.02, reset_buf=True (phi=0.40 -> MUST stay unchanged via ~reset_buf)
    #    env 2: dt=0.0 (DS ds_hold_rem=-0.05 -> MUST stay in DS, unchanged)
    #    env 3: dt=0.02, reset_buf=False (phi=0.99 -> MUST land & latch error_td_xy=0.06)
    #    env 4: dt=0.04, reset_buf=False (phi=0.30 -> MUST advance by 0.04/0.40 = 0.10)
    #    env 5: dt=-0.01 (or NaN) (DS ds_hold_rem=0.50 -> MUST stay unchanged)
    cmd.retarget_prob = 0.0
    env.reset_buf[:] = False
    env.reset_buf[1] = True
    cmd_dt = torch.tensor([0.0, step_dt, 0.0, step_dt, 0.04, float("nan")], dtype=torch.float32)

    orig_item = torch.Tensor.item

    def _forbid_item(self_t):
        raise AssertionError("unexpected GPU->CPU .item() sync during _update_command")

    cmd.time_left.fill_(1.0e6)
    cmd._compute_dt = cmd_dt
    try:
        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        cmd._update_command(None)
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
        cmd._compute_dt = None
    env.reset_buf[:] = False

    for frozen_i in (0, 1, 2, 5):
        for k in snap_plan:
            assert torch.equal(cmd.plan[k][frozen_i], snap_plan[k][frozen_i]), f"env {frozen_i} plan[{k}] mutated"
        assert cmd.metrics["error_td_valid"][frozen_i].item() == 0.0
    # Active env 3 landed & latched pre-transition error_td_xy == 0.06
    assert cmd.plan["mode"][3].item() == MODE_LEFT_SWING
    assert cmd.metrics["error_td_valid"][3].item() == 1.0
    assert cmd.metrics["error_td_xy"][3].item() == pytest.approx(0.06, abs=1e-5)
    # Active env 4 advanced with heterogeneous dt=0.04 (0.30 + 0.04/0.40 = 0.40)
    assert cmd.plan["phi"][4].item() == pytest.approx(0.40, abs=1e-6)
    assert cmd.metrics["error_td_valid"][4].item() == 0.0

    # Also verify full compute(dt=mixed_tensor) end-to-end
    phi4_before = cmd.plan["phi"][4].item()
    hold5_before = cmd.plan["ds_hold_rem"][5].item()
    cmd.compute(torch.tensor([0.0, 0.0, 0.0, 0.0, step_dt, -0.05], dtype=torch.float32))
    assert cmd._compute_dt is None
    assert cmd.plan["phi"][4].item() == pytest.approx(phi4_before + step_dt / 0.40, abs=1e-6)
    assert cmd.plan["ds_hold_rem"][5].item() == hold5_before

    # 4. Normal scalar compute(dt=step_dt) and direct _update_command() / _update_command(subset) fallback
    phi4_before = cmd.plan["phi"][4].item()
    hold5_before = cmd.plan["ds_hold_rem"][5].item()
    cmd.compute(step_dt)
    assert cmd.plan["phi"][4].item() == pytest.approx(phi4_before + step_dt / 0.40, abs=1e-6)
    assert cmd.plan["ds_hold_rem"][5].item() == pytest.approx(hold5_before - step_dt, abs=1e-6)

    phi4_before = cmd.plan["phi"][4].item()
    cmd._update_command()  # direct fallback uses self._env.step_dt
    assert cmd.plan["phi"][4].item() == pytest.approx(phi4_before + step_dt / 0.40, abs=1e-6)

    phi1_before = cmd.plan["phi"][1].item()
    phi4_before = cmd.plan["phi"][4].item()
    cmd._update_command(torch.tensor([1], dtype=torch.long))
    assert cmd.plan["phi"][1].item() == pytest.approx(phi1_before + step_dt / 0.40, abs=1e-6)
    assert cmd.plan["phi"][4].item() == phi4_before

    # 5. Exception safety: try/finally restores _compute_dt to None on AssertionError & shape mismatch,
    #    and _normalize_dt_tensor rejects invalid tensor shapes with ValueError
    with pytest.raises(AssertionError):
        cmd.compute(torch.zeros(n), env_ids=torch.tensor([0], dtype=torch.long))
    assert cmd._compute_dt is None
    with pytest.raises((RuntimeError, ValueError)):
        cmd.compute(torch.zeros(2))
    assert cmd._compute_dt is None
    with pytest.raises((RuntimeError, ValueError)):
        cmd.compute(torch.zeros(n, 1))
    assert cmd._compute_dt is None

    # 6. Direct _advance_plan_one_tick with dt=0.0 (legacy dict without stop_flag_1), mixed tensor dt & bad shapes
    legacy = {k: v[:2].clone() for k, v in snap_plan.items() if k != "stop_flag_1"}
    with pytest.raises(ValueError, match="tensor dt must be"):
        _advance_plan_one_tick(legacy, torch.zeros(3))
    with pytest.raises(ValueError, match="tensor dt must be"):
        _advance_plan_one_tick(legacy, torch.zeros(2, 1))
    out_zero = _advance_plan_one_tick(legacy, 0.0, retarget_prob=5.0)
    assert "stop_flag_1" in out_zero and torch.all(out_zero["stop_flag_1"] == 0.0)
    for k, v in legacy.items():
        assert torch.equal(out_zero[k], v)
    out_mix = _advance_plan_one_tick(legacy, torch.tensor([0.0, step_dt]), retarget_prob=5.0)
    for k, v in legacy.items():
        assert torch.equal(out_mix[k][0], v[0])
    assert out_mix["phi"][1].item() == pytest.approx(legacy["phi"][1].item() + step_dt / 0.40, abs=1e-6)
    # Row 1 (phi=0.40, inside retarget window) with dt=0.0 must stay untouched even with retarget_prob=5.0
    out_mix_ret = _advance_plan_one_tick(legacy, torch.tensor([step_dt, 0.0]), retarget_prob=5.0)
    for k, v in legacy.items():
        assert torch.equal(out_mix_ret[k][1], v[1])


# --------------------------------------------------------------------------- 9. ROI #2–#5 training-efficiency optimizations


def test_roi2_rollout_compile_auto_cpu_zero_recompile_fresh_rng_and_fallback(cpu_fk_and_heads, monkeypatch):
    import supermimic.envs.footstep_sampler as fs_mod

    fk, q0, _, _, _ = cpu_fk_and_heads
    s0 = _sample_states(q0, batch=8, seed=303)
    plan0 = init_plan_state_from_robot_state(s0, fk, step_scale=0.8, ds_prob=0.25)

    # 1. compile_mode="auto" on CPU stays eager (does not populate _COMPILED_OPEN_LOOP_STEP_CACHE)
    cache_before = dict(fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE)
    try:
        fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE.clear()
        ht_auto = rollout_footstep_horizon(s0, plan0, horizon=4, dt=0.02, fk=fk, step_scale=0.8, retarget_prob=0.2)
        assert fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE == {}
        assert ht_auto.mode.shape == (5, 8)

        # dt <= 0.0 / NaN short-circuits by repeating st0
        for bad_dt in (0.0, -0.02, float("nan")):
            ht_z = rollout_footstep_horizon(s0, plan0, horizon=3, dt=bad_dt, fk=fk, step_scale=0.8, retarget_prob=0.5)
            for t in range(1, 4):
                assert torch.equal(ht_z.mode[t], ht_z.mode[0])
                assert torch.equal(ht_z.phi[t], ht_z.phi[0])
                assert torch.equal(ht_z.p1_w[t], ht_z.p1_w[0])

        # 2. Verify fullgraph=True, dynamic=False compiles ONCE per use_retarget bool across changing curriculum floats
        backend_compiles: list[int] = [0]
        from torch._functorch.aot_autograd import aot_module_simplified

        def _counting_aot_eager(gm, example_inputs):
            backend_compiles[0] += 1
            return aot_module_simplified(gm, example_inputs, fw_compiler=lambda g, _: g)

        orig_compile = torch.compile

        def _patched_compile(fn, *args, **kwargs):
            return orig_compile(fn, backend=_counting_aot_eager, fullgraph=True, dynamic=False)

        monkeypatch.setattr(torch, "compile", _patched_compile)

        # Multiple varying (step_scale, dt) with retarget_prob=0.0 -> strictly 1 compile!
        for sc, dtv in ((0.35, 0.015), (0.62, 0.02), (0.91, 0.025), (1.0, 0.02)):
            _ = rollout_footstep_horizon(
                s0, plan0, horizon=3, dt=dtv, fk=fk, step_scale=sc, retarget_prob=0.0, compile_mode="default"
            )
        assert backend_compiles[0] == 1, f"recompile storm on retarget=False: {backend_compiles[0]} compiles"

        # Multiple varying (step_scale, dt, retarget_prob > 0) -> strictly +1 compile (total 2)!
        for sc, dtv, rp in ((0.45, 0.02, 0.08), (0.75, 0.018, 0.19), (1.0, 0.022, 0.35)):
            _ = rollout_footstep_horizon(
                s0, plan0, horizon=3, dt=dtv, fk=fk, step_scale=sc, retarget_prob=rp, compile_mode="default"
            )
        assert backend_compiles[0] == 2, f"recompile storm on retarget=True: {backend_compiles[0]} compiles"
        assert set(fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE.keys()) == {
            (False, "cpu", "default"),
            (True, "cpu", "default"),
        }

        # Exact parity vs eager when seeded identically (both retarget=0 and retarget=0.25)
        for rp in (0.0, 0.25):
            torch.manual_seed(4242)
            ht_eager = rollout_footstep_horizon(
                s0, plan0, horizon=8, dt=0.02, fk=fk, step_scale=0.85, retarget_prob=rp, compile_mode=None
            )
            torch.manual_seed(4242)
            ht_comp = rollout_footstep_horizon(
                s0, plan0, horizon=8, dt=0.02, fk=fk, step_scale=0.85, retarget_prob=rp, compile_mode="default"
            )
            assert torch.equal(ht_comp.mode, ht_eager.mode)
            torch.testing.assert_close(ht_comp.p0_w, ht_eager.p0_w, atol=1e-6, rtol=0)
            torch.testing.assert_close(ht_comp.p1_w, ht_eager.p1_w, atol=1e-6, rtol=0)
            torch.testing.assert_close(ht_comp.p2_w, ht_eager.p2_w, atol=1e-6, rtol=0)
            torch.testing.assert_close(ht_comp.phi, ht_eager.phi, atol=1e-6, rtol=0)
            torch.testing.assert_close(ht_comp.t_rem, ht_eager.t_rem, atol=1e-6, rtol=0)
            torch.testing.assert_close(ht_comp.stop_flag_2, ht_eager.stop_flag_2, atol=1e-6, rtol=0)

        # Fresh RNG draws on consecutive compiled calls (force landing on step 1 so fresh p2_w is sampled)
        plan_land = {k: v.clone() for k, v in plan0.items()}
        plan_land["mode"].fill_(MODE_LEFT_SWING)
        plan_land["phi"].fill_(0.99)
        plan_land["stop_flag_1"].fill_(0.0)
        plan_land["stop_flag_2"].fill_(0.0)
        ht_a = rollout_footstep_horizon(
            s0, plan_land, horizon=2, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.0, compile_mode="default"
        )
        ht_b = rollout_footstep_horizon(
            s0, plan_land, horizon=2, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.0, compile_mode="default"
        )
        assert not torch.equal(ht_a.p2_w[1], ht_b.p2_w[1]), "compiled step produced frozen RNG draws!"

        # 3. Runtime fallback to eager_fn when compiled callable raises
        def _broken_step(*args, **kwargs):
            raise RuntimeError("simulated inductor runtime failure")

        fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE[(False, "cpu", "default")] = _broken_step
        ht_fb = rollout_footstep_horizon(
            s0, plan0, horizon=3, dt=0.02, fk=fk, step_scale=0.8, retarget_prob=0.0, compile_mode="default"
        )
        assert ht_fb.mode.shape == (4, 8)
        assert fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE[(False, "cpu", "default")] is fs_mod._OPEN_LOOP_EAGER_FNS[False]
    finally:
        fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE.clear()
        fs_mod._COMPILED_OPEN_LOOP_STEP_CACHE.update(cache_before)


def test_roi3_roi4_roi5_caching_sync_free_reset_single_d2h_and_recorder_view(cpu_fk_and_heads, monkeypatch):
    from types import SimpleNamespace

    import supermimic.envs.footstep_sampler as fs_mod
    from supermimic.data.recorder import ReplayRecorder
    from supermimic.envs.footstep_sampler import (
        FootstepWalkCommand,
        FootstepWalkCommandCfg,
        sole_center_and_heading_from_ankle,
    )
    from supermimic.training.loop import _log_footstep_metrics

    fk, q0, _, _, _ = cpu_fk_and_heads

    # --- ROI #3: constant caches survive inference_mode warmup & support subsequent autograd backward ---
    sole_before = dict(fs_mod._SOLE_OFFSET_CACHE)
    u2_before = dict(fs_mod._U2_DS_CACHE)
    try:
        fs_mod._SOLE_OFFSET_CACHE.clear()
        fs_mod._U2_DS_CACHE.clear()
        with torch.inference_mode():
            p0 = torch.zeros(2, 3)
            q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)
            _ = sole_center_and_heading_from_ankle(p0, q_id)
            _ = encode_g_step_torch(
                torch.tensor([MODE_DS_STOP, MODE_DS_STOP]),
                p0, torch.zeros(2), p0, torch.zeros(2), torch.ones(2), torch.zeros(2),
            )
        key = (torch.device("cpu"), torch.float32)
        c_sole = fs_mod._SOLE_OFFSET_CACHE[key]
        c_u2 = fs_mod._U2_DS_CACHE[key]
        assert not c_sole.is_inference() and not c_u2.is_inference()
        assert fs_mod._get_sole_center_offset(*key) is c_sole
        assert fs_mod._get_u2_ds_const(*key) is c_u2

        s_ag = _sample_states(q0, batch=2, seed=71).requires_grad_(True)
        pl_ag = init_plan_state_from_robot_state(s_ag.detach(), fk, step_scale=1.0, ds_prob=0.5)
        st_ag = fs_mod._plan_dict_to_step_targets(pl_ag)
        g_ag = build_footstep_goal_tensor(s_ag, st_ag, fk)
        (grad_ag,) = torch.autograd.grad(g_ag.sum(), s_ag)
        assert torch.isfinite(grad_ag).all() and float(grad_ag[:, 0:3].abs().max()) > 0.0
    finally:
        fs_mod._SOLE_OFFSET_CACHE.clear()
        fs_mod._SOLE_OFFSET_CACHE.update(sole_before)
        fs_mod._U2_DS_CACHE.clear()
        fs_mod._U2_DS_CACHE.update(u2_before)

    # --- ROI #4: pre-built ranges, intra-step sole/error cache reuse & invalidation, sync-free reset() ---
    n = 4
    env, robot, _, _ = _make_fake_footstep_env(n, q0, step_dt=0.02)
    env._sim_step_counter = 10
    cfg = FootstepWalkCommandCfg(
        pose_range={"x": (-0.05, 0.05), "yaw": (-0.2, 0.2)},
        velocity_range={"x": (-0.1, 0.1)},
        ds_spawn_prob=0.0,
    )
    cmd = FootstepWalkCommand(cfg, env)  # type: ignore[arg-type]
    assert cmd._pose_ranges is not None and cmd._pose_ranges.shape == (6, 2)
    assert cmd._vel_ranges is not None and cmd._vel_ranges.shape == (6, 2)

    cmd_empty = FootstepWalkCommand(FootstepWalkCommandCfg(), env)  # type: ignore[arg-type]
    assert cmd_empty._pose_ranges is None and cmd_empty._vel_ranges is None

    # Sync-free reset() returns {} with 0 Tensor.item() calls and preserves command_counter/time_left/metrics zeroing
    orig_item = torch.Tensor.item
    monkeypatch.setattr(torch.Tensor, "item", lambda self_t: (_ for _ in ()).throw(AssertionError("unexpected .item()")))
    try:
        cmd.metrics["error_td_xy"].fill_(0.5)
        cmd.metrics["error_td_valid"].fill_(1.0)
        assert cmd.reset() == {}
        assert torch.all(cmd.metrics["error_td_xy"] == 0.0)
        assert torch.all(cmd.metrics["error_td_valid"] == 0.0)
        assert torch.all(cmd.command_counter == 1)
        assert torch.all(cmd.time_left > 1.0e8)
        cmd.metrics["error_td_xy"].fill_(0.25)
        assert cmd.reset(torch.tensor([0, 2], dtype=torch.long)) == {}
        assert cmd.metrics["error_td_xy"][0] == 0.0 and cmd.metrics["error_td_xy"][1] == 0.25
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    sole_calls = 0
    err_calls = 0
    norm_calls = 0
    orig_soles = cmd._live_sole_poses_local_w
    orig_err = FootstepWalkCommand._compute_foot_error
    orig_norm = fs_mod._normalize_dt_tensor

    def _cnt_soles():
        nonlocal sole_calls
        sole_calls += 1
        return orig_soles()

    def _cnt_err(*args, **kwargs):
        nonlocal err_calls
        err_calls += 1
        return orig_err(*args, **kwargs)

    def _cnt_norm(*args, **kwargs):
        nonlocal norm_calls
        norm_calls += 1
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(cmd, "_live_sole_poses_local_w", _cnt_soles)
    monkeypatch.setattr(cmd, "_compute_foot_error", _cnt_err)
    monkeypatch.setattr(fs_mod, "_normalize_dt_tensor", _cnt_norm)

    # Scalar compute(0.02) + goal -> 1x sole, 1x err; 2nd immediate goal pops & recomputes
    cmd.compute(0.02)
    g1 = cmd.goal
    assert sole_calls == 1 and err_calls == 1
    g2 = cmd.goal
    assert sole_calls == 2
    torch.testing.assert_close(g1, g2, atol=0, rtol=0)

    # Mixed 1-D tensor compute(dt_vec) + goal -> 1x sole, 1x err, 1x _normalize_dt_tensor (ROI #5!)
    sole_calls = err_calls = norm_calls = 0
    env._sim_step_counter += 1
    cmd.compute(torch.tensor([0.0, 0.02, 0.02, 0.0]))
    _ = cmd.goal
    assert sole_calls == 1 and err_calls == 1 and norm_calls == 1

    # Scalar compute(0.0, env_ids=...) + goal -> 1x sole, 1x err
    sole_calls = err_calls = 0
    cmd.compute(0.0, env_ids=torch.tensor([0, 1], dtype=torch.long))
    _ = cmd.goal
    assert sole_calls == 1 and err_calls == 1

    # In-place body_link_pos_w mutation invalidates sole cache before goal read (never stale!)
    sole_calls = 0
    cmd.compute(0.02)
    robot.data.body_link_pos_w[:, cmd.right_ankle_idx, 0] += 0.35
    robot.data.body_link_pos_w[:, cmd.left_ankle_idx, 0] += 0.35
    g_mut = cmd.goal
    assert sole_calls == 2
    g_fresh = cmd.goal
    torch.testing.assert_close(g_mut, g_fresh, atol=1e-6, rtol=0)

    # Step counter advance invalidates sole cache
    sole_calls = 0
    cmd.compute(0.02)
    env._sim_step_counter += 1
    _ = cmd.goal
    assert sole_calls == 2

    # Mid-episode _resample invalidates both sole & error caches before _update_command
    sole_calls = err_calls = 0
    cmd.time_left.fill_(0.0)
    cmd.compute(0.02)
    assert sole_calls == 2 and err_calls == 2

    # Direct _update_command() outside compute() always recomputes fresh
    sole_calls = err_calls = 0
    cmd._update_command()
    assert sole_calls == 1 and err_calls == 1

    # Inference mode without _sim_step_counter bypasses cache safely (no _version error)
    delattr(env, "_sim_step_counter")
    sole_calls = 0
    with torch.inference_mode():
        robot.data.body_link_pos_w = robot.data.body_link_pos_w.clone()
        robot.data.body_link_quat_w = robot.data.body_link_quat_w.clone()
        cmd.compute(0.02)
        _ = cmd.goal
    assert sole_calls == 2
    # Convert plan tensors back to regular (non-inference) tensors for subsequent in-place mutation test
    cmd.plan = {k: v.clone() for k, v in cmd.plan.items()}

    # --- ROI #5: single D2H transfer in _log_footstep_metrics ---
    cpu_calls = 0
    orig_cpu = torch.Tensor.cpu

    def _cnt_cpu(self_t, *args, **kwargs):
        nonlocal cpu_calls
        cpu_calls += 1
        return orig_cpu(self_t, *args, **kwargs)

    class _StubWriter:
        def __init__(self):
            self.scalars: dict[str, float] = {}

        def add_scalar(self, tag: str, value: float, step: int) -> None:
            self.scalars[tag] = float(value)

    monkeypatch.setattr(torch.Tensor, "cpu", _cnt_cpu)
    monkeypatch.setattr(torch.Tensor, "item", lambda self_t: (_ for _ in ()).throw(AssertionError("unexpected .item()")))
    try:
        w = _StubWriter()
        metrics_same = {
            "error_foot_xy": torch.linspace(0.0, 1.0, 64, dtype=torch.float32),
            "error_foot_yaw": torch.linspace(0.0, 0.5, 64, dtype=torch.float16),
            "error_td_xy": torch.linspace(0.1, 0.9, 64, dtype=torch.bfloat16),
            "error_td_yaw": torch.linspace(0.01, 0.3, 64, dtype=torch.float32),
            "error_td_valid": (torch.arange(64) % 2 == 0),
        }
        _log_footstep_metrics(w, metrics_same, step=10)  # type: ignore[arg-type]
        assert cpu_calls == 1, f"expected 1 stacked D2H .cpu() call, got {cpu_calls}"
        assert len(w.scalars) == 12 and all(math.isfinite(v) for v in w.scalars.values())

        # Empty / error_td_valid-only performs 0 .cpu() calls
        cpu_calls = 0
        w_none = _StubWriter()
        _log_footstep_metrics(w_none, {"error_td_valid": torch.ones(16)}, step=11)  # type: ignore[arg-type]
        _log_footstep_metrics(w_none, {"error_foot_xy": torch.empty(0)}, step=12)  # type: ignore[arg-type]
        assert cpu_calls == 0 and w_none.scalars == {}

        # Mixed-length fallback still matches torch.quantile
        w_mix = _StubWriter()
        a = torch.tensor([0.1, 0.2, 0.5, 0.9], dtype=torch.float32)
        b = torch.tensor([0.05, 0.15], dtype=torch.float32)
        _log_footstep_metrics(w_mix, {"error_foot_xy": a, "error_foot_yaw": b}, step=13)  # type: ignore[arg-type]
    finally:
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
        monkeypatch.setattr(torch.Tensor, "item", orig_item)
    assert w_mix.scalars["footstep/error_foot_xy_p90"] == pytest.approx(float(torch.quantile(a, 0.9)), abs=1e-6)
    assert w_mix.scalars["footstep/error_foot_yaw_median"] == pytest.approx(0.10, abs=1e-6)

    # --- ROI #5: imagination_state_view() & ReplayRecorder._remember() non-aliasing ---
    assert cmd.imagination_state_view() is cmd.plan
    cloned = cmd.imagination_state()
    assert cloned["p1_w"].data_ptr() != cmd.plan["p1_w"].data_ptr()

    view_hits = 0
    clone_hits = 0
    orig_view = cmd.imagination_state_view
    orig_clone = cmd.imagination_state

    def _cnt_view():
        nonlocal view_hits
        view_hits += 1
        return orig_view()

    def _cnt_clone():
        nonlocal clone_hits
        clone_hits += 1
        return orig_clone()

    monkeypatch.setattr(cmd, "imagination_state_view", _cnt_view)
    monkeypatch.setattr(cmd, "imagination_state", _cnt_clone)

    rec = object.__new__(ReplayRecorder)
    rec._env = SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: cmd))
    rec.command_name = "motion"
    rec.free_walk = False
    rec._use_vel_ctx = True
    rec.prev_s = torch.zeros(n, 71)
    rec.prev_xi = torch.zeros(n, 41)
    rec.prev_frame = torch.zeros(n, dtype=torch.long)
    rec.prev_clip = torch.zeros(n, dtype=torch.long)
    rec.prev_ref_root_pos = torch.zeros(n, 3)
    rec.prev_ref_root_quat = torch.zeros(n, 4)
    rec.prev_extra = {}
    rec.state_io = SimpleNamespace(
        read=lambda: torch.zeros(n, 71),
        origins=torch.zeros(n, 3),
    )
    rec.ctx = SimpleNamespace(read=lambda: torch.zeros(n, 41))

    rec._remember(torch.arange(n, dtype=torch.long))
    assert view_hits == 1 and clone_hits == 0
    assert rec.prev_extra["p1_w"].data_ptr() != cmd.plan["p1_w"].data_ptr()
    p1_saved = rec.prev_extra["p1_w"].clone()
    cmd.plan["p1_w"][:] += 7.5
    torch.testing.assert_close(rec.prev_extra["p1_w"], p1_saved, atol=0, rtol=0)

    # Partial ids updates only selected rows
    rec._remember(torch.tensor([1], dtype=torch.long))
    torch.testing.assert_close(rec.prev_extra["p1_w"][1], cmd.plan["p1_w"][1], atol=0, rtol=0)
    torch.testing.assert_close(rec.prev_extra["p1_w"][0], p1_saved[0], atol=0, rtol=0)

    # Fallback to imagination_state when imagination_state_view is None
    monkeypatch.setattr(cmd, "imagination_state_view", None)
    rec._remember(torch.tensor([0], dtype=torch.long))
    assert clone_hits == 1


# --------------------------------------------------------------------------- 15. Pre-M0 env audit regressions (M1, M6-M12)


def test_m1_foot_ground_contact_tracker_sync_free_and_cfg_wiring(cpu_fk_and_heads, monkeypatch):
    from types import SimpleNamespace

    from supermimic.envs.footstep_sampler import FootstepWalkCommand, FootstepWalkCommandCfg
    from supermimic.envs.rough_tribology import (
        FEET_GROUND_CONTACT_SENSOR_NAME,
        FootGroundContactTracker,
    )
    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg

    # make_env_cfg wires native ContactSensor + tracker for footstep/omni/free/rough even when DR is off,
    # while leaving legacy tracking untouched.
    for kw in (
        {"footstep_walk": True, "domain_randomization": False},
        {"footstep_walk": True, "domain_randomization": True},
        {"free_walk": True, "domain_randomization": False},
        {"omni_walk": True, "domain_randomization": False},
        {"rough_flat": True, "domain_randomization": False},
    ):
        ecfg = make_env_cfg(SuperMimicEnvCfgArgs(**kw))
        snames = [s.name for s in ecfg.scene.sensors]
        assert FEET_GROUND_CONTACT_SENSOR_NAME in snames, kw
        assert "foot_ground_contacts" in ecfg.events, kw

    ecfg_legacy = make_env_cfg(SuperMimicEnvCfgArgs(domain_randomization=False))
    assert len(ecfg_legacy.scene.sensors) == 0
    assert "foot_ground_contacts" not in ecfg_legacy.events

    # Tracker reads live sensordata (bypassing stale cached sensor.data), maps reversed [right, left] primary order,
    # supports partial update/reset, and performs zero .cpu() / .item() calls.
    n = 4
    sensordata = torch.zeros((n, 6), dtype=torch.float32)
    adr_map = {
        f"{FEET_GROUND_CONTACT_SENSOR_NAME}_right_ankle_roll_link_found": SimpleNamespace(adr=[1], dim=[1]),
        f"{FEET_GROUND_CONTACT_SENSOR_NAME}_left_ankle_roll_link_found": SimpleNamespace(adr=[4], dim=[1]),
    }
    stale_data = SimpleNamespace(found=torch.full((n, 2), 99.0))
    fake_sensor = SimpleNamespace(
        primary_names=["right_ankle_roll_link", "left_ankle_roll_link"],
        cfg=SimpleNamespace(num_slots=1),
        data=stale_data,
    )
    fake_env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        scene={FEET_GROUND_CONTACT_SENSOR_NAME: fake_sensor},
        sim=SimpleNamespace(
            mj_model=SimpleNamespace(sensor=lambda nm: adr_map[nm]),
            data=SimpleNamespace(sensordata=sensordata),
        ),
    )
    tracker = FootGroundContactTracker(
        SimpleNamespace(params={"sensor_name": FEET_GROUND_CONTACT_SENSOR_NAME}),
        fake_env,  # type: ignore[arg-type]
    )
    assert fake_env._sm_foot_contacts.shape == (n, 2)
    assert fake_env._sm_foot_contacts.dtype == torch.float32
    assert torch.equal(fake_env._sm_foot_contacts, torch.zeros(n, 2))

    # Populate left=[5, 0, 12, 0] (col 4), right=[0, 3, 7, 0] (col 1)
    sensordata[:, 4] = torch.tensor([5.0, 0.0, 12.0, 0.0])
    sensordata[:, 1] = torch.tensor([0.0, 3.0, 7.0, 0.0])

    orig_cpu = torch.Tensor.cpu
    orig_item = torch.Tensor.item
    sync_calls = 0

    def _no_cpu(self_t, *a, **kw):
        nonlocal sync_calls
        sync_calls += 1
        return orig_cpu(self_t, *a, **kw)

    def _no_item(self_t):
        nonlocal sync_calls
        sync_calls += 1
        return orig_item(self_t)

    monkeypatch.setattr(torch.Tensor, "cpu", _no_cpu)
    monkeypatch.setattr(torch.Tensor, "item", _no_item)
    try:
        tracker(fake_env)  # type: ignore[arg-type]
        exp = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
        assert torch.equal(fake_env._sm_foot_contacts, exp)
        tracker.reset(torch.tensor([0, 2], dtype=torch.long))
        assert torch.equal(
            fake_env._sm_foot_contacts,
            torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        )
        sensordata[2, 4] = 0.0
        sensordata[2, 1] = 4.0
        tracker.update(torch.tensor([2], dtype=torch.long))
        assert torch.equal(
            fake_env._sm_foot_contacts,
            torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0]]),
        )
        assert sync_calls == 0
    finally:
        monkeypatch.setattr(torch.Tensor, "cpu", orig_cpu)
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    # FootstepWalkCommand.compute() refreshes tracker right after sim.forward()
    _, q0, _, _, _ = cpu_fk_and_heads
    cmd_env, _, _, _ = _make_fake_footstep_env(n, q0)
    cmd_env._sm_foot_contact_tracker = tracker
    cmd = FootstepWalkCommand(FootstepWalkCommandCfg(ds_spawn_prob=0.0), cmd_env)  # type: ignore[arg-type]
    cmd.reset(torch.arange(n, dtype=torch.long))
    sensordata[:, 4] = torch.tensor([1.0, 2.0, 0.0, 0.0])
    sensordata[:, 1] = torch.tensor([0.0, 2.0, 0.0, 3.0])
    cmd.compute(0.0, env_ids=torch.tensor([0, 3], dtype=torch.long))
    assert torch.equal(tracker.contacts[0], torch.tensor([1.0, 0.0]))
    assert torch.equal(tracker.contacts[3], torch.tensor([0.0, 1.0]))


def test_m6_replan_on_push_enforces_freeze_phi_lock_and_dt_guard():
    from supermimic.envs.footstep_sampler import (
        ELLIPSOID_LIMIT,
        FREEZE_PHI_LOCK,
        G1_MAX_DX_BWD,
        G1_MAX_DX_FWD,
        MIN_ANTI_CROSSOVER_Y,
        replan_footstep_plan_on_push,
    )

    # Rows 0..3: late swing > FREEZE_PHI_LOCK (0.70) -> MUST stay frozen
    # Rows 4..5: allowed swing <= FREEZE_PHI_LOCK (0.35, 0.70) -> replan active
    # Row 6: DS-stop -> exits into outward recovery swing step
    phis = torch.tensor([0.701, 0.80, 0.94, 0.98, 0.35, 0.70, 1.0], dtype=torch.float32)
    n = phis.shape[0]
    mode = torch.tensor(
        [MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP],
        dtype=torch.long,
    )
    sign_y = torch.where(mode == MODE_LEFT_SWING, 1.0, -1.0)
    p0 = torch.zeros(n, 3)
    psi0 = torch.zeros(n)
    p1 = torch.stack([torch.full((n,), 0.15), sign_y * 0.24, torch.zeros(n)], dim=-1)
    psi1 = torch.zeros(n)
    p2 = torch.stack([torch.full((n,), 0.30), torch.zeros(n), torch.zeros(n)], dim=-1)
    psi2 = torch.zeros(n)
    p_l = torch.where((mode == MODE_LEFT_SWING).unsqueeze(-1), p1.clone(), p0.clone())
    p_r = torch.where((mode == MODE_LEFT_SWING).unsqueeze(-1), p0.clone(), p1.clone())
    plan = {
        "mode": mode,
        "p0_w": p0,
        "psi0_w": psi0,
        "p1_w": p1,
        "psi1_w": psi1,
        "p2_w": p2,
        "psi2_w": psi2,
        "phi": phis,
        "t1_dur": torch.full((n,), 0.50),
        "t2_dur": torch.full((n,), 0.40),
        "stop_flag_1": (mode == MODE_DS_STOP).float(),
        "stop_flag_2": (mode == MODE_DS_STOP).float(),
        "ds_hold_rem": torch.where(mode == MODE_DS_STOP, torch.full((n,), 0.5), torch.zeros(n)),
        "retarget_done": torch.zeros(n, dtype=torch.bool),
    }
    state = torch.zeros(n, 71)
    state[:, 0] = 0.05
    state[:, 36] = 0.45
    state[:, 37] = 0.25

    upd = replan_footstep_plan_on_push(
        plan, torch.ones(n, dtype=torch.bool), state, p_l, torch.zeros(n), p_r, torch.zeros(n), dt=0.02
    )
    assert FREEZE_PHI_LOCK == pytest.approx(0.70)
    for k in ("p1_w", "psi1_w", "p2_w", "psi2_w", "t2_dur", "retarget_done"):
        assert torch.equal(upd[k][:4], plan[k][:4]), f"row with phi > 0.70 mutated in {k}!"
    assert float((upd["p1_w"][4:6] - plan["p1_w"][4:6]).abs().max()) > 0.02
    assert bool(upd["retarget_done"][4:6].all())
    assert int(upd["mode"][6].item()) != MODE_DS_STOP

    # Verify dt guard freezes even when phi <= 0.70 if t_rem <= dt + 1e-5
    plan_dt = {k: v[4:5].clone() for k, v in plan.items()}
    plan_dt["phi"].fill_(0.65)
    plan_dt["t1_dur"].fill_(0.30)  # t_rem = 0.105 s
    upd_dt = replan_footstep_plan_on_push(
        plan_dt, torch.ones(1, dtype=torch.bool), state[4:5], p_l[4:5], torch.zeros(1), p_r[4:5], torch.zeros(1), dt=0.105
    )
    assert torch.equal(upd_dt["p1_w"], plan_dt["p1_w"])
    assert not bool(upd_dt["retarget_done"].any())

    # Verify feasibility on replanned swing row (u1 & u2) and DS recovery row
    for idx in (4, 5, 6):
        sy = 1.0 if int(upd["mode"][idx].item()) == MODE_LEFT_SWING else -1.0
        d = upd["p1_w"][idx, :2] - upd["p0_w"][idx, :2]
        c0, s0 = math.cos(float(upd["psi0_w"][idx])), math.sin(float(upd["psi0_w"][idx]))
        dx = float(c0 * d[0] + s0 * d[1])
        dy_out = sy * float(-s0 * d[0] + c0 * d[1])
        dpsi = float(upd["psi1_w"][idx] - upd["psi0_w"][idx])
        assert math.cos(dpsi) * dy_out - sy * math.sin(dpsi) * dx >= MIN_ANTI_CROSSOVER_Y - 1e-5
        dx_lim = G1_MAX_DX_FWD if dx >= 0.0 else G1_MAX_DX_BWD
        ell = (dx / dx_lim) ** 2 + ((dy_out - NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
        assert ell <= ELLIPSOID_LIMIT + 1e-5


def test_m7_maybe_retarget_enforces_u2_v_swing_max_and_reverse_fland(cpu_fk_and_heads):
    from supermimic.envs.footstep_sampler import (
        ELLIPSOID_LIMIT,
        G1_MAX_DX_BWD,
        G1_MAX_DX_FWD,
        MIN_ANTI_CROSSOVER_Y,
    )

    torch.manual_seed(77)
    n = 256
    mode = torch.where(torch.arange(n) % 2 == 0, MODE_LEFT_SWING, MODE_RIGHT_SWING)
    sign_y = torch.where(mode == MODE_LEFT_SWING, 1.0, -1.0)
    p0 = torch.zeros(n, 3)
    psi0 = torch.zeros(n)
    # Audit counterexample: dx1=0.30, dx2=0.34 -> shifting dx1 toward 0.38 yields 0.72/0.55 = 1.31 > 1.10 m/s!
    p1 = torch.stack([torch.full((n,), 0.30), sign_y * 0.24, torch.zeros(n)], dim=-1)
    psi1 = sign_y * 0.20
    c1, s1 = torch.cos(psi1), torch.sin(psi1)
    dx2_init, dy2_init = 0.34, -sign_y * 0.16
    p2 = torch.stack(
        [p1[:, 0] + c1 * dx2_init - s1 * dy2_init, p1[:, 1] + s1 * dx2_init + c1 * dy2_init, torch.zeros(n)],
        dim=-1,
    )
    psi2 = psi1 - sign_y * 0.35
    t1 = torch.full((n,), 0.45)
    t2 = torch.full((n,), 0.35)
    phi = torch.full((n,), 0.40)

    p1_o, psi1_o, p2_o, psi2_o, t2_o = maybe_retarget_mid_swing(
        mode, phi, t1, p0, psi0, p1, psi1, p2, psi2, torch.zeros(n),
        p_swing_curr_w=p1.clone(), retarget_mask=torch.ones(n, dtype=torch.bool),
        step_scale=1.0, t2_dur=t2, return_t2_dur=True,
    )
    changed = ((p1_o - p1).abs().sum(-1) > 1e-6) | ((psi1_o - psi1).abs() > 1e-6)
    assert bool(changed.any())
    assert float(t2_o[changed].max()) > 0.35, "expected t2_dur to lengthen for shifted u_2"
    assert float(t2_o.min()) >= STEP_T_MIN - 1e-6 and float(t2_o.max()) <= STEP_T_MAX + 1e-6
    v_sw2 = torch.norm(p2_o[changed, :2] - p0[changed, :2], dim=-1) / t2_o[changed]
    assert float(v_sw2.max()) <= V_SWING_MAX + 1e-4

    # Check u_2 reverse F_land & ellipsoid on changed rows
    c1o, s1o = torch.cos(psi1_o[changed]), torch.sin(psi1_o[changed])
    d2 = p2_o[changed, :2] - p1_o[changed, :2]
    rx2 = c1o * d2[:, 0] + s1o * d2[:, 1]
    ry2 = -s1o * d2[:, 0] + c1o * d2[:, 1]
    nsy = -sign_y[changed]
    dy2_out = nsy * ry2
    dp2 = torch.atan2(torch.sin(psi2_o[changed] - psi1_o[changed]), torch.cos(psi2_o[changed] - psi1_o[changed]))
    lat_rev2 = torch.cos(dp2) * dy2_out - nsy * torch.sin(dp2) * rx2
    assert float(lat_rev2.min()) >= MIN_ANTI_CROSSOVER_Y - 1e-5
    dx2_lim = torch.where(rx2 >= 0.0, G1_MAX_DX_FWD, G1_MAX_DX_BWD)
    ell2 = (rx2 / dx2_lim) ** 2 + ((dy2_out - NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dp2 / 0.52) ** 2
    assert float(ell2.max()) <= ELLIPSOID_LIMIT + 1e-5

    # Legacy 4-tuple return with fixed t2_dur clamps ||p2 - p0|| / t2_dur <= V_SWING_MAX
    p1_4, _, p2_4, _ = maybe_retarget_mid_swing(
        mode, phi, t1, p0, psi0, p1, psi1, p2, psi2, torch.zeros(n),
        p_swing_curr_w=p1.clone(), retarget_mask=torch.ones(n, dtype=torch.bool),
        step_scale=1.0, t2_dur=t2,
    )
    ch4 = (p1_4 - p1).abs().sum(-1) > 1e-6
    assert bool(ch4.any())
    assert float((torch.norm(p2_4[ch4, :2] - p0[ch4, :2], dim=-1) / t2[ch4]).max()) <= V_SWING_MAX + 1e-4

    # Full horizon rollout with high retarget_prob=0.50 maintains V_SWING_MAX across all active non-stop steps
    fk, q0, _, _, _ = cpu_fk_and_heads
    s0 = _sample_states(q0, batch=128, seed=19)
    pl0 = init_plan_state_from_robot_state(s0, fk, step_scale=1.0, ds_prob=0.15)
    ht = rollout_footstep_horizon(s0, pl0, horizon=60, dt=0.02, fk=fk, step_scale=1.0, retarget_prob=0.50)
    sw = (ht.mode != MODE_DS_STOP) & (ht.stop_flag_2 < 0.5) & (ht.stop_flag_1 < 0.5)
    v_all = torch.norm(ht.p2_w[..., :2] - ht.p0_w[..., :2], dim=-1) / ht.t2_dur.clamp(min=STEP_T_MIN)
    assert float(v_all[sw].max()) <= V_SWING_MAX + 1e-4


def test_m8_footstep_push_dw_cap_and_zero_dv_disables_all_impulse():
    from types import SimpleNamespace

    from supermimic.envs.mdp.events import RandomVelocityImpulse
    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg

    ecfg_def = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=True))
    p_def = ecfg_def.events["random_velocity_impulse"].params
    assert p_def["dv_xy_max"] == pytest.approx(0.45)
    assert p_def["dw_max"] == pytest.approx((0.45, 0.45, 0.60))
    assert p_def["dw_clamp"] == pytest.approx((0.45, 0.45, 0.60))
    assert p_def["enabled"] is True

    # Lower free_push_dw is never inflated above caller value
    ecfg_low = make_env_cfg(
        SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=True, free_push_dw=(0.2, 0.2, 0.3))
    )
    assert ecfg_low.events["random_velocity_impulse"].params["dw_max"] == pytest.approx((0.2, 0.2, 0.3))

    # free_walk retains its original (1.2, 1.2, 1.5) angular push
    ecfg_free = make_env_cfg(SuperMimicEnvCfgArgs(free_walk=True, free_push_enabled=True))
    assert ecfg_free.events["random_velocity_impulse"].params["dw_max"] == pytest.approx((1.2, 1.2, 1.5))

    # footstep_push_dv_xy == 0.0 OR free_push_dv_xy <= 0.0 zeroes dw_max, disables event,
    # and matches TrainConfig.sync_footstep_push_cfg() (zero unmatched pure-angular impulses/replan).
    for zero_kw, exp_clamp in (
        ({"footstep_push_dv_xy": 0.0}, 0.0),
        ({"free_push_dv_xy": 0.0, "footstep_push_dv_xy": 0.45}, 0.45),
        ({"free_push_dv_xy": -0.1, "footstep_push_dv_xy": 0.45}, 0.45),
    ):
        ecfg_z = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=True, **zero_kw))
        pz = ecfg_z.events["random_velocity_impulse"].params
        assert pz["dv_xy_max"] == 0.0 and pz["dv_xy_clamp"] == pytest.approx(exp_clamp)
        assert pz["dw_max"] == (0.0, 0.0, 0.0) and pz["dw_clamp"] == (0.0, 0.0, 0.0)
        assert pz["enabled"] is False

    p_zero = make_env_cfg(
        SuperMimicEnvCfgArgs(footstep_walk=True, free_push_enabled=True, footstep_push_dv_xy=0.0)
    ).events["random_velocity_impulse"].params

    n = 16
    writes: list[torch.Tensor] = []
    replans: list[torch.Tensor] = []
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_vel_w=torch.zeros(n, 6),
            root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n, 4).clone(),
        ),
        write_root_link_velocity_to_sim=lambda v, env_ids=None: writes.append(v.clone()),
    )
    cmd = SimpleNamespace(replan_on_push=lambda ids, root_lin_vel_w=None: replans.append(ids.clone()))
    fake_env = SimpleNamespace(
        num_envs=n,
        device=torch.device("cpu"),
        scene={"robot": robot},
        command_manager=SimpleNamespace(active_terms=("motion",), get_term=lambda name: cmd),
    )
    ev_zero = RandomVelocityImpulse(
        SimpleNamespace(params={**p_zero, "interval_steps": (1, 1), "push_scale": 1.0}),
        fake_env,  # type: ignore[arg-type]
    )
    ev_zero.set_enabled(True)
    ev_zero.steps_until_push.fill_(1)
    ev_zero(fake_env)  # type: ignore[arg-type]
    assert len(writes) == 0 and len(replans) == 0 and not bool(ev_zero.push_step_mask.any())

    # Active footstep push clamps both linear dv_xy <= 0.45 and angular |dw| <= (0.45, 0.45, 0.60)
    ev_cap = RandomVelocityImpulse(
        SimpleNamespace(
            params={
                "interval_steps": (1, 1),
                "dv_xy_max": 1.2,
                "dv_xy_clamp": 0.45,
                "dw_max": (1.2, 1.2, 1.5),
                "dw_clamp": (0.45, 0.45, 0.60),
                "push_scale": 1.0,
                "enabled": True,
                "replan_on_push": True,
            }
        ),
        fake_env,  # type: ignore[arg-type]
    )
    ev_cap.steps_until_push.fill_(1)
    ev_cap(fake_env)  # type: ignore[arg-type]
    assert len(writes) == 1 and len(replans) == 1
    assert float(writes[0][:, :2].norm(dim=-1).max()) <= 0.45 + 1e-6
    assert (writes[0][:, 3:6].abs() <= torch.tensor([0.45, 0.45, 0.60]) + 1e-6).all()


def test_m9_planner_types_single_source_reverse_fland_and_ellipsoid():
    import numpy as np

    from supermimic.envs import footstep_sampler as fs
    from supermimic.planner import types as pt

    # Single source of truth checks
    assert fs.SOLE_CENTER_OFFSET == pt.SOLE_CENTER_OFFSET
    assert fs.SOLE_OFFSETS == pt.SOLE_OFFSETS
    assert fs.FOOTSTEP_CMD_DIM == pt.FOOTSTEP_CMD_DIM
    assert fs.FOOTSTEP_CMD_SCALE == pt.FOOTSTEP_CMD_SCALE
    assert fs.GRAVITY_ACCEL == pt.G1_GRAVITY
    assert fs.NOMINAL_STANCE_WIDTH == pt.G1_NOMINAL_STANCE_WIDTH
    assert fs.MIN_LATERAL_CLEARANCE == pt.G1_MIN_LATERAL_Y == pt.G1_MIN_ANTI_CROSSOVER_Y == 0.15
    assert fs.MAX_LATERAL_REACH == pt.G1_MAX_LATERAL_Y
    assert fs.STEP_DX_BACK_MAX == -pt.G1_MAX_DX_BWD
    assert fs.STEP_DX_FWD_MAX == pt.G1_MAX_DX_FWD
    assert fs.STEP_DYAW_INWARD_MAX == -pt.G1_MAX_DPSI_INWARD
    assert fs.STEP_DYAW_MAX == pt.G1_MAX_DPSI_OUTWARD
    assert fs.V_SWING_MAX == pt.G1_V_SWING_MAX
    assert fs.RETARGET_PERT_CAP == pt.G1_RETARGET_PERT_CAP
    assert fs.DS_MAX_STAGGER_X == pt.G1_DS_MAX_STAGGER_X
    assert fs.STEP_T_MIN == pt.G1_STEP_T_MIN
    assert fs.STEP_T_MAX == pt.G1_STEP_T_MAX
    assert fs.RETARGET_PHI_MAX == pt.G1_RETARGET_PHI_MAX
    assert fs.FREEZE_PHI_LOCK == pt.G1_FREEZE_PHI_LOCK
    assert fs.ELLIPSOID_LIMIT == pt.G1_ELLIPSOID_LIMIT == 1.35

    def _assert_all_feasible(dx: torch.Tensor, dy: torch.Tensor, dpsi: torch.Tensor, sw_l: torch.Tensor):
        sy = torch.where(sw_l, 1.0, -1.0)
        dy_out = sy * dy
        yaw_s = sy * dpsi
        assert float(dx.min()) >= -pt.G1_MAX_DX_BWD - 1e-5
        assert float(dx.max()) <= pt.G1_MAX_DX_FWD + 1e-5
        assert float(dy_out.min()) >= pt.G1_MIN_LATERAL_Y - 1e-5
        assert float(dy_out.max()) <= pt.G1_MAX_LATERAL_Y + 1e-5
        assert float(yaw_s.min()) >= -pt.G1_MAX_DPSI_INWARD - 1e-5
        assert float(yaw_s.max()) <= pt.G1_MAX_DPSI_OUTWARD + 1e-5
        lat_rev = torch.cos(dpsi) * dy_out - sy * torch.sin(dpsi) * dx
        assert float(lat_rev.min()) >= pt.G1_MIN_ANTI_CROSSOVER_Y - 1e-5
        dx_lim = torch.where(dx >= 0.0, pt.G1_MAX_DX_FWD, pt.G1_MAX_DX_BWD)
        ell = (dx / dx_lim) ** 2 + ((dy_out - pt.G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (dpsi / 0.52) ** 2
        assert float(ell.max()) <= pt.G1_ELLIPSOID_LIMIT + 1e-5

    # Exact audit counterexamples + parity with planner.types.clamp_u1_local_np
    corners = [
        (0.38, 0.15, 0.45),
        (0.27, 0.15, 0.20),
        (0.26, 0.24, 0.34),
        (-0.22, 0.15, -0.22),
        (0.38, 0.36, 0.0),
        (0.0, 0.24, 0.0),
    ]
    for is_l in (True, False):
        sy = 1.0 if is_l else -1.0
        mode_i = MODE_LEFT_SWING if is_l else MODE_RIGHT_SWING
        for dx_v, lat_v, dp_v in corners:
            o = torch.ones(1)
            dx_t, dy_t, dp_t = fs._project_rel_step_feasible(
                torch.tensor([dx_v]), torch.tensor([sy * lat_v]), torch.tensor([sy * dp_v]),
                torch.tensor([sy]),
                dx_lo=o * fs.STEP_DX_BACK_MAX, dx_hi=o * fs.STEP_DX_FWD_MAX,
                lat_lo=o * fs.MIN_LATERAL_CLEARANCE, lat_hi=o * fs.MAX_LATERAL_REACH,
                dpsi_signed_lo=o * fs.STEP_DYAW_INWARD_MAX, dpsi_signed_hi=o * fs.STEP_DYAW_MAX,
            )
            pos_np, yaw_np = pt.clamp_u1_local_np(mode_i, np.array([dx_v, sy * lat_v, 0.0]), sy * dp_v)
            assert float(dx_t[0]) == pytest.approx(float(pos_np[0]), abs=5e-5)
            assert float(dy_t[0]) == pytest.approx(float(pos_np[1]), abs=5e-5)
            assert float(dp_t[0]) == pytest.approx(float(yaw_np), abs=5e-5)

    # Neutral stance & valid closing stop strictly invariant
    sw_l_2 = torch.tensor([True, False])
    p_prev = torch.tensor([[0.0, 0.24, 0.0], [0.0, -0.24, 0.0]])
    dx_n, dy_n, _, dp_n, _ = fs.enforce_step_feasibility(
        p_prev, torch.zeros(2), torch.zeros(2, 3), torch.zeros(2),
        torch.zeros(2), torch.tensor([0.24, -0.24]), torch.zeros(2), torch.zeros(2),
        torch.full((2,), 0.42), sw_l_2,
    )
    torch.testing.assert_close(dx_n, torch.zeros(2), atol=1e-6, rtol=0)
    torch.testing.assert_close(dy_n, torch.tensor([0.24, -0.24]), atol=1e-6, rtol=0)
    torch.testing.assert_close(dp_n, torch.zeros(2), atol=1e-6, rtol=0)

    # Fuzz 10,000 samples across i.i.d. sampler, bout sampler, and enforce_step_feasibility (with disk clamping)
    torch.manual_seed(909)
    m = 10_000
    sw_l = torch.rand(m) < 0.5
    is_stop = torch.rand(m) < 0.15
    dx_r, dy_r, _, dp_r = fs.sample_relative_footstep(sw_l, step_scale=1.0, is_closing_stop=is_stop)
    _assert_all_feasible(dx_r, dy_r, dp_r, sw_l)

    bt, _, bc = fs.sample_gait_bout(m, torch.device("cpu"))
    dx_b, dy_b, _, dp_b = fs.sample_bout_relative_footstep(sw_l, bt, bc, step_scale=1.0, is_closing_stop=is_stop)
    _assert_all_feasible(dx_b, dy_b, dp_b, sw_l)

    # Extreme out-of-box & high-speed prev foot inputs to enforce_step_feasibility
    sy = torch.where(sw_l, 1.0, -1.0)
    psi_ref = (torch.rand(m) * 2.0 - 1.0) * math.pi
    p_ref = (torch.rand(m, 3) * 2.0 - 1.0) * 5.0
    p_ref[:, 2] = 0.0
    x0_loc = -0.38 + 0.60 * torch.rand(m)
    y0_loc = sy * (0.15 + 0.21 * torch.rand(m))
    c_r, s_r = torch.cos(psi_ref), torch.sin(psi_ref)
    p_prev_f = torch.stack([p_ref[:, 0] + c_r * x0_loc - s_r * y0_loc, p_ref[:, 1] + s_r * x0_loc + c_r * y0_loc, torch.zeros(m)], dim=-1)
    dx_f, dy_f, dz_f, dp_f, t_f = fs.enforce_step_feasibility(
        p_prev_f, psi_ref, p_ref, psi_ref,
        (torch.rand(m) * 2.0 - 1.0) * 0.8,
        sy * (-0.2 + 0.8 * torch.rand(m)),
        torch.zeros(m),
        (torch.rand(m) * 2.0 - 1.0) * 1.2,
        0.20 + 0.50 * torch.rand(m),
        sw_l,
        t_prev_dur=torch.full((m,), 0.40),
        is_closing_stop=is_stop,
    )
    _assert_all_feasible(dx_f, dy_f, dp_f, sw_l)
    p_new, _ = fs.apply_world_rel_step(p_ref, psi_ref, dx_f, dy_f, dz_f, dp_f)
    v_sw = torch.norm(p_new[:, :2] - p_prev_f[:, :2], dim=-1) / t_f
    assert float(v_sw.max()) <= pt.G1_V_SWING_MAX + 1e-4


def test_m10_reset_3pt_heel_toe_z_lift_and_roughness_clearance(cpu_fk_and_heads):
    from types import SimpleNamespace

    from supermimic.envs.footstep_sampler import (
        FootstepWalkCommand,
        FootstepWalkCommandCfg,
        _sole_3pt_z_from_ankle,
    )
    from supermimic.envs.rough_tribology import (
        compute_roughness_reset_z_clearance,
        roughness_reset_z_clearance,
    )
    from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg

    _, q0, _, _, _ = cpu_fk_and_heads
    torch.manual_seed(1010)
    n = 32
    env, _, written, model = _make_fake_footstep_env(n, q0)
    # Strong pitch noise pushes heel/toe (~12 cm lever arm) well below sole center even when center z > 0!
    cfg = FootstepWalkCommandCfg(
        pose_range={"z": (-0.015, 0.005), "roll": (-0.12, 0.12), "pitch": (-0.18, 0.18)},
        joint_position_range=(-0.20, 0.20),
        reset_z_offset=0.009,
    )
    cmd = FootstepWalkCommand(cfg, env)  # type: ignore[arg-type]
    cmd.reset(torch.arange(n, dtype=torch.long))
    pos_l, quat_l, pos_r, quat_r, _, _, _, _ = _mj_forward_sole_poses_local(
        model, written["root_state"], written["joint_pos"], torch.zeros(n, 3)
    )
    min_3pt = torch.minimum(
        _sole_3pt_z_from_ankle(pos_l, quat_l).amin(dim=-1),
        _sole_3pt_z_from_ankle(pos_r, quat_r).amin(dim=-1),
    )
    assert float(min_3pt.min()) >= 0.009 - 1e-4, f"heel/toe dipped below 9mm: {float(min_3pt.min())}"

    # Generator terrain with max_roughness_m = 0.020 lifts to >= 0.022 even if cfg.reset_z_offset = 0.009
    env.scene.terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_type="generator"))
    env._sm_tribology = SimpleNamespace(max_roughness_m=0.020)
    cmd.reset(torch.arange(n, dtype=torch.long))
    pos_l2, quat_l2, pos_r2, quat_r2, _, _, _, _ = _mj_forward_sole_poses_local(
        model, written["root_state"], written["joint_pos"], torch.zeros(n, 3)
    )
    min_3pt_r = torch.minimum(
        _sole_3pt_z_from_ankle(pos_l2, quat_l2).amin(dim=-1),
        _sole_3pt_z_from_ankle(pos_r2, quat_r2).amin(dim=-1),
    )
    assert float(min_3pt_r.min()) >= 0.022 - 1e-4

    # make_env_cfg propagates clearance to FootstepWalkCommandCfg and roughness_reset_z_clearance avoids double-lift
    assert compute_roughness_reset_z_clearance(0.005) == pytest.approx(0.009)
    assert compute_roughness_reset_z_clearance(0.008) == pytest.approx(0.010)
    assert compute_roughness_reset_z_clearance(0.018) == pytest.approx(0.020)
    ecfg_r = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, rough_flat=True, max_roughness_m=0.018))
    assert ecfg_r.commands["motion"].reset_z_offset == pytest.approx(0.020)
    z_ev = ecfg_r.events["roughness_z_clearance"].params["z_clearance_m"]
    assert z_ev == pytest.approx(0.020)
    lifted = []
    mock_r_env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        command_manager=SimpleNamespace(
            active_terms=("motion",),
            get_term=lambda name: SimpleNamespace(cfg=ecfg_r.commands["motion"]),
        ),
        scene={"robot": SimpleNamespace(write_root_link_pose_to_sim=lambda p, env_ids=None: lifted.append(p))},
    )
    roughness_reset_z_clearance(mock_r_env, None, z_clearance_m=z_ev)  # type: ignore[arg-type]
    assert len(lifted) == 0, "roughness_reset_z_clearance double-lifted despite FootstepWalkCommand reset_z_offset!"


def test_m11_compute_e_step_priv_3pt_csoft_vel_fallback_and_lever_arm(cpu_fk_and_heads):
    from supermimic.envs.mdp.rewards import sole_points_fk

    fk, q0, _, _, _ = cpu_fk_and_heads
    s = _sample_states(q0, batch=4, seed=111)
    # Pitch left ankle strongly so toe drops near ground while center stays elevated (> 0.03 m)
    s[:, 2] = 0.785
    s[:, 7 + 4] = 0.45  # left_ankle_pitch_joint
    s[:, 39:42] = torch.tensor([[1.5, -2.0, 1.2]])
    s[:, 42 + 4] = 3.0  # angular velocity at left ankle creates clear lever-arm omega x r_sole_w

    plan = init_plan_state_from_robot_state(s, fk, step_scale=1.0, ds_prob=0.0)
    st = rollout_footstep_horizon(s, plan, horizon=1, dt=0.02, fk=fk).at(0)

    out_fk = fk(s[:, :36], s[:, 36:])
    li, ri = fk.body_index("left_ankle_roll_link"), fk.body_index("right_ankle_roll_link")
    ap = (out_fk["pos"][:, li], out_fk["quat"][:, li], out_fk["pos"][:, ri], out_fk["quat"][:, ri])
    lv = (out_fk["lin_vel"][:, li], out_fk["lin_vel"][:, ri])
    av = (out_fk["ang_vel"][:, li], out_fk["ang_vel"][:, ri])

    e_full = compute_e_step_priv(s, st, fk, roughness_amp=0.004)
    # (a) 3-pt c_soft matches rewards.sole_points_fk amax over [heel, center, toe] and differs from center-only
    sp_l, sv_l = sole_points_fk(ap[0], ap[1], lv[0], av[0])
    sp_r, _sv_r = sole_points_fk(ap[2], ap[3], lv[1], av[1])
    c_exp_l = torch.sigmoid((0.020 + 0.004 - sp_l[..., 2]) / 0.005).amax(dim=-1)
    c_exp_r = torch.sigmoid((0.020 + 0.004 - sp_r[..., 2]) / 0.005).amax(dim=-1)
    c_ctr_l = torch.sigmoid((0.020 + 0.004 - sp_l[:, 1, 2]) / 0.005)
    torch.testing.assert_close(e_full[:, 24], c_exp_l, atol=1e-6, rtol=0)
    torch.testing.assert_close(e_full[:, 25], c_exp_r, atol=1e-6, rtol=0)
    assert float((c_exp_l - c_ctr_l).abs().max()) > 0.05

    # (b) Passing ankle_poses without ankle_lin_vels falls back to FK(qpos, qvel) instead of zeroing v_feet
    e_fallback = compute_e_step_priv(s, st, fk, ankle_poses=ap, roughness_amp=0.004)
    torch.testing.assert_close(e_fallback, e_full, atol=1e-6, rtol=0)
    assert float(e_fallback[:, 18:24].abs().max()) > 0.1

    # (c) Lever-arm transported sole-center velocity (tuple & stacked tensor forms) matches sole_points_fk[:, 1]
    e_tup = compute_e_step_priv(s, st, None, ankle_poses=ap, ankle_lin_vels=lv, ankle_ang_vels=av, roughness_amp=0.004)
    e_ten = compute_e_step_priv(
        s, st, None, ankle_poses=ap,
        ankle_lin_vels=torch.stack(lv, dim=-2),
        ankle_ang_vels=torch.stack(av, dim=-2),
        roughness_amp=0.004,
    )
    torch.testing.assert_close(e_tup, e_full, atol=1e-6, rtol=0)
    torch.testing.assert_close(e_ten, e_full, atol=1e-6, rtol=0)
    c0, s0 = torch.cos(st.psi0_w), torch.sin(st.psi0_w)
    vl_ctr = sv_l[:, 1]
    vl_loc = torch.stack([c0 * vl_ctr[:, 0] + s0 * vl_ctr[:, 1], -s0 * vl_ctr[:, 0] + c0 * vl_ctr[:, 1], vl_ctr[:, 2]], dim=-1)
    torch.testing.assert_close(e_tup[:, 18:21], vl_loc * torch.tensor([1.0 / 1.5, 1.0 / 1.5, 1.0]), atol=1e-6, rtol=0)

    # Backward compatibility: fk=None and ankle_ang_vels=None keeps un-transported ankle-origin velocity
    e_no_ang = compute_e_step_priv(s, st, None, ankle_poses=ap, ankle_lin_vels=lv, roughness_amp=0.004)
    assert float((e_no_ang[:, 18:24] - e_full[:, 18:24]).abs().max()) > 0.02


def test_m12_footstep_walk_locked_action_l2_when_lock_waist(cpu_fk_and_heads):
    from supermimic.envs.lock_waist import LOCKED_JOINT_IDS
    from supermimic.envs.mdp.rewards import footstep_walk_reward_terms
    from supermimic.envs.tracking_env_cfg import (
        SuperMimicEnvCfgArgs,
        make_default_footstep_walk_reward_cfg,
        make_env_cfg,
    )

    assert len(FOOTSTEP_WALK_REWARD_NAMES) == 23
    ecfg_ul = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, lock_waist=False))
    assert "locked_action_l2" not in ecfg_ul.rewards and len(ecfg_ul.rewards) == 23

    ecfg_lw = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, lock_waist=True, locked_action_weight=-0.1))
    assert "locked_action_l2" in ecfg_lw.rewards and len(ecfg_lw.rewards) == 24

    ecfg_lw0 = make_env_cfg(SuperMimicEnvCfgArgs(footstep_walk=True, lock_waist=True, locked_action_weight=0.0))
    assert "locked_action_l2" not in ecfg_lw0.rewards and len(ecfg_lw0.rewards) == 23

    fk, q0, _, rcfg_ul, heads = cpu_fk_and_heads
    s = _sample_states(q0, batch=2, seed=121)
    b = heads.robot_bodies(s)
    p_l, psi_l, p_r, psi_r = fk_sole_centers_and_yaw(s, fk)
    a_val = torch.zeros(2, 29)
    a_val[0, list(LOCKED_JOINT_IDS)] = torch.tensor([0.5, -1.0])
    a_val[1, list(LOCKED_JOINT_IDS)] = torch.tensor([0.0, 0.0])
    a = a_val.clone().requires_grad_(True)
    common = {
        "robot_body_pos_w": b["pos"],
        "robot_body_quat_w": b["quat"],
        "robot_body_lin_vel_w": b["lin_vel"],
        "robot_body_ang_vel_w": b["ang_vel"],
        "anchor_index": heads.anchor_index,
        "action": a,
        "prev_action": torch.zeros(2, 29),
        "joint_pos": s[:, 7:36],
        "soft_limits": heads.soft_limits,
        "mode": torch.tensor([MODE_LEFT_SWING, MODE_LEFT_SWING]),
        "p0_w": p_r, "psi0_w": psi_r, "p1_w": p_l, "psi1_w": psi_l,
        "phi": torch.full((2,), 0.5),
    }
    t_ul = footstep_walk_reward_terms(cfg=rcfg_ul, **common)
    assert "locked_action_l2" not in t_ul

    rcfg_lw = make_default_footstep_walk_reward_cfg(
        SuperMimicEnvCfgArgs(footstep_walk=True, lock_waist=True, locked_action_weight=-0.1),
        locked_ids=LOCKED_JOINT_IDS,
    )
    t_lw = footstep_walk_reward_terms(cfg=rcfg_lw, **common)
    assert "locked_action_l2" in t_lw
    exp_pen = torch.tensor([-rcfg_lw.dt * 0.1 * (0.25 + 1.0), 0.0])
    torch.testing.assert_close(t_lw["locked_action_l2"], exp_pen, atol=1e-6, rtol=0)
    torch.testing.assert_close(t_lw["total"], t_ul["total"] + t_lw["locked_action_l2"], atol=1e-6, rtol=0)
    (ga,) = torch.autograd.grad(t_lw["locked_action_l2"].sum(), a)
    assert float(ga[0, 13].item()) == pytest.approx(-rcfg_lw.dt * 0.1 * 1.0, abs=1e-6)
    assert float(ga[0, 14].item()) == pytest.approx(-rcfg_lw.dt * 0.1 * -2.0, abs=1e-6)
    unlocked = [i for i in range(29) if i not in set(LOCKED_JOINT_IDS)]
    assert float(ga[:, unlocked].abs().max()) == 0.0




