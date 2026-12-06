"""End-to-end integration test suite for Omni-Walk V2 (``free_walk``).

Covers:
  1. FreeVelocityCommand L-R symmetry, raw 3D sampling, agile jumps, and curriculum scaling.
  2. Elbow asymmetric soft upper limit (1.30 rad) & elbow_hyperext / arm_posture gradients.
  3. World-frame world_upright, torso_ang_vel_xy, waist_posture, and tilt_hinge gradients.
  4. Live GPU simulator vs AnalyticHeads.free_walk_reward numerical parity (< 2e-5 across all 22 terms).
  5. RandomVelocityImpulse + ReplayBuffer.window_mask(8) zero leakage of pushed transitions (unit + live GPU).
  6. LAFAN1 133 -> 170 WorldModel warm-start exact parity on logs/lafan1_paper_2gpu/ckpt_latest.pt.
  7. Full WorldModelTrainer + AMPTrainer + PolicyTrainer step (finite grads, dual impulse in imagine(),
     frozen AMP discriminator during BPTT, and continuous cosine curriculum).
  8. ONNX export [1,1395],[1,3] -> [1,29] parity (< 1e-5), deploy_config.json, and DeployCore + FreeVelGoalSource.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.deploy import export as deploy_export
from supermimic.deploy.core import (
    FREE_GOAL_DIM,
    DeployConfig,
    DeployCore,
    FreeVelGoalSource,
    OnnxPolicy,
    SafetyCfg,
)
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_free_walk_reward_cfg, make_env
from supermimic.envs.mdp.free_vel_commands import (
    FREE_CMD_DIM,
    VX_MAX,
    VX_MIN,
    VY_MAX,
    WZ_MAX,
    sample_free_velocity_commands,
)
from supermimic.envs.mdp.rewards import (
    FREE_WALK_REWARD_NAMES,
    TrackingRewardCfg,
    free_walk_reward_terms,
    get_free_walk_reward_tracker,
    joint_torque_constants,
)
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.imagination.rollout import imagine
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.amp import (
    AMP_FEAT_DIM,
    AMPCfg,
    AMPDiscriminator,
    AMPExpertBuffer,
    AMPTrainer,
    extract_amp_features,
)
from supermimic.policy.nets import (
    Critic,
    CriticCfg,
    Policy,
    PolicyCfg,
    warmstart_wm_from_mimic_ckpt,
)
from supermimic.training.schedule import FreeWalkCurriculumCfg, free_walk_curriculum_at
from supermimic.envs.lock_waist import full_joint_constants
from supermimic.world_model.heads import AnalyticHeads, compute_vel_step_error
from supermimic.envs.state_io import StateIO
from supermimic.world_model.state_spec import StateSpec, StateSpecCfg
from supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg

LAFAN_CKPT = Path("logs/lafan1_paper_2gpu/ckpt_latest.pt")
AMP_LIB_PATH = Path("data/library/amp_loco_v2.pt")
CUDA_OK = torch.cuda.is_available()


def _make_dummy_body_inputs(batch: int = 8, device: str = "cpu"):
    """Create differentiable synthetic body/state tensors matching TRACKED_BODIES (14 bodies)."""
    n_bodies = len(TRACKED_BODIES)
    anchor_idx = TRACKED_BODIES.index(ANCHOR_BODY)
    pos = torch.zeros(batch, n_bodies, 3, device=device)
    pos[:, :, 2] = 0.757
    pos[:, 3, 2] = 0.05  # left_ankle_roll_link
    pos[:, 6, 2] = 0.05  # right_ankle_roll_link
    quat = torch.zeros(batch, n_bodies, 4, device=device)
    quat[:, :, 0] = 1.0
    lin_vel = torch.zeros(batch, n_bodies, 3, device=device)
    ang_vel = torch.zeros(batch, n_bodies, 3, device=device)
    action = torch.zeros(batch, 29, device=device)
    prev_action = torch.zeros(batch, 29, device=device)
    joint_pos = torch.zeros(batch, 29, device=device)
    joint_vel = torch.zeros(batch, 29, device=device)
    soft_limits = torch.stack(
        [torch.full((29,), -2.0, device=device), torch.full((29,), 2.0, device=device)],
        dim=-1,
    )
    soft_limits[18, 1] = 1.30
    soft_limits[25, 1] = 1.30
    cmd_vel = torch.zeros(batch, 3, device=device)
    return dict(
        robot_body_pos_w=pos,
        robot_body_quat_w=quat,
        robot_body_lin_vel_w=lin_vel,
        robot_body_ang_vel_w=ang_vel,
        anchor_index=anchor_idx,
        action=action,
        prev_action=prev_action,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        soft_limits=soft_limits,
        cmd_vel=cmd_vel,
    )


# --------------------------------------------------------------------------- 1. FreeVelocityCommand sampling & symmetry


def test_free_velocity_command_symmetry_and_sampling():
    torch.manual_seed(0)
    n = 16384
    cmd, hold = sample_free_velocity_commands(n, cmd_scale=1.0, agile_prob=0.0, dt=0.02)
    assert cmd.shape == (n, FREE_CMD_DIM)
    assert hold.shape == (n,)
    assert torch.isfinite(cmd).all()

    # Exact paired L-R symmetry -> zero batch mean in vy and wz
    assert abs(float(cmd[:, 1].mean())) < 1e-6
    assert abs(float(cmd[:, 2].mean())) < 1e-6

    # Raw 3D box envelope (no Pi_F coupling shrinkage: corners approach full box bounds)
    assert float(cmd[:, 0].min()) >= VX_MIN - 1e-6
    assert float(cmd[:, 0].max()) <= VX_MAX + 1e-6
    assert float(cmd[:, 1].abs().max()) <= VY_MAX + 1e-6
    assert float(cmd[:, 2].abs().max()) <= WZ_MAX + 1e-6
    # Verify high-speed 2/3-axis samples exist beyond V1 Pi_F ellipsoid (vx > 1.1 and |wz| > 1.0 simultaneously)
    combo = (cmd[:, 0] > 1.0) & (cmd[:, 2].abs() > 1.0)
    assert int(combo.sum()) > 20, "expected unclipped raw 3D combinations (no Pi_F)"

    # Slice proportions: ~12% stand, ~38% pure 1-axis, ~50% 2/3-axis when agile_prob=0
    nz = (cmd.abs() > 1e-7).sum(dim=-1)
    frac_stand = float((nz == 0).float().mean())
    frac_1ax = float((nz == 1).float().mean())
    frac_23ax = float((nz >= 2).float().mean())
    assert 0.10 <= frac_stand <= 0.14, frac_stand
    assert 0.35 <= frac_1ax <= 0.41, frac_1ax
    assert 0.46 <= frac_23ax <= 0.54, frac_23ax

    # Hold time in [2.5, 5.0] s => [125, 250] steps at dt=0.02
    assert int(hold.min()) >= 125 and int(hold.max()) <= 250

    # Curriculum scaling
    cmd_half, _ = sample_free_velocity_commands(4096, cmd_scale=0.5, agile_prob=0.0, dt=0.02)
    assert float(cmd_half[:, 0].max()) <= 0.5 * VX_MAX + 1e-6
    assert float(cmd_half[:, 0].min()) >= 0.5 * VX_MIN - 1e-6
    assert float(cmd_half[:, 1].abs().max()) <= 0.5 * VY_MAX + 1e-6
    assert float(cmd_half[:, 2].abs().max()) <= 0.5 * WZ_MAX + 1e-6
    assert abs(float(cmd_half[:, 1].mean())) < 1e-6
    assert abs(float(cmd_half[:, 2].mean())) < 1e-6

    # Agile mid-episode step jumps (emergency stop + sign flip)
    prev = torch.tensor([[1.0, 0.4, 0.8]] * 4096, dtype=torch.float32)
    cmd_ag, hold_ag = sample_free_velocity_commands(
        4096, cmd_scale=1.0, agile_prob=0.15, prev_cmd_raw=prev, dt=0.02
    )
    flipped_ref = torch.tensor([-0.75, -0.4, -0.8])
    is_flipped = (cmd_ag - flipped_ref).abs().max(dim=-1).values < 1e-5
    assert int(is_flipped.sum()) > 250, f"expected ~10% agile sign flips, got {int(is_flipped.sum())}/4096"
    assert int(hold_ag[is_flipped].min()) >= 75 and int(hold_ag[is_flipped].max()) <= 150


# --------------------------------------------------------------------------- 2. Elbow cap & world-frame gradients


def test_elbow_hyperext_and_arm_posture_gradients():
    cfg = TrackingRewardCfg(free_walk=True)
    inp = _make_dummy_body_inputs(batch=6)

    # Below 1.30 rad -> elbow_hyperext == 0, grad == 0
    q_ok = torch.zeros(6, 29, requires_grad=True)
    with torch.no_grad():
        q_ok[:, 18] = torch.linspace(-0.5, 1.30, 6)
        q_ok[:, 25] = torch.linspace(-0.5, 1.30, 6)
    inp["joint_pos"] = q_ok
    t_ok = free_walk_reward_terms(**inp, cfg=cfg)
    assert torch.allclose(t_ok["elbow_hyperext"], torch.zeros(6), atol=1e-7)

    # Above 1.30 rad -> strictly negative reward & negative grad pushing elbow < 1.30
    q_hi = torch.zeros(6, 29, requires_grad=True)
    with torch.no_grad():
        q_hi[:, 18] = torch.tensor([1.35, 1.45, 1.57, 1.70, 1.85, 2.00])
        q_hi[:, 25] = torch.tensor([1.32, 1.40, 1.57, 1.65, 1.80, 1.95])
    inp["joint_pos"] = q_hi
    t_hi = free_walk_reward_terms(**inp, cfg=cfg)
    assert (t_hi["elbow_hyperext"] < 0.0).all()
    t_hi["elbow_hyperext"].sum().backward()
    assert q_hi.grad is not None
    assert (q_hi.grad[:, 18] < 0.0).all(), "gradient must push left elbow < 1.30"
    assert (q_hi.grad[:, 25] < 0.0).all(), "gradient must push right elbow < 1.30"
    # Non-elbow joints get zero gradient from elbow_hyperext
    non_elbow = [i for i in range(29) if i not in (18, 25)]
    assert torch.allclose(q_hi.grad[:, non_elbow], torch.zeros(6, len(non_elbow)))

    # arm_posture: shoulder_roll/yaw (1.0) & wrist (0.8) penalized more strongly than shoulder_pitch (0.08)
    inp_arm = _make_dummy_body_inputs(batch=1)
    q_arm = torch.zeros(1, 29, requires_grad=True)
    with torch.no_grad():
        q_arm[0, 15] = 0.2 + 0.5  # sh_pitch +0.5 from q0=0.2
        q_arm[0, 16] = 0.2 + 0.5  # sh_roll +0.5 from q0=0.2
        q_arm[0, 19] = 0.0 + 0.5  # wrist_roll +0.5 from q0=0.0
    inp_arm["joint_pos"] = q_arm
    t_arm = free_walk_reward_terms(**inp_arm, cfg=cfg)
    t_arm["arm_posture"].sum().backward()
    g_pitch = float(q_arm.grad[0, 15].abs())
    g_roll = float(q_arm.grad[0, 16].abs())
    g_wrist = float(q_arm.grad[0, 19].abs())
    assert g_roll > 10.0 * g_pitch and g_wrist > 8.0 * g_pitch, (g_pitch, g_roll, g_wrist)


def test_world_upright_and_torso_ang_vel_xy_gradients():
    cfg = TrackingRewardCfg(free_walk=True, w_tilt_hinge=-20.0)

    # Pure yaw rotation around Z must NOT reduce world_upright
    yaw = torch.tensor([0.0, 0.7, -1.5, 2.8])
    inp_yaw = _make_dummy_body_inputs(batch=4)
    q_yaw = torch.zeros(4, 4)
    q_yaw[:, 0] = torch.cos(0.5 * yaw)
    q_yaw[:, 3] = torch.sin(0.5 * yaw)
    inp_yaw["robot_body_quat_w"] = q_yaw[:, None, :].expand(4, len(TRACKED_BODIES), 4).clone()
    t_yaw = free_walk_reward_terms(**inp_yaw, cfg=cfg)
    expected_max = cfg.dt * cfg.w_world_upright * (0.35 + 0.45 + 0.25)
    assert torch.allclose(t_yaw["world_upright"], torch.full((4,), expected_max), atol=1e-6)
    assert torch.allclose(t_yaw["tilt_hinge"], torch.zeros(4), atol=1e-7)

    # Pitch tilt reduces world_upright and yields gradient back toward upright (pitch -> 0)
    pitch = torch.tensor([0.15, 0.30], requires_grad=True)
    inp_tilt = _make_dummy_body_inputs(batch=2)
    q_pitch = torch.stack(
        [torch.cos(0.5 * pitch), torch.zeros_like(pitch), torch.sin(0.5 * pitch), torch.zeros_like(pitch)],
        dim=-1,
    )
    inp_tilt["robot_body_quat_w"] = q_pitch[:, None, :].expand(2, len(TRACKED_BODIES), 4)
    t_tilt = free_walk_reward_terms(**inp_tilt, cfg=cfg)
    assert (t_tilt["world_upright"] < expected_max).all()
    assert t_tilt["tilt_hinge"][0].item() == pytest.approx(0.0, abs=1e-6)  # 0.15 < 0.21 knee
    assert t_tilt["tilt_hinge"][1].item() < -1e-3  # 0.30 > 0.21 knee
    (t_tilt["world_upright"] + t_tilt["tilt_hinge"]).sum().backward()
    assert pitch.grad is not None and (pitch.grad < 0.0).all()

    # torso_ang_vel_xy: penalizes torso body-frame roll/pitch angular velocity, ignores yaw wz
    inp_w = _make_dummy_body_inputs(batch=3)
    anchor_idx = inp_w["anchor_index"]
    # Rotate torso by 90 deg yaw so world X/Y maps to body Y/-X, testing body-frame projection
    q_90 = torch.tensor([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=torch.float32)
    inp_w["robot_body_quat_w"][:, anchor_idx, :] = q_90
    w_torso_w = torch.tensor(
        [
            [0.0, 0.0, 2.5],   # pure yaw -> zero penalty
            [1.2, 0.0, 0.0],   # world X -> torso -Y -> negative penalty
            [0.0, -0.8, 1.5],  # world Y -> torso +X -> negative penalty
        ],
        requires_grad=True,
    )
    ang_all = torch.zeros(3, len(TRACKED_BODIES), 3)
    ang_all[:, anchor_idx, :] = w_torso_w
    inp_w["robot_body_ang_vel_w"] = ang_all
    t_w = free_walk_reward_terms(**inp_w, cfg=cfg)
    assert abs(float(t_w["torso_ang_vel_xy"][0].detach())) < 1e-7
    assert float(t_w["torso_ang_vel_xy"][1].detach()) == pytest.approx(-cfg.dt * 0.35 * 1.2**2, abs=1e-6)
    assert float(t_w["torso_ang_vel_xy"][2].detach()) == pytest.approx(-cfg.dt * 0.35 * 0.8**2, abs=1e-6)
    t_w["torso_ang_vel_xy"].sum().backward()
    assert w_torso_w.grad is not None
    assert abs(float(w_torso_w.grad[0, 2])) < 1e-7  # zero yaw grad
    assert float(w_torso_w.grad[1, 0]) < 0.0        # pushes wx -> 0
    assert float(w_torso_w.grad[2, 1]) > 0.0        # pushes wy (-0.8) -> 0


@pytest.mark.parametrize("dt, flight_weight, alternate_weight", [(0.02, -2.0, -0.5), (0.01, -3.0, -0.75)])
def test_free_foot_rewards(dt, flight_weight, alternate_weight):
    args = SuperMimicEnvCfgArgs(
        free_walk=True, free_flight_weight=flight_weight,
        free_alternate_support_weight=alternate_weight, free_support_lag_steps=7,
    )
    cfg = make_default_free_walk_reward_cfg(args)
    cfg.dt = dt
    assert cfg.free_support_lag_steps == 7 and cfg.w_base_z_vel == -0.5
    assert cfg.max_step_reward == pytest.approx(dt * (5.05 + abs(alternate_weight)))
    # Flight, double support, two swaps, two holds, standing in flight and on one foot.
    z = torch.tensor([[.14, .14], [0, 0], [0, .14], [.14, 0], [0, .14], [.14, 0], [.14, .14], [0, .14]])
    prev = torch.tensor([1., 1., -1., 1., 1., -1., 1., -1.])
    inp = _make_dummy_body_inputs(batch=len(z))
    inp["robot_body_pos_w"][:, [3, 6], 2] = z + 0.035
    inp["cmd_vel"][:6] = torch.tensor([[.8, 0, 0], [0, .3, 0], [-.5, 0, 0], [0, 0, .6], [.8, 0, 0], [0, -.3, 0]])
    terms = free_walk_reward_terms(**inp, cfg=cfg, lagged_support_diff=prev)
    c_l, c_r = torch.sigmoid((.020 - z) / .005).unbind(-1)
    moving = torch.tensor([1.] * 6 + [0.] * 2)
    torch.testing.assert_close(terms["free_flight"], dt * flight_weight * moving * (1 - c_l) * (1 - c_r))
    torch.testing.assert_close(terms["free_alternate_support"], dt * alternate_weight * moving * (c_l - c_r) * prev)
    assert terms["free_flight"][0] < terms["free_flight"][1] < 0
    assert (terms["free_alternate_support"][2:4] > 0).all()
    assert (terms["free_alternate_support"][4:6] < 0).all()
    assert len(FREE_WALK_REWARD_NAMES) == 22 and set(terms) == {*FREE_WALK_REWARD_NAMES, "total"}
    torch.testing.assert_close(terms["total"], sum(terms[k] for k in FREE_WALK_REWARD_NAMES))
    assert not free_walk_reward_terms(**inp, cfg=cfg)["free_alternate_support"].any()


def test_free_foot_reward_gradients_in_soft_contact_band():
    cfg = TrackingRewardCfg(free_walk=True)
    inp = _make_dummy_body_inputs(batch=1)
    inp["cmd_vel"][:, 0] = 0.8
    pos = inp["robot_body_pos_w"]
    pos[:, [3, 6], 2] = torch.tensor([0.052, 0.058])
    pos.requires_grad_()
    prev = torch.tensor([-0.7], requires_grad=True)
    terms = free_walk_reward_terms(**inp, cfg=cfg, lagged_support_diff=prev)
    flight_grad, = torch.autograd.grad(terms["free_flight"].sum(), pos, retain_graph=True)
    alt_grad, prev_grad = torch.autograd.grad(terms["free_alternate_support"].sum(), (pos, prev))
    assert all(g.isfinite().all() for g in (flight_grad, alt_grad, prev_grad))
    assert (flight_grad[0, [3, 6], 2] < 0).all()
    assert alt_grad[0, 3, 2] < 0 < alt_grad[0, 6, 2] and prev_grad.item() < 0


# --------------------------------------------------------------------------- 3. ReplayBuffer history and push mask


@pytest.mark.parametrize("lag", [1, 15, 23])
def test_replay_support_history_across_wrap_and_reset(monkeypatch, lag):
    # The oldest surviving slot can sit in the middle of a long episode,
    # with newer same-episode rows behind it.
    capacity = 20
    buf = ReplayBuffer(2, capacity, 71, 29, 41, "cpu", free_walk=True, support_lag_steps=lag)
    envs = torch.arange(2)
    a, s, xi = torch.zeros(2, 29), torch.zeros(2, 71), torch.zeros(2, 41)
    for t in range(36):
        terminal = (envs == 0) & (t == 24)
        first = (t == 0) | ((envs == 0) & (t == 25))
        diff = (envs + t + 1).float() / 50
        buf.add(
            envs, s, a, a, xi, s[:, 0], s[:, 0], torch.full_like(envs, t), envs, terminal, first,
            support_diff=diff if t != 33 else None,
        )
        buf.end_episode(envs[terminal])

    e = torch.tensor([0, 0, 0, 1, 1])
    t = torch.tensor([23, 25, 35, 20, 35])

    def select(mask, n):
        assert n == len(t) and mask[e, t % capacity].all()
        return e, t % capacity

    monkeypatch.setattr(buf, "_sample_from_mask", select)
    batch = buf.sample_starts(n=len(t), hist=2)
    frames = t + torch.arange(1 - lag, 1)[:, None]
    earliest = torch.where((e == 0) & (t >= 25), 25, 16)
    expected = torch.where((frames >= earliest) & (frames != 33), (e + frames + 1) / 50, 0.)
    torch.testing.assert_close(batch.support_history, expected)
    assert buf.support_diff.shape == (2, capacity)


def test_replay_buffer_window_mask_zero_push_leakage():
    E, T = 4, 32
    buf = ReplayBuffer(E, T, 71, 29, 41, device="cpu", free_walk=True)
    ids = torch.arange(E)
    s = torch.zeros(E, 71)
    a = torch.zeros(E, 29)
    xi = torch.zeros(E, 41)
    fr = torch.zeros(E, dtype=torch.long)
    cl = torch.zeros(E, dtype=torch.long)

    r = torch.zeros(E)
    d = torch.zeros(E)

    # Write 24 steps; mark env 0 pushed at t=10, env 1 pushed at t=5 and t=18
    for step in range(24):
        pushed = torch.zeros(E, dtype=torch.bool)
        if step == 10:
            pushed[0] = True
        if step in (5, 18):
            pushed[1] = True
        buf.add(
            ids,
            s=s + step,
            a=a,
            a_exec=a,
            xi=xi,
            r=r,
            done=d,
            frame=fr + step,
            clip=cl,
            terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.full((E,), step == 0, dtype=torch.bool),
            pushed=pushed,
        )

    m8 = buf.window_mask(8)
    # Env 0 pushed at t=10: windows starting at t in [3..10] cross transition 10 -> MUST be False.
    # Window starting at t=2 uses transitions 2..9 (ends at s_10 pre-push) -> True.
    # Window starting at t=11 uses transitions 11..18 (recovery after push) -> True.
    assert bool(m8[0, 2]) is True
    for t_bad in range(3, 11):
        assert bool(m8[0, t_bad]) is False, f"window starting at t={t_bad} leaked pushed transition t=10"
    assert bool(m8[0, 11]) is True

    # Sample 512 windows of length 8 and verify ZERO pushed transitions in any window
    w8 = buf.sample_windows(512, 8)
    # Verify every True slot in m8 has pushed==False over all offsets 0..7
    e_ok, t_ok = m8.nonzero(as_tuple=True)
    for j in range(8):
        assert not bool(buf.pushed[e_ok, (t_ok + j) % T].any())
    assert w8.states.shape == (9, 512, 71)
    # Also check window_mask(1) used by AMPTrainer
    m1 = buf.window_mask(1)
    assert bool(m1[0, 10]) is False
    assert bool(m1[0, 9]) is True and bool(m1[0, 11]) is True
    assert bool(m1[1, 5]) is False and bool(m1[1, 18]) is False

    # Ring wrap-around clears stale pushed=True flags when overwritten with pushed=None/False
    for step in range(24, 56):
        buf.add(
            ids,
            s=s + step,
            a=a,
            a_exec=a,
            xi=xi,
            r=r,
            done=d,
            frame=fr + step,
            clip=cl,
            terminal=torch.zeros(E, dtype=torch.bool),
            ep_start=torch.zeros(E, dtype=torch.bool),
            pushed=None,
        )
    assert not bool(buf.pushed.any()), "ring overwrite must clear stale pushed flags"


# --------------------------------------------------------------------------- 4. LAFAN1 133 -> 170 WM warm-start parity


@pytest.mark.skipif(not LAFAN_CKPT.exists(), reason="LAFAN1 base checkpoint not present")
def test_lafan1_wm_133_to_170_warmstart_exact_parity():
    ck = torch.load(LAFAN_CKPT, map_location="cpu", weights_only=False)
    fk = G1Kinematics(load_g1_model(), device="cpu")
    q0 = torch.zeros(29)
    soft = torch.stack([torch.full((29,), -2.0), torch.full((29,), 2.0)], dim=-1)
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, q0, TrackingRewardCfg())

    wm_133 = WorldModel(WorldModelCfg(omni_walk=False, state_spec=StateSpecCfg(omni_walk=False)), heads, "cpu")
    wm_133.load_state_dict(ck["wm"])
    wm_133.eval()

    wm_170 = WorldModel(WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True)), heads, "cpu")
    info = warmstart_wm_from_mimic_ckpt(wm_170, LAFAN_CKPT)
    wm_170.eval()
    assert info["wm_layers"] > 0

    torch.manual_seed(42)
    B = 16
    s = torch.randn(B, 71) * 0.1
    s[:, 2] = 0.76
    s[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    a = torch.randn(B, 29) * 0.2
    a_prev = torch.randn(B, 29) * 0.2

    mu = torch.rand(B, 1) * 0.8 + 0.3
    enc_bias = torch.randn(B, 29) * 0.005
    com = torch.randn(B, 3) * 0.02
    xi_133 = torch.cat([mu, enc_bias, com], dim=-1)
    assert xi_133.shape == (B, 33)

    # Construct equivalent 41-D xi matching normalized mu (133 scale 0.45 vs 170 scale 0.50), bias, com;
    # new channels sit at xi_offset (0 after normalize_xi).
    spec_133 = wm_133.spec
    spec_170 = wm_170.spec
    xi_170 = spec_170.xi_offset[None].expand(B, -1).clone()
    mu_norm = (mu - spec_133.xi_offset[0]) / spec_133.xi_scale[0]
    mu_170 = spec_170.xi_offset[0] + mu_norm * spec_170.xi_scale[0]
    xi_170[:, 0:1] = mu_170
    xi_170[:, 1:2] = mu_170
    xi_170[:, 8:37] = enc_bias
    xi_170[:, 37:40] = com
    assert xi_170.shape == (B, 41)

    with torch.no_grad():
        s_next_133 = wm_133.step(s, a, xi_133)
        s_next_170 = wm_170.step(s, a, xi_170, prev_action=a_prev)
        tf = torch.randn(B, 2) * 0.1
        t_133 = wm_133.term_head(tf)
        t_170 = wm_170.term_head(tf)

    wm_diff = float((s_next_133 - s_next_170).abs().max())
    term_diff = float((t_133 - t_170).abs().max())
    assert wm_diff < 1e-5, f"WM 133->170 warm-start mismatch: {wm_diff}"
    assert term_diff == 0.0, f"TerminationHead warm-start mismatch: {term_diff}"


# --------------------------------------------------------------------------- 5. Curriculum schedule continuity


def test_free_walk_curriculum_schedule():
    cfg = FreeWalkCurriculumCfg()
    T = 60_000
    s0 = free_walk_curriculum_at(0, T, cfg)
    s1 = free_walk_curriculum_at(15_000, T, cfg)
    s2 = free_walk_curriculum_at(33_000, T, cfg)
    s3 = free_walk_curriculum_at(60_000, T, cfg)

    assert s0.phase == 1 and s0.w_amp == pytest.approx(1.0) and s0.cmd_scale == pytest.approx(0.50)
    assert s0.push_scale == pytest.approx(0.0) and s0.imag_push_prob == pytest.approx(0.0)
    assert s0.mu_range == (0.35, 1.25)

    assert s1.phase == 2 and s1.w_amp == pytest.approx(1.0) and s1.cmd_scale == pytest.approx(0.75)
    assert s1.agile_prob == pytest.approx(0.0) and s1.push_scale == pytest.approx(0.0)
    assert s1.mu_range == (0.25, 1.35)

    assert free_walk_curriculum_at(24_000, T, cfg).w_amp == pytest.approx(0.60)
    assert s2.phase == 3 and s2.w_amp == pytest.approx(0.20) and s2.cmd_scale == pytest.approx(1.0)
    assert s2.agile_prob == pytest.approx(0.15) and s2.push_scale == pytest.approx(0.35)
    assert s2.imag_push_prob == pytest.approx(0.12) and s2.mu_range == (0.20, 1.35)

    assert s3.phase == 3 and s3.w_amp == pytest.approx(0.20) and s3.cmd_scale == pytest.approx(1.0)
    assert s3.push_scale == pytest.approx(1.0) and s3.imag_push_prob == pytest.approx(0.35)


# --------------------------------------------------------------------------- 6. Live GPU env: elbow cap, sim-vs-heads parity, push mask, and full trainers


@pytest.mark.skipif(not CUDA_OK, reason="CUDA required for live mjlab GPU env tests")
def test_live_gpu_free_walk_env_parity_push_and_trainers():
    device = "cuda:0"
    n_envs = 8
    env_args = SuperMimicEnvCfgArgs(
        npz_files=[],
        num_envs=n_envs,
        free_walk=True,
        rough_flat=True,
        waist_coupling=True,
        waist_roll_range=0.72,
        unitree_hip_roll_effort=True,
        tilt_hinge_weight=-20.0,
        joint_torque_weight=-0.02,
        joint_vel_hinge_weight=-0.05,
        free_push_enabled=True,
        elbow_soft_upper=1.30,
        stand_pelvis_z=0.757,
        replay_capacity=64,
    )
    rcfg = make_default_free_walk_reward_cfg(env_args, locked_ids=())
    env_args.free_walk_reward_cfg = rcfg
    env = make_env(env_args, device=device)

    try:
        robot = env.scene["robot"]
        # Verify elbow soft upper cap = 1.30 rad
        names = [n.split("/")[-1] for n in robot.joint_names]
        l_elb, r_elb = names.index("left_elbow_joint"), names.index("right_elbow_joint")
        assert l_elb == 18 and r_elb == 25
        assert torch.allclose(
            robot.data.soft_joint_pos_limits[:, [18, 25], 1],
            torch.full((n_envs, 2), 1.30, device=device),
            atol=1e-6,
        )
        assert float(robot.data.soft_joint_pos_limits[0, 18, 0]) < -0.5  # lower limit stayed nominal

        fk = G1Kinematics(load_g1_model(), device=device)
        q0_full, soft_full = full_joint_constants(robot)
        assert float(soft_full[18, 1]) == pytest.approx(1.30, abs=1e-6)
        assert float(soft_full[25, 1]) == pytest.approx(1.30, abs=1e-6)
        from supermimic.config import EnvCfg

        ec = EnvCfg()
        pd = joint_torque_constants(
            ec.joint_torque_jw,
            ec.joint_torque_jw_default,
            device,
            unitree_hip_roll_effort=True,
        )
        heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full, rcfg, pd=pd)
        state_io = StateIO(env)
        cmd = env.command_manager.get_term("motion")
        recorder = env.recorder_manager.get_term("replay")
        push_ev = env._sm_velocity_impulse
        push_ev.set_push_scale(0.0)  # disable push first for exact sim-vs-heads parity check

        obs, _ = env.reset()
        assert obs["policy"].shape == (n_envs, 15 * 93)
        assert obs["goal"].shape == (n_envs, 3)

        # Exercise the full lag twice, including partial manual and automatic resets.
        cmd.forced_cmd_raw = torch.tensor(
            [[0.8, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.6], [0.0, 0.0, 0.0]] * 2,
            device=device,
            dtype=torch.float32,
        )
        tracker = get_free_walk_reward_tracker(env, "motion", rcfg, TRACKED_BODIES)
        torch.manual_seed(7)
        buf = recorder.buffer
        env_ids = torch.arange(n_envs, device=device)
        lag = rcfg.free_support_lag_steps
        assert lag == 15
        history = [torch.zeros(n_envs, device=device) for _ in range(lag)]
        # Give lateral, turning and standing robots the same clear single-support poses.
        # Small random actions from a grounded reset can leave both feet planted.
        stand = torch.zeros(3, 71, device=device)
        stand[:, 2] = rcfg.stand_pelvis_z
        stand[:, 3] = 1
        stand[:, 7:36] = q0_full
        bend = torch.tensor([-0.45, 0.95, -0.50], device=device)
        left = [7 + names.index(f"left_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch")]
        right = [7 + names.index(f"right_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch")]
        max_alt = 0.0
        for step_i in range(2 * lag + 5):
            single_support = stand.clone()
            single_support[:, left if (step_i // lag) % 2 else right] += bend
            state_io.write(env_ids[1:4], single_support)
            if step_i == lag + 3:
                env.reset(env_ids=env_ids[:1])
                for row in history:
                    row[0] = 0
            if step_i == lag + 5:
                env.episode_length_buf[1] = env.max_episode_length
            slot = buf.ptr.clone()
            prev_support = tracker.support_diff.clone()
            lagged = history.pop(0)
            a = torch.randn(n_envs, 29, device=device) * 0.15
            obs, rew, term, trunc, _ = env.step(a)
            torch.testing.assert_close(buf.support_diff[env_ids, slot], prev_support)
            if step_i == lag + 5:
                assert trunc[1] and buf.terminal[1, (slot[1] + 1) % buf.T]
            cached = tracker.evaluate()
            assert tracker.evaluate() is cached
            torch.testing.assert_close(cached["total"], rew, atol=2e-5, rtol=0)
            alive = ~(term | trunc)
            terminal_slot = (slot + 1) % buf.T
            reached_support = torch.where(alive, tracker.support_diff, buf.support_diff[env_ids, terminal_slot])
            expected_alt = rcfg.w_free_alternate_support * rcfg.dt * reached_support * lagged
            torch.testing.assert_close(cached["free_alternate_support"], expected_alt)
            assert tracker.support_diff[3] == 0
            if alive.any():
                # mjlab refreshes FK after RewardManager runs. Compare sim and heads on
                # that same fresh state, with the lagged values from the completed steps.
                sim_terms = tracker.evaluate(update_state=False)
                s_now = state_io.read()
                trib = getattr(env, "_sm_tribology", None)
                rough_amp = trib.roughness_amp if trib is not None else None
                a_now = env.action_manager.action
                a_prev_now = env.action_manager.prev_action
                a_pp_now = tracker.prev_prev_action
                head_terms = heads.free_walk_reward(
                    s_now,
                    a_now,
                    a_prev_now,
                    cmd_vel=cmd.cmd_vel,
                    walk_mask=cmd.walk_mask,
                    ema_vel_err=cmd.ema_vel_err,
                    prev_prev_action=a_pp_now,
                    roughness_amp=rough_amp,
                    lagged_support_diff=lagged,
                )
                for k in (*FREE_WALK_REWARD_NAMES, "total"):
                    d = float((sim_terms[k][alive] - head_terms[k][alive]).abs().max())
                    assert d < 2e-5, f"sim vs AnalyticHeads mismatch on {k}: {d:.2e}"
                max_alt = max(max_alt, float(sim_terms["free_alternate_support"][alive].abs().max()))
            assert tracker.evaluate() is cached
            for row in history:
                row[~alive] = 0
            history.append(tracker.support_diff.clone())
        assert max_alt > 2e-5
        start = buf.sample_starts(32, 15)

        # Now test live RandomVelocityImpulse + ReplayBuffer.window_mask(8) zero leakage
        push_ev.set_push_scale(1.0)
        push_ev.steps_until_push[:] = 500
        push_ev.steps_until_push[:4] = 2  # trigger impulse on envs 0..3 on step 2
        saw_push = False
        for _ in range(18):
            a = torch.randn(n_envs, 29, device=device) * 0.05
            env.step(a)
            if bool(env._sm_push_step_mask.any()):
                saw_push = True
        assert saw_push, "RandomVelocityImpulse did not fire"
        assert bool(buf.pushed.any()), "ReplayRecorder did not record pushed=True in buffer"

        m8 = buf.window_mask(8)
        assert bool(m8.any()), "expected valid non-pushed k=8 windows"
        # Verify EVERY True slot (e, t) in window_mask(8) has pushed[e, (t+j)%T] == False for all j in 0..7
        e_idx, t_idx = m8.nonzero(as_tuple=True)
        for j in range(8):
            tj = (t_idx + j) % buf.T
            assert not bool(buf.pushed[e_idx, tj].any()), f"window_mask(8) leaked pushed frame at offset j={j}"

        # Full WorldModelTrainer + AMPTrainer + PolicyTrainer step (with dual impulse & frozen AMP disc)
        wm_cfg = WorldModelCfg(omni_walk=True, state_spec=StateSpecCfg(omni_walk=True))
        wm = WorldModel(wm_cfg, heads, device)
        p_cfg = PolicyCfg(free_walk=True)
        assert p_cfg.goal_dim == 3 and p_cfg.history == 15
        policy = Policy(p_cfg).to(device)
        assert not hasattr(policy, "encoders") or len(policy.encoders) == 0
        assert policy.decoder.mlp.net[0].in_features == 1414
        c_cfg = CriticCfg(free_walk=True)
        critic = Critic(c_cfg, pcfg=p_cfg).to(device)
        assert critic.mlp.net[0].in_features == 123

        amp_cfg = AMPCfg(batch_size=32, batches_per_update=2)
        amp_disc = AMPDiscriminator(amp_cfg).to(device)
        if AMP_LIB_PATH.exists():
            amp_exp = AMPExpertBuffer(AMP_LIB_PATH, device=device)
        else:
            amp_exp = AMPExpertBuffer(
                device=device,
                phi_t=torch.randn(128, AMP_FEAT_DIM),
                phi_tp1=torch.randn(128, AMP_FEAT_DIM),
            )
        amp_trainer = AMPTrainer(amp_disc, amp_exp, amp_cfg)
        wm_trainer = WorldModelTrainer(wm, lib=None, cfg=WMTrainerCfg(window=4, batch_size=32, batches_per_update=2, compile=None))
        pi_trainer = PolicyTrainer(
            wm,
            policy,
            critic,
            lib=None,
            cfg=PolicyTrainerCfg(
                free_walk=True,
                horizon=12,
                batch_size=16,
                compile=None,
                critic_epochs=1,
            ),
            default_joint_pos=q0_full,
            amp_disc=amp_disc,
        )

        # Ensure enough rows for history=15 starts
        for _ in range(12):
            env.step(torch.randn(n_envs, 29, device=device) * 0.05)

        m_wm = wm_trainer.update(buf)
        assert all(np.isfinite(v) for v in m_wm.values()), m_wm

        def _fk_ankle_z(states: torch.Tensor) -> torch.Tensor:
            b = wm.heads.robot_bodies(states)
            al, ar = int(wm.heads.ankle_indices[0]), int(wm.heads.ankle_indices[1])
            return torch.stack([b["pos"][..., al, 2], b["pos"][..., ar, 2]], dim=-1)

        m_amp = amp_trainer.update(buf, _fk_ankle_z, q0_full)
        assert all(np.isfinite(v) for v in m_amp.values()), m_amp

        # Check the first imagined step against the replay seed, then follow a
        # predicted support value through a full lag on the autograd graph.
        predicted_support = []
        first_terms = []

        def record_step(*args, **kwargs):
            result = pi_trainer.step_fn(*args, **kwargs)
            if not predicted_support:
                first_terms.append(result[2])
            predicted_support.append(result[-1])
            return result

        torch.manual_seed(123)
        ro_nopush = imagine(
            wm, policy, None, start, horizon=lag + 1, obs_noise=False, step_fn=record_step,
            free_walk=True, default_joint_pos=q0_full, amp_disc=amp_disc, w_amp=0.8,
            imag_push_prob=0.0, push_scale=0.0,
        )
        s1 = ro_nopush.states[1]
        ema1 = 0.92 * start.ema_vel_err + 0.08 * compute_vel_step_error(s1, start.cmd_raw)
        expected = heads.free_walk_reward(
            s1, ro_nopush.actions[0], start.prev_action, cmd_vel=start.cmd_raw, ema_vel_err=ema1,
            prev_prev_action=start.prev_prev_action, roughness_amp=start.xi[:, 5],
            lagged_support_diff=start.support_history[0],
        )
        torch.testing.assert_close(
            first_terms[0], torch.stack([expected[k] for k in FREE_WALK_REWARD_NAMES]), atol=2e-5, rtol=0,
        )
        assert expected["free_alternate_support"].abs().max() > 2e-5
        grad, = torch.autograd.grad(ro_nopush.rewards[-1].sum(), predicted_support[0])
        torch.testing.assert_close(grad, rcfg.w_free_alternate_support * rcfg.dt * predicted_support[-1])
        assert grad.abs().max() > 0

        # Verify the dual impulse changes imagined velocities/observations.
        torch.manual_seed(123)
        ro_push = imagine(
            wm, policy, None, start, horizon=lag + 1, obs_noise=False,
            free_walk=True, default_joint_pos=q0_full, amp_disc=amp_disc, w_amp=0.8,
            imag_push_prob=1.0, push_scale=1.0,
        )
        vel_diff = float((ro_push.states[:, :, 36:42] - ro_nopush.states[:, :, 36:42]).detach().abs().max())
        assert vel_diff > 0.25, f"dual impulse did not perturb imagined velocity (max diff={vel_diff})"
        assert "amp_style" in ro_push.reward_terms and ro_push.reward_terms["amp_style"] > 0.0

        # Snapshot AMP disc weights before PolicyTrainer.update -> must stay strictly frozen!
        amp_before = {k: v.detach().clone() for k, v in amp_disc.state_dict().items()}
        pi_trainer.set_curriculum(w_amp=0.8, push_scale=1.0, imag_push_prob=0.5)
        m_pi = pi_trainer.update(buf)
        assert all(np.isfinite(v) for v in m_pi.values()), m_pi
        assert m_pi["policy_grad_norm"] > 0
        assert {"imag_r/free_flight", "imag_r/free_alternate_support"} <= m_pi.keys()
        for k, v0 in amp_before.items():
            assert torch.equal(amp_disc.state_dict()[k], v0), f"AMP disc param {k} mutated during PolicyTrainer.update!"
    finally:
        env.close()


# --------------------------------------------------------------------------- 7. ONNX export + DeployCore + FreeVelGoalSource


@pytest.mark.skipif(not CUDA_OK, reason="CUDA required for deploy_export.config cross-check env")
def test_free_walk_onnx_export_and_deploy_core(tmp_path: Path):
    torch.manual_seed(0)
    tcfg = TrainConfig(free_walk=True)
    assert tcfg.free_walk and tcfg.policy.free_walk and tcfg.policy.goal_dim == 3 and tcfg.policy.history == 15
    assert tcfg.world_model.omni_walk is True

    policy = Policy(tcfg.policy).eval()
    ckpt_path = tmp_path / "free_walk_test.pt"
    torch.save(
        {
            "iteration": 10,
            "policy": policy.state_dict(),
            "config": dataclasses.asdict(tcfg),
        },
        ckpt_path,
    )

    out_dir = tmp_path / "export_bundle"
    deploy_export.config(
        ckpts=(str(ckpt_path),),
        device="cuda:0",
        out_root=out_dir,
        deploy_table=None,
    )
    tag = deploy_export.ckpt_tag(str(ckpt_path))
    cfg_path = out_dir / tag / "deploy_config.json"
    assert cfg_path.exists()
    raw_json = json.loads(cfg_path.read_text())
    assert raw_json["free_walk"] is True
    assert raw_json["omni_walk"] is False
    assert raw_json["obs_history"] == 15
    assert raw_json["goal_dim"] == 3
    assert raw_json["elbow_soft_upper"] == pytest.approx(1.30)

    onnx_res = deploy_export.onnx(
        ckpts=(str(ckpt_path),),
        out_root=out_dir,
        deploy_table=None,
        allow_reference_fallback=True,
    )
    info = onnx_res[tag]
    assert info["free_walk"] is True
    assert info["inputs"] == [("obs", [1, 1395], 1), ("goal", [1, 3], 1)]
    assert info["outputs"] == [("action", [1, 29], 1)]
    assert info["ir_version"] <= 9
    assert info["random"]["max_abs_diff"] < 1e-5

    # Load DeployConfig + OnnxPolicy + FreeVelGoalSource + DeployCore
    dcfg = DeployConfig.load(cfg_path)
    assert dcfg.free_walk and not dcfg.omni_walk and dcfg.obs_history == 15 and dcfg.goal_dim == FREE_GOAL_DIM
    l_elb = dcfg.joint_names.index("left_elbow_joint")
    r_elb = dcfg.joint_names.index("right_elbow_joint")
    assert dcfg.soft_upper[l_elb] == pytest.approx(1.30, abs=1e-6)
    assert dcfg.soft_upper[r_elb] == pytest.approx(1.30, abs=1e-6)

    src = FreeVelGoalSource(dcfg)
    onnx_pol = OnnxPolicy(info["path"], threads=1)
    core = DeployCore(dcfg, onnx_pol, src, SafetyCfg())
    assert core.is_vel_mode is True

    q = dcfg.default_joint_pos.copy()
    dq = np.zeros(29, dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    gyro = np.zeros(3, dtype=np.float64)
    core.reset(0)

    # Normal walk command + clipping of out-of-range joystick
    r1 = core.step(q, dq, gyro, quat, advance=True, cmd_vel=np.array([2.5, -1.5, 3.0]))
    assert r1.abort is None and not r1.done
    assert r1.cmd_vel is not None
    assert np.allclose(r1.cmd_vel, np.array([1.40, -0.60, 1.60]), atol=1e-6)
    assert np.isfinite(r1.action).all() and r1.q_target.shape == (29,)

    # Stop ramp smooth decay to zero
    src.request_stop_ramp(duration_s=0.4)
    assert src.stopping
    last_r = r1
    for _ in range(25):
        last_r = core.step(q, dq, gyro, quat, advance=True, cmd_vel=np.array([1.0, 0.0, 0.0]))
    assert src.stop_done
    assert last_r.done is True
    assert np.allclose(last_r.cmd_vel, np.zeros(3), atol=1e-6)

    # Yaw spin-out guard triggers after > max_yaw_err_s with large |wz - wz_cmd|
    core.reset(0)
    aborted = None
    for _ in range(15):
        rr = core.step(q, dq, np.array([0.0, 0.0, 4.5]), quat, advance=True, cmd_vel=np.array([0.0, 0.0, 0.0]))
        if rr.abort is not None:
            aborted = rr.abort
            break
    assert aborted is not None and "yaw" in aborted.lower()
