"""Phase 2 recurrent inference, safety fallback and sensor parity."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from supermimic.planner.dcm_dcbf_qp import DCMFootstepQP
from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.ego_grid import LocalEgoGridBuilder, make_ego_intent_np
from supermimic.planner.ego_sampler_np import PlanKStep
from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
from supermimic.planner.hybrid_planner import HybridFootstepPlanner, HybridPlannerCfg
from supermimic.planner.types import (
    FOOT_LEFT,
    FOOT_RIGHT,
    G1_NOMINAL_STANCE_WIDTH,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    FootstepTarget,
    local_to_world_pose_np,
)


class RecordingTeacher:
    obs_dim = 40

    def __init__(self, left=False):
        self.left = left
        self.inputs = []

    def forward_raw(self, *inputs):
        grid = inputs[0]
        self.inputs.append(tuple(x.copy() for x in inputs))
        raw = np.zeros((*grid.shape[:-3], 166), dtype=np.float32)
        raw[..., 3:75] = np.tile(physical_to_pretanh_np(np.array([0.22, 0.245, 0.0, 0.42])), 18)
        raw[..., 147:165] = -10
        raw[..., -1] = 1.0 if self.left else -1.0
        return raw, inputs[-1] + 1


@pytest.mark.parametrize("local,left", [(False, False), (True, True)])
def test_teacher_recurrent_lifecycle(local, left):
    actor = RecordingTeacher(left=left)
    planner = HybridFootstepPlanner(teacher=actor, cfg=HybridPlannerCfg())
    pl, pr = np.array([0.0, 0.12, 0.0]), np.array([0.0, -0.12, 0.0])
    intent = (
        make_ego_intent_np(mode="goal", local_goal_xy=(2.0, 0.0), local_goal_yaw=0.15)
        if local
        else make_ego_intent_np(v_x=0.5)
    )
    planner.set_ego_intent(intent)
    mode = planner.choose_initial_swing_mode(pl, 0.0, pr, 0.0)
    assert mode == (MODE_LEFT_SWING if left else MODE_RIGHT_SWING)
    assert len(actor.inputs) == 1
    _, _, intent_rows, delta, previous, h = actor.inputs[0]
    np.testing.assert_array_equal(intent_rows[:, :2], [intent[:2], intent[:2]])
    np.testing.assert_allclose(delta, [[0, 0, 0], [0, -0.24, 0]])
    assert not previous.any() and not h.any()

    plan = planner.plan_step(mode, pl, 0.0, pr, 0.0, step_id=1, t_now=0.0)
    assert len(actor.inputs) == 1
    assert plan.steps[0].foot == (FOOT_LEFT if left else FOOT_RIGHT)
    assert len(plan.steps) >= 4
    planner.plan_step(mode, pl, 0.0, pr, 0.0, step_id=1, phi=0.2, t_now=0.02)
    assert len(actor.inputs) == 1
    planner.plan_step(
        mode,
        pl,
        0.0,
        pr,
        0.0,
        step_id=1,
        phi=0.4,
        t_now=0.15,
        force_replan=True,
        teacher_step_delta=np.array([2.0, 1.0, 0.3]),
    )
    _, _, _, delta, previous, h = actor.inputs[-1]
    assert not delta.any()
    assert previous[24] == 1
    assert np.all(h == 1)
    before_switch = [x.copy() for x in planner._prev_committed_steps]
    if left:
        pl = before_switch[0].pos
    else:
        pr = before_switch[0].pos
    mode = MODE_RIGHT_SWING if left else MODE_LEFT_SWING
    shift = np.array([0.22, 0.24 if left else -0.24, 0.01], dtype=np.float32)
    planner.plan_step(mode, pl, 0.0, pr, 0.0, step_id=2, t_now=0.5, teacher_step_delta=shift)
    _, _, _, delta, previous, h = actor.inputs[-1]
    np.testing.assert_array_equal(delta, shift)
    expected_history = PlanKStep(tuple(before_switch[1:])).encode_history(
        pl if left else pr,
        0.0,
        FOOT_RIGHT if left else FOOT_LEFT,
    )
    np.testing.assert_allclose(previous, expected_history)
    assert np.all(h == 2)

    planner.reset_runtime_state()
    planner.set_ego_intent(intent)
    planner.choose_initial_swing_mode(pl, 0.0, pr, 0.0)
    assert not actor.inputs[-1][-1].any()


def _reference_steps():
    steps = []
    p = np.zeros(3)
    yaw = 0.0
    for i in range(6):
        foot = FOOT_RIGHT if i % 2 == 0 else FOOT_LEFT
        p, yaw = local_to_world_pose_np(
            np.array([0.18, -0.24 if i % 2 == 0 else 0.24, 0]), 0.0, p, yaw
        )
        steps.append(FootstepTarget(foot, p, yaw, step_duration=0.42, ds_duration=0.04))
    return steps


def test_tail_reconnect_and_dual_esdf_infeasibility():
    planner = HybridFootstepPlanner(teacher=RecordingTeacher())
    ref = _reference_steps()
    head = [s.copy() for s in ref[:4]]
    head[-1].pos += np.array([0.04, 0.02, 0.0])
    tail = planner._reconnect_teacher_tail(
        head, ref, stance=np.zeros(3), stance_yaw=0.0, obstacles=[]
    )
    assert len(tail) == 6
    np.testing.assert_allclose(tail[-1].pos, ref[-1].pos + [0.04, 0.02, 0.0])
    planner._teacher_esdf = DualESDF(np.full((64, 64), -0.5), np.ones((64, 64)))
    assert (
        len(
            planner._reconnect_teacher_tail(
                head, ref, stance=np.zeros(3), stance_yaw=0.0, obstacles=[]
            )
        )
        == 4
    )

    qp = DCMFootstepQP(n_steps=4)
    blank = np.ones((64, 64))
    occupied = np.full_like(blank, -0.5)
    world_foot = np.array([[0.20, -0.24]])
    assert DualESDF(blank, blank).clearance(world_foot, np.zeros(2), 0.0) > 0
    assert DualESDF(occupied, blank).clearance(world_foot, np.zeros(2), 0.0) < 0
    assert DualESDF(blank, occupied).clearance(world_foot, np.zeros(2), 0.0) < 0
    result = qp.solve(
        FOOT_LEFT,
        np.zeros(3),
        0.0,
        np.zeros(2),
        ref,
        phi=0.8,
        locked_step1=ref[0],
        esdf=DualESDF(occupied, blank),
    )
    assert result.used_capture_stop
    np.testing.assert_array_equal(result.steps[0].pos, ref[0].pos)


def test_dynamic_cells_exclude_only_owned_component(monkeypatch):
    grid = LocalEgoGridBuilder()
    low = np.zeros((64, 64), np.float32)
    body = low.copy()
    body[20:22, 22:24] = 3.0
    low[29:31, 22:24] = 3.0
    grid.replace_evidence(low, body, np.ones_like(body))
    monkeypatch.setattr(
        grid,
        "_update_velocity_tracks_10hz",
        lambda segments, t: {0: (np.array([0.0, 0.5]), 0.0, 1)},
    )
    tubes = grid.extract_bounded_obstacle_tubes()
    assert any(np.linalg.norm(t.vel_xy) > 0.08 for t in tubes)
    union, tall = grid.get_static_dual_esdf_m()
    assert union[20, 22] > 0 and np.all(tall == 1.0)
    assert union[29, 22] < 0
    assert grid.get_dual_esdf_m()[1][20, 22] < 0


@pytest.mark.parametrize("obs_dim", [34, 40])
def test_teacher_multitick_export(tmp_path, obs_dim):
    pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet, export_ego_teacher

    torch.manual_seed(7)
    model = EgoFootstepSamplerNet(obs_dim)
    result = export_ego_teacher(model, tmp_path)
    assert result["ir_version"] <= 9
    assert result["numpy_max_abs_error"] < 1e-5
    assert result["onnx_max_abs_error"] < 1e-5


def test_fixed_cylinders_torch_and_numpy_grid_agree():
    torch = pytest.importorskip("torch")
    from supermimic.envs.ego_clutter_generator import cylinder_rays
    from supermimic.envs.ego_grid_torch import fuse_grid_scans
    from supermimic.kinematics.ego_sensor_geometry import d435_unit_rays, rpy_extrinsic_xyz_to_mat

    backend = "cuda" if torch.cuda.is_available() else "cpu"
    columns = torch.tensor(
        [[[1.15, -0.3, 0.14, 1.2, 0.0, 0.0], [0.8, 0.32, 0.18, 0.16, 0.0, 0.0]]],
        device=backend,
    )
    rays = d435_unit_rays(48, 36, 87.0, 58.0) @ rpy_extrinsic_xyz_to_mat(0.0, 0.83, 0.0).T
    origin = torch.tensor([[0.055, 0.018, 1.23]], device=backend)
    direction = torch.tensor(rays[None], dtype=origin.dtype, device=backend)
    distance, geom = cylinder_rays(origin, direction, columns, 3.5)
    endpoints = (origin[:, None] + distance[..., None] * direction)[0].cpu().numpy()
    hits = geom[0].cpu().numpy() != -1
    scan = (origin[0].cpu().numpy(), endpoints, hits)
    cpu, device = LocalEgoGridBuilder(), LocalEgoGridBuilder()
    for _ in range(2):
        cpu.integrate_scan(*scan, sensor="d435")
        fuse_grid_scans([device], [scan], "d435", backend)
    np.testing.assert_allclose(cpu.get_local_grid(), device.get_local_grid(), atol=1e-6)
    assert cpu.occ_low.max() > 0.5 and cpu.occ_body.max() > 0.5


def test_phase2_import_isolation():
    root = Path(__file__).resolve().parents[1]
    template = """
import sys
%s
assert not any(name.split('.')[0] in %r for name in sys.modules)
"""
    for imports, forbidden in (
        (
            "import supermimic.planner.hybrid_planner, supermimic.deploy.core",
            {"torch", "mjlab", "mujoco"},
        ),
        ("import scripts.deploy.sim2sim", {"torch", "mjlab"}),
    ):
        subprocess.run(
            [sys.executable, "-c", template % (imports, forbidden)], cwd=root, check=True
        )


def test_vel_heading_demo_contract_stop_req_and_k6_tail():
    """Verify P0-1 & P1-1 demo invariants: VEL_HEADING w_z diversity, gy==0, stop_req, and K=6 tail."""
    from supermimic.training.ego_imitation import collect_demonstrations

    data = collect_demonstrations(
        seed=19,
        sequences=24,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=12,
        workers=8,
    )
    mask = data["mask"]
    intent = data["ego_intent"]
    steps = data["steps"]
    step_mask = data["step_mask"]

    vel = mask & (intent[..., 0] > 0.5)
    stop_mask = mask & (intent[..., 9] > 0.5)
    vel_cruise = vel & (~stop_mask)
    vel_stop = vel & stop_mask
    assert vel_cruise.any()
    assert vel_stop.any()

    # VEL_HEADING never passes lateral goal offset (dy_g == 0)
    assert float(np.abs(intent[..., 6][vel]).max()) == 0.0

    # Turning command diversity & positive correlation with sin_g and predicted dyaw
    wz = intent[..., 4][vel_cruise]
    sin_g = intent[..., 8][vel_cruise]
    dyaw0 = steps[..., 0, 2][vel_cruise]
    dyaw01 = (steps[..., 0, 2] + steps[..., 1, 2])[vel_cruise]
    assert abs(float(wz.mean())) < 0.15
    assert float(wz.std()) > 0.15
    assert float(np.corrcoef(wz, sin_g)[0, 1]) > 0.90
    assert float(np.corrcoef(wz, dyaw0)[0, 1]) > 0.20
    assert float(np.corrcoef(wz, dyaw01)[0, 1]) > 0.25

    # Step-start swing frames must NOT leak target steps[0] into obs_state[14:19]
    obs_state = data["obs_state"]
    start_sw = mask & (~data["event"]) & (obs_state[..., 2] < 0.5)
    assert start_sw.any()
    expected_lat = np.where(
        obs_state[start_sw, 0] > 0.5, G1_NOMINAL_STANCE_WIDTH, -G1_NOMINAL_STANCE_WIDTH
    )
    np.testing.assert_allclose(obs_state[start_sw, 14], 0.0, atol=1e-6)
    np.testing.assert_allclose(obs_state[start_sw, 15], expected_lat, atol=1e-6)
    np.testing.assert_allclose(obs_state[start_sw, 16], 0.0, atol=1e-6)
    np.testing.assert_allclose(obs_state[start_sw, 17], 1.0, atol=1e-6)
    np.testing.assert_allclose(obs_state[start_sw, 18], 0.0, atol=1e-6)

    # Safe stop maneuvers are covered with zero linear/angular velocity command
    stop_frac = float(stop_mask.sum()) / float(mask.sum())
    assert stop_frac >= 0.05
    assert float(np.abs(intent[..., 2][vel_stop]).max()) == 0.0
    assert float(np.abs(intent[..., 4][vel_stop]).max()) == 0.0

    # K=6 tail steps (k=4,5) during cruising do not collapse or emit spurious stops
    for k in (4, 5):
        mk = vel_cruise & step_mask[..., k]
        assert mk.any()
        assert float(steps[..., k, 0][mk].mean()) > 0.14
        assert float(steps[..., k, 4][mk].mean()) < 0.10


def test_stage2_best_selection_curriculum_gate():
    """Verify ``_update_best_selection`` ignores mid-curriculum peaks and resets at full difficulty."""
    root = Path(__file__).resolve().parents[1]
    scripts_train = str(root / "scripts" / "train")
    if scripts_train not in sys.path:
        sys.path.insert(0, scripts_train)
    from train_ego_footstep_teacher import _update_best_selection

    best_score = float("-inf")
    best_update = 0
    ema_return = None
    best_at_full = False

    # Updates 1..2 are still ramping curriculum (< 1.0): must NOT update best_update
    for upd_num, prog, ret in ((1, 0.0, 10.0), (2, 0.5, 12.0)):
        ema_return, best_score, best_update, best_at_full, is_best = _update_best_selection(
            mean_return=ret,
            ema_return=ema_return,
            ema_alpha=0.2,
            best_score=best_score,
            best_update=best_update,
            best_at_full_difficulty=best_at_full,
            update_num=upd_num,
            total_updates=5,
            cur_prog=prog,
            curriculum_active=True,
        )
        assert not is_best
        assert best_update == 0
        assert not best_at_full

    # Update 3 hits full difficulty (1.0): resets EMA & best tracker to mean_return
    ema_return, best_score, best_update, best_at_full, is_best = _update_best_selection(
        mean_return=4.0,
        ema_return=ema_return,
        ema_alpha=0.2,
        best_score=best_score,
        best_update=best_update,
        best_at_full_difficulty=best_at_full,
        update_num=3,
        total_updates=5,
        cur_prog=1.0,
        curriculum_active=True,
    )
    assert is_best and best_at_full
    assert best_update == 3
    assert ema_return == pytest.approx(4.0)
    assert best_score == pytest.approx(4.0)

    # Update 4 drops -> no new best
    ema_return, best_score, best_update, best_at_full, is_best = _update_best_selection(
        mean_return=3.5,
        ema_return=ema_return,
        ema_alpha=0.2,
        best_score=best_score,
        best_update=best_update,
        best_at_full_difficulty=best_at_full,
        update_num=4,
        total_updates=5,
        cur_prog=1.0,
        curriculum_active=True,
    )
    assert not is_best and best_at_full
    assert best_update == 3
    assert ema_return == pytest.approx(3.9)

    # Update 5 beats full-difficulty best
    ema_return, best_score, best_update, best_at_full, is_best = _update_best_selection(
        mean_return=8.0,
        ema_return=ema_return,
        ema_alpha=0.2,
        best_score=best_score,
        best_update=best_update,
        best_at_full_difficulty=best_at_full,
        update_num=5,
        total_updates=5,
        cur_prog=1.0,
        curriculum_active=True,
    )
    assert is_best and best_update == 5
    assert best_score == pytest.approx(4.72)

    # Single-update / no-curriculum fallback selects best immediately
    ema_s, best_s, upd_s, full_s, is_best_s = _update_best_selection(
        mean_return=2.0,
        ema_return=None,
        ema_alpha=0.2,
        best_score=float("-inf"),
        best_update=0,
        best_at_full_difficulty=False,
        update_num=1,
        total_updates=1,
        cur_prog=0.0,
        curriculum_active=False,
    )
    assert is_best_s and upd_s == 1 and best_s == pytest.approx(2.0) and ema_s == pytest.approx(2.0)
    assert not full_s

    # Final-update fallback when curriculum never hit 1.0 still produces a valid best
    _, best_fb, upd_fb, full_fb, is_best_fb = _update_best_selection(
        mean_return=1.5,
        ema_return=1.5,
        ema_alpha=0.2,
        best_score=float("-inf"),
        best_update=0,
        best_at_full_difficulty=False,
        update_num=4,
        total_updates=4,
        cur_prog=0.8,
        curriculum_active=True,
    )
    assert is_best_fb and upd_fb == 4 and not full_fb and best_fb == pytest.approx(1.5)
