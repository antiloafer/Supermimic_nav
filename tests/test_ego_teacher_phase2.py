"""Phase 2 recurrent inference, safety fallback and sensor parity."""

import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from supermimic.planner.dcm_dcbf_qp import DCMFootstepQP
from supermimic.planner.ego_esdf import DualESDF
from supermimic.planner.ego_grid import LocalEgoGridBuilder
from supermimic.planner.ego_sampler_np import (
    EGO_WEIGHT_SCHEMA,
    NumpyEgoFootstepSampler,
    PlanKStep,
    shift_ref_path_np,
)
from supermimic.planner.footstep_sampler_np import physical_to_pretanh_np
from supermimic.planner.hybrid_planner import HybridFootstepPlanner, HybridPlannerCfg
from supermimic.planner.path_utils import SE2Path, resample_ref_path_5d_np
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

    def _arm_planner() -> None:
        if local:
            wp = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.15], [4.0, 0.0, 0.15]], dtype=np.float64)
            planner.set_local_trajectory(
                wp,
                t_obs=0.0,
                base_pos_odom=np.zeros(2, dtype=np.float64),
                base_yaw_odom=0.0,
                t_now=0.0,
                is_terminal=True,
            )
        else:
            s_grid = np.linspace(0.0, 5.0, 11)
            planner.set_path(
                SE2Path(
                    xy=np.column_stack([s_grid, np.zeros_like(s_grid)]),
                    psi=np.zeros_like(s_grid),
                    v_ref=np.zeros_like(s_grid),
                )
            )

    _arm_planner()
    mode = planner.choose_initial_swing_mode(pl, 0.0, pr, 0.0)
    assert mode == (MODE_LEFT_SWING if left else MODE_RIGHT_SWING)
    assert len(actor.inputs) == 1
    _, _, ref_rows, delta, previous, h = actor.inputs[0]
    assert ref_rows.shape == (2, 12, 5) and ref_rows.dtype == np.float32
    expected_row0 = resample_ref_path_5d_np(
        planner.path, pl[:2], 0.0, s_cursor=planner.path_s_cursor, is_terminal=True
    )
    np.testing.assert_allclose(ref_rows[0], expected_row0, atol=1e-5)
    left_to_right = np.array([0.0, -0.24, 0.0], dtype=np.float32)
    np.testing.assert_allclose(
        ref_rows[1], shift_ref_path_np(ref_rows[0], left_to_right), atol=1e-5
    )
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
    _arm_planner()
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


def test_dual_esdf_no_dynamic_carving():
    """Verify DualESDF reflects all physical obstacle occupancy with zero dynamic exclusion carving."""
    grid = LocalEgoGridBuilder()
    low = np.zeros((64, 64), np.float32)
    body = low.copy()
    body[20:22, 22:24] = 3.0
    low[29:31, 22:24] = 3.0
    grid.replace_evidence(low, body, np.ones_like(body))
    assert grid.get_local_grid().shape == (10, 64, 64)
    union, tall = grid.get_dual_esdf_m()
    assert union[20, 22] < 0 and tall[20, 22] < 0
    assert union[29, 22] < 0 and tall[29, 22] > 0
    stat_union, stat_tall = grid.get_static_dual_esdf_m()
    np.testing.assert_array_equal(stat_union, union)
    np.testing.assert_array_equal(stat_tall, tall)


@pytest.mark.parametrize("obs_dim", [34, 40])
def test_teacher_multitick_export(tmp_path, obs_dim):
    onnx = pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet, export_ego_teacher

    torch.manual_seed(7)
    model = EgoFootstepSamplerNet(obs_dim)
    deploy_params = sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith("blind_occ.")
    )
    assert deploy_params == (297_534 if obs_dim == 40 else 297_150)

    result = export_ego_teacher(model, tmp_path)
    assert result["ir_version"] <= 9
    assert result["numpy_max_abs_error"] < 1e-5
    assert result["onnx_max_abs_error"] < 1e-5

    graph = onnx.load(tmp_path / "teacher.onnx")
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["contract"] == "local_ref_path_12x5"
    assert props["schema"] == str(EGO_WEIGHT_SCHEMA)
    assert props["obs_dim"] == str(obs_dim)

    # Reject legacy schema-1, schema-2, and schema-3 .npz weights.
    with np.load(tmp_path / "teacher.npz", allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files if k != "version"}
    for bad_ver in (1, 2, 3):
        bad_npz = tmp_path / f"teacher_v{bad_ver}.npz"
        np.savez_compressed(bad_npz, version=bad_ver, **payload)
        with pytest.raises(ValueError, match="Unsupported Teacher weight schema"):
            NumpyEgoFootstepSampler.load_npz(bad_npz)

    # NumPy single-inference latency check.
    sampler = NumpyEgoFootstepSampler.load_npz(tmp_path / "teacher.npz")
    rng = np.random.default_rng(123)
    sample_inputs = tuple(rng.normal(0.0, 0.2, s).astype(np.float32) for s in sampler.input_shapes)
    for _ in range(10):
        sampler.forward_raw(*sample_inputs)
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        sampler.forward_raw(*sample_inputs)
    ms_per_call = (time.perf_counter() - t0) * 1000.0 / iters
    assert ms_per_call < 5.0, f"NumPy single-inference took {ms_per_call:.3f} ms"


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


def test_geodesic_connectivity_and_intent_independence():
    from supermimic.envs.ego_clutter_generator import sample_unified_se2_scenario
    from supermimic.planner.path_utils import compute_se2_progress_np

    bends = turns = low = total = moving = 0
    terminal_count = 0
    lengths = []
    for seed in range(64):
        sc = sample_unified_se2_scenario(seed, 0.35)
        terminal_count += sc["is_terminal"]
        lengths.append(sc["intent_path"].spatial_length)
        p, guide = sc["intent_path"], sc["guide_path_xy"]
        np.testing.assert_allclose(p.s, compute_se2_progress_np(p.xy, p.psi))
        np.testing.assert_array_equal(p.xy, sample_unified_se2_scenario(seed, 0)["intent_path"].xy)
        assert not p.v_ref.any()
        assert np.allclose(guide[[0, -1]], p.xy[[0, -1]])
        turns += p.spatial_length == 0
        cols = sc["columns"]
        assert cols.shape == (40, 6)
        cols = cols[cols[:, 2] > 0]
        sep = (
            np.linalg.norm(cols[:, None, :2] - cols[None, :, :2], axis=-1)
            - cols[:, None, 2]
            - cols[None, :, 2]
        )
        np.fill_diagonal(sep, np.inf)
        assert sep.min() >= 0.85 - 1e-5
        speed = np.linalg.norm(cols[:, 4:], axis=1)
        low += (cols[:, 3] <= 0.2).sum()
        total += len(cols)
        moving += (speed > 0).sum()
        assert np.all((speed == 0) | ((speed >= 0.15) & (speed <= 0.65)))
        static = cols[speed == 0]

        def gap(xy, static=static):
            v = np.diff(xy, axis=0)
            d = static[None, :, :2] - xy[:-1, None, :]
            a = np.clip(
                (d * v[:, None]).sum(-1) / np.maximum((v * v).sum(-1, keepdims=True), 1e-12), 0, 1
            )
            return (np.linalg.norm(d - a[..., None] * v[:, None], axis=-1) - static[:, 2]).min()

        assert gap(guide) >= 0.44 - 1e-5
        i, j = np.rint((p.xy[[0, -1]] - sc["geo_origin"]) / sc["geo_res"]).astype(int).T
        dist = sc["geo_dist_map"]
        assert dist.shape == (96, 46) and np.isfinite(dist).all()
        start, goal = dist[i, j]
        assert goal == 0 and start < 40
        if gap(p.xy) < 0 and start > np.linalg.norm(p.xy[-1] - p.xy[0]) + 0.5:
            bends += 1
    assert terminal_count >= 0.8 * 64
    assert min(lengths) == 0 and 6 < max(lengths) <= 10.5
    assert bends > 0 and turns > 0 and 0.25 < low / total < 0.35 and moving > 0


def test_path_demo_contract_stop_and_bc_grad():
    import torch

    from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet
    from supermimic.training.ego_imitation import (
        _augment_local_ref_path,
        collect_demonstrations,
        imitation_loss,
    )

    data = collect_demonstrations(
        seed=19,
        sequences=20,
        obs_dim=40,
        device="cpu",
        min_steps=8,
        max_steps=12,
        workers=4,
    )
    assert "ego_intent" not in data
    mask = data["mask"]
    ref = data["local_ref_path"]
    steps = data["steps"]
    step_mask = data["step_mask"]

    assert ref.ndim == 4 and ref.shape[1:] == (20, 12, 5) and ref.dtype == np.float32
    assert np.isfinite(ref[mask]).all()
    np.testing.assert_allclose(np.hypot(ref[mask][..., 2], ref[mask][..., 3]), 1.0, atol=1e-5)

    # The left DS frame and its delta cannot depend on the label or the safe guide.
    from supermimic.envs.ego_clutter_generator import sample_unified_se2_scenario

    for i, seed in enumerate(data["seed"]):
        scene = sample_unified_se2_scenario(int(seed), density=0.0)
        intent = scene["intent_path"]
        yaw = intent.psi[0]
        left = intent.xy[0] + 0.12 * np.array([-np.sin(yaw), np.cos(yaw)])
        expected = resample_ref_path_5d_np(intent, left, yaw, is_terminal=scene["is_terminal"])
        np.testing.assert_allclose(ref[0, i], expected, atol=1e-5)
        np.testing.assert_allclose(data["step_delta"][0, i], [0, -0.24, 0], atol=1e-6)

    # Independently reconstruct every labelled stop, including intermediate K-step
    # forecasts and the left-to-right startup transform.
    stop_rows = np.argwhere(step_mask & (steps[..., 4] > 0.5))
    assert len(stop_rows) > 0
    for t, i, k in stop_rows:
        x, y, c, sn, terminal = ref[t, i, -1]
        assert terminal == 1
        goal = np.array([x, y]) + np.array([1, -1])[:, None] * 0.12 * np.array([-sn, c])
        foot = FOOT_LEFT if data["first_left"][t, i] else FOOT_RIGHT
        xy, heading = np.zeros(2), 0.0
        if data["obs_state"][t, i, 2] and foot == FOOT_LEFT:
            xy, heading = data["step_delta"][t, i, :2], data["step_delta"][t, i, 2]
        soles, angles = np.zeros((2, 2)), np.zeros(2)
        soles[1 - foot], angles[1 - foot] = xy, heading
        for dx, dy, da, _, _ in steps[t, i, : k + 1]:
            co, si = np.cos(heading), np.sin(heading)
            xy = xy + [co * dx - si * dy, si * dx + co * dy]
            heading += da
            soles[foot], angles[foot] = xy, heading
            foot = 1 - foot
        assert np.linalg.norm(soles - goal, axis=1).max() <= 0.03 + 1e-6
        err = angles - np.arctan2(sn, c)
        assert np.abs(np.arctan2(np.sin(err), np.cos(err))).max() <= np.deg2rad(3) + 1e-6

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

    # Stop encoding ([:, 4] == 1.0) and K=6 tail steps during forward cruising
    full_stop_mask = mask & np.all(ref[..., 4] > 0.5, axis=-1)
    assert full_stop_mask.any()
    assert np.allclose(ref[full_stop_mask], ref[full_stop_mask][:, :1])
    fwd_cruise = mask & (~np.any(ref[..., 4] > 0.5, axis=-1))
    assert fwd_cruise.any()
    for k in (4, 5):
        mk = fwd_cruise & step_mask[..., k]
        assert mk.any()
        assert float(steps[..., k, 0][mk].mean()) > 0.14
        assert float(steps[..., k, 4][mk].mean()) < 0.10

    # workers=1 vs workers=4 bit-identical determinism across the unified distribution
    det_1 = collect_demonstrations(
        seed=31, sequences=8, obs_dim=40, device="cpu", min_steps=8, max_steps=10, workers=1
    )
    det_4 = collect_demonstrations(
        seed=31, sequences=8, obs_dim=40, device="cpu", min_steps=8, max_steps=10, workers=4
    )
    assert set(det_1.keys()) == set(det_4.keys())
    for key in sorted(det_1.keys()):
        assert np.array_equal(det_1[key], det_4[key]), f"non-identical {key}"

    # Mild BC waypoint augmentation only perturbs non-terminal waypoints
    torch.manual_seed(5)
    batch = {k: torch.as_tensor(v) for k, v in data.items() if v.ndim >= 2}
    ref_orig = batch["local_ref_path"].clone()
    obs_orig = batch["obs_state"].clone()
    aug_ref = _augment_local_ref_path(batch["local_ref_path"])
    keep_unchanged = ref_orig[..., 4] >= 0.5
    torch.testing.assert_close(
        aug_ref[keep_unchanged], ref_orig[keep_unchanged], atol=0.0, rtol=0.0
    )

    # CPU 1-step imitation_loss backward pass (augment=False and augment=True)
    model = EgoFootstepSamplerNet(obs_dim=40)
    for augment_flag in (False, True):
        model.zero_grad(set_to_none=True)
        loss = imitation_loss(
            model,
            batch,
            augment=augment_flag,
            obs_noise_std=0.05,
            xi_noise_std=0.05,
            xi_dropout_prob=0.25,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert model.convs[0].weight.grad is not None
        assert model.convs[0].weight.grad[:, 6].abs().sum().item() > 0.0
        assert model.path_fc.weight.grad is not None
        assert model.path_fc.weight.grad.abs().sum().item() > 0.0

    torch.testing.assert_close(batch["local_ref_path"], ref_orig, atol=0.0, rtol=0.0)
    torch.testing.assert_close(batch["obs_state"], obs_orig, atol=0.0, rtol=0.0)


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


def test_symmetric_cylinder_pocket_routes_around_both_flanks():
    from supermimic.envs.ego_clutter_generator import FIELD_MIN, GEO_RES, _geodesic

    # Symmetric saddle with a 0.86 m surface gap and two wings extending back toward the robot.
    path = SE2Path(np.array([[0.0, 0.0], [6.0, 0.0]]), 0.0, 0.0)
    columns = np.zeros((4, 6))
    columns[:, :2] = [(2.6, 0.63), (2.6, -0.63), (1.8, 1.68), (1.8, -1.68)]
    columns[:, 2:4] = (0.20, 1.0)
    field, guide = _geodesic(path, columns)
    assert np.max(np.abs(guide[:, 1])) > 2.0
    np.testing.assert_allclose(guide[[0, -1]], path.xy)
    points = np.linspace(guide[:-1], guide[1:], 101).reshape(-1, 2)
    radii = np.linalg.norm(points[:, None] - columns[:, :2], axis=-1)
    assert np.all(radii > 0.64)
    x, y = np.rint((path.xy[0] - FIELD_MIN) / GEO_RES).astype(int)
    assert field[x, y] > 6.5
    # Both branches give progress after escaping the mouth, independent of the chosen guide.
    x1 = x + 12
    assert field[x1, y + 12] < field[x, y] and field[x1, y - 12] < field[x, y]


def test_capture_discards_whole_demonstration(monkeypatch):
    from supermimic.training.ego_imitation import _demonstrate

    original = HybridFootstepPlanner.plan_step
    calls = []

    def capture(self, *args, **kwargs):
        plan = original(self, *args, **kwargs)
        calls.append(plan)
        if len(calls) == 2:
            plan.used_capture_stop = True
        return plan

    monkeypatch.setattr(HybridFootstepPlanner, "plan_step", capture)
    assert _demonstrate(7, 32, 40, "cpu") == []
    assert len(calls) == 2


def test_chain_alignment_rotates_offsets_and_weights_both_terminal_feet():
    import torch

    from supermimic.training.ego_imitation import _chain_alignment_loss, _chain_se2

    label = torch.zeros(1, 6, 5)
    label[:, 0, 2] = torch.pi / 2
    label[:, 1:, 0] = 0.1
    xy, _ = _chain_se2(label)
    torch.testing.assert_close(xy[0, -1], torch.tensor([0.0, 0.5]))
    pred = label[..., :4].clone().requires_grad_()
    valid = torch.ones_like(label[..., 4])
    for k in (4, 5):
        drift = torch.zeros_like(pred)
        drift[:, k, 0] = 0.01
        plain = _chain_alignment_loss(pred + drift, label, valid)
        terminal = label.clone()
        terminal[:, 5, 4] = 1
        weighted = _chain_alignment_loss(pred + drift, terminal, valid)
        torch.testing.assert_close(weighted, 4 * plain)
        weighted.sum().backward()
    assert pred.grad[0, 0, :2].abs().sum() > 0


def test_ego_teacher_warmstart_to_11ch_parity_and_schema_v4_export(tmp_path: Path):
    """Verify 5/7->11 convs.0 zero-init warmstart preserves static predictions and exports schema 4."""
    import torch
    import torch.nn.functional as F

    from supermimic.policy.ego_footstep_net import (
        EgoFootstepSamplerNet,
        export_ego_teacher,
        warmstart_ego_teacher_from_npz,
    )

    torch.manual_seed(42)
    ref_model = EgoFootstepSamplerNet(obs_dim=40).eval()
    sd = {k: v.clone() for k, v in ref_model.state_dict().items()}
    w5 = sd["convs.0.weight"][:, :5].clone()
    w5[:, 4] = sd["convs.0.weight"][:, 10].clone()  # Legacy v2 channel 4 = path_heat.
    old_sd = dict(sd)
    old_sd["convs.0.weight"] = w5

    warm_model = EgoFootstepSamplerNet(obs_dim=40).eval()
    warm_model.load_state_dict_warmstart(old_sd)
    torch.testing.assert_close(warm_model.convs[0].weight[:, :4], w5[:, :4], atol=0.0, rtol=0.0)
    torch.testing.assert_close(warm_model.convs[0].weight[:, 10], w5[:, 4], atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        warm_model.convs[0].weight[:, 4:10],
        torch.zeros_like(warm_model.convs[0].weight[:, 4:10]),
        atol=0.0,
        rtol=0.0,
    )

    # Save version=2 .npz payload and verify warmstart_ego_teacher_from_npz exact static parity.
    old_npz = tmp_path / "legacy_v2.npz"
    np_payload = {k: v.detach().cpu().numpy() for k, v in old_sd.items()}
    np.savez_compressed(old_npz, version=2, obs_dim=40, **np_payload)
    loaded_warm = warmstart_ego_teacher_from_npz(old_npz).eval()

    grid10 = torch.randn(2, 10, 64, 64)
    grid10[:, 4:10] = 0.0
    obs = torch.randn(2, 40)
    path = torch.randn(2, 12, 5)
    mode_emb = torch.randn(2, 3)
    foot_st = torch.randn(2, 28)
    h0 = torch.randn(2, 128)
    with torch.inference_mode():
        raw_warm, h_warm = loaded_warm(grid10, obs, path, mode_emb, foot_st, h0)
        assert torch.isfinite(raw_warm).all() and torch.isfinite(h_warm).all()
        # Recompute convs[0] using old 5-ch weights against [0:4] + heat[10]:
        grid5 = torch.cat((grid10[:, :4], loaded_warm.path_splat(path)), dim=1)
        conv0_ref = F.silu(F.conv2d(grid5, w5, bias=old_sd["convs.0.bias"], stride=2, padding=1))
        conv0_got = F.silu(
            loaded_warm.convs[0](torch.cat((grid10, loaded_warm.path_splat(path)), dim=1))
        )
        torch.testing.assert_close(conv0_got, conv0_ref, atol=1e-6, rtol=0.0)

    # Also verify legacy schema=3 (7-ch conv0) warmstarts cleanly to 11-ch schema=4.
    w7 = sd["convs.0.weight"][:, :7].clone()
    w7[:, 6] = sd["convs.0.weight"][:, 10].clone()
    sd_v3 = dict(sd)
    sd_v3["convs.0.weight"] = w7
    warm_v3 = EgoFootstepSamplerNet(obs_dim=40).eval()
    warm_v3.load_state_dict_warmstart(sd_v3)
    torch.testing.assert_close(warm_v3.convs[0].weight[:, :4], w7[:, :4], atol=0.0, rtol=0.0)
    torch.testing.assert_close(warm_v3.convs[0].weight[:, 10], w7[:, 6], atol=0.0, rtol=0.0)
    torch.testing.assert_close(
        warm_v3.convs[0].weight[:, 4:10],
        torch.zeros_like(warm_v3.convs[0].weight[:, 4:10]),
        atol=0.0,
        rtol=0.0,
    )

    import onnx

    report = export_ego_teacher(ref_model, tmp_path / "exp_v4")
    graph = onnx.load(tmp_path / "exp_v4" / "teacher.onnx")
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["schema"] == "4"
    assert report["ir_version"] <= 9
    assert report["numpy_max_abs_error"] < 1e-5
    assert report["onnx_max_abs_error"] < 1e-5
