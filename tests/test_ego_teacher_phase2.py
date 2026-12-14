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
    np.testing.assert_allclose(ref_rows[1], shift_ref_path_np(ref_rows[0], left_to_right), atol=1e-5)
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
    onnx = pytest.importorskip("onnx")
    torch = pytest.importorskip("torch")
    from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet, export_ego_teacher

    torch.manual_seed(7)
    model = EgoFootstepSamplerNet(obs_dim)
    deploy_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("blind_occ."))
    assert deploy_params == (296_670 if obs_dim == 40 else 296_286)

    result = export_ego_teacher(model, tmp_path)
    assert result["ir_version"] <= 9
    assert result["numpy_max_abs_error"] < 1e-5
    assert result["onnx_max_abs_error"] < 1e-5

    graph = onnx.load(tmp_path / "teacher.onnx")
    props = {p.key: p.value for p in graph.metadata_props}
    assert props["contract"] == "local_ref_path_12x5"
    assert props["schema"] == str(EGO_WEIGHT_SCHEMA)
    assert props["obs_dim"] == str(obs_dim)

    # Reject legacy schema-1 .npz weights.
    v1_npz = tmp_path / "teacher_v1.npz"
    with np.load(tmp_path / "teacher.npz", allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files if k != "version"}
    np.savez_compressed(v1_npz, version=1, **payload)
    with pytest.raises(ValueError, match="Unsupported Teacher weight schema"):
        NumpyEgoFootstepSampler.load_npz(v1_npz)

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


def test_path_demo_contract_75_25_stop_and_bc_grad():
    """Verify M-Path-2 bounds, 75/25 omni scenarios, 50/50 ref path, determinism, and BC grads."""
    import math

    import torch

    from supermimic.envs.ego_clutter_generator import (
        ALL_LAYOUTS,
        FIELD_MAX,
        FIELD_MIN,
        LAYOUTS,
        N_CYLINDERS,
        OMNI_LAYOUTS,
        PATH_SAFE_MAX_NODES,
        START_XY,
        corridor_path,
        cylinder_layout,
        downsample_path_safe,
        sample_path_scenario,
    )
    from supermimic.planner.types import wrap_to_pi_np
    from supermimic.policy.ego_footstep_net import EgoFootstepSamplerNet
    from supermimic.training.ego_imitation import (
        _augment_local_ref_path,
        build_decoupled_ref_path_np,
        collect_demonstrations,
        imitation_loss,
    )

    assert tuple(FIELD_MIN.tolist()) == (-3.0, -4.5)
    assert tuple(FIELD_MAX.tolist()) == (16.0, 4.5)
    assert PATH_SAFE_MAX_NODES == 32
    assert len(LAYOUTS) == 6 and len(OMNI_LAYOUTS) == 3
    assert ALL_LAYOUTS == LAYOUTS + OMNI_LAYOUTS

    # downsample_path_safe preserves exact endpoints and caps to <= 32 knots
    dense = np.column_stack([np.linspace(0.0, 8.0, 81), np.sin(np.linspace(0.0, 4.0, 81))])
    down = downsample_path_safe(dense)
    assert down.shape == (PATH_SAFE_MAX_NODES, 2)
    np.testing.assert_allclose(down[0], dense[0], atol=0.0)
    np.testing.assert_allclose(down[-1], dense[-1], atol=0.0)

    # Validate cylinder_layout and sample_path_scenario across all forward and omni layouts
    for fam in ALL_LAYOUTS:
        for s in range(4):
            cols, cpath = cylinder_layout(s, fam, 0.25)
            assert cols.shape == (N_CYLINDERS, 6) and cols.dtype == np.float32
            assert 2 <= len(cpath) <= PATH_SAFE_MAX_NODES

            sc = sample_path_scenario(s, fam, 0.25)
            pxy, ppsi, ps = sc["path_xy"], sc["path_psi"], sc["path_s"]
            assert sc["columns"].shape == (N_CYLINDERS, 6)
            assert 2 <= len(pxy) <= PATH_SAFE_MAX_NODES and pxy.dtype == np.float64
            assert ppsi.shape == (len(pxy),) and ps.shape == (len(pxy),)
            assert np.all(np.diff(ps) >= -1e-9)

            if fam in LAYOUTS:
                assert not sc["is_omni"] and not sc["is_stationary"]
                assert -0.35 <= sc["init_yaw"] <= 0.35
            elif fam == "omni_inplace_turn":
                assert sc["is_omni"] and sc["is_stationary"] and sc["is_terminal"]
                np.testing.assert_allclose(pxy, np.tile(START_XY, (12, 1)), atol=1e-9)
                d_yaw = abs(float(wrap_to_pi_np(ppsi[-1] - ppsi[0])))
                assert math.radians(44.9) <= d_yaw <= math.radians(150.1)
                assert ps[-1] == pytest.approx(0.5 * d_yaw, abs=1e-5)
                active = sc["columns"][sc["columns"][:, 2] > 0]
                if len(active):
                    clr = np.linalg.norm(active[:, :2] - START_XY, axis=-1) - active[:, 2]
                    assert float(clr.min()) >= 0.95
            elif fam == "omni_lateral_strafe":
                assert sc["is_omni"] and not sc["is_stationary"] and sc["is_terminal"]
                disp = float(np.linalg.norm(pxy[-1] - START_XY))
                assert 0.5 <= disp <= 1.5 + 1e-6
                assert corridor_path(sc["columns"], START_XY, pxy[-1]) is not None
                assert abs(float(wrap_to_pi_np(ppsi[-1] - sc["init_yaw"]))) <= 0.16
            elif fam == "omni_backward_escape":
                assert sc["is_omni"] and not sc["is_stationary"] and sc["is_terminal"]
                assert -0.6 - 1e-6 <= pxy[-1, 0] <= 0.4 + 1e-6
                assert corridor_path(sc["columns"], START_XY, pxy[-1]) is not None
                assert abs(float(wrap_to_pi_np(ppsi[-1] - sc["init_yaw"]))) <= 0.21

    # Verify build_decoupled_ref_path_np 50/50 accurate vs coarse + stop_req
    fwd_sc = sample_path_scenario(7, "sparse_slalom", 0.18)
    fwd_se2 = SE2Path(xy=fwd_sc["path_xy"], psi=fwd_sc["path_psi"], v_ref=np.zeros(len(fwd_sc["path_xy"])))
    stop_ref = build_decoupled_ref_path_np(
        fwd_se2,
        START_XY,
        0.0,
        s_cursor=0.0,
        rng=np.random.default_rng(0),
        is_omni=False,
        is_stationary=False,
        is_terminal=False,
        stop_req=True,
        p_mid_xy=START_XY,
        mid_yaw=0.1,
    )
    assert stop_ref.shape == (12, 5) and stop_ref.dtype == np.float32
    np.testing.assert_allclose(stop_ref[:, 4], 1.0, atol=0.0)
    np.testing.assert_allclose(np.arctan2(stop_ref[:, 3], stop_ref[:, 2]), 0.1, atol=1e-5)

    turn_sc = sample_path_scenario(2, "omni_inplace_turn", 0.18)
    turn_se2 = SE2Path(
        xy=turn_sc["path_xy"],
        psi=turn_sc["path_psi"],
        v_ref=np.zeros(len(turn_sc["path_xy"])),
        s=turn_sc["path_s"],
    )
    turn_ref = build_decoupled_ref_path_np(
        turn_se2,
        START_XY,
        turn_sc["init_yaw"],
        s_cursor=0.0,
        rng=np.random.default_rng(1),
        is_omni=True,
        is_stationary=True,
        is_terminal=True,
        stop_req=False,
    )
    assert turn_ref.shape == (12, 5)
    np.testing.assert_allclose(turn_ref[:, :2], 0.0, atol=1e-6)

    # Verify 50/50 accurate vs coarse branches on bent omni & forward paths
    bent_omni = SE2Path(
        xy=np.array([[1.0, 0.0], [0.5, 0.8], [0.0, 0.0]], dtype=np.float64),
        psi=np.array([0.0, 0.05, 0.10], dtype=np.float64),
        v_ref=np.zeros(3, dtype=np.float64),
    )
    rng_split = np.random.default_rng(99)
    n_exact_omni = 0
    n_coarse_omni = 0
    for _ in range(40):
        sample_ref = build_decoupled_ref_path_np(
            bent_omni,
            START_XY,
            0.0,
            s_cursor=0.0,
            rng=rng_split,
            is_omni=True,
            is_stationary=False,
            is_terminal=True,
            stop_req=False,
        )
        assert sample_ref.shape == (12, 5) and np.isfinite(sample_ref).all()
        if float(np.max(np.abs(sample_ref[:, 1]))) > 0.20:
            n_exact_omni += 1
        else:
            n_coarse_omni += 1
            np.testing.assert_allclose(np.arctan2(sample_ref[:, 3], sample_ref[:, 2]), 0.10, atol=1e-5)
    assert n_exact_omni >= 10 and n_coarse_omni >= 10

    # Full 75/25 collection check (20 sequences -> 15 forward + 5 omni)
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
    assert "local_ref_path" in data and "is_omni" in data
    mask = data["mask"]
    ref = data["local_ref_path"]
    is_omni = data["is_omni"]
    steps = data["steps"]
    step_mask = data["step_mask"]

    assert ref.ndim == 4 and ref.shape[1:] == (20, 12, 5) and ref.dtype == np.float32
    assert is_omni.shape == mask.shape and is_omni.dtype == bool
    assert np.isfinite(ref[mask]).all()
    np.testing.assert_allclose(np.hypot(ref[mask][..., 2], ref[mask][..., 3]), 1.0, atol=1e-5)

    # 75% forward / 25% omni sequence split (both train and validation splits covered)
    seq_omni = is_omni[0]
    assert int(seq_omni.sum()) == 5
    assert int((~seq_omni).sum()) == 15
    assert seq_omni[data["validation"]].any() and (~seq_omni[data["validation"]]).any()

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
    assert float(full_stop_mask.sum()) / float(mask.sum()) >= 0.05
    fwd_cruise = mask & (~is_omni) & (~np.any(ref[..., 4] > 0.5, axis=-1))
    assert fwd_cruise.any()
    for k in (4, 5):
        mk = fwd_cruise & step_mask[..., k]
        assert mk.any()
        assert float(steps[..., k, 0][mk].mean()) > 0.14
        assert float(steps[..., k, 4][mk].mean()) < 0.10

    # workers=1 vs workers=4 bit-identical determinism (covers forward + omni)
    det_1 = collect_demonstrations(
        seed=31, sequences=8, obs_dim=40, device="cpu", min_steps=8, max_steps=10, workers=1
    )
    det_4 = collect_demonstrations(
        seed=31, sequences=8, obs_dim=40, device="cpu", min_steps=8, max_steps=10, workers=4
    )
    assert set(det_1.keys()) == set(det_4.keys())
    for key in sorted(det_1.keys()):
        assert np.array_equal(det_1[key], det_4[key]), f"non-identical {key}"

    # Mild BC waypoint augmentation only perturbs non-omni & non-terminal waypoints
    torch.manual_seed(5)
    batch = {k: torch.as_tensor(v) for k, v in data.items() if v.ndim >= 2}
    ref_orig = batch["local_ref_path"].clone()
    obs_orig = batch["obs_state"].clone()
    aug_ref = _augment_local_ref_path(batch["local_ref_path"], batch["is_omni"])
    keep_unchanged = batch["is_omni"][..., None] | (ref_orig[..., 4] >= 0.5)
    torch.testing.assert_close(aug_ref[keep_unchanged], ref_orig[keep_unchanged], atol=0.0, rtol=0.0)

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
        assert model.convs[0].weight.grad[:, 4].abs().sum().item() > 0.0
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
