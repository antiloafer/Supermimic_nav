"""Regression tests for M0 data hygiene, pure real-sim StepOutcomeBuffer, and SE(2) path utils.

Covers Decisions B1, C3, D2, and E1 across:
  1. Terminal-row ``extra_state`` population (live ``imagination_state_view`` + ``prev_extra``
     fallback), ``done`` double-labeling invariant & ``term_base``, ring wrap-around zeroing,
     ``sample_windows(..., include_extra_state=True)``, and ``sample_starts()`` terminal skip /
     legacy compatibility in ``ReplayRecorder`` & ``ReplayBuffer``.
  2. Pure real-sim ``StepOutcomeBuffer`` & ``StepOutcomeAccumulator``: provenance guards
     (``label_source == "real_sim"``, ``policy_ckpt_sha``), exact touchdown metrics & ``±pi`` wrap,
     ``compute_target_capture_point_xy`` / ``StateSpec.normalize_xi`` / ``sole_points_fk`` parity,
     E1 threshold boundaries & ``sample()`` override, termination without survivor bias vs
     ``time_out`` discard / exact-TD finalization, ``pushed_in_step`` & ``retargeted_*`` flags,
     71-D spec §5.2.5 mid-swing snapshots & SE(2) invariance, ``DS_STOP`` ignore, closing-stop
     ``has_u2 = 0``, partial reset discard, foot contacts tracking, ring wrap-around & oversized
     ``write_count > capacity`` tail preservation, CUDA zero-sync, and live ``ManagerBasedRlEnv``
     smoke integration.
  3. Pure-NumPy ``planner/path_utils.py`` and GPU-batched ``envs/path_generator.py``: equal
     arc-length decoupled SE(2) resampling, ``DynamicObstacleTube`` slots & tie-breaking, all 8
     path families, static/dynamic/blocking obstacle spawn clearance, NumPy vs PyTorch fp32 parity
     (CPU & CUDA), ``EpisodePathTable`` ring eviction / wrap / ``state_dict``, CUDA zero-sync,
     8 B/row & <= 64 MiB memory budget gate, and subprocess zero-dependency import isolation.
"""

from __future__ import annotations

import ast
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.data.landability_collect_mix import (
    BUCKET_BOUNDARY,
    BUCKET_MOMENTUM,
    BUCKET_NATURAL,
    BUCKET_UNIFORM,
    BUCKET_UNKNOWN,
    SRC_BOUNDARY,
    SRC_MOMENTUM_BREAK,
    SRC_NATURAL_BOUT,
    SRC_NATURAL_IID,
    SRC_UNIFORM,
    SRC_UNKNOWN,
)
from supermimic.data.motion_convert import G1_JOINT_NAMES
from supermimic.data.replay_buffer import ReplayBuffer
from supermimic.data.step_outcome_buffer import (
    CONTACT_XI_DIM,
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    G1_LEG_JOINT_NAMES,
    LABEL_SOURCE_REAL_SIM,
    LANDABILITY_INPUT_DIM,
    LANDABILITY_MARGIN_DIM,
    LEG_JOINT_DIM,
    LEG_QPOS_SLICE,
    LEG_QVEL_SLICE,
    OBS_STATE_CORE_DIM,
    STEP_QUERY_DIM,
    StepOutcomeAccumulator,
    StepOutcomeBuffer,
    StepOutcomeThresholds,
    build_landability_snapshot,
    compute_step_feasible,
    compute_target_capture_point_xy,
    normalize_contact_xi,
    sole_kinematics_from_ankles,
    tilt_rad_from_quat,
)
from supermimic.envs.footstep_sampler import (
    compute_target_capture_point_xy as fs_compute_target_capture_point_xy,
)
from supermimic.envs.mdp.rewards import sole_points_fk
from supermimic.envs.path_generator import (
    DEFAULT_OBS_NUM_SLOTS,
    DEFAULT_PATH_NUM_KNOTS,
    DEFAULT_PATH_NUM_WAYPOINTS,
    DEFAULT_PATH_TABLE_CAPACITY,
    INVALID_EPISODE_ID,
    NUM_PATH_FAMILIES,
    OBS_TUBE_SLOT_DIM,
    PATH_ARC,
    PATH_BACKWARD,
    PATH_EXTRA_STATE_BYTES_PER_ROW,
    PATH_FAMILY_NAMES,
    PATH_INPLACE_TURN,
    PATH_MID_STOP,
    PATH_S_CURVE,
    PATH_STRAFE,
    PATH_STRAIGHT,
    PATH_TERMINAL_STOP,
    PATH_WAYPOINT_DIM,
    EpisodePathTable,
    PathGeneratorCfg,
    RandomPathGenerator,
)
from supermimic.kinematics.rotations import projected_gravity, quat_from_rotvec, quat_mul
from supermimic.planner import (
    DEFAULT_YAW_PROGRESS_SCALE,
    DynamicObstacleTube,
    SE2Path,
    compute_arc_length_np,
    compute_se2_progress_np,
    encode_obstacles_local_np,
    project_cursor_onto_path_np,
    resample_path_local_np,
)
from supermimic.planner.types import (
    G1_OMEGA_0,
    G1_RETARGET_PHI_MAX,
    MODE_DS_STOP,
    MODE_LEFT_SWING,
    MODE_RIGHT_SWING,
    wrap_to_pi_np,
)
from supermimic.world_model.state_spec import StateSpec, StateSpecCfg

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
CUDA_AVAILABLE = torch.cuda.is_available()

# Import after supermimic.envs is loaded (pre-existing recorder <-> tracking_env_cfg cycle).
from supermimic.data.recorder import ReplayRecorder

# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _make_stub_recorder(
    buf: ReplayBuffer,
    num_envs: int,
    *,
    cmd_obj: object | None = None,
    term_manager: object | None = None,
    footstep_walk: bool = True,
    omni_walk: bool = True,
):
    state_box = {"s": torch.zeros(num_envs, 71), "xi": torch.zeros(num_envs, 41)}
    act_term = SimpleNamespace(
        raw_actions=torch.zeros(num_envs, 29),
        executed_raw=torch.zeros(num_envs, 29),
    )
    cmd = SimpleNamespace() if cmd_obj is None else cmd_obj
    env = SimpleNamespace(
        num_envs=num_envs,
        device=torch.device("cpu"),
        reward_buf=torch.zeros(num_envs),
        reset_buf=torch.zeros(num_envs, dtype=torch.bool),
        reset_terminated=torch.zeros(num_envs, dtype=torch.bool),
        termination_manager=term_manager,
        _sm_push_step_mask=torch.zeros(num_envs, dtype=torch.bool),
        _sm_foot_contacts=torch.zeros(num_envs, 2),
        action_manager=SimpleNamespace(action=act_term.raw_actions, get_term=lambda name: act_term),
        command_manager=SimpleNamespace(get_term=lambda name: cmd),
    )
    rec = object.__new__(ReplayRecorder)
    rec._env = env
    rec.buffer = buf
    rec.command_name = "motion"
    rec.action_name = "joint_pos"
    rec.enabled = True
    rec.omni_walk = omni_walk
    rec.free_walk = False
    rec.footstep_walk = footstep_walk
    rec._use_vel_ctx = omni_walk or footstep_walk
    rec.prev_s = torch.zeros(num_envs, 71)
    rec.prev_xi = torch.zeros(num_envs, 41)
    rec.prev_frame = torch.zeros(num_envs, dtype=torch.long)
    rec.prev_clip = torch.zeros(num_envs, dtype=torch.long)
    rec.prev_ema_vel_err = torch.zeros(num_envs, 3)
    rec.prev_cmd_raw = torch.zeros(num_envs, 3)
    rec.prev_c_cmd = torch.zeros(num_envs, 12)
    rec.prev_ref_root_pos = torch.zeros(num_envs, 3)
    rec.prev_ref_root_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(num_envs, 4).clone()
    rec.prev_extra = {}
    rec.prev_contacts = None
    rec.ep_start = torch.ones(num_envs, dtype=torch.bool)
    rec.step_outcomes = None
    rec.step_accumulator = None
    rec.state_io = SimpleNamespace(
        read=lambda: state_box["s"].clone(),
        origins=torch.zeros(num_envs, 3),
    )
    rec.ctx = SimpleNamespace(read=lambda: state_box["xi"].clone())
    rec._read_cmd_frame_clip = lambda ids: (
        torch.zeros(ids.numel(), dtype=torch.long),
        torch.zeros(ids.numel(), dtype=torch.long),
    )
    return rec, env, act_term, state_box


def _quat_tilt_x(rad: torch.Tensor) -> torch.Tensor:
    """Unit quaternion (w, x, y, z) for pure roll tilt about world X."""
    half = 0.5 * rad
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), torch.sin(half), z, z], dim=-1)


def _make_upright_state(
    n: int,
    *,
    device: str | torch.device = "cpu",
    pos_xy: tuple[float, float] = (0.0, 0.0),
    vel_xy: tuple[float, float] = (0.0, 0.0),
    tilt_rad: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    dev = torch.device(device)
    s = torch.zeros(n, 71, dtype=torch.float32, device=dev)
    s[:, 0] = pos_xy[0]
    s[:, 1] = pos_xy[1]
    s[:, 2] = 0.75
    t_rad = (
        tilt_rad.to(device=dev, dtype=torch.float32)
        if isinstance(tilt_rad, torch.Tensor)
        else torch.full((n,), float(tilt_rad), dtype=torch.float32, device=dev)
    )
    s[:, 3:7] = _quat_tilt_x(t_rad)
    s[:, 36] = vel_xy[0]
    s[:, 37] = vel_xy[1]
    return s


def _make_plan(
    n: int,
    *,
    mode: int | list[int] = MODE_LEFT_SWING,
    phi: float | list[float] = 0.0,
    t1_dur: float = 0.40,
    t2_dur: float = 0.40,
    p0_xy: tuple[float, float] = (0.0, -0.12),
    p1_xy: tuple[float, float] = (0.25, 0.12),
    psi1: float = 0.0,
    p2_xy: tuple[float, float] = (0.50, -0.12),
    psi2: float = 0.0,
    stop_flag_1: float = 0.0,
    stop_flag_2: float = 0.0,
    retarget_done: bool | list[bool] = False,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    m_t = (
        torch.full((n,), mode, dtype=torch.long, device=dev)
        if isinstance(mode, int)
        else torch.tensor(mode, dtype=torch.long, device=dev)
    )
    phi_t = (
        torch.full((n,), float(phi), dtype=torch.float32, device=dev)
        if isinstance(phi, (int, float))
        else torch.tensor(phi, dtype=torch.float32, device=dev)
    )
    p0 = torch.zeros(n, 3, dtype=torch.float32, device=dev)
    p0[:, 0], p0[:, 1] = p0_xy
    p1 = torch.zeros(n, 3, dtype=torch.float32, device=dev)
    p1[:, 0], p1[:, 1] = p1_xy
    p2 = torch.zeros(n, 3, dtype=torch.float32, device=dev)
    p2[:, 0], p2[:, 1] = p2_xy
    ret_t = (
        torch.full((n,), retarget_done, dtype=torch.bool, device=dev)
        if isinstance(retarget_done, bool)
        else torch.tensor(retarget_done, dtype=torch.bool, device=dev)
    )
    return {
        "mode": m_t,
        "p0_w": p0,
        "p1_w": p1,
        "psi1_w": torch.full((n,), float(psi1), dtype=torch.float32, device=dev),
        "p2_w": p2,
        "psi2_w": torch.full((n,), float(psi2), dtype=torch.float32, device=dev),
        "phi": phi_t,
        "t1_dur": torch.full((n,), float(t1_dur), dtype=torch.float32, device=dev),
        "t2_dur": torch.full((n,), float(t2_dur), dtype=torch.float32, device=dev),
        "stop_flag_1": torch.full((n,), float(stop_flag_1), dtype=torch.float32, device=dev),
        "stop_flag_2": torch.full((n,), float(stop_flag_2), dtype=torch.float32, device=dev),
        "retarget_done": ret_t,
    }


def _make_soles(
    n: int,
    *,
    p_l_xy: tuple[float, float] = (0.0, 0.12),
    psi_l: float = 0.0,
    p_r_xy: tuple[float, float] = (0.0, -0.12),
    psi_r: float = 0.0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    p_l = torch.zeros(n, 3, dtype=torch.float32, device=dev)
    p_l[:, 0], p_l[:, 1] = p_l_xy
    p_r = torch.zeros(n, 3, dtype=torch.float32, device=dev)
    p_r[:, 0], p_r[:, 1] = p_r_xy
    return (
        p_l,
        torch.full((n,), float(psi_l), dtype=torch.float32, device=dev),
        p_r,
        torch.full((n,), float(psi_r), dtype=torch.float32, device=dev),
    )


def _make_dummy_write_kwargs(
    n: int,
    *,
    device: str | torch.device = "cpu",
    tag: torch.Tensor | None = None,
    e_land_xy: float | torch.Tensor = 0.01,
    e_land_yaw: float | torch.Tensor = 0.02,
    e_dcm: float | torch.Tensor = 0.03,
    peak_tilt: float | torch.Tensor = 0.05,
    max_slip: float | torch.Tensor = 0.005,
    max_torque_ratio: float | torch.Tensor = 0.40,
    fell: bool | torch.Tensor = False,
    pushed: bool | torch.Tensor = False,
    retargeted: bool | torch.Tensor = False,
    mid_valid: bool | torch.Tensor = True,
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)

    def _f(v):
        return (
            v.to(device=dev, dtype=torch.float32)
            if isinstance(v, torch.Tensor)
            else torch.full((n,), float(v), dtype=torch.float32, device=dev)
        )

    def _b(v):
        return (
            v.to(device=dev, dtype=torch.bool)
            if isinstance(v, torch.Tensor)
            else torch.full((n,), bool(v), dtype=torch.bool, device=dev)
        )

    start_core = torch.zeros(n, OBS_STATE_CORE_DIM, dtype=torch.float32, device=dev)
    mid_core = torch.ones(n, OBS_STATE_CORE_DIM, dtype=torch.float32, device=dev)
    if tag is not None:
        tag_f = tag.to(device=dev, dtype=torch.float32)
        start_core[:, 0] = tag_f
        mid_core[:, 0] = tag_f + 1000.0
    return {
        "start_obs_state_core": start_core,
        "start_q_legs": torch.zeros(n, LEG_JOINT_DIM, dtype=torch.float32, device=dev),
        "start_dq_legs": torch.zeros(n, LEG_JOINT_DIM, dtype=torch.float32, device=dev),
        "start_xi_contact": torch.zeros(n, CONTACT_XI_DIM, dtype=torch.float32, device=dev),
        "start_query": torch.zeros(n, STEP_QUERY_DIM, dtype=torch.float32, device=dev),
        "start_mode": torch.zeros(n, dtype=torch.int8, device=dev),
        "start_phi": torch.zeros(n, dtype=torch.float32, device=dev),
        "start_contacts": torch.tensor([[0.0, 1.0]], device=dev).expand(n, 2).clone(),
        "mid_obs_state_core": mid_core,
        "mid_q_legs": torch.full((n, LEG_JOINT_DIM), 0.25, dtype=torch.float32, device=dev),
        "mid_dq_legs": torch.full((n, LEG_JOINT_DIM), -0.1, dtype=torch.float32, device=dev),
        "mid_xi_contact": torch.zeros(n, CONTACT_XI_DIM, dtype=torch.float32, device=dev),
        "mid_query": torch.full((n, STEP_QUERY_DIM), 0.5, dtype=torch.float32, device=dev),
        "mid_mode": torch.zeros(n, dtype=torch.int8, device=dev),
        "mid_phi": torch.full((n,), 0.40, dtype=torch.float32, device=dev),
        "mid_contacts": torch.tensor([[0.0, 1.0]], device=dev).expand(n, 2).clone(),
        "mid_valid": _b(mid_valid),
        "retargeted_before_mid": torch.zeros(n, dtype=torch.bool, device=dev),
        "retargeted_after_mid": torch.zeros(n, dtype=torch.bool, device=dev),
        "e_land_xy": _f(e_land_xy),
        "e_land_yaw": _f(e_land_yaw),
        "e_dcm": _f(e_dcm),
        "peak_tilt": _f(peak_tilt),
        "max_slip": _f(max_slip),
        "max_torque_ratio": _f(max_torque_ratio),
        "fell": _b(fell),
        "end_phi": torch.ones(n, dtype=torch.float32, device=dev),
        "step_ticks": torch.full((n,), 20, dtype=torch.int32, device=dev),
        "pushed_in_step": _b(pushed),
        "retargeted_in_step": _b(retargeted),
        "end_contacts": torch.tensor([[1.0, 1.0]], device=dev).expand(n, 2).clone(),
        "contacts_valid": torch.ones(n, dtype=torch.bool, device=dev),
        "stance_contact_frac": torch.ones(n, dtype=torch.float32, device=dev),
        "swing_contact_frac": torch.full((n,), 0.05, dtype=torch.float32, device=dev),
    }


def _wrap_angle_rad(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------------------
# 1. Terminal Row extra_state & ReplayBuffer Hygiene
# ---------------------------------------------------------------------------


def test_recorder_pre_reset_terminal_extra_state_live_and_fallback():
    """record_pre_reset reads live imagination_state_view (post replan_on_push) & falls back."""
    e, cap = 2, 16
    live_plan = {
        "p1_w": torch.tensor([[0.20, 0.12, 0.0], [0.22, -0.12, 0.0]]),
        "psi1_w": torch.tensor([0.10, -0.10]),
        "retarget_done": torch.tensor([False, False]),
        "path_episode_id": torch.tensor([11, 22], dtype=torch.int32),
    }
    cmd_live = SimpleNamespace(imagination_state_view=lambda: live_plan)
    buf = ReplayBuffer(e, cap, 71, 29, 41, device="cpu", footstep_walk=True)
    rec, env, _, state_box = _make_stub_recorder(buf, e, cmd_obj=cmd_live)
    all_ids = torch.arange(e, dtype=torch.long)

    state_box["s"][:, 0] = 0.0
    rec.record_post_reset(all_ids)
    # Seed an extra key only present in prev_extra to verify partial-key fallback merging.
    rec.prev_extra["only_in_prev"] = torch.tensor([7.5, -3.25])

    # Advance one surviving step (row 0 written, prev_extra holds pre-mutation values for row 1).
    state_box["s"][:, 0] = 1.0
    rec.record_post_step()

    # Simulate mid-step replan_on_push mutating live plan BEFORE record_pre_reset.
    live_plan["p1_w"][0] = torch.tensor([0.45, 0.25, 0.0])
    live_plan["psi1_w"][0] = 0.55
    live_plan["retarget_done"][0] = True
    state_box["s"][:, 0] = 2.0
    env.reset_terminated[:] = torch.tensor([True, False])
    rec.record_pre_reset(all_ids)

    # Row 1 (surviving pre-terminal row T) preserves pre-mutation prev_extra.
    torch.testing.assert_close(buf.extra_state["p1_w"][0, 1], torch.tensor([0.20, 0.12, 0.0]))
    assert not bool(buf.extra_state["retarget_done"][0, 1].item())
    # Row 2 (terminal row T+1) reflects live replan_on_push mutation + partial prev_extra fallback.
    assert bool(buf.terminal[0, 2].item()) and bool(buf.terminal[1, 2].item())
    torch.testing.assert_close(buf.extra_state["p1_w"][0, 2], torch.tensor([0.45, 0.25, 0.0]))
    assert buf.extra_state["psi1_w"][0, 2].item() == pytest.approx(0.55)
    assert bool(buf.extra_state["retarget_done"][0, 2].item())
    assert int(buf.extra_state["path_episode_id"][1, 2].item()) == 22
    assert buf.extra_state["only_in_prev"][0, 2].item() == pytest.approx(7.5)
    assert buf.extra_state["only_in_prev"][1, 2].item() == pytest.approx(-3.25)

    # Fallback when live view method is absent completely.
    buf_fb = ReplayBuffer(e, cap, 71, 29, 41, device="cpu", footstep_walk=True)
    rec_fb, env_fb, _, sb_fb = _make_stub_recorder(buf_fb, e, cmd_obj=SimpleNamespace())
    rec_fb.record_post_reset(all_ids)
    rec_fb.prev_extra = {
        "p1_w": torch.tensor([[0.31, 0.14, 0.0], [0.29, -0.14, 0.0]]),
        "path_s_cursor": torch.tensor([1.25, 2.50]),
    }
    sb_fb["s"][:, 0] = 1.0
    env_fb.reset_terminated[:] = torch.tensor([True, True])
    rec_fb.record_pre_reset(all_ids)

    assert bool(buf_fb.terminal[0, 1].item())
    torch.testing.assert_close(buf_fb.extra_state["p1_w"][0, 1], torch.tensor([0.31, 0.14, 0.0]))
    torch.testing.assert_close(buf_fb.extra_state["path_s_cursor"][:, 1], torch.tensor([1.25, 2.50]))


def test_recorder_done_double_label_invariant_and_term_base():
    """Row T has done=0, terminal row T+1 has done=terminated, and term_base isolates base falls."""
    e, cap = 4, 32
    # env 0: root_tilt (base=1, done=1)
    # env 1: root_height (base=1, done=1)
    # env 2: footstep_td_miss only (base=0, done=1)
    # env 3: time_out (base=0, done=0)
    term_map = {
        "root_tilt": torch.tensor([True, False, False, False]),
        "root_height": torch.tensor([False, True, False, False]),
        "footstep_td_miss": torch.tensor([False, False, True, False]),
    }
    tm = SimpleNamespace(
        active_terms=tuple(term_map.keys()),
        get_term=lambda nm: term_map.get(nm),
    )
    buf = ReplayBuffer(e, cap, 71, 29, 41, device="cpu", footstep_walk=True)
    rec, env, _, state_box = _make_stub_recorder(buf, e, term_manager=tm)
    all_ids = torch.arange(e, dtype=torch.long)

    rec.record_post_reset(all_ids)
    for t in range(1, 6):
        state_box["s"][:, 0] = float(t)
        rec.record_post_step()

    state_box["s"][:, 0] = 6.0
    env.reset_terminated[:] = torch.tensor([True, True, True, False])
    rec.record_pre_reset(all_ids)

    # Row T (index 5) is surviving pre-terminal -> done == 0 and term_base == 0 everywhere.
    assert torch.equal(buf.done[:, 5], torch.zeros(e))
    assert not bool(buf.terminal[:, 5].any().item())
    assert buf.term_base is not None
    assert torch.equal(buf.term_base[:, 5], torch.zeros(e))

    # Row T+1 (index 6) is terminal -> done matches reset_terminated, term_base matches height|tilt.
    assert bool(buf.terminal[:, 6].all().item())
    torch.testing.assert_close(buf.done[:, 6], torch.tensor([1.0, 1.0, 1.0, 0.0]))
    torch.testing.assert_close(buf.term_base[:, 6], torch.tensor([1.0, 1.0, 0.0, 0.0]))


def test_replay_buffer_extra_state_wraparound_clears_stale_slots():
    """ReplayBuffer.add clears stale extra_state slots on wrap-around when None or omitted."""
    e, cap = 2, 4
    buf = ReplayBuffer(e, cap, 6, 3, 8, device="cpu", omni_walk=True)
    ids = torch.arange(e, dtype=torch.long)
    z_s = torch.zeros(e, 6)
    z_a = torch.zeros(e, 3)
    z_x = torch.zeros(e, 8)
    z_f = torch.zeros(e)
    z_l = torch.zeros(e, dtype=torch.long)
    z_b = torch.zeros(e, dtype=torch.bool)

    # Fill all 4 slots with distinct non-zero extra_state values (float32 + int32).
    for t in range(cap):
        buf.add(
            ids, z_s, z_a, z_a, z_x, z_f, z_f, z_l, z_l, z_b, z_b,
            extra_state={
                "a": torch.full((e, 2), float(t + 10)),
                "b": torch.full((e,), float(t + 20)),
                "path_episode_id": torch.full((e,), t + 100, dtype=torch.int32),
            },
        )
    assert torch.equal(buf.ptr, torch.zeros(e, dtype=torch.long))

    # Slot 0: overwrite with extra_state=None -> all keys zeroed.
    buf.add(ids, z_s, z_a, z_a, z_x, z_f, z_f, z_l, z_l, z_b, z_b, extra_state=None)
    assert torch.equal(buf.extra_state["a"][:, 0], torch.zeros(e, 2))
    assert torch.equal(buf.extra_state["b"][:, 0], torch.zeros(e))
    assert torch.equal(buf.extra_state["path_episode_id"][:, 0], torch.zeros(e, dtype=torch.int32))
    # Untouched slot 1 remains intact.
    assert torch.equal(buf.extra_state["b"][:, 1], torch.full((e,), 21.0))

    # Slot 1: overwrite with empty dict {} -> all keys zeroed.
    buf.add(ids, z_s, z_a, z_a, z_x, z_f, z_f, z_l, z_l, z_b, z_b, extra_state={})
    assert torch.equal(buf.extra_state["a"][:, 1], torch.zeros(e, 2))
    assert torch.equal(buf.extra_state["b"][:, 1], torch.zeros(e))
    assert torch.equal(buf.extra_state["path_episode_id"][:, 1], torch.zeros(e, dtype=torch.int32))

    # Slot 2: overwrite with only key "a" -> "a" updated, omitted keys "b" and int32 ID zeroed.
    buf.add(
        ids, z_s, z_a, z_a, z_x, z_f, z_f, z_l, z_l, z_b, z_b,
        extra_state={"a": torch.full((e, 2), 99.0)},
    )
    assert torch.equal(buf.extra_state["a"][:, 2], torch.full((e, 2), 99.0))
    assert torch.equal(buf.extra_state["b"][:, 2], torch.zeros(e))
    assert torch.equal(buf.extra_state["path_episode_id"][:, 2], torch.zeros(e, dtype=torch.int32))
    # Slot 3 still holds original values.
    assert torch.equal(buf.extra_state["path_episode_id"][:, 3], torch.full((e,), 103, dtype=torch.int32))


def test_replay_buffer_sample_windows_extra_state_alignment():
    """sample_windows defaults to extra_state=None; include_extra_state=True aligns index k."""
    torch.manual_seed(123)
    e, cap, k = 1, 8, 4
    buf = ReplayBuffer(e, cap, 4, 2, 6, device="cpu", footstep_walk=True)
    ids = torch.tensor([0], dtype=torch.long)
    z_a = torch.zeros(1, 2)
    z_x = torch.zeros(1, 6)
    z_l = torch.zeros(1, dtype=torch.long)

    # Write a throwaway episode of 5 rows first so the next episode wraps around ring slot 0.
    for t in range(5):
        s = torch.full((1, 4), -1.0)
        buf.add(
            ids, s, z_a, z_a, z_x, torch.zeros(1), torch.zeros(1), z_l, z_l,
            torch.tensor([t == 4]), torch.tensor([t == 0]),
            extra_state={"tag": torch.tensor([-99.0]), "vec": torch.full((1, 3), -99.0)},
        )
    buf.end_episode(ids)

    # Episode 1 has exactly k+1 = 5 rows (t=0..3 surviving, t=4 terminal), wrapping slots 5,6,7,0,1.
    for t in range(k + 1):
        is_term = t == k
        tag_val = 500.0 if is_term else float(t + 1)
        s = torch.full((1, 4), float(t + 1))
        buf.add(
            ids, s, z_a, z_a, z_x, torch.zeros(1),
            torch.tensor([1.0 if is_term else 0.0]),
            z_l, z_l,
            torch.tensor([is_term]), torch.tensor([t == 0]),
            extra_state={"tag": torch.tensor([tag_val]), "vec": torch.full((1, 3), tag_val * 2.0)},
        )

    # Default call keeps extra_state=None.
    wb_default = buf.sample_windows(16, k)
    assert wb_default.extra_state is None

    # Opt-in include_extra_state=True returns (k+1, n, ...) aligned with states & terminal row at k.
    wb = buf.sample_windows(16, k, include_extra_state=True)
    assert wb.extra_state is not None
    assert wb.extra_state["tag"].shape == (k + 1, 16)
    assert wb.extra_state["vec"].shape == (k + 1, 16, 3)
    expected_tags = torch.tensor([1.0, 2.0, 3.0, 4.0, 500.0])[:, None].expand(k + 1, 16)
    torch.testing.assert_close(wb.extra_state["tag"], expected_tags)
    torch.testing.assert_close(
        wb.extra_state["vec"],
        expected_tags.unsqueeze(-1).expand(k + 1, 16, 3) * 2.0,
    )
    torch.testing.assert_close(
        wb.states[:, :, 0],
        torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])[:, None].expand(k + 1, 16),
    )
    torch.testing.assert_close(wb.done[-1], torch.ones(16))
    torch.testing.assert_close(wb.done[:-1], torch.zeros(k - 1, 16))

    # Legacy mode (omni_walk=False) always returns extra_state=None.
    legacy = ReplayBuffer(1, 8, 4, 2, 6, device="cpu", omni_walk=False)
    for t in range(6):
        legacy.add(
            ids, torch.full((1, 4), float(t)), z_a, z_a, z_x, torch.zeros(1), torch.zeros(1),
            z_l, z_l, torch.tensor([False]), torch.tensor([t == 0]),
            extra_state={"ignored": torch.tensor([1.0])},
        )
    assert legacy.sample_windows(4, 2, include_extra_state=True).extra_state is None


def test_replay_buffer_sample_starts_skips_terminal_and_legacy_compat():
    """sample_starts skips terminal rows, preserves synth_state, and keeps legacy mode clean."""
    torch.manual_seed(7)
    e, cap = 2, 24
    buf = ReplayBuffer(e, cap, 4, 2, 6, device="cpu", footstep_walk=True)
    ids = torch.arange(e, dtype=torch.long)
    z_a = torch.zeros(e, 2)
    z_x = torch.zeros(e, 6)
    z_l = torch.zeros(e, dtype=torch.long)

    # Alternate short 2-row episodes: row 0 surviving (s=100+ep), row 1 terminal (s=-999).
    for ep in range(8):
        val = float(100 + ep)
        buf.add(
            ids, torch.full((e, 4), val), z_a + ep, z_a + ep, z_x,
            torch.zeros(e), torch.zeros(e), z_l, z_l,
            torch.zeros(e, dtype=torch.bool), torch.ones(e, dtype=torch.bool),
            extra_state={"tag": torch.full((e,), val), "ep_i32": torch.full((e,), ep, dtype=torch.int32)},
        )
        buf.add(
            ids, torch.full((e, 4), -999.0), z_a, z_a, z_x,
            torch.zeros(e), torch.ones(e), z_l, z_l,
            torch.ones(e, dtype=torch.bool), torch.zeros(e, dtype=torch.bool),
            extra_state={"tag": torch.full((e,), -999.0), "ep_i32": torch.full((e,), -1, dtype=torch.int32)},
        )
        buf.end_episode(ids)

    sb = buf.sample_starts(256, hist=3)
    assert sb.synth_state is not None
    assert (sb.state[:, 0] >= 100.0).all(), "sample_starts returned a terminal row"
    torch.testing.assert_close(sb.synth_state["tag"], sb.state[:, 0])
    assert (sb.synth_state["ep_i32"] >= 0).all()
    assert sb.synth_state["ep_i32"].dtype == torch.int32
    assert sb.hist_states.shape == (3, 256, 4)
    assert sb.hist_actions.shape == (3, 256, 2)

    # Legacy mode compatibility (omni_walk=False).
    leg = ReplayBuffer(e, cap, 4, 2, 6, device="cpu", omni_walk=False)
    for t in range(8):
        is_term = t in (3, 7)
        leg.add(
            ids, torch.full((e, 4), -5.0 if is_term else float(t)), z_a, z_a, z_x,
            torch.zeros(e), torch.full((e,), 1.0 if is_term else 0.0), z_l, z_l,
            torch.full((e,), is_term, dtype=torch.bool),
            torch.full((e,), t in (0, 4), dtype=torch.bool),
        )
        if is_term:
            leg.end_episode(ids)
    sb_leg = leg.sample_starts(64, hist=2)
    assert (sb_leg.state[:, 0] >= 0.0).all()
    assert sb_leg.synth_state is None
    assert sb_leg.ema_vel_err is None
    assert sb_leg.cmd_raw is None
    assert sb_leg.c_cmd is None
    assert sb_leg.support_history is None


# ---------------------------------------------------------------------------
# 2. Pure Real-Sim StepOutcomeBuffer & StepOutcomeAccumulator (C3 / D2 / E1)
# ---------------------------------------------------------------------------


def test_step_outcome_provenance_and_serialization():
    """Enforces label_source=='real_sim' and policy_ckpt_sha across init, state_dict, and merge."""
    for bad_src in ("world_model", "counterfactual", "imagined", ""):
        with pytest.raises(ValueError, match="real_sim"):
            StepOutcomeBuffer(8, "cpu", label_source=bad_src)

    custom_thr = StepOutcomeThresholds(
        max_peak_tilt_rad=math.radians(15.0),
        max_e_land_xy_m=0.04,
        max_e_land_yaw_rad=0.12,
        max_slip_m=0.03,
        max_torque_ratio=0.90,
    )
    buf_a = StepOutcomeBuffer(6, "cpu", policy_ckpt_sha="sha_v3_aaa", thresholds=custom_thr)
    assert buf_a.label_source == LABEL_SOURCE_REAL_SIM
    assert buf_a.policy_ckpt_sha == "sha_v3_aaa"

    tags_a = torch.tensor([1.0, 2.0, 3.0])
    buf_a.write_masked(torch.ones(3, dtype=torch.bool), **_make_dummy_write_kwargs(3, tag=tags_a))

    sd = buf_a.state_dict()
    assert sd["label_source"] == "real_sim"
    assert sd["policy_ckpt_sha"] == "sha_v3_aaa"
    assert sd["capacity"] == 6
    assert sd["tensors"]["valid"].shape == (6,)  # unread sink slot excluded

    restored = StepOutcomeBuffer.from_state_dict(sd, device="cpu")
    assert restored.label_source == "real_sim"
    assert restored.policy_ckpt_sha == "sha_v3_aaa"
    assert restored.thresholds == custom_thr
    assert restored.size == 3
    torch.testing.assert_close(restored.start_obs_state_core[:3, 0], tags_a)

    # Corrupted label_source rejected by from_state_dict & load_state_dict.
    bad_sd = dict(sd, label_source="world_model")
    with pytest.raises(ValueError, match="real_sim"):
        StepOutcomeBuffer.from_state_dict(bad_sd)
    with pytest.raises(ValueError, match="real_sim"):
        StepOutcomeBuffer(6, "cpu").load_state_dict(bad_sd)

    # Mismatched policy_ckpt_sha rejected on load_state_dict unless allow_sha_mismatch=True.
    buf_other = StepOutcomeBuffer(6, "cpu", policy_ckpt_sha="sha_v2_bbb")
    with pytest.raises(ValueError, match="policy_ckpt_sha"):
        buf_other.load_state_dict(sd)
    buf_other.load_state_dict(sd, allow_sha_mismatch=True)
    assert buf_other.policy_ckpt_sha == "sha_v3_aaa"
    assert buf_other.size == 3

    # Mismatched policy_ckpt_sha rejected on merge unless allow_sha_mismatch=True.
    buf_b = StepOutcomeBuffer(6, "cpu", policy_ckpt_sha="sha_v2_bbb")
    buf_b.write_masked(
        torch.ones(2, dtype=torch.bool),
        **_make_dummy_write_kwargs(2, tag=torch.tensor([10.0, 11.0]), e_land_xy=0.045),
    )
    with pytest.raises(ValueError, match="policy_ckpt_sha"):
        buf_a.merge(buf_b)

    # Tampered label_source rejected on merge.
    buf_fake = StepOutcomeBuffer(4, "cpu", policy_ckpt_sha="sha_v3_aaa")
    buf_fake.label_source = "world_model"
    with pytest.raises(ValueError, match="real_sim"):
        buf_a.merge(buf_fake)

    # Empty untagged buffer adopts other.policy_ckpt_sha on merge.
    buf_empty = StepOutcomeBuffer(8, "cpu")
    assert buf_empty.merge(buf_a) == 3
    assert buf_empty.policy_ckpt_sha == "sha_v3_aaa"

    # Override merges cleanly and recomputes feasible under target's stricter threshold (0.04 m).
    assert buf_b.feasible[:2].all()  # 0.045 <= 0.05 default
    assert buf_a.merge(buf_b, allow_sha_mismatch=True) == 2
    assert buf_a.size == 5
    torch.testing.assert_close(
        buf_a.start_obs_state_core[:5, 0],
        torch.tensor([1.0, 2.0, 3.0, 10.0, 11.0]),
    )
    assert buf_a.feasible[:3].all()
    assert not buf_a.feasible[3:5].any()  # 0.045 > 0.04 custom_thr


def test_step_outcome_normal_touchdown_exact_metrics_and_dcm_parity():
    """Verifies exact touchdown metrics, ±pi yaw wrap, DCM/xi/FK/joint-name parity."""
    # Exact joint-name contract parity.
    assert tuple(G1_LEG_JOINT_NAMES) == tuple(G1_JOINT_NAMES[:12])

    # Exact StateSpec.normalize_xi parity on contact slice [0:6].
    gen = torch.Generator().manual_seed(17)
    xi_raw = torch.rand(12, 41, generator=gen)
    spec = StateSpec(StateSpecCfg(omni_walk=True), device="cpu")
    torch.testing.assert_close(
        normalize_contact_xi(xi_raw),
        spec.normalize_xi(xi_raw)[..., :6],
        atol=1e-7,
        rtol=0.0,
    )

    # Bit-exact parity with footstep_sampler.compute_target_capture_point_xy (incl. stop_flag_1).
    modes = torch.tensor([0, 1, 2, 0, 1, 0, 1, 2], dtype=torch.long)
    p0 = torch.randn(8, 3, generator=gen)
    p1 = torch.randn(8, 3, generator=gen)
    p2 = torch.randn(8, 3, generator=gen)
    sf1 = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    sf2 = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    t2 = torch.tensor([0.35, 0.45, 0.40, 0.30, 0.50, 0.05, 0.55, 0.25])  # includes t2 < 0.10 clamp
    torch.testing.assert_close(
        compute_target_capture_point_xy(modes, p0, p1, p2, sf2, t2, G1_OMEGA_0, stop_flag_1=sf1),
        fs_compute_target_capture_point_xy(modes, p0, p1, p2, sf2, t2, G1_OMEGA_0, stop_flag_1=sf1),
        atol=0.0,
        rtol=0.0,
    )

    # Exact sole_kinematics_from_ankles parity with sole_points_fk center (index 1).
    pos_l = torch.randn(6, 3, generator=gen)
    pos_r = torch.randn(6, 3, generator=gen)
    ql = quat_from_rotvec(torch.randn(6, 3, generator=gen) * 0.5)
    qr = quat_from_rotvec(torch.randn(6, 3, generator=gen) * 0.5)
    vl = torch.randn(6, 3, generator=gen)
    wl = torch.randn(6, 3, generator=gen)
    vr = torch.randn(6, 3, generator=gen)
    wr = torch.randn(6, 3, generator=gen)
    (pl_s, _, pr_s, _), (vl_s, vr_s) = sole_kinematics_from_ankles(
        pos_l, ql, pos_r, qr, vl, wl, vr, wr
    )
    ref_pl, ref_vl = sole_points_fk(pos_l, ql, vl, wl)
    ref_pr, ref_vr = sole_points_fk(pos_r, qr, vr, wr)
    torch.testing.assert_close(pl_s, ref_pl[:, 1, :], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(pr_s, ref_pr[:, 1, :], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(vl_s, ref_vl[:, 1, :], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(vr_s, ref_vr[:, 1, :], atol=1e-6, rtol=0.0)

    # tilt_rad_from_quat parity against rotations.projected_gravity.
    pg = projected_gravity(ql)
    torch.testing.assert_close(
        tilt_rad_from_quat(ql),
        torch.acos((-pg[:, 2]).clamp(-1.0, 1.0)),
        atol=1e-6,
        rtol=0.0,
    )

    # Drive 2 envs through a 4-tick normal touchdown (dt=0.10, t1_dur=0.40 -> phi=0, 0.25, 0.5, 0.75, 1.0).
    # Env 0: L_swing (stop_flag_1=0), ±pi yaw wrap (+pi - 0.04 vs -pi + 0.06 -> 0.10 rad).
    # Env 1: R_swing (stop_flag_1=1 closing stop -> p_cap_xy = midpoint(p0, p1)).
    buf = StepOutcomeBuffer(16, "cpu", policy_ckpt_sha="exact_test")
    acc = StepOutcomeAccumulator(
        2, buf, dt=0.10, omega_0=G1_OMEGA_0, capture_point_fn=fs_compute_target_capture_point_xy,
        generator=torch.Generator().manual_seed(5),
    )
    plan0 = _make_plan(2, mode=[MODE_LEFT_SWING, MODE_RIGHT_SWING], phi=0.0, t1_dur=0.40, t2_dur=0.40)
    plan0["p0_w"][0] = torch.tensor([0.0, -0.12, 0.0])
    plan0["p1_w"][0] = torch.tensor([0.30, 0.12, 0.0])
    plan0["p2_w"][0] = torch.tensor([0.60, -0.12, 0.0])
    plan0["psi1_w"][0] = math.pi - 0.04
    plan0["stop_flag_1"][0] = 0.0
    plan0["stop_flag_2"][0] = 0.0

    plan0["p0_w"][1] = torch.tensor([1.0, 0.12, 0.0])
    plan0["p1_w"][1] = torch.tensor([1.0, -0.12, 0.0])
    plan0["p2_w"][1] = torch.tensor([2.5, 0.50, 0.0])  # ignored because stop_flag_1 == 1
    plan0["psi1_w"][1] = -math.pi + 0.03
    plan0["stop_flag_1"][1] = 1.0
    plan0["stop_flag_2"][1] = 0.0

    soles0 = (
        torch.tensor([[0.0, 0.12, 0.0], [1.0, 0.12, 0.0]]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([[0.0, -0.12, 0.0], [1.0, -0.12, 0.0]]),
        torch.tensor([0.0, 0.0]),
    )
    s0 = _make_upright_state(2)
    acc.reset(None, s0, plan0, sole_poses=soles0, xi=xi_raw[:2])

    tilts = [0.05, 0.22, 0.14, 0.08]
    torques = [0.30, 0.88, 0.65, 0.42]
    slips_env0 = [(0.0, 0.0), (0.03, 0.0), (0.01, 0.0), (0.015, 0.0)]  # max = 0.03
    slips_env1 = [(0.0, 0.0), (0.0, 0.01), (0.012, 0.016), (0.0, 0.0)]  # max = 0.02

    for tick in range(1, 5):
        s_t = _make_upright_state(2, tilt_rad=torch.tensor([tilts[tick - 1], tilts[tick - 1] * 0.5]))
        if tick == 4:
            s_t[0, 0:2] = torch.tensor([0.32, 0.10])
            s_t[0, 36:38] = torch.tensor([0.50, -0.20])
            s_t[1, 0:2] = torch.tensor([1.03, 0.04])
            s_t[1, 36:38] = torch.tensor([0.0, 0.0])

        pl_t = soles0[0].clone()
        pr_t = soles0[2].clone()
        # Move stance foot by slip (env0 stance=R, env1 stance=L).
        pr_t[0, 0] += slips_env0[tick - 1][0]
        pr_t[0, 1] += slips_env0[tick - 1][1]
        pl_t[1, 0] += slips_env1[tick - 1][0]
        pl_t[1, 1] += slips_env1[tick - 1][1]
        psi_l_t = torch.zeros(2)
        psi_r_t = torch.zeros(2)
        if tick == 4:
            # Swing foot landing error: env0 = (0.03, 0.04) -> 0.05? use (0.024, 0.018) -> 0.03 m.
            pl_t[0, 0:2] = torch.tensor([0.324, 0.138])
            psi_l_t[0] = -math.pi + 0.06  # wrap diff from pi - 0.04 is exactly 0.10 rad
            # Env1 (R_swing): error (-0.01, 0.0) -> 0.01 m, yaw wrap diff = 0.08 rad.
            pr_t[1, 0:2] = torch.tensor([0.99, -0.12])
            psi_r_t[1] = math.pi - 0.05

        if tick < 4:
            plan_next = {k: v.clone() for k, v in plan0.items()}
            plan_next["phi"] = torch.full((2,), 0.25 * tick)
        else:
            # Touchdown transitions into DS_STOP.
            plan_next = _make_plan(2, mode=MODE_DS_STOP, phi=1.0)

        acc.step(
            s_t,
            plan_next,
            sole_poses=(pl_t, psi_l_t, pr_t, psi_r_t),
            xi=xi_raw[:2],
            torque_ratio=torch.tensor([torques[tick - 1], torques[tick - 1] * 0.5]),
        )

    assert buf.size == 2
    assert buf.e_land_xy[0].item() == pytest.approx(0.03, abs=1e-6)
    assert buf.e_land_yaw[0].item() == pytest.approx(0.10, abs=1e-5)
    assert buf.peak_tilt[0].item() == pytest.approx(0.22, abs=1e-5)
    assert buf.max_slip[0].item() == pytest.approx(0.03, abs=1e-6)
    assert buf.max_torque_ratio[0].item() == pytest.approx(0.88, abs=1e-6)
    assert not bool(buf.fell[0].item())
    assert bool(buf.feasible[0].item())
    assert buf.end_phi[0].item() == pytest.approx(1.0, abs=1e-6)
    assert int(buf.step_ticks[0].item()) == 4

    exp_pcap = fs_compute_target_capture_point_xy(
        plan0["mode"], plan0["p0_w"], plan0["p1_w"], plan0["p2_w"],
        plan0["stop_flag_2"], plan0["t2_dur"], G1_OMEGA_0, stop_flag_1=plan0["stop_flag_1"],
    )
    xi_dcm_0 = torch.tensor([0.32, 0.10]) + torch.tensor([0.50, -0.20]) / G1_OMEGA_0
    assert buf.e_dcm[0].item() == pytest.approx(float(torch.linalg.norm(xi_dcm_0 - exp_pcap[0])), abs=1e-5)

    # Env 1 closing stop: p_cap = (1.0, 0.0), xi_dcm = (1.03, 0.04) -> e_dcm = 0.05 m.
    assert buf.e_land_xy[1].item() == pytest.approx(0.01, abs=1e-6)
    assert buf.e_land_yaw[1].item() == pytest.approx(0.08, abs=1e-5)
    assert buf.e_dcm[1].item() == pytest.approx(0.05, abs=1e-6)
    assert buf.peak_tilt[1].item() == pytest.approx(0.11, abs=1e-5)
    assert buf.max_slip[1].item() == pytest.approx(0.02, abs=1e-6)
    assert buf.max_torque_ratio[1].item() == pytest.approx(0.44, abs=1e-6)
    assert not bool(buf.fell[1].item())
    assert bool(buf.feasible[1].item())


def test_step_outcome_e1_threshold_boundaries_and_sample_override():
    """Verifies each E1 default feasibility threshold just inside/at vs just outside + override."""
    thr = DEFAULT_STEP_OUTCOME_THRESHOLDS
    assert thr.max_peak_tilt_rad == pytest.approx(math.radians(18.0))
    assert thr.max_e_land_xy_m == pytest.approx(0.05)
    assert thr.max_e_land_yaw_rad == pytest.approx(0.15)
    assert thr.max_slip_m == pytest.approx(0.04)
    assert thr.max_torque_ratio == pytest.approx(0.95)

    base = {
        "fell": False,
        "peak_tilt": thr.max_peak_tilt_rad,
        "e_land_xy": thr.max_e_land_xy_m,
        "e_land_yaw": thr.max_e_land_yaw_rad,
        "max_slip": thr.max_slip_m,
        "max_torque_ratio": thr.max_torque_ratio,
    }
    eps = 1e-4

    def _eval(overrides: dict[str, float | bool]) -> bool:
        vals = dict(base, **overrides)
        res = compute_step_feasible(
            torch.tensor([vals["fell"]], dtype=torch.bool),
            torch.tensor([vals["peak_tilt"]], dtype=torch.float32),
            torch.tensor([vals["e_land_xy"]], dtype=torch.float32),
            torch.tensor([vals["e_land_yaw"]], dtype=torch.float32),
            torch.tensor([vals["max_slip"]], dtype=torch.float32),
            torch.tensor([vals["max_torque_ratio"]], dtype=torch.float32),
        )
        return bool(res[0].item())

    # Exact boundary passes; fell=True always fails even with zero errors.
    assert _eval({}) is True
    assert _eval({
        "fell": True, "peak_tilt": 0.0, "e_land_xy": 0.0,
        "e_land_yaw": 0.0, "max_slip": 0.0, "max_torque_ratio": 0.0,
    }) is False

    for field, limit in (
        ("peak_tilt", thr.max_peak_tilt_rad),
        ("e_land_xy", thr.max_e_land_xy_m),
        ("e_land_yaw", thr.max_e_land_yaw_rad),
        ("max_slip", thr.max_slip_m),
        ("max_torque_ratio", thr.max_torque_ratio),
    ):
        assert _eval({field: limit - eps}) is True, f"{field} just inside should pass"
        assert _eval({field: limit}) is True, f"{field} exact boundary should pass"
        assert _eval({field: limit + eps}) is False, f"{field} just outside should fail"

    # Custom threshold override at sample() time does not mutate stored buf.feasible.
    buf = StepOutcomeBuffer(8, "cpu")
    buf.write_masked(
        torch.ones(2, dtype=torch.bool),
        **_make_dummy_write_kwargs(
            2,
            e_land_xy=torch.tensor([0.02, 0.04]),
            max_torque_ratio=torch.tensor([0.50, 0.85]),
        ),
    )
    assert buf.feasible[:2].tolist() == [True, True]

    strict = StepOutcomeThresholds(max_e_land_xy_m=0.03, max_torque_ratio=0.80)
    batch = buf.sample(64, thresholds=strict, generator=torch.Generator().manual_seed(0))
    expected = (batch.e_land_xy <= 0.03) & (batch.max_torque_ratio <= 0.80)
    assert torch.equal(batch.feasible, expected)
    assert buf.feasible[:2].tolist() == [True, True]


def test_step_outcome_termination_no_survivor_bias_and_timeout_handling():
    """Terminated steps record fell=True & real e_land_xy; time_out discards unless exact TD."""
    # 6 envs:
    # 0: tilt termination mid-step (phi=0.50)
    # 1: height termination mid-step (phi=0.50)
    # 2: td_miss termination at touchdown (phi=1.0)
    # 3: body_contact termination mid-step (phi=0.50)
    # 4: incomplete time_out (terminated=False, phi=0.50) -> DISCARDED
    # 5: exact-TD time_out (terminated=False, phi=1.0) -> FINALIZED with fell=False
    buf = StepOutcomeBuffer(16, "cpu")
    acc = StepOutcomeAccumulator(6, buf, dt=0.10, generator=torch.Generator().manual_seed(11))
    init_phi = [0.40, 0.40, 0.75, 0.40, 0.40, 0.75]
    plan = _make_plan(6, mode=MODE_LEFT_SWING, phi=init_phi, t1_dur=0.40, p1_xy=(0.30, 0.12))
    acc.reset(None, _make_upright_state(6), plan, sole_poses=_make_soles(6))

    s_term = _make_upright_state(6, tilt_rad=torch.tensor([0.60, 0.10, 0.05, 0.12, 0.05, 0.04]))
    s_term[1, 2] = 0.28  # low pelvis height
    pl, psil, pr, psir = _make_soles(6)
    # Distinct swing landing offsets so we verify real e_land_xy preserved (no survivor bias).
    expected_err = [0.17, 0.23, 0.29, 0.11, 0.42, 0.02]
    for i, err in enumerate(expected_err):
        pl[i, 0] = 0.30 + err
        pl[i, 1] = 0.12

    terminated = torch.tensor([True, True, True, True, False, False])
    all_ids = torch.arange(6, dtype=torch.long)
    acc.pre_reset(all_ids, s_term, terminated, sole_poses=(pl, psil, pr, psir))

    # Env 4 (incomplete time_out) was discarded -> exactly 5 outcomes written: envs 0,1,2,3,5.
    assert buf.size == 5
    torch.testing.assert_close(
        buf.e_land_xy[:5],
        torch.tensor([0.17, 0.23, 0.29, 0.11, 0.02]),
        atol=1e-6,
        rtol=0.0,
    )
    assert buf.fell[:5].tolist() == [True, True, True, True, False]
    assert buf.feasible[:5].tolist() == [False, False, False, False, True]
    torch.testing.assert_close(
        buf.end_phi[:5],
        torch.tensor([0.65, 0.65, 1.0, 0.65, 1.0]),
        atol=1e-6,
        rtol=0.0,
    )
    assert buf.peak_tilt[0].item() == pytest.approx(0.60, abs=1e-5)

    # Repeated pre_reset on the same envs must not double-finalize.
    acc.pre_reset(all_ids, s_term, terminated, sole_poses=(pl, psil, pr, psir))
    assert buf.size == 5

    # Exact-TD check with plan_live mutation in pre_reset updating e_land_xy & retarget flags.
    buf2 = StepOutcomeBuffer(8, "cpu")
    acc2 = StepOutcomeAccumulator(1, buf2, dt=0.10)
    p_init = _make_plan(1, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.20, 0.12))
    acc2.reset(None, _make_upright_state(1), p_init, sole_poses=_make_soles(1))
    acc2.target_phi.fill_(0.25)
    p_mid = _make_plan(1, mode=MODE_LEFT_SWING, phi=0.25, t1_dur=0.40, p1_xy=(0.20, 0.12))
    acc2.step(_make_upright_state(1), p_mid, sole_poses=_make_soles(1))
    assert bool(acc2.mid_captured[0].item())

    p_live = _make_plan(1, mode=MODE_LEFT_SWING, phi=0.25, t1_dur=0.40, p1_xy=(0.45, 0.12))
    pl_m, psil_m, pr_m, psir_m = _make_soles(1, p_l_xy=(0.40, 0.12))
    acc2.pre_reset(
        torch.tensor([0]), _make_upright_state(1), torch.tensor([True]),
        sole_poses=(pl_m, psil_m, pr_m, psir_m), plan_live=p_live,
    )
    assert buf2.size == 1
    assert buf2.e_land_xy[0].item() == pytest.approx(0.05, abs=1e-6)
    assert bool(buf2.retargeted_in_step[0].item())
    assert not bool(buf2.retargeted_before_mid[0].item())
    assert bool(buf2.retargeted_after_mid[0].item())


def test_step_outcome_pushed_filtering():
    """pushed_in_step tags pushed steps and sample(exclude_pushed=...) filters accurately."""
    buf = StepOutcomeBuffer(16, "cpu")
    acc = StepOutcomeAccumulator(3, buf, dt=0.20)
    plan0 = _make_plan(3, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
    acc.reset(None, _make_upright_state(3), plan0, sole_poses=_make_soles(3))

    # Tick 1 (phi=0.5): push env 1 only.
    plan1 = _make_plan(3, mode=MODE_LEFT_SWING, phi=0.5, t1_dur=0.40, p1_xy=(0.25, 0.12))
    acc.step(
        _make_upright_state(3), plan1, sole_poses=_make_soles(3),
        pushed=torch.tensor([False, True, False]),
    )
    # Tick 2 (TD): env 0 & 1 finish via step(); env 2 pushed on pre_reset termination.
    acc.pre_reset(
        torch.tensor([2]), _make_upright_state(1), torch.tensor([True]),
        sole_poses=_make_soles(1), pushed=torch.tensor([True]),
    )
    acc.step(
        _make_upright_state(3), _make_plan(3, mode=MODE_DS_STOP, phi=1.0),
        sole_poses=_make_soles(3, p_l_xy=(0.25, 0.12)),
        survive_mask=torch.tensor([True, True, False]),
    )

    assert buf.size == 3
    assert buf.eligible_count(exclude_pushed=True) == 1
    assert buf.eligible_count(exclude_pushed=False) == 3

    b_clean = buf.sample(32, exclude_pushed=True, generator=torch.Generator().manual_seed(1))
    assert not bool(b_clean.pushed_in_step.any().item())

    b_all = buf.sample(128, exclude_pushed=False, generator=torch.Generator().manual_seed(2))
    assert bool(b_all.pushed_in_step.any().item())
    assert bool((~b_all.pushed_in_step).any().item())

    # All-pushed buffer raises RuntimeError when exclude_pushed=True.
    buf_pushed = StepOutcomeBuffer(4, "cpu")
    buf_pushed.write_masked(
        torch.ones(2, dtype=torch.bool),
        **_make_dummy_write_kwargs(2, pushed=True),
    )
    with pytest.raises(RuntimeError, match="no eligible outcomes"):
        buf_pushed.sample(4, exclude_pushed=True)


def test_step_outcome_retargeted_timing_flags():
    """Checks retargeted_in_step, retargeted_before_mid, retargeted_after_mid, and filtering."""
    # 5 envs, dt=0.08, t1_dur=0.40 -> ticks at phi = 0.20, 0.40 (mid snap), 0.60, 0.80, 1.00 (TD).
    # env 0: clean
    # env 1: p1_w retarget strictly before mid (at phi=0.20)
    # env 2: psi1_w retarget on exact mid tick (at phi=0.40)
    # env 3: retarget_done flag rising edge strictly after mid (at phi=0.60)
    # env 4: retarget both before (phi=0.20) and after (phi=0.80) mid
    buf = StepOutcomeBuffer(16, "cpu")
    acc = StepOutcomeAccumulator(5, buf, dt=0.08)
    plan = _make_plan(5, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
    acc.reset(None, _make_upright_state(5), plan, sole_poses=_make_soles(5))
    # Fix deterministic target_phi so mid-swing snapshot lands exactly at tick 2 (phi=0.40).
    acc.target_phi.fill_(0.35)

    for tick in range(1, 6):
        phi_val = 0.20 * tick
        if tick < 5:
            p_next = {k: v.clone() for k, v in plan.items()}
            p_next["phi"] = torch.full((5,), phi_val)
            if tick == 1:
                p_next["p1_w"][1, 0] = 0.30
                p_next["p1_w"][4, 0] = 0.28
            elif tick == 2:
                p_next["psi1_w"][2] = 0.15
            elif tick == 3:
                p_next["retarget_done"][3] = True
            elif tick == 4:
                p_next["p1_w"][4, 1] = 0.16
            plan = p_next
        else:
            p_next = _make_plan(5, mode=MODE_DS_STOP, phi=1.0)
        acc.step(_make_upright_state(5), p_next, sole_poses=_make_soles(5, p_l_xy=(0.25, 0.12)))

    assert buf.size == 5
    assert buf.mid_valid[:5].all()
    torch.testing.assert_close(buf.mid_phi[:5], torch.full((5,), 0.40), atol=1e-6, rtol=0.0)
    assert buf.retargeted_in_step[:5].tolist() == [False, True, True, True, True]
    assert buf.retargeted_before_mid[:5].tolist() == [False, True, True, False, True]
    assert buf.retargeted_after_mid[:5].tolist() == [False, False, False, True, True]

    assert buf.eligible_count(exclude_retargeted=True) == 1
    b_unret = buf.sample(16, exclude_retargeted=True, generator=torch.Generator().manual_seed(3))
    assert not bool(b_unret.retargeted_in_step.any().item())


def test_step_outcome_mid_swing_snap_71d_se2_invariance_ds_stop_and_partial_reset():
    """Verifies mid-swing phi in (0, 0.65], 71-D contract, SE(2) invariance, DS_STOP, closing stop, partial reset."""
    assert LANDABILITY_INPUT_DIM == 71
    assert LANDABILITY_MARGIN_DIM == 7
    assert OBS_STATE_CORE_DIM == 29
    assert LEG_JOINT_DIM == 12
    assert CONTACT_XI_DIM == 6
    assert STEP_QUERY_DIM == 12
    assert LEG_QPOS_SLICE == slice(7, 19)
    assert LEG_QVEL_SLICE == slice(42, 54)

    # 1) 71-D spec §5.2.5 SE(2) world-frame invariance (across ±pi yaw & arbitrary XY translation).
    g = torch.Generator().manual_seed(42)
    b = 12
    s = torch.zeros(b, 71)
    s[:, 0:2] = (torch.rand(b, 2, generator=g) - 0.5) * 4.0
    s[:, 2] = 0.74 + 0.04 * torch.rand(b, generator=g)
    s[:, 3:7] = quat_from_rotvec((torch.rand(b, 3, generator=g) - 0.5) * torch.tensor([0.2, 0.2, 6.2]))
    s[:, 7:36] = (torch.rand(b, 29, generator=g) - 0.5) * 0.8
    s[:, 36:39] = (torch.rand(b, 3, generator=g) - 0.5) * 1.2
    s[:, 39:42] = (torch.rand(b, 3, generator=g) - 0.5) * 1.0
    s[:, 42:71] = (torch.rand(b, 29, generator=g) - 0.5) * 2.0

    mode = torch.tensor([MODE_LEFT_SWING] * 4 + [MODE_RIGHT_SWING] * 4 + [MODE_DS_STOP] * 4)
    phi = torch.linspace(0.05, 0.65, b)
    t1_dur = torch.full((b,), 0.42)
    p_l = s[:, 0:3] + torch.tensor([0.05, 0.13, -0.72])
    p_r = s[:, 0:3] + torch.tensor([-0.04, -0.11, -0.73])
    psi_l = (torch.rand(b, generator=g) - 0.5) * 6.0
    psi_r = (torch.rand(b, generator=g) - 0.5) * 6.0
    v_l = (torch.rand(b, 3, generator=g) - 0.5) * 0.9
    v_r = (torch.rand(b, 3, generator=g) - 0.5) * 0.9
    p1 = s[:, 0:3] + torch.tensor([0.25, 0.14, -0.74])
    psi1 = (torch.rand(b, generator=g) - 0.5) * 6.0
    p2 = p1 + torch.tensor([0.22, -0.24, 0.0])
    psi2 = (torch.rand(b, generator=g) - 0.5) * 6.0
    sf1 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    sf2 = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    xi = torch.rand(b, 41, generator=g)

    parts_a = build_landability_snapshot(
        s, mode, phi, t1_dur, p1, psi1, (p_l, psi_l, p_r, psi_r),
        sole_vels=(v_l, v_r), xi=xi, stop_flag_1=sf1, p2_w=p2, psi2_w=psi2, stop_flag_2=sf2,
    )
    feat_a = torch.cat(parts_a, dim=-1)
    assert feat_a.shape == (b, 71)
    # Raw leg qpos/qvel verified directly.
    torch.testing.assert_close(parts_a[1], s[:, 7:19])
    torch.testing.assert_close(parts_a[2], s[:, 42:54])
    # Closing stops (sf1 == 1) & DS_STOP zero u2 (query[6:10]), set sf2=1 (query[10]), has_u2=0 (query[11]).
    q_a = parts_a[4]
    closing = (sf1 > 0.5) | (mode == MODE_DS_STOP)
    assert torch.equal(q_a[closing, 6:10], torch.zeros(int(closing.sum()), 4))
    assert torch.equal(q_a[closing, 10], torch.ones(int(closing.sum())))
    assert torch.equal(q_a[closing, 11], torch.zeros(int(closing.sum())))
    assert torch.equal(q_a[~closing, 11], torch.ones(int((~closing).sum())))

    # Omitting p2_w also zeros u2, sets canonical stop_flag_2=1, and sets has_u2=0.
    parts_no_p2 = build_landability_snapshot(
        s, mode, phi, t1_dur, p1, psi1, (p_l, psi_l, p_r, psi_r), xi=xi, stop_flag_1=torch.zeros(b),
    )
    assert torch.equal(parts_no_p2[4][:, 6:10], torch.zeros(b, 4))
    assert torch.equal(parts_no_p2[4][:, 10], torch.ones(b))
    assert torch.equal(parts_no_p2[4][:, 11], torch.zeros(b))

    # Apply global SE(2) shift + Z-rotation crossing ±pi.
    alpha = 2.71
    ca, sa = math.cos(alpha), math.sin(alpha)
    shift = torch.tensor([5.3, -4.1, 0.0])
    qz = torch.tensor([math.cos(0.5 * alpha), 0.0, 0.0, math.sin(0.5 * alpha)]).expand(b, 4)

    def _rot_xy(v: torch.Tensor) -> torch.Tensor:
        return torch.stack([ca * v[:, 0] - sa * v[:, 1], sa * v[:, 0] + ca * v[:, 1], v[:, 2]], dim=-1)

    def _wrap_t(ang: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(ang), torch.cos(ang))

    s_rot = s.clone()
    s_rot[:, 0:3] = _rot_xy(s[:, 0:3]) + shift
    s_rot[:, 3:7] = quat_mul(qz, s[:, 3:7])
    s_rot[:, 36:39] = _rot_xy(s[:, 36:39])

    parts_b = build_landability_snapshot(
        s_rot, mode, phi, t1_dur,
        _rot_xy(p1) + shift, _wrap_t(psi1 + alpha),
        (_rot_xy(p_l) + shift, _wrap_t(psi_l + alpha), _rot_xy(p_r) + shift, _wrap_t(psi_r + alpha)),
        sole_vels=(_rot_xy(v_l), _rot_xy(v_r)), xi=xi, stop_flag_1=sf1,
        p2_w=_rot_xy(p2) + shift, psi2_w=_wrap_t(psi2 + alpha), stop_flag_2=sf2,
    )
    feat_b = torch.cat(parts_b, dim=-1)
    torch.testing.assert_close(feat_a, feat_b, atol=1e-5, rtol=0.0)

    # 2) Mid-swing sampling range (0, 0.65], DS_STOP ignore, partial reset discard, sample() contract.
    e = 32
    buf = StepOutcomeBuffer(256, "cpu")
    acc = StepOutcomeAccumulator(e, buf, dt=0.02, generator=torch.Generator().manual_seed(99))
    # Start all envs in DS_STOP -> must remain inactive and emit 0 outcomes.
    ds_plan = _make_plan(e, mode=MODE_DS_STOP, phi=1.0, t1_dur=0.40)
    acc.reset(None, _make_upright_state(e), ds_plan, sole_poses=_make_soles(e))
    assert not bool(acc.active.any().item())
    for _ in range(5):
        acc.step(_make_upright_state(e), ds_plan, sole_poses=_make_soles(e))
    assert buf.size == 0

    # Transition DS_STOP -> L_swing (t1_dur=0.40 -> 20 ticks at dt=0.02).
    sw_plan = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
    acc.step(_make_upright_state(e), sw_plan, sole_poses=_make_soles(e))
    assert bool(acc.active.all().item())

    for tick in range(1, 10):
        p_t = _make_plan(e, mode=MODE_LEFT_SWING, phi=tick / 20.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
        s_t = _make_upright_state(e)
        s_t[:, 7:19] = float(tick) * 0.01  # distinct mid-swing q_legs
        acc.step(s_t, p_t, sole_poses=_make_soles(e))

    # Partial reset on first 8 envs into DS_STOP -> discards their incomplete swing cleanly.
    reset_ids = torch.arange(8, dtype=torch.long)
    acc.reset(reset_ids, _make_upright_state(8), _make_plan(8, mode=MODE_DS_STOP, phi=1.0), sole_poses=_make_soles(8))
    assert buf.size == 0
    assert not bool(acc.active[:8].any().item())
    assert bool(acc.active[8:].all().item())

    # Finish the remaining 24 surviving envs to touchdown.
    for tick in range(10, 21):
        if tick < 20:
            modes_t = [MODE_DS_STOP] * 8 + [MODE_LEFT_SWING] * 24
            phis_t = [1.0] * 8 + [tick / 20.0] * 24
            p_t = _make_plan(e, mode=modes_t, phi=phis_t, t1_dur=0.40, p1_xy=(0.25, 0.12))
        else:
            p_t = _make_plan(e, mode=MODE_DS_STOP, phi=1.0, t1_dur=0.40)
        s_t = _make_upright_state(e)
        s_t[:, 7:19] = float(tick) * 0.01
        acc.step(s_t, p_t, sole_poses=_make_soles(e, p_l_xy=(0.25, 0.12)))

    assert buf.size == 24
    mv = buf.mid_valid[:24]
    assert bool(mv.all().item())
    mphi = buf.mid_phi[:24]
    assert bool(((mphi > 0.0) & (mphi <= G1_RETARGET_PHI_MAX + 1e-6)).all().item())

    b_mid = buf.sample(
        48, include_mid_swing=True, mid_swing_prob=1.0, generator=torch.Generator().manual_seed(4)
    )
    assert bool(b_mid.is_mid_swing.all().item())
    assert bool(((b_mid.phi > 0.0) & (b_mid.phi <= G1_RETARGET_PHI_MAX + 1e-6)).all().item())
    assert b_mid.features_71.shape == (48, 71)
    assert torch.equal(b_mid.features_71, b_mid.to_landability_input())
    assert b_mid.to_target_margins().shape == (48, 7)
    assert bool((b_mid.q_legs[:, 0] > 0.0).all().item())

    b_start = buf.sample(48, include_mid_swing=False, generator=torch.Generator().manual_seed(4))
    assert not bool(b_start.is_mid_swing.any().item())
    assert torch.equal(b_start.phi, torch.zeros(48))
    assert torch.equal(b_start.q_legs, torch.zeros(48, 12))


def test_build_landability_snapshot_canonical_stop_flag_2_when_no_u2():
    """build_landability_snapshot canonicalizes stop_flag_2=1.0 whenever has_u2==0 (incl. p2_w=None)."""
    b = 6
    s = _make_upright_state(b)
    mode = torch.tensor([MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_LEFT_SWING, MODE_RIGHT_SWING, MODE_DS_STOP, MODE_DS_STOP])
    phi = torch.full((b,), 0.25)
    t1_dur = torch.full((b,), 0.42)
    soles = _make_soles(b)
    p1 = torch.tensor([[0.25, 0.12, 0.0]]).expand(b, 3).clone()
    psi1 = torch.zeros(b)
    p2 = torch.tensor([[0.50, -0.12, 0.0]]).expand(b, 3).clone()
    psi2 = torch.full((b,), 0.15)
    zeros_b = torch.zeros(b)
    ones_b = torch.ones(b)

    ref_q = build_landability_snapshot(
        s, mode, phi, t1_dur, p1, psi1, soles,
        stop_flag_1=zeros_b, p2_w=p2, psi2_w=psi2, stop_flag_2=zeros_b, has_u2=zeros_b,
    )[4]
    assert torch.equal(ref_q[:, 6:10], torch.zeros(b, 4))
    assert torch.equal(ref_q[:, 10], ones_b)
    assert torch.equal(ref_q[:, 11], zeros_b)

    for kw in (
        {"p2_w": None, "psi2_w": None, "stop_flag_2": zeros_b},
        {"p2_w": None, "psi2_w": None, "stop_flag_2": zeros_b, "has_u2": ones_b},
        {"p2_w": p2, "psi2_w": None, "stop_flag_2": zeros_b},
        {"p2_w": None, "psi2_w": psi2, "stop_flag_2": zeros_b},
    ):
        q = build_landability_snapshot(
            s, mode, phi, t1_dur, p1, psi1, soles, stop_flag_1=zeros_b, **kw,
        )[4]
        assert torch.equal(q[:, 6:10], torch.zeros(b, 4))
        assert torch.equal(q[:, 10], ones_b)
        assert torch.equal(q[:, 11], zeros_b)
        assert torch.equal(q, ref_q)

    # Also verify StepOutcomeAccumulator when plan dict omits p2_w while passing stop_flag_2=0.
    buf = StepOutcomeBuffer(8, "cpu")
    acc = StepOutcomeAccumulator(b, buf, dt=0.02)
    plan_no_p2 = _make_plan(b, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.42, stop_flag_1=0.0, stop_flag_2=0.0)
    plan_no_p2.pop("p2_w")
    plan_no_p2.pop("psi2_w")
    acc.reset(None, s, plan_no_p2, sole_poses=soles)
    assert torch.equal(acc.start_query[:, 6:10], torch.zeros(b, 4))
    assert torch.equal(acc.start_query[:, 10], ones_b)
    assert torch.equal(acc.start_query[:, 11], zeros_b)


def test_step_outcome_mid_swing_discrete_tick_quantization_and_uniformity():
    """Discrete tick target_phi achieves 100% capture, uniform tick coverage, and strict (start_phi, 0.65]."""
    dt = 0.02
    hi = G1_RETARGET_PHI_MAX
    e = 2048

    # Cases advanced via repeated fp32 `phi <- phi + dt / t1_dur` matching `_advance_plan_one_tick`.
    cases = [
        (0.30, 0.0, 9),             # 0.65 / (0.02/0.30) = 9.75 -> ticks 1..9
        (0.40, 0.0, 12),            # fp32 repeated +0.05f hits 0.6500000358 > float32(0.65) on tick 13
        (0.42, 0.0, 13),            # 0.65 / (0.02/0.42) = 13.65 -> ticks 1..13
        (0.46, 0.0, 14),            # 0.65 / (0.02/0.46) = 14.95 -> ticks 1..14
        (0.55, 0.0, 17),            # 0.65 / (0.02/0.55) = 17.875 -> ticks 1..17
        (0.36, dt / 0.36, 10),      # DS push-exit start_phi ≈ 0.0556 -> ticks 1..10 (phi 2/18..11/18)
    ]
    for seed_idx, (t1_dur, start_phi, expected_k_max) in enumerate(cases):
        buf = StepOutcomeBuffer(e, "cpu")
        gen = torch.Generator().manual_seed(1200 + seed_idx)
        acc = StepOutcomeAccumulator(e, buf, dt=dt, mid_swing_phi_max=hi, generator=gen)
        soles = _make_soles(e)
        s0 = _make_upright_state(e)
        plan0 = _make_plan(e, mode=MODE_LEFT_SWING, phi=start_phi, t1_dur=t1_dur)
        acc.reset(None, s0, plan0, sole_poses=soles)
        assert bool((acc.target_phi > start_phi).all().item())
        assert bool((acc.target_phi <= hi).all().item())

        dphi_t = torch.tensor(dt, dtype=torch.float32) / torch.tensor(t1_dur, dtype=torch.float32)
        phi_cur = torch.tensor(start_phi, dtype=torch.float32)
        tick = 0
        while True:
            tick += 1
            phi_cur = phi_cur + dphi_t
            landed = bool(phi_cur >= 1.0 - 1.0e-6)
            p_t = (
                _make_plan(e, mode=MODE_DS_STOP, phi=1.0, t1_dur=t1_dur)
                if landed
                else _make_plan(e, mode=MODE_LEFT_SWING, phi=float(phi_cur.item()), t1_dur=t1_dur)
            )
            s_t = _make_upright_state(e)
            s_t[:, 7] = float(tick)
            acc.step(s_t, p_t, sole_poses=soles)
            if landed:
                break

        assert buf.size == e
        assert bool(buf.mid_valid[:e].all().item()), f"missed mid_swing_snap for t1_dur={t1_dur}, start_phi={start_phi}"
        mphi = buf.mid_phi[:e]
        sphi = buf.start_phi[:e]
        assert bool((mphi > 0.0).all().item())
        assert bool((mphi > sphi).all().item())
        assert bool((mphi <= hi).all().item()), f"strict mid_phi <= {hi} violated: max={float(mphi.max().item())}"

        captured_ticks = buf.mid_q_legs[:e, 0].round().to(torch.long)
        counts = torch.bincount(captured_ticks, minlength=expected_k_max + 1)
        assert int(counts[0].item()) == 0
        assert counts.shape[0] == expected_k_max + 1
        bin_counts = counts[1:].to(torch.float32)
        assert bool((bin_counts > 0).all().item()), f"missing ticks for t1_dur={t1_dur}: {bin_counts.tolist()}"
        expected_mu = e / float(expected_k_max)
        chi2 = float((((bin_counts - expected_mu) ** 2) / expected_mu).sum().item())
        # Loose deterministic chi-square gate (df <= 16 -> mean <= 16, p < 1e-4 threshold ~ 46).
        assert chi2 < 3.5 * expected_k_max, f"non-uniform ticks for t1_dur={t1_dur}: chi2={chi2:.2f}, counts={bin_counts.tolist()}"

    # Also verify multiplicative phase progression `phi = tick * dt / t1_dur` keeps 100% capture & strict bound.
    for t1_dur in (0.30, 0.40, 0.42, 0.46, 0.55):
        n_env = 128
        buf_m = StepOutcomeBuffer(n_env, "cpu")
        acc_m = StepOutcomeAccumulator(
            n_env, buf_m, dt=dt, mid_swing_phi_max=hi, generator=torch.Generator().manual_seed(77),
        )
        soles_m = _make_soles(n_env)
        acc_m.reset(None, _make_upright_state(n_env), _make_plan(n_env, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=t1_dur), sole_poses=soles_m)
        tick = 0
        while True:
            tick += 1
            phi_val = tick * dt / t1_dur
            landed = phi_val >= 1.0 - 1.0e-6
            p_t = (
                _make_plan(n_env, mode=MODE_DS_STOP, phi=1.0, t1_dur=t1_dur)
                if landed
                else _make_plan(n_env, mode=MODE_LEFT_SWING, phi=phi_val, t1_dur=t1_dur)
            )
            acc_m.step(_make_upright_state(n_env), p_t, sole_poses=soles_m)
            if landed:
                break
        assert buf_m.size == n_env
        assert bool(buf_m.mid_valid[:n_env].all().item())
        assert bool(((buf_m.mid_phi[:n_env] > 0.0) & (buf_m.mid_phi[:n_env] <= hi)).all().item())

    # Edge case A: no discrete tick fits strictly in (start_phi, 0.65] (start_phi + dphi > 0.65) -> safe fallback.
    for start_phi, t1_dur, step_dt in ((0.62, 0.40, 0.02), (0.0, 0.40, 0.30), (0.65, 0.40, 0.02)):
        n_edge = 8
        buf_e = StepOutcomeBuffer(n_edge, "cpu")
        acc_e = StepOutcomeAccumulator(n_edge, buf_e, dt=step_dt, mid_swing_phi_max=hi)
        soles_e = _make_soles(n_edge)
        acc_e.reset(
            None, _make_upright_state(n_edge),
            _make_plan(n_edge, mode=MODE_LEFT_SWING, phi=start_phi, t1_dur=t1_dur),
            sole_poses=soles_e,
        )
        if start_phi == hi:
            # Even a frozen tick at nphi == start_phi == hi must not capture mid_swing_snap.
            acc_e.step(
                _make_upright_state(n_edge),
                _make_plan(n_edge, mode=MODE_LEFT_SWING, phi=hi, t1_dur=t1_dur),
                sole_poses=soles_e,
            )
        phi_cur = start_phi
        dphi_val = step_dt / t1_dur
        while True:
            phi_cur += dphi_val
            landed = phi_cur >= 1.0 - 1.0e-6
            p_t = (
                _make_plan(n_edge, mode=MODE_DS_STOP, phi=1.0, t1_dur=t1_dur)
                if landed
                else _make_plan(n_edge, mode=MODE_LEFT_SWING, phi=phi_cur, t1_dur=t1_dur)
            )
            acc_e.step(_make_upright_state(n_edge), p_t, sole_poses=soles_e)
            if landed:
                break
        assert buf_e.size == n_edge
        assert not bool(buf_e.mid_valid[:n_edge].any().item())
        batch_fb = buf_e.sample(
            16, include_mid_swing=True, mid_swing_prob=1.0, generator=torch.Generator().manual_seed(5),
        )
        assert not bool(batch_fb.is_mid_swing.any().item())

    # Edge case B: single tick landing exactly on float32(mid_swing_phi_max) captures cleanly.
    buf_exact = StepOutcomeBuffer(4, "cpu")
    acc_exact = StepOutcomeAccumulator(4, buf_exact, dt=hi, mid_swing_phi_max=hi)
    soles_x = _make_soles(4)
    acc_exact.reset(
        None, _make_upright_state(4), _make_plan(4, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=1.0), sole_poses=soles_x,
    )
    acc_exact.step(
        _make_upright_state(4), _make_plan(4, mode=MODE_LEFT_SWING, phi=hi, t1_dur=1.0), sole_poses=soles_x,
    )
    acc_exact.step(
        _make_upright_state(4), _make_plan(4, mode=MODE_DS_STOP, phi=1.0, t1_dur=1.0), sole_poses=soles_x,
    )
    assert buf_exact.size == 4
    assert bool(buf_exact.mid_valid[:4].all().item())
    assert bool((buf_exact.mid_phi[:4] <= hi).all().item())
    torch.testing.assert_close(buf_exact.mid_phi[:4], torch.full((4,), hi, dtype=torch.float32))


def test_recorder_post_step_clears_accumulator_on_missing_plan_or_kin():
    """record_post_step calls acc.clear(ids) when footstep plan is absent or sole kinematics return None."""
    e = 4
    full_plan = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40)

    # Case 1: missing / incomplete footstep plan.
    rb1 = ReplayBuffer(e, 16, 71, 29, 41, device="cpu", footstep_walk=True)
    rec1, env1, _, _ = _make_stub_recorder(rb1, e, cmd_obj=SimpleNamespace(imagination_state_view=lambda: {"phi": torch.zeros(e)}))
    so1 = StepOutcomeBuffer(16, "cpu")
    acc1 = StepOutcomeAccumulator(e, so1, dt=0.02)
    acc1.reset(None, _make_upright_state(e), full_plan, sole_poses=_make_soles(e))
    cleared1: list[list[int]] = []
    orig_clear1 = acc1.clear

    def _spy_clear1(env_ids=None):
        cleared1.append([] if env_ids is None else env_ids.tolist())
        orig_clear1(env_ids)

    acc1.clear = _spy_clear1  # type: ignore[method-assign]
    rec1.step_outcomes = so1
    rec1.step_accumulator = acc1
    rec1.ep_start.fill_(False)
    env1.reset_buf[:] = torch.tensor([False, True, False, True])
    rec1.record_post_step()
    assert cleared1 == [[0, 2]]
    assert acc1.active.tolist() == [False, True, False, True]
    assert so1.size == 0

    # Case 2: valid footstep plan present, but _read_sole_kinematics returns None.
    rb2 = ReplayBuffer(e, 16, 71, 29, 41, device="cpu", footstep_walk=True)
    rec2, env2, _, _ = _make_stub_recorder(rb2, e, cmd_obj=SimpleNamespace(imagination_state_view=lambda: full_plan))
    rec2._read_sole_kinematics = lambda *args, **kwargs: None  # type: ignore[method-assign]
    so2 = StepOutcomeBuffer(16, "cpu")
    acc2 = StepOutcomeAccumulator(e, so2, dt=0.02)
    acc2.reset(None, _make_upright_state(e), full_plan, sole_poses=_make_soles(e))
    cleared2: list[list[int]] = []
    orig_clear2 = acc2.clear

    def _spy_clear2(env_ids=None):
        cleared2.append([] if env_ids is None else env_ids.tolist())
        orig_clear2(env_ids)

    acc2.clear = _spy_clear2  # type: ignore[method-assign]
    rec2.step_outcomes = so2
    rec2.step_accumulator = acc2
    rec2.ep_start.fill_(False)
    env2.reset_buf[:] = torch.tensor([True, False, False, True])
    rec2.record_post_step()
    assert cleared2 == [[1, 2]]
    assert acc2.active.tolist() == [True, False, False, True]
    assert so2.size == 0


def test_step_outcome_foot_contacts_tracking():
    """Tracks start/mid/end contacts, contacts_valid, stance_contact_frac, swing_contact_frac."""
    # Env 0: L_swing (stance=R idx 1, swing=L idx 0).
    # Env 1: R_swing (stance=L idx 0, swing=R idx 1).
    buf = StepOutcomeBuffer(8, "cpu")
    acc = StepOutcomeAccumulator(2, buf, dt=0.10)
    plan0 = _make_plan(2, mode=[MODE_LEFT_SWING, MODE_RIGHT_SWING], phi=0.0, t1_dur=0.40)
    fc_start = torch.tensor([[1.0, 1.0], [1.0, 1.0]])
    acc.reset(None, _make_upright_state(2), plan0, sole_poses=_make_soles(2), foot_contacts=fc_start)
    acc.target_phi.fill_(0.45)  # captures mid snap at tick 2 (phi=0.50)

    # 4 ticks:
    # Env 0 (L_swing): R contact = [1, 1, 0, 1] -> stance=3/4; L contact = [0, 0, 0, 1] -> swing=1/4
    # Env 1 (R_swing): L contact = [1, 0, 1, 0] -> stance=2/4; R contact = [1, 0, 1, 1] -> swing=3/4
    fc_seq = [
        torch.tensor([[0.0, 1.0], [1.0, 1.0]]),
        torch.tensor([[0.0, 1.0], [0.0, 0.0]]),  # mid snap tick (phi=0.50)
        torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        torch.tensor([[1.0, 1.0], [0.0, 1.0]]),  # TD tick (phi=1.00)
    ]
    for tick, fc in enumerate(fc_seq, start=1):
        p_next = (
            _make_plan(2, mode=[MODE_LEFT_SWING, MODE_RIGHT_SWING], phi=0.25 * tick, t1_dur=0.40)
            if tick < 4
            else _make_plan(2, mode=MODE_DS_STOP, phi=1.0)
        )
        acc.step(_make_upright_state(2), p_next, sole_poses=_make_soles(2), foot_contacts=fc)

    assert buf.size == 2
    assert buf.contacts_valid[:2].tolist() == [True, True]
    torch.testing.assert_close(buf.start_contacts[:2], fc_start)
    torch.testing.assert_close(buf.mid_contacts[:2], fc_seq[1])
    torch.testing.assert_close(buf.end_contacts[:2], fc_seq[3])
    torch.testing.assert_close(buf.stance_contact_frac[:2], torch.tensor([0.75, 0.50]))
    torch.testing.assert_close(buf.swing_contact_frac[:2], torch.tensor([0.25, 0.75]))

    # Missing foot_contacts yields contacts_valid=False and zeroed fractions.
    buf_nc = StepOutcomeBuffer(4, "cpu")
    acc_nc = StepOutcomeAccumulator(1, buf_nc, dt=0.40)
    acc_nc.reset(
        None, _make_upright_state(1), _make_plan(1, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40),
        sole_poses=_make_soles(1), foot_contacts=None,
    )
    acc_nc.step(
        _make_upright_state(1), _make_plan(1, mode=MODE_DS_STOP, phi=1.0),
        sole_poses=_make_soles(1), foot_contacts=None,
    )
    assert buf_nc.size == 1
    assert not bool(buf_nc.contacts_valid[0].item())
    assert buf_nc.stance_contact_frac[0].item() == 0.0
    assert buf_nc.swing_contact_frac[0].item() == 0.0
    assert torch.equal(buf_nc.end_contacts[0], torch.zeros(2))


def test_step_outcome_ring_wraparound_and_oversized_batch_tail_preservation():
    """Ring wrap-around & write_count > capacity keep exact tail rows and never read sink slot."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        cap = 4
        buf = StepOutcomeBuffer(cap, "cpu", policy_ckpt_sha="wrap")

        # Sequential writes past capacity (write 6 valid rows interleaved with False mask entries).
        mask1 = torch.tensor([True, False, True, True, False])
        tags1 = torch.tensor([1.0, -999.0, 2.0, 3.0, -888.0])
        buf.write_masked(mask1, **_make_dummy_write_kwargs(5, tag=tags1))
        assert buf.size == 3 and buf.ptr == 3 and buf.total_written == 3

        mask2 = torch.tensor([False, True, True, True])
        tags2 = torch.tensor([-777.0, 4.0, 5.0, 6.0])
        buf.write_masked(mask2, **_make_dummy_write_kwargs(4, tag=tags2))
        assert buf.size == cap and buf.total_written == 6 and buf.ptr == 2

        # Poison unread sink slot cap with NaN/True and ensure sampling & state_dict never touch it.
        buf.start_obs_state_core[cap].fill_(float("nan"))
        buf.e_land_xy[cap] = float("nan")
        buf.valid[cap] = True

        batch = buf.sample(64, include_mid_swing=False, generator=torch.Generator().manual_seed(6))
        assert torch.isfinite(batch.obs_state_core).all()
        assert torch.isfinite(batch.e_land_xy).all()
        sampled_tags = set(batch.obs_state_core[:, 0].tolist())
        assert sampled_tags.issubset({3.0, 4.0, 5.0, 6.0})
        sd = buf.state_dict()
        assert torch.isfinite(sd["tensors"]["start_obs_state_core"]).all()

        # Single oversized call with write_count = 9 > capacity = 4 preserves exact latest 4 [5,6,7,8].
        buf.clear()
        big_mask = torch.tensor([True, False, True, True, True, False, True, True, True, True, True])
        big_tags = torch.tensor([0.0, -1.0, 1.0, 2.0, 3.0, -2.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        buf.write_masked(big_mask, **_make_dummy_write_kwargs(11, tag=big_tags))
        assert buf.size == 4
        assert buf.total_written == 9
        assert buf.ptr == 1  # 9 % 4 == 1
        # Slot mapping: rank 5->1 (tag 5), rank 6->2 (tag 6), rank 7->3 (tag 7), rank 8->0 (tag 8).
        ordered_idx = buf._ordered_valid_indices()
        torch.testing.assert_close(
            buf.start_obs_state_core[ordered_idx, 0],
            torch.tensor([5.0, 6.0, 7.0, 8.0]),
        )
        assert set(buf.start_obs_state_core[:cap, 0].tolist()) == {5.0, 6.0, 7.0, 8.0}
    finally:
        torch.use_deterministic_algorithms(prev_det)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
def test_step_outcome_cuda_deterministic_oversized_batch_tail_preservation():
    """CUDA deterministic mode + write_count > capacity from non-zero ptr keeps exact tail rows."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        cap = 4
        dev = torch.device("cuda")
        buf = StepOutcomeBuffer(cap, dev, policy_ckpt_sha="wrap_cuda")

        # Advance ptr to non-zero position (ptr = 2).
        init_mask = torch.tensor([True, False, True], device=dev)
        init_tags = torch.tensor([100.0, -500.0, 101.0], device=dev)
        buf.write_masked(init_mask, **_make_dummy_write_kwargs(3, device=dev, tag=init_tags))
        assert buf.size == 2 and buf.ptr == 2 and buf.total_written == 2

        # Poison unread sink slot cap with NaN/True to verify it stays isolated.
        buf.start_obs_state_core[cap].fill_(float("nan"))
        buf.e_land_xy[cap] = float("nan")
        buf.valid[cap] = True

        # Oversized write (write_count = 9 > cap = 4) starting at ptr = 2 -> exact tail [5, 6, 7, 8].
        big_mask = torch.tensor(
            [True, False, True, True, True, False, True, True, True, True, True],
            device=dev,
        )
        big_tags = torch.tensor(
            [0.0, -1.0, 1.0, 2.0, 3.0, -2.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            device=dev,
        )
        buf.write_masked(big_mask, **_make_dummy_write_kwargs(11, device=dev, tag=big_tags))
        assert buf.size == cap
        assert buf.total_written == 11
        assert buf.ptr == 3  # (2 + 9) % 4 == 3
        # Slot mapping: rank 5 -> (2+5)%4=3 (5.0), rank 6 -> 0 (6.0), rank 7 -> 1 (7.0), rank 8 -> 2 (8.0).
        ordered_idx = buf._ordered_valid_indices()
        torch.testing.assert_close(
            buf.start_obs_state_core[ordered_idx, 0],
            torch.tensor([5.0, 6.0, 7.0, 8.0], device=dev),
        )
        torch.testing.assert_close(
            buf.start_obs_state_core[:cap, 0],
            torch.tensor([6.0, 7.0, 8.0, 5.0], device=dev),
        )
        batch = buf.sample(32, include_mid_swing=False, generator=torch.Generator(device=dev).manual_seed(11))
        assert torch.isfinite(batch.obs_state_core).all()
        assert torch.isfinite(batch.e_land_xy).all()
        assert set(batch.obs_state_core[:, 0].cpu().tolist()).issubset({5.0, 6.0, 7.0, 8.0})
        sd = buf.state_dict()
        assert torch.isfinite(sd["tensors"]["start_obs_state_core"]).all()
    finally:
        torch.use_deterministic_algorithms(prev_det)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
def test_step_outcome_cuda_zero_sync():
    """All StepOutcomeBuffer & StepOutcomeAccumulator hot paths perform zero GPU->CPU syncs."""
    e, cap = 16, 8  # intentionally cap < e to exercise write_count > capacity on CUDA too
    dev = torch.device("cuda")
    gen = torch.Generator(device="cuda").manual_seed(31)
    buf = StepOutcomeBuffer(cap, "cuda", policy_ckpt_sha="cuda_zero_sync")
    acc = StepOutcomeAccumulator(e, buf, dt=0.10, generator=gen)

    # Pre-allocate all inputs on device before enabling strict sync debug mode.
    s0 = _make_upright_state(e, device=dev)
    p0 = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, device=dev)
    p_mid = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.25, t1_dur=0.40, p1_xy=(0.28, 0.12), device=dev)
    p_td = _make_plan(e, mode=MODE_RIGHT_SWING, phi=0.0, t1_dur=0.40, device=dev)
    soles = _make_soles(e, device=dev)
    vels = (torch.zeros(e, 3, device=dev), torch.zeros(e, 3, device=dev))
    xi = torch.rand(e, 41, device=dev, generator=gen)
    fc = torch.tensor([[0.0, 1.0]], device=dev).expand(e, 2).clone()
    pushed = torch.zeros(e, dtype=torch.bool, device=dev)
    pushed[:2] = True
    tq = torch.full((e,), 0.45, device=dev)
    sub_ids = torch.tensor([0, 3, 7], dtype=torch.long, device=dev)
    surv = torch.ones(e, dtype=torch.bool, device=dev)
    surv[sub_ids] = False
    s_sub = _make_upright_state(3, device=dev)
    p_sub = _make_plan(3, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, device=dev)
    p_sub_live = _make_plan(3, mode=MODE_LEFT_SWING, phi=0.50, t1_dur=0.40, p1_xy=(0.33, 0.12), device=dev)
    soles_sub = _make_soles(3, device=dev)
    fc_sub = fc[:3].clone()
    term_sub = torch.tensor([True, False, True], dtype=torch.bool, device=dev)
    tq_sub = torch.full((3,), 0.60, device=dev)
    w_mask = torch.ones(e, dtype=torch.bool, device=dev)
    w_kw = _make_dummy_write_kwargs(e, device=dev, tag=torch.arange(e, dtype=torch.float32, device=dev))
    w_kw["cmd_source_u1"] = torch.full((e,), SRC_UNIFORM, dtype=torch.uint8, device=dev)
    w_kw["cmd_source_u2"] = torch.full((e,), SRC_MOMENTUM_BREAK, dtype=torch.uint8, device=dev)
    w_kw["env_bucket"] = torch.full((e,), BUCKET_UNIFORM, dtype=torch.uint8, device=dev)
    src_all = {
        "u1": torch.full((e,), SRC_NATURAL_BOUT, dtype=torch.uint8, device=dev),
        "u2": torch.full((e,), SRC_MOMENTUM_BREAK, dtype=torch.uint8, device=dev),
        "bucket": torch.full((e,), BUCKET_MOMENTUM, dtype=torch.uint8, device=dev),
    }
    src_sub = {k: v[:3].clone() for k, v in src_all.items()}

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        acc.reset(None, s0, p0, sole_poses=soles, sole_vels=vels, xi=xi, foot_contacts=fc, step_source=src_all)
        acc.step(
            s0, p_mid, sole_poses=soles, sole_vels=vels, xi=xi, foot_contacts=fc,
            pushed=pushed, torque_ratio=tq, step_source=src_all,
        )
        acc.step(
            s0, _make_plan_on_device_clone(p_mid, 0.50),
            sole_poses=soles, sole_vels=vels, xi=xi, foot_contacts=fc, torque_ratio=tq, step_source=src_all,
        )
        acc.step(
            s0, _make_plan_on_device_clone(p_mid, 0.75),
            sole_poses=soles, sole_vels=vels, xi=xi, foot_contacts=fc, torque_ratio=tq, step_source=src_all,
        )
        acc.pre_reset(
            sub_ids, s_sub, term_sub, sole_poses=soles_sub, plan_live=p_sub_live,
            foot_contacts=fc_sub, pushed=pushed[:3], torque_ratio=tq_sub,
        )
        acc.reset(sub_ids, s_sub, p_sub, sole_poses=soles_sub, foot_contacts=fc_sub, step_source=src_sub)
        acc.step(
            s0, p_td, sole_poses=soles, sole_vels=vels, survive_mask=surv,
            xi=xi, foot_contacts=fc, torque_ratio=tq, step_source=src_all,
        )
        buf.write_masked(w_mask, **w_kw)
        _ = buf.ptr_tensor
        _ = buf.total_written_tensor
        _ = buf.size_tensor
        acc.clear(sub_ids)
        acc.clear(None)
        buf.clear()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    assert buf.size == 0


def _make_plan_on_device_clone(base: dict[str, torch.Tensor], phi_val: float) -> dict[str, torch.Tensor]:
    out = dict(base)
    out["phi"] = torch.full_like(base["phi"], phi_val)
    return out


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="mjlab mujoco_warp live env needs CUDA")
def test_live_footstep_env_recorder_and_step_outcomes_smoke():
    """Live ManagerBasedRlEnv(footstep_walk=True, record_step_outcomes=True) end-to-end smoke test."""
    from mjlab.envs import ManagerBasedRlEnv

    from supermimic.envs import SuperMimicEnvCfgArgs, make_env_cfg

    args = SuperMimicEnvCfgArgs(
        num_envs=8,
        footstep_walk=True,
        record_transitions=True,
        replay_capacity=128,
        seed=7,
    )
    cfg = make_env_cfg(args)
    # Default config keeps record_step_outcomes OFF (zero VRAM overhead unless opted in).
    assert not cfg.recorders["replay"].params.get("record_step_outcomes", False)
    assert cfg.recorders["replay"].params.get("step_outcome_capacity", 0) == 0

    cfg.recorders["replay"].params["record_step_outcomes"] = True
    cfg.recorders["replay"].params["step_outcome_capacity"] = 256
    cfg.recorders["replay"].params["policy_ckpt_sha"] = "smoke_sha_v3"

    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        env.reset(seed=7)
        rec: ReplayRecorder = env.recorder_manager.get_term("replay")
        cmd = env.command_manager.get_term("motion")
        assert rec.step_outcomes is not None and rec.step_accumulator is not None
        assert rec.step_outcomes.label_source == LABEL_SOURCE_REAL_SIM
        assert rec.step_outcomes.policy_ckpt_sha == "smoke_sha_v3"

        expected_plan_keys = set(cmd.imagination_state_view().keys())
        assert len(expected_plan_keys) == 17

        gen = torch.Generator(device=env.device).manual_seed(13)
        for step_i in range(42):
            # Mild random actions produce natural touchdowns and at least one fall/reset.
            act = 0.25 * torch.randn((8, 29), device=env.device, generator=gen)
            env.step(act)
            if step_i == 12:
                # Partial reset must discard uncommitted steps cleanly (no spurious write).
                size_before = rec.step_outcomes.size
                env.reset(env_ids=torch.tensor([0, 1], dtype=torch.long, device=env.device))
                assert rec.step_outcomes.size == size_before

        # Foot contacts wired on env.
        fc = getattr(env, "_sm_foot_contacts", None)
        assert fc is not None and tuple(fc.shape) == (8, 2)

        # 17-key ReplayBuffer extra_state populated, including terminal rows.
        rb = rec.buffer
        assert set(rb.extra_state.keys()) == expected_plan_keys
        term_mask = rb.valid & rb.terminal
        assert int(term_mask.sum().item()) >= 1, "expected at least one terminal row in 42 steps"
        for k_name, tensor in rb.extra_state.items():
            assert torch.isfinite(tensor[term_mask].float()).all(), f"non-finite terminal {k_name}"
        assert (rb.extra_state["t1_dur"][term_mask] > 0.0).all()

        wb = rb.sample_windows(8, 4, include_extra_state=True)
        assert wb.extra_state is not None and set(wb.extra_state.keys()) == expected_plan_keys
        assert wb.extra_state["p1_w"].shape == (5, 8, 3)

        # Pure real-sim step outcomes recorded with wired contacts and finite 71-D inputs.
        so = rec.step_outcomes
        assert so.size > 0, "expected >= 1 finalized step outcome in 42 ticks"
        st = so.stats()
        assert st["label_source"] == "real_sim"
        assert st["policy_ckpt_sha"] == "smoke_sha_v3"
        assert st["contacts_valid_rate"] == pytest.approx(1.0)

        batch = so.sample(
            16, exclude_pushed=False, include_mid_swing=True,
            generator=torch.Generator(device=env.device).manual_seed(19),
        )
        f71 = batch.features_71
        m7 = batch.to_target_margins()
        assert f71.shape == (16, 71) and torch.isfinite(f71).all()
        assert m7.shape == (16, 7) and torch.isfinite(m7).all()
        if bool(batch.is_mid_swing.any().item()):
            mphi = batch.phi[batch.is_mid_swing]
            assert bool(((mphi > 0.0) & (mphi <= G1_RETARGET_PHI_MAX + 1e-6)).all().item())
    finally:
        env.close()


def test_step_outcome_v2_schema_v1_compat_mixed_merge_and_stats():
    """Verifies v2 state_dict, v1 load fallback (255), mixed v1/v2 merge, StepOutcomeBatch, and stats()."""
    cap = 8
    buf_v2 = StepOutcomeBuffer(cap, "cpu", policy_ckpt_sha="sha_v3_mix")
    # 654 B/slot * (cap + 1) + 24 B for 3 int64 device scalars (_ptr, _total_written, _sink_idx).
    assert buf_v2.memory_bytes() == 654 * (cap + 1) + 24
    # Uninitialized provenance slots default to 255 (unknown), not 0 (natural).
    assert (buf_v2.cmd_source_u1 == SRC_UNKNOWN).all()
    assert (buf_v2.cmd_source_u2 == SRC_UNKNOWN).all()
    assert (buf_v2.env_bucket == BUCKET_UNKNOWN).all()

    # Write 4 v2 rows with distinct buckets, sources, and feasibility/fall outcomes.
    # row 0: natural, natural_bout, feasible=True, fell=False
    # row 1: momentum, momentum_break, feasible=False (fell=True)
    # row 2: uniform, uniform, feasible=True, fell=False
    # row 3: boundary, boundary, feasible=False (e_land_xy=0.10, fell=False)
    kw_v2 = _make_dummy_write_kwargs(
        4,
        tag=torch.tensor([1.0, 2.0, 3.0, 4.0]),
        e_land_xy=torch.tensor([0.01, 0.02, 0.01, 0.10]),
        fell=torch.tensor([False, True, False, False]),
    )
    kw_v2["cmd_source_u1"] = torch.tensor(
        [SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_UNIFORM, SRC_BOUNDARY], dtype=torch.uint8
    )
    kw_v2["cmd_source_u2"] = torch.tensor(
        [SRC_NATURAL_IID, SRC_NATURAL_BOUT, SRC_UNIFORM, SRC_BOUNDARY], dtype=torch.uint8
    )
    kw_v2["env_bucket"] = torch.tensor(
        [BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY], dtype=torch.uint8
    )
    buf_v2.write_masked(torch.ones(4, dtype=torch.bool), **kw_v2)

    sd_v2 = buf_v2.state_dict()
    assert sd_v2["version"] == 2
    assert {"cmd_source_u1", "cmd_source_u2", "env_bucket"}.issubset(sd_v2["tensors"].keys())
    restored_v2 = StepOutcomeBuffer.from_state_dict(sd_v2, device="cpu")
    assert restored_v2.cmd_source_u1[:4].tolist() == [
        SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_UNIFORM, SRC_BOUNDARY,
    ]
    assert restored_v2.cmd_source_u2[:4].tolist() == [
        SRC_NATURAL_IID, SRC_NATURAL_BOUT, SRC_UNIFORM, SRC_BOUNDARY,
    ]
    assert restored_v2.env_bucket[:4].tolist() == [
        BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY,
    ]

    # Sampled StepOutcomeBatch exposes provenance tags.
    batch = restored_v2.sample(32, include_mid_swing=False, generator=torch.Generator().manual_seed(7))
    assert batch.cmd_source_u1 is not None and batch.cmd_source_u1.dtype == torch.uint8
    assert batch.cmd_source_u2 is not None and batch.cmd_source_u2.dtype == torch.uint8
    assert batch.env_bucket is not None and batch.env_bucket.dtype == torch.uint8
    assert set(batch.env_bucket.tolist()).issubset({0, 1, 2, 3})

    # Synthesize legacy v1 state_dict (version=1, missing the 3 provenance tensors).
    sd_v1 = buf_v2.state_dict()
    sd_v1["version"] = 1
    for k in ("cmd_source_u1", "cmd_source_u2", "env_bucket"):
        sd_v1["tensors"].pop(k)
    buf_v1 = StepOutcomeBuffer.from_state_dict(sd_v1, device="cpu")
    assert buf_v1.size == 4
    assert (buf_v1.cmd_source_u1[:cap] == SRC_UNKNOWN).all()
    assert (buf_v1.cmd_source_u2[:cap] == SRC_UNKNOWN).all()
    assert (buf_v1.env_bucket[:cap] == BUCKET_UNKNOWN).all()

    # Legacy v1 payload omitting version key altogether also loads cleanly.
    sd_v1_nover = {k: v for k, v in sd_v1.items() if k != "version"}
    buf_v1_nover = StepOutcomeBuffer.from_state_dict(sd_v1_nover, device="cpu")
    assert (buf_v1_nover.env_bucket[:cap] == BUCKET_UNKNOWN).all()

    # Unsupported version rejected; v2 missing provenance tensor raises KeyError.
    with pytest.raises(ValueError, match="version"):
        StepOutcomeBuffer.from_state_dict(dict(sd_v2, version=3))
    with pytest.raises(ValueError, match="version"):
        StepOutcomeBuffer.from_state_dict(dict(sd_v2, version=0))
    sd_v2_corrupt = buf_v2.state_dict()
    sd_v2_corrupt["tensors"].pop("env_bucket")
    with pytest.raises(KeyError, match="env_bucket"):
        StepOutcomeBuffer.from_state_dict(sd_v2_corrupt)

    # write_masked without optional kwargs defaults provenance to 255.
    buf_default = StepOutcomeBuffer(4, "cpu", policy_ckpt_sha="sha_v3_mix")
    buf_default.write_masked(torch.ones(2, dtype=torch.bool), **_make_dummy_write_kwargs(2))
    assert buf_default.cmd_source_u1[:2].tolist() == [SRC_UNKNOWN, SRC_UNKNOWN]
    assert buf_default.cmd_source_u2[:2].tolist() == [SRC_UNKNOWN, SRC_UNKNOWN]
    assert buf_default.env_bucket[:2].tolist() == [BUCKET_UNKNOWN, BUCKET_UNKNOWN]

    # Mixed v1 + v2 merge preserves 255 for v1 rows and exact tags for v2 rows.
    merged = StepOutcomeBuffer(16, "cpu", policy_ckpt_sha="sha_v3_mix")
    assert merged.merge(buf_v1) == 4
    assert merged.merge(buf_v2) == 4
    assert merged.size == 8
    assert merged.env_bucket[:8].tolist() == [
        BUCKET_UNKNOWN, BUCKET_UNKNOWN, BUCKET_UNKNOWN, BUCKET_UNKNOWN,
        BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM, BUCKET_BOUNDARY,
    ]
    assert merged.cmd_source_u1[:8].tolist() == [
        SRC_UNKNOWN, SRC_UNKNOWN, SRC_UNKNOWN, SRC_UNKNOWN,
        SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_UNIFORM, SRC_BOUNDARY,
    ]

    # stats() reports per-bucket counts, per-source_u1 counts, and per-bucket feasible_rate / fell_rate.
    st = merged.stats()
    assert st["env_bucket_counts"] == {
        "natural": 1,
        "momentum": 1,
        "uniform": 1,
        "boundary": 1,
        "unknown": 4,
    }
    assert st["cmd_source_u1_counts"] == {
        "natural_bout": 1,
        "natural_iid": 0,
        "momentum_break": 1,
        "uniform": 1,
        "boundary": 1,
        "unknown": 4,
    }
    assert st["env_bucket_feasible_rate"] == pytest.approx(
        {"natural": 1.0, "momentum": 0.0, "uniform": 1.0, "boundary": 0.0, "unknown": 0.5}
    )
    assert st["env_bucket_fell_rate"] == pytest.approx(
        {"natural": 0.0, "momentum": 1.0, "uniform": 0.0, "boundary": 0.0, "unknown": 0.25}
    )


def test_step_outcome_accumulator_and_recorder_step_source_lifecycle():
    """Accumulator captures step_source ONLY at step start (reused across mid-swing/TD/pre_reset); recorder wires cmd.collect_step_source."""
    e = 3
    buf = StepOutcomeBuffer(16, "cpu")
    acc = StepOutcomeAccumulator(e, buf, dt=0.20, generator=torch.Generator().manual_seed(17))

    # Step 1 starts on reset (t1_dur=0.40 -> 2 ticks: phi=0.5 mid-swing, phi=1.0 TD).
    plan0 = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
    src_step1 = {
        "u1": torch.tensor([SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_UNIFORM], dtype=torch.uint8),
        "u2": torch.tensor([SRC_NATURAL_IID, SRC_NATURAL_BOUT, SRC_UNIFORM], dtype=torch.uint8),
        "bucket": torch.tensor([BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_UNIFORM], dtype=torch.uint8),
    }
    acc.reset(None, _make_upright_state(e), plan0, sole_poses=_make_soles(e), step_source=src_step1)
    acc.target_phi.fill_(0.45)

    # Tick 1 (mid-swing, phi=0.50): deliberately pass DIFFERENT step_source -> MUST be ignored for continuing steps.
    src_bogus_mid = {
        "u1": torch.full((e,), SRC_BOUNDARY, dtype=torch.uint8),
        "u2": torch.full((e,), SRC_BOUNDARY, dtype=torch.uint8),
        "bucket": torch.full((e,), BUCKET_BOUNDARY, dtype=torch.uint8),
    }
    plan_mid = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.50, t1_dur=0.40, p1_xy=(0.25, 0.12))
    acc.step(_make_upright_state(e), plan_mid, sole_poses=_make_soles(e), step_source=src_bogus_mid)
    assert bool(acc.mid_captured.all().item())
    assert acc.start_src_u1.tolist() == [SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_UNIFORM]

    # Env 2 terminates in pre_reset before TD -> finalizes with step 1's captured start_src_*.
    acc.pre_reset(
        torch.tensor([2]),
        _make_upright_state(1),
        torch.tensor([True]),
        sole_poses=_make_soles(1),
    )
    assert buf.size == 1
    assert buf.cmd_source_u1[0].item() == SRC_UNIFORM
    assert buf.cmd_source_u2[0].item() == SRC_UNIFORM
    assert buf.env_bucket[0].item() == BUCKET_UNIFORM

    # Tick 2 (TD for envs 0 & 1): transitions directly into Step 2 (R_swing) with NEW step_source.
    # Envs 0 & 1 MUST finalize Step 1 using src_step1, then latch src_step2 for Step 2!
    src_step2 = {
        "u1": torch.tensor([SRC_NATURAL_IID, SRC_NATURAL_BOUT, SRC_BOUNDARY], dtype=torch.uint8),
        "u2": torch.tensor([SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK, SRC_BOUNDARY], dtype=torch.uint8),
        "bucket": torch.tensor([BUCKET_NATURAL, BUCKET_MOMENTUM, BUCKET_BOUNDARY], dtype=torch.uint8),
    }
    plan_step2 = _make_plan(e, mode=MODE_RIGHT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, -0.12))
    acc.step(
        _make_upright_state(e),
        plan_step2,
        sole_poses=_make_soles(e, p_l_xy=(0.25, 0.12)),
        survive_mask=torch.tensor([True, True, False]),
        step_source=src_step2,
    )
    assert buf.size == 3
    # Rows 1 and 2 are Step 1 touchdowns for envs 0 & 1 (must carry src_step1, NOT src_step2).
    assert buf.cmd_source_u1[1:3].tolist() == [SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK]
    assert buf.cmd_source_u2[1:3].tolist() == [SRC_NATURAL_IID, SRC_NATURAL_BOUT]
    assert buf.env_bucket[1:3].tolist() == [BUCKET_NATURAL, BUCKET_MOMENTUM]
    # Accumulator now holds src_step2 for envs 0 & 1 (env 2 was ~surv, untouched).
    assert acc.start_src_u1[:2].tolist() == [SRC_NATURAL_IID, SRC_NATURAL_BOUT]
    assert acc.start_src_u2[:2].tolist() == [SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK]
    assert acc.start_bucket[:2].tolist() == [BUCKET_NATURAL, BUCKET_MOMENTUM]

    # Finish Step 2 for envs 0 & 1 into DS_STOP (2 ticks) and verify Step 2 writes carry src_step2.
    acc.step(
        _make_upright_state(e),
        _make_plan(e, mode=MODE_RIGHT_SWING, phi=0.50, t1_dur=0.40, p1_xy=(0.25, -0.12)),
        sole_poses=_make_soles(e),
        survive_mask=torch.tensor([True, True, False]),
        step_source=None,
    )
    acc.step(
        _make_upright_state(e),
        _make_plan(e, mode=MODE_DS_STOP, phi=1.0, t1_dur=0.40),
        sole_poses=_make_soles(e, p_r_xy=(0.25, -0.12)),
        survive_mask=torch.tensor([True, True, False]),
        step_source=None,
    )
    assert buf.size == 5
    assert buf.cmd_source_u1[3:5].tolist() == [SRC_NATURAL_IID, SRC_NATURAL_BOUT]
    assert buf.cmd_source_u2[3:5].tolist() == [SRC_NATURAL_BOUT, SRC_MOMENTUM_BREAK]

    # clear() resets start_src_* to 255.
    acc.clear(torch.tensor([0]))
    assert acc.start_src_u1[0].item() == SRC_UNKNOWN
    assert acc.start_bucket[0].item() == BUCKET_UNKNOWN
    acc.clear(None)
    assert (acc.start_src_u1 == SRC_UNKNOWN).all()
    assert (acc.start_src_u2 == SRC_UNKNOWN).all()
    assert (acc.start_bucket == BUCKET_UNKNOWN).all()

    # ReplayRecorder wiring: reads cmd.collect_step_source in record_post_reset (sliced) & record_post_step.
    rb = ReplayBuffer(e, 16, 71, 29, 41, device="cpu", footstep_walk=True)
    live_plan = _make_plan(e, mode=MODE_LEFT_SWING, phi=0.0, t1_dur=0.40, p1_xy=(0.25, 0.12))
    live_src = {
        "u1": torch.tensor([SRC_NATURAL_BOUT, SRC_UNIFORM, SRC_BOUNDARY], dtype=torch.uint8),
        "u2": torch.tensor([SRC_NATURAL_IID, SRC_UNIFORM, SRC_BOUNDARY], dtype=torch.uint8),
        "bucket": torch.tensor([BUCKET_NATURAL, BUCKET_UNIFORM, BUCKET_BOUNDARY], dtype=torch.uint8),
    }
    cmd_stub = SimpleNamespace(
        imagination_state_view=lambda: live_plan,
        collect_step_source=live_src,
    )
    rec, env, _, _ = _make_stub_recorder(rb, e, cmd_obj=cmd_stub)
    so_rec = StepOutcomeBuffer(16, "cpu")
    acc_rec = StepOutcomeAccumulator(e, so_rec, dt=0.40)
    rec.step_outcomes = so_rec
    rec.step_accumulator = acc_rec
    rec._read_sole_kinematics = lambda cmd, s, ids, **kw: (
        _make_soles(s.shape[0], p_l_xy=(0.25, 0.12)),
        (torch.zeros(s.shape[0], 3), torch.zeros(s.shape[0], 3)),
    )  # type: ignore[method-assign]

    # Partial reset on env_ids=[1, 2] slices collect_step_source properly.
    rec.record_post_reset(torch.tensor([1, 2], dtype=torch.long))
    assert acc_rec.start_src_u1.tolist() == [SRC_UNKNOWN, SRC_UNIFORM, SRC_BOUNDARY]
    assert acc_rec.start_bucket.tolist() == [BUCKET_UNKNOWN, BUCKET_UNIFORM, BUCKET_BOUNDARY]

    # Post-step TD on envs [1, 2] transitions into DS_STOP and writes exact tags; env 0 stays inactive.
    live_plan["mode"] = torch.full((e,), MODE_DS_STOP, dtype=torch.long)
    live_plan["phi"] = torch.ones(e)
    env.reset_buf[:] = torch.tensor([True, False, False])
    rec.record_post_step()
    assert so_rec.size == 2
    assert so_rec.cmd_source_u1[:2].tolist() == [SRC_UNIFORM, SRC_BOUNDARY]
    assert so_rec.env_bucket[:2].tolist() == [BUCKET_UNIFORM, BUCKET_BOUNDARY]

    # When cmd lacks collect_step_source, recorder cleanly falls back to 255.
    delattr(cmd_stub, "collect_step_source")
    live_plan["mode"] = torch.full((e,), MODE_LEFT_SWING, dtype=torch.long)
    live_plan["phi"] = torch.zeros(e)
    rec.record_post_reset(torch.tensor([0], dtype=torch.long))
    assert acc_rec.start_src_u1[0].item() == SRC_UNKNOWN
    assert acc_rec.start_bucket[0].item() == BUCKET_UNKNOWN


# ---------------------------------------------------------------------------
# 3. Path Resampling & Dynamic Obstacle Slots (Decision B1)
# ---------------------------------------------------------------------------


def test_path_utils_se2_resampling_and_edge_cases():
    """Tests equal arc-length SE(2) resampling, decoupled heading, ±pi interp, K=1/K=0, stationary."""
    assert DEFAULT_PATH_NUM_WAYPOINTS == 10
    assert PATH_WAYPOINT_DIM == 6

    # K=0 raises ValueError across entry points.
    empty_xy = np.zeros((0, 2), dtype=np.float64)
    empty_1d = np.zeros((0,), dtype=np.float64)
    with pytest.raises(ValueError, match="K=0"):
        compute_arc_length_np(empty_xy)
    with pytest.raises(ValueError, match="K=0"):
        compute_se2_progress_np(empty_xy, empty_1d)
    with pytest.raises(ValueError, match="K=0"):
        resample_path_local_np(empty_xy, empty_1d, empty_1d, np.zeros(2), 0.0)
    with pytest.raises(ValueError, match="K=0"):
        SE2Path(empty_xy, empty_1d, empty_1d)
    with pytest.raises(ValueError, match="K=0"):
        SE2Path.from_array(np.zeros((0, 4)))

    # K=1 single-point path: all N=10 rows repeat terminal knot with is_terminal=1.0.
    wp1 = resample_path_local_np(
        np.array([[2.0, 1.0]]), np.array([0.5]), np.array([0.0]),
        np.array([1.0, 1.0]), math.pi / 2.0,
    )
    assert wp1.shape == (10, 6) and wp1.dtype == np.float32
    np.testing.assert_allclose(wp1[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(wp1[:, 1], -1.0, atol=1e-6)
    np.testing.assert_allclose(np.hypot(wp1[:, 2], wp1[:, 3]), 1.0, atol=1e-6)
    np.testing.assert_allclose(wp1[:, 5], 1.0, atol=0.0)

    # Decoupled heading: strafe (+y motion, psi=0), backward (-x motion, psi=0), oblique.
    s_grid = np.linspace(0.0, 4.0, 9)
    wp_strafe = resample_path_local_np(
        np.stack([np.zeros_like(s_grid), s_grid], axis=1),
        np.zeros_like(s_grid),
        np.full_like(s_grid, 0.30),
        np.zeros(2), 0.0, lookahead_m=1.8,
    )
    assert wp_strafe.shape == (10, 6)
    np.testing.assert_allclose(wp_strafe[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(wp_strafe[:, 1], np.linspace(0.0, 1.8, 10), atol=1e-6)
    np.testing.assert_allclose(wp_strafe[:, 2], 1.0, atol=1e-6)  # cos(0)
    np.testing.assert_allclose(wp_strafe[:, 3], 0.0, atol=1e-6)  # sin(0)
    np.testing.assert_allclose(wp_strafe[:, 5], 0.0, atol=0.0)

    wp_bwd = resample_path_local_np(
        np.stack([-s_grid, np.zeros_like(s_grid)], axis=1),
        np.zeros_like(s_grid),
        np.full_like(s_grid, 0.25),
        np.zeros(2), 0.0, lookahead_m=2.0, include_current=False,
    )
    np.testing.assert_allclose(wp_bwd[:, 0], -np.arange(1, 11) * 0.2, atol=1e-6)
    np.testing.assert_allclose(wp_bwd[:, 2], 1.0, atol=1e-6)

    # Oblique + terminal padding beyond s_end=1.0 m.
    th = 1.15
    ob_xy = np.array([[0.0, 0.0], [math.cos(th), math.sin(th)]])
    wp_ob = resample_path_local_np(
        ob_xy, np.array([0.4, 0.4]), np.array([0.5, 0.0]),
        np.zeros(2), 0.0, num_waypoints=5, lookahead_m=2.0,
    )
    # Offsets: 0.0, 0.5, 1.0 (terminal), 1.5 (terminal), 2.0 (terminal).
    np.testing.assert_allclose(wp_ob[:, 5], [0.0, 0.0, 1.0, 1.0, 1.0], atol=0.0)
    np.testing.assert_allclose(wp_ob[2:, 0], math.cos(th), atol=1e-6)
    np.testing.assert_allclose(wp_ob[2:, 1], math.sin(th), atol=1e-6)
    np.testing.assert_allclose(np.arctan2(wp_ob[:, 3], wp_ob[:, 2]), 0.4, atol=1e-6)

    # Shortest-arc angle interpolation across ±pi (+3.0 -> -3.0 goes through ±pi, NOT 0).
    wrap_xy = np.array([[0.0, 0.0], [2.0, 0.0]])
    wrap_psi = np.array([3.0, -3.0])
    wp_wrap = resample_path_local_np(
        wrap_xy, wrap_psi, np.array([0.5, 0.5]),
        np.zeros(2), 0.0, num_waypoints=5, lookahead_m=2.0,
    )
    mid_cos, mid_sin = float(wp_wrap[2, 2]), float(wp_wrap[2, 3])
    assert mid_cos == pytest.approx(-1.0, abs=1e-6)
    assert mid_sin == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(np.hypot(wp_wrap[:, 2], wp_wrap[:, 3]), 1.0, atol=1e-6)

    # Stationary inplace_turn virtual progress s = cumsum(|wrap(dpsi)| * stationary_yaw_scale).
    k_turn = 9
    turn_xy = np.tile(np.array([[1.0, -2.0]]), (k_turn, 1))
    turn_psi = wrap_to_pi_np(np.linspace(2.6, 2.6 + math.pi, k_turn))  # crosses +pi -> -pi
    s_turn = compute_se2_progress_np(turn_xy, turn_psi)
    assert s_turn[0] == 0.0
    assert s_turn[-1] == pytest.approx(math.pi * DEFAULT_YAW_PROGRESS_SCALE, abs=1e-6)
    path_turn = SE2Path(turn_xy, turn_psi, np.zeros(k_turn))
    assert path_turn.is_stationary
    assert path_turn.spatial_length == 0.0
    assert path_turn.total_length == pytest.approx(math.pi * DEFAULT_YAW_PROGRESS_SCALE, abs=1e-6)
    wp_turn = path_turn.resample_local(np.array([1.0, -2.0]), 2.6, lookahead_m=path_turn.total_length)
    # Heading rotates smoothly from 0 to pi in stance frame instead of collapsing.
    ang_loc = np.arctan2(wp_turn[:, 3], wp_turn[:, 2])
    assert ang_loc[0] == pytest.approx(0.0, abs=1e-5)
    assert ang_loc[4] == pytest.approx(4.0 / 9.0 * math.pi, abs=1e-5)
    assert abs(ang_loc[-1]) == pytest.approx(math.pi, abs=1e-5)
    assert wp_turn[0, 5] == 0.0 and wp_turn[-1, 5] == 1.0

    # Truly constant pose keeps s == 0 and all is_terminal == 1.0.
    const_s = compute_se2_progress_np(turn_xy, np.full(k_turn, 0.3))
    np.testing.assert_allclose(const_s, 0.0)

    # project_cursor_onto_path_np: clamps s_min > s_end and pins zero-length segments to t_lo.
    s_proj, dist_m, _ = project_cursor_onto_path_np(
        np.array([1.0, -2.0]), turn_xy, path_s=s_turn, s_min=0.4, s_max=1.2,
    )
    assert s_proj == pytest.approx(0.4, abs=1e-6) and dist_m == pytest.approx(0.0, abs=1e-6)
    s_hi_clamp, _, _ = project_cursor_onto_path_np(
        np.array([1.0, 0.0]), wrap_xy, s_min=10.0, s_max=20.0,
    )
    assert s_hi_clamp == pytest.approx(2.0, abs=1e-6)

    # SE2Path from_array / to_array round-trip.
    arr5 = path_turn.to_array(include_s=True)
    assert arr5.shape == (k_turn, 5)
    rebuilt = SE2Path.from_array(arr5)
    assert len(rebuilt) == k_turn
    np.testing.assert_allclose(rebuilt.to_array(include_s=True), arr5, atol=1e-12)


def test_path_utils_dynamic_obstacle_slots():
    """Tests nearest M DynamicObstacleTube slots, center/radius growth, tie-break, range, zeros."""
    assert DEFAULT_OBS_NUM_SLOTS == 6
    assert OBS_TUBE_SLOT_DIM == 7

    # center_at / radius_at including t < t0 clamp.
    tube = DynamicObstacleTube(pos_xy=np.array([1.0, 2.0]), vel_xy=np.array([0.5, -0.25]), radius=0.30, sigma_v=0.10, t0=1.0)
    np.testing.assert_allclose(tube.center_at(0.5), [1.0, 2.0])
    assert tube.radius_at(0.5) == pytest.approx(0.30)
    np.testing.assert_allclose(tube.center_at(3.0), [2.0, 1.5])
    assert tube.radius_at(3.0) == pytest.approx(0.50)

    # Surface signed-distance sorting & exact lexicographic tie-break (surf_dist, center_dist, orig_idx).
    obs = [
        # idx 0: center=2.0, r=0.5 -> surf_dist=1.5
        DynamicObstacleTube(pos_xy=np.array([2.0, 0.0]), radius=0.5, sigma_v=0.0),
        # idx 1: center=1.7, r=0.2 -> surf_dist=1.5 (same surf_dist as idx 0, smaller center_dist -> BEFORE idx 0!)
        DynamicObstacleTube(pos_xy=np.array([0.0, 1.7]), radius=0.2, sigma_v=0.0),
        # idx 2: center=1.7, r=0.2 -> surf_dist=1.5, center=1.7 (same as idx 1, higher orig_idx -> AFTER idx 1!)
        DynamicObstacleTube(pos_xy=np.array([0.0, -1.7]), radius=0.2, sigma_v=0.0),
        # idx 3: center=1.8, r=0.9 -> surf_dist=0.9 (larger center_dist than idx 1, smaller surf_dist -> FIRST!)
        DynamicObstacleTube(pos_xy=np.array([1.8, 0.0]), radius=0.9, sigma_v=0.0),
    ]
    enc = encode_obstacles_local_np(obs, np.zeros(2), 0.0)
    assert enc.shape == (6, 7) and enc.dtype == np.float32
    # Expected order: idx 3, idx 1, idx 2, idx 0, then 2 strictly all-zero empty slots.
    np.testing.assert_allclose(enc[0, :2], [1.8, 0.0], atol=1e-6)
    np.testing.assert_allclose(enc[1, :2], [0.0, 1.7], atol=1e-6)
    np.testing.assert_allclose(enc[2, :2], [0.0, -1.7], atol=1e-6)
    np.testing.assert_allclose(enc[3, :2], [2.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(enc[:4, 6], 1.0)
    assert np.all(enc[4:] == 0.0)

    # Dynamic propagation + stance frame rotation + max_range_m filtering.
    dyn = [
        DynamicObstacleTube(pos_xy=np.array([1.0, 1.0]), vel_xy=np.array([1.0, 0.0]), radius=0.20, sigma_v=0.10),
        DynamicObstacleTube(pos_xy=np.array([10.0, 0.0]), vel_xy=np.array([0.0, 0.0]), radius=0.20, sigma_v=0.0),
    ]
    p_st = np.array([1.0, 0.0])
    psi_st = math.pi / 2.0  # F_stance +x is world +y, +y is world -x
    enc_dyn = encode_obstacles_local_np(dyn, p_st, psi_st, t_query=2.0, max_range_m=5.0)
    # At t=2: c_w=(3.0, 1.0), dc=(2.0, 1.0) -> local=(1.0, -2.0); v_w=(1,0) -> local=(0,-1); r=0.40.
    np.testing.assert_allclose(enc_dyn[0], [1.0, -2.0, 0.0, -1.0, 0.40, 0.10, 1.0], atol=1e-6)
    assert np.all(enc_dyn[1:] == 0.0)

    # Array (K, 7) input drops valid_mask=0 rows and matches DynamicObstacleTube sequence.
    arr7 = np.array([
        [1.0, 1.0, 1.0, 0.0, 0.20, 0.10, 1.0],
        [1.1, 0.0, 0.0, 0.0, 0.50, 0.05, 0.0],  # invalid -> ignored
        [10.0, 0.0, 0.0, 0.0, 0.20, 0.00, 1.0],
    ])
    enc_arr = encode_obstacles_local_np(arr7, p_st, psi_st, t_query=2.0, max_range_m=5.0)
    np.testing.assert_allclose(enc_arr, enc_dyn, atol=1e-6)


def test_path_generator_all_eight_families():
    """Checks geometry, heading decoupling, and speed profiles for all 8 GPU path families."""
    assert NUM_PATH_FAMILIES == 8
    assert PATH_FAMILY_NAMES == (
        "straight", "arc", "s_curve", "strafe",
        "backward", "inplace_turn", "mid_stop", "terminal_stop",
    )
    cfg = PathGeneratorCfg(capacity_episodes=512, num_knots=32, max_obstacles=6)
    rpg = RandomPathGenerator(num_envs=0, cfg=cfg, device="cpu")
    gen = torch.Generator().manual_seed(2026)

    b = 16
    start_xy = (torch.rand(b, 2, generator=gen) - 0.5) * 6.0
    start_psi = (torch.rand(b, generator=gen) - 0.5) * (2.0 * math.pi)

    for fam_id in range(NUM_PATH_FAMILIES):
        ep_ids = rpg.sample_episodes(
            None, start_xy, start_psi, family_ids=fam_id,
            difficulty=1.0, obstacle_prob=0.0, generator=gen,
        )
        slots = rpg.table.slot_of(ep_ids)
        poly = rpg.table.polylines[slots]  # (B, K, 5)
        xy = poly[..., 0:2]
        psi = poly[..., 2]
        v_ref = poly[..., 3]
        s = poly[..., 4]

        # Common invariants: finite, start anchor, wrapped heading, monotone s starting at 0.
        assert torch.isfinite(poly).all()
        torch.testing.assert_close(xy[:, 0, :], start_xy, atol=1e-5, rtol=0.0)
        assert (psi.abs() <= math.pi + 1e-6).all()
        torch.testing.assert_close(s[:, 0], torch.zeros(b), atol=1e-6, rtol=0.0)
        assert (s[:, 1:] >= s[:, :-1] - 1e-6).all()
        assert (s[:, -1] > 0.0).all()

        # Transform xy into local start frame.
        dxy = xy - start_xy.unsqueeze(1)
        cs, ss = torch.cos(start_psi).unsqueeze(1), torch.sin(start_psi).unsqueeze(1)
        x_loc = cs * dxy[..., 0] + ss * dxy[..., 1]
        y_loc = -ss * dxy[..., 0] + cs * dxy[..., 1]
        psi_loc = torch.atan2(torch.sin(psi - start_psi.unsqueeze(1)), torch.cos(psi - start_psi.unsqueeze(1)))

        if fam_id == PATH_STRAIGHT:
            torch.testing.assert_close(y_loc, torch.zeros_like(y_loc), atol=1e-5, rtol=0.0)
            torch.testing.assert_close(psi_loc, torch.zeros_like(psi_loc), atol=1e-5, rtol=0.0)
            assert (x_loc[:, -1] >= cfg.length_range_m[0] - 1e-4).all()
            assert (v_ref > 0.0).all()
        elif fam_id == PATH_ARC:
            assert (y_loc[:, -1].abs() > 0.1).all()
            assert (psi_loc[:, -1].abs() > 0.1).all()
            assert (v_ref > 0.0).all()
        elif fam_id == PATH_S_CURVE:
            # Opposing curvature returns final heading to 0 while maintaining lateral offset.
            torch.testing.assert_close(psi_loc[:, -1], torch.zeros(b), atol=1e-4, rtol=0.0)
            assert (y_loc[:, -1].abs() > 0.05).all()
            assert (v_ref > 0.0).all()
        elif fam_id == PATH_STRAFE:
            torch.testing.assert_close(x_loc, torch.zeros_like(x_loc), atol=1e-5, rtol=0.0)
            assert (y_loc[:, -1].abs() >= cfg.strafe_length_range_m[0] - 1e-4).all()
            torch.testing.assert_close(psi_loc, torch.zeros_like(psi_loc), atol=1e-5, rtol=0.0)
            assert (v_ref > 0.0).all()
        elif fam_id == PATH_BACKWARD:
            torch.testing.assert_close(y_loc, torch.zeros_like(y_loc), atol=1e-5, rtol=0.0)
            assert (x_loc[:, -1] <= -cfg.backward_length_range_m[0] + 1e-4).all()
            torch.testing.assert_close(psi_loc, torch.zeros_like(psi_loc), atol=1e-5, rtol=0.0)
            assert (v_ref > 0.0).all()
        elif fam_id == PATH_INPLACE_TURN:
            torch.testing.assert_close(xy, start_xy.unsqueeze(1).expand_as(xy), atol=0.0, rtol=0.0)
            torch.testing.assert_close(v_ref, torch.zeros_like(v_ref), atol=0.0, rtol=0.0)
            assert (s[:, -1] >= cfg.inplace_turn_angle_range_rad[0] * cfg.yaw_progress_scale - 1e-5).all()
        elif fam_id == PATH_MID_STOP:
            # At least one exact 0.0 interior knot per episode.
            assert (v_ref[:, 1:-1].amin(dim=1) == 0.0).all()
            assert (v_ref[:, 0] > 0.0).all()
        elif fam_id == PATH_TERMINAL_STOP:
            assert (v_ref[:, 0] > 0.0).all()
            torch.testing.assert_close(v_ref[:, -1], torch.zeros(b), atol=0.0, rtol=0.0)
            assert (s[:, -1] <= cfg.terminal_stop_length_range_m[1] + 1e-3).all()


def test_path_generator_obstacles_and_spawn_clearance():
    """Verifies static/dynamic/blocking obstacles, difficulty scaling, and spawn clearance safety."""
    cfg = PathGeneratorCfg(capacity_episodes=1024, num_knots=32, max_obstacles=6)
    rpg = RandomPathGenerator(num_envs=0, cfg=cfg, device="cpu")
    gen = torch.Generator().manual_seed(77)

    b = 256
    start_xy = (torch.rand(b, 2, generator=gen) - 0.5) * 8.0
    start_psi = (torch.rand(b, generator=gen) - 0.5) * (2.0 * math.pi)
    fam_ids = torch.arange(b) % NUM_PATH_FAMILIES

    ep_ids = rpg.sample_episodes(
        None, start_xy, start_psi, family_ids=fam_ids,
        difficulty=1.0, obstacle_prob=1.0, blocking_prob=1.0, dynamic_frac=0.5, generator=gen,
    )
    slots = rpg.table.slot_of(ep_ids)
    tubes = rpg.table.obs_tubes[slots]  # (B, 6, 7)
    poly = rpg.table.polylines[slots]

    valid = tubes[..., 6] > 0.5
    assert valid.any(dim=1).all()
    # Inactive slots are strictly all zeros.
    assert torch.equal(tubes[~valid], torch.zeros_like(tubes[~valid]))

    # Unconditional spawn clearance: ||c0 - start_xy||_2 - r0 >= obs_spawn_clearance_m.
    dist_start = torch.linalg.norm(tubes[..., 0:2] - start_xy.unsqueeze(1), dim=-1)
    clearance = dist_start - tubes[..., 4]
    assert (clearance[valid] >= cfg.obs_spawn_clearance_m - 1e-5).all()

    # Mix of static (speed == 0, sigma_v == static) and dynamic (speed > 0, sigma_v in dyn range).
    speed = torch.linalg.norm(tubes[..., 2:4], dim=-1)
    static_m = valid & (speed == 0.0)
    dyn_m = valid & (speed > 0.0)
    assert int(static_m.sum()) > 50 and int(dyn_m.sum()) > 50
    torch.testing.assert_close(
        tubes[..., 5][static_m],
        torch.full((int(static_m.sum()),), cfg.obs_sigma_v_static),
        atol=1e-6, rtol=0.0,
    )
    assert (tubes[..., 5][dyn_m] >= cfg.obs_sigma_v_dynamic_range[0] - 1e-6).all()
    assert (tubes[..., 5][dyn_m] <= cfg.obs_sigma_v_dynamic_range[1] + 1e-6).all()

    # Blocking obstacle (slot 0) on long straight paths lies close to the polyline.
    str_mask = fam_ids == PATH_STRAIGHT
    c0_str = tubes[str_mask, 0, 0:2].unsqueeze(1)
    min_knot_dist = torch.linalg.norm(poly[str_mask, :, 0:2] - c0_str, dim=-1).amin(dim=1)
    assert (min_knot_dist <= cfg.blocking_lateral_offset_m + 0.05).all()

    # obstacle_prob=None uses cfg.obstacle_prob * difficulty (0 at difficulty=0); explicit overrides.
    ep_zero = rpg.sample_episodes(None, start_xy[:16], start_psi[:16], difficulty=0.0, generator=gen)
    assert torch.equal(rpg.table.obs_tubes[rpg.table.slot_of(ep_zero)], torch.zeros(16, 6, 7))
    ep_expl = rpg.sample_episodes(
        None, start_xy[:16], start_psi[:16], difficulty=0.0, obstacle_prob=1.0, generator=gen,
    )
    assert (rpg.table.obs_tubes[rpg.table.slot_of(ep_expl)][..., 6] > 0.5).any(dim=1).all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_path_numpy_vs_torch_parity_cpu_and_cuda(device: str):
    """NumPy vs PyTorch fp32 parity (< 1e-5) for waypoints, obstacles, and advance_cursor."""
    if device == "cuda" and not CUDA_AVAILABLE:
        pytest.skip("CUDA unavailable")

    cfg = PathGeneratorCfg(capacity_episodes=64, num_knots=32, max_obstacles=6)
    rpg = RandomPathGenerator(num_envs=16, cfg=cfg, device=device)
    gen = torch.Generator(device=device).manual_seed(55)

    b = 16
    env_ids = torch.arange(b, dtype=torch.long, device=device)
    fam_ids = torch.arange(b, dtype=torch.long, device=device) % NUM_PATH_FAMILIES
    start_xy = (torch.rand(b, 2, device=device, generator=gen) - 0.5) * 4.0
    start_psi = (torch.rand(b, device=device, generator=gen) - 0.5) * (2.0 * math.pi)
    ep_ids = rpg.sample_episodes(
        env_ids, start_xy, start_psi, family_ids=fam_ids,
        difficulty=1.0, obstacle_prob=1.0, blocking_prob=0.5, generator=gen,
    )

    s_cursor = torch.rand(b, device=device, generator=gen) * 2.5
    p_st = start_xy + (torch.rand(b, 2, device=device, generator=gen) - 0.5) * 1.5
    psi_st = (torch.rand(b, device=device, generator=gen) - 0.5) * (2.0 * math.pi)
    t_elapsed = torch.rand(b, device=device, generator=gen) * 1.8

    for inc_cur in (True, False):
        wp_t = rpg.resample_local(ep_ids, s_cursor, p_st, psi_st, include_current=inc_cur).cpu().numpy()
        for i in range(b):
            ep = int(ep_ids[i].item())
            path_np = rpg.get_episode_path_np(ep)
            wp_ref = path_np.resample_local(
                p_st[i].cpu().numpy(), float(psi_st[i].item()),
                s_cursor=float(s_cursor[i].item()), include_current=inc_cur,
            )
            assert np.max(np.abs(wp_t[i] - wp_ref)) < 1e-5
            # Also verify parity when path_s=None (recomputed inside path_utils).
            wp_nos = resample_path_local_np(
                path_np.xy, path_np.psi, path_np.v_ref,
                p_st[i].cpu().numpy(), float(psi_st[i].item()),
                s_cursor=float(s_cursor[i].item()), include_current=inc_cur,
            )
            assert np.max(np.abs(wp_t[i] - wp_nos)) < 1e-5

    # 2-D batch shape parity.
    ep_2d = ep_ids.view(4, 4)
    wp_2d = rpg.resample_local(ep_2d, s_cursor.view(4, 4), p_st.view(4, 4, 2), psi_st.view(4, 4))
    assert wp_2d.shape == (4, 4, DEFAULT_PATH_NUM_WAYPOINTS, PATH_WAYPOINT_DIM)

    # Obstacle encoding parity (with and without max_range_m).
    for max_r in (None, 2.5):
        obs_t = rpg.encode_obstacles_local(
            ep_ids, t_elapsed, p_st, psi_st, max_range_m=max_r,
        ).cpu().numpy()
        for i in range(b):
            tubes_np = rpg.get_episode_obstacles_np(int(ep_ids[i].item()))
            obs_ref = encode_obstacles_local_np(
                tubes_np, p_st[i].cpu().numpy(), float(psi_st[i].item()),
                t_query=float(t_elapsed[i].item()), max_range_m=max_r,
            )
            assert np.max(np.abs(obs_t[i] - obs_ref)) < 1e-5

    # Deterministic tie-break parity (dyadic floats so surf_dist==1.5 is exact in fp32 & fp64).
    tie_tubes = torch.tensor(
        [[
            [2.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0],
            [0.0, 1.75, 0.0, 0.0, 0.25, 0.0, 1.0],
            [0.0, -1.75, 0.0, 0.0, 0.25, 0.0, 1.0],
            [1.75, 0.0, 0.0, 0.0, 0.75, 0.0, 1.0],
        ]],
        dtype=torch.float32,
        device=device,
    )
    tie_poly = torch.zeros(1, cfg.num_knots, 5, dtype=torch.float32, device=device)
    tie_ep = rpg.table.allocate_and_write(None, tie_poly, obs_tubes=tie_tubes)
    tie_t = rpg.encode_obstacles_local(
        tie_ep, 0.0, torch.zeros(1, 2, device=device), torch.zeros(1, device=device),
    ).cpu().numpy()[0]
    tie_np = encode_obstacles_local_np(tie_tubes.cpu().numpy()[0], np.zeros(2), 0.0)
    assert np.max(np.abs(tie_t - tie_np)) < 1e-6

    # Spatial advance_cursor parity vs project_cursor_onto_path_np.
    q_xy = start_xy + (torch.rand(b, 2, device=device, generator=gen) - 0.5) * 3.0
    s_adv = rpg.advance_cursor(
        ep_ids, s_cursor, q_xy, max_step_ahead_m=1.0, update_table_env_ids=env_ids,
    )
    torch.testing.assert_close(rpg.table.env_s_cursor, s_adv)
    for i in range(b):
        path_np = rpg.get_episode_path_np(int(ep_ids[i].item()))
        s_lo = float(s_cursor[i].item())
        s_ref, _, _ = path_np.project_cursor(
            q_xy[i].cpu().numpy(), s_min=s_lo, s_max=min(s_lo + 1.0, path_np.s_end),
        )
        assert abs(float(s_adv[i].item()) - s_ref) < 1e-5

    # inplace_turn angular advance_cursor across ±pi wrap.
    k = cfg.num_knots
    turn_poly = torch.zeros(1, k, 5, dtype=torch.float32, device=device)
    turn_psi = torch.linspace(2.6, 2.6 + math.pi, k, device=device)
    turn_poly[0, :, 2] = torch.atan2(torch.sin(turn_psi), torch.cos(turn_psi))
    turn_poly[0, :, 4] = torch.linspace(0.0, math.pi * cfg.yaw_progress_scale, k, device=device)
    turn_ep = rpg.table.allocate_and_write(
        None, turn_poly, path_family=torch.tensor([PATH_INPLACE_TURN], device=device),
    )
    # Without yaw_curr, cursor pins at s_cursor.
    sc0 = torch.tensor([0.0], device=device)
    s_pin = rpg.advance_cursor(turn_ep, sc0, torch.zeros(1, 2, device=device), yaw_curr=None)
    assert float(s_pin[0].item()) == pytest.approx(0.0, abs=1e-6)
    # With yaw_curr past ±pi branch cut (2.6 + 1.2 = 3.8 -> wrapped ≈ -2.483 rad).
    yaw_q = torch.tensor([_wrap_angle_rad(2.6 + 1.2)], dtype=torch.float32, device=device)
    s_rot = rpg.advance_cursor(
        turn_ep, sc0, torch.zeros(1, 2, device=device), max_step_ahead_m=2.0, yaw_curr=yaw_q,
    )
    assert float(s_rot[0].item()) == pytest.approx(1.2 * cfg.yaw_progress_scale, abs=1e-4)
    # Monotonicity: querying an earlier angle must not move cursor backward.
    yaw_back = torch.tensor([2.8], dtype=torch.float32, device=device)
    s_mono = rpg.advance_cursor(
        turn_ep, s_rot, torch.zeros(1, 2, device=device), max_step_ahead_m=2.0, yaw_curr=yaw_back,
    )
    assert float(s_mono[0].item()) == pytest.approx(float(s_rot[0].item()), abs=1e-6)


def test_episode_path_table_ring_eviction_and_state_dict():
    """Tests non-pow2 ring eviction, int32 wrap, B > cap, invalid IDs, and state_dict round-trip."""
    cap, k, m = 7, 8, 4  # non-power-of-two capacity
    cfg = PathGeneratorCfg(capacity_episodes=cap, num_knots=k, max_obstacles=m)
    rpg = RandomPathGenerator(num_envs=4, cfg=cfg, device="cpu")
    tbl = rpg.table

    def _poly(batch: int, base_val: float) -> torch.Tensor:
        p = torch.zeros(batch, k, 5, dtype=torch.float32)
        for i in range(batch):
            p[i, :, 0] = torch.linspace(0.0, 2.0, k) + (base_val + i)
            p[i, :, 4] = torch.linspace(0.0, 2.0, k)
        return p

    ids1 = tbl.allocate_and_write(torch.arange(4), _poly(4, 10.0), initial_s_cursor=0.25)
    assert ids1.dtype == torch.int32 and ids1.tolist() == [0, 1, 2, 3]
    assert tbl.is_valid(ids1).all()

    # Overwrite slots 4,5,6,0,1 -> IDs 0 and 1 evicted, 2..8 resident.
    ids2 = tbl.allocate_and_write(None, _poly(5, 20.0))
    assert ids2.tolist() == [4, 5, 6, 7, 8]
    assert tbl.is_valid(ids1).tolist() == [False, False, True, True]
    assert tbl.is_valid(ids2).all()

    # Evicted, negative, and out-of-range IDs safely zero waypoints/obstacles & keep cursor.
    bad_ids = torch.tensor([INVALID_EPISODE_ID, -999, 0, 1, tbl._id_modulus + 3], dtype=torch.int64)
    assert not tbl.is_valid(bad_ids).any()
    sc_in = torch.tensor([0.3, 0.4, 0.5, 0.6, 0.7])
    wp_bad = rpg.resample_local(bad_ids, sc_in, torch.zeros(5, 2), torch.zeros(5))
    obs_bad = rpg.encode_obstacles_local(bad_ids, 0.5, torch.zeros(5, 2), torch.zeros(5))
    sc_bad = rpg.advance_cursor(bad_ids, sc_in, torch.ones(5, 2))
    assert torch.equal(wp_bad, torch.zeros_like(wp_bad))
    assert torch.equal(obs_bad, torch.zeros_like(obs_bad))
    torch.testing.assert_close(sc_bad, sc_in)

    for bad_ep in (-1, 0, 1, tbl._id_modulus):
        with pytest.raises(KeyError):
            tbl.get_episode_path_np(bad_ep)
        with pytest.raises(KeyError):
            tbl.get_episode_obstacles_np(bad_ep)

    # Single call with B > capacity keeps latest `cap` entries cleanly.
    big_ids = tbl.allocate_and_write(None, _poly(12, 100.0))
    assert big_ids.shape == (12,)
    assert not tbl.is_valid(big_ids[:5]).any()
    assert tbl.is_valid(big_ids[5:]).all()
    for i in range(5, 12):
        ep = int(big_ids[i].item())
        assert tbl.get_episode_path_np(ep).xy[0, 0] == pytest.approx(100.0 + i, abs=1e-5)

    # Non-negative int32 wrap across _id_modulus preserves consecutive slot mapping.
    tbl.next_episode_id.fill_(tbl._id_modulus - 2)
    wrap_ids = tbl.allocate_and_write(None, _poly(5, 300.0))
    assert (wrap_ids >= 0).all() and (wrap_ids != INVALID_EPISODE_ID).all()
    assert wrap_ids.tolist() == [tbl._id_modulus - 2, tbl._id_modulus - 1, 0, 1, 2]
    assert tbl.is_valid(wrap_ids).all()

    # state_dict / load_state_dict round-trip and dimension mismatch rejection.
    sd = tbl.state_dict()
    tbl_copy = EpisodePathTable(cap, k, m, num_envs=4, device="cpu")
    tbl_copy.load_state_dict(sd)
    assert torch.equal(tbl_copy.slot_episode_id, tbl.slot_episode_id)
    assert torch.equal(tbl_copy.polylines, tbl.polylines)
    assert torch.equal(tbl_copy.next_episode_id, tbl.next_episode_id)
    assert torch.equal(tbl_copy.env_episode_id, tbl.env_episode_id)
    torch.testing.assert_close(tbl_copy.env_s_cursor, tbl.env_s_cursor)

    with pytest.raises(ValueError, match="capacity_episodes mismatch"):
        EpisodePathTable(cap + 1, k, m, device="cpu").load_state_dict(sd)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
def test_path_generator_cuda_zero_sync():
    """All EpisodePathTable & RandomPathGenerator hot paths perform zero GPU->CPU syncs."""
    dev = torch.device("cuda")
    cfg = PathGeneratorCfg(capacity_episodes=16, num_knots=16, max_obstacles=6)
    rpg = RandomPathGenerator(num_envs=8, cfg=cfg, device=dev)
    gen = torch.Generator(device="cuda").manual_seed(88)

    env_ids = torch.arange(8, dtype=torch.long, device=dev)
    sub_ids = torch.tensor([1, 4, 6], dtype=torch.long, device=dev)
    start_xy = torch.rand(8, 2, device=dev, generator=gen)
    start_psi = torch.rand(8, device=dev, generator=gen)
    fam_t = torch.arange(8, dtype=torch.long, device=dev) % NUM_PATH_FAMILIES
    big_poly = torch.zeros(24, 16, 5, dtype=torch.float32, device=dev)
    big_poly[..., 4] = torch.linspace(0.0, 3.0, 16, device=dev)
    s_init_vec = torch.full((3,), 0.5, device=dev)
    q_xy = torch.rand(8, 2, device=dev, generator=gen)
    yaw_q = torch.rand(8, device=dev, generator=gen)
    t_vec = torch.rand(8, device=dev, generator=gen)

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        ep1 = rpg.sample_episodes(env_ids, start_xy, start_psi, generator=gen)
        ep2 = rpg.sample_episodes(sub_ids, start_xy[:3], start_psi[:3], family_ids=fam_t[:3], generator=gen)
        _ = rpg.table.allocate_and_write(sub_ids, big_poly[:3], initial_s_cursor=0.0)
        _ = rpg.table.allocate_and_write(sub_ids, big_poly[:3], initial_s_cursor=0.25)
        _ = rpg.table.allocate_and_write(sub_ids, big_poly[:3], initial_s_cursor=s_init_vec)
        _ = rpg.table.allocate_and_write(None, big_poly)  # B > capacity
        _ = rpg.is_valid(ep1)
        _ = rpg.is_valid(ep2)
        view_all = rpg.extra_state_index_view()
        _ = rpg.extra_state_index_view(sub_ids)
        _ = rpg.resample_local(
            view_all["path_episode_id"], view_all["path_s_cursor"], start_xy, start_psi,
        )
        _ = rpg.resample_local(
            view_all["path_episode_id"].view(2, 4),
            view_all["path_s_cursor"].view(2, 4),
            start_xy.view(2, 4, 2),
            start_psi.view(2, 4),
            include_current=False,
        )
        _ = rpg.encode_obstacles_local(view_all["path_episode_id"], 0.5, start_xy, start_psi)
        _ = rpg.encode_obstacles_local(
            view_all["path_episode_id"], t_vec, start_xy, start_psi, max_range_m=3.0,
        )
        _ = rpg.advance_cursor(
            view_all["path_episode_id"], view_all["path_s_cursor"], q_xy,
            yaw_curr=yaw_q, update_table_env_ids=env_ids,
        )
        rpg.table.clear(reset_ids=False)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


# ---------------------------------------------------------------------------
# 4. Memory Budget Assertions (Decision B1)
# ---------------------------------------------------------------------------


def test_path_table_memory_budget_gate():
    """Enforces 8 B/row extra_state index (31.25 MiB @ 4096x1000) and <= 64 MiB total gate."""
    assert PATH_EXTRA_STATE_BYTES_PER_ROW == 8
    assert 4096 * 1000 * PATH_EXTRA_STATE_BYTES_PER_ROW == 32_768_000
    assert 32_768_000 / (1024 * 1024) == pytest.approx(31.25)

    table_no_env = EpisodePathTable(
        capacity_episodes=DEFAULT_PATH_TABLE_CAPACITY,
        num_knots=DEFAULT_PATH_NUM_KNOTS,
        max_obstacles=DEFAULT_OBS_NUM_SLOTS,
        num_envs=0,
        device="cpu",
    )
    table_with_env = EpisodePathTable(
        capacity_episodes=DEFAULT_PATH_TABLE_CAPACITY,
        num_knots=DEFAULT_PATH_NUM_KNOTS,
        max_obstacles=DEFAULT_OBS_NUM_SLOTS,
        num_envs=4096,
        device="cpu",
    )

    view = table_with_env.extra_state_index_view()
    assert set(view.keys()) == {"path_episode_id", "path_s_cursor"}
    assert view["path_episode_id"].dtype == torch.int32
    assert view["path_episode_id"].element_size() == 4
    assert view["path_s_cursor"].dtype == torch.float32
    assert view["path_s_cursor"].element_size() == 4
    bytes_per_row = sum(t.element_size() for t in view.values())
    assert bytes_per_row == 8

    budget_bytes = 64 * 1024 * 1024
    assert table_no_env.total_memory_bytes(4096, 1000) <= budget_bytes
    assert table_with_env.total_memory_bytes(4096, 1000) <= budget_bytes

    # Confirm ReplayBuffer stores the 2-key index view at exact 8 B/row without widening dtypes.
    rb = ReplayBuffer(4, 8, 4, 2, 6, device="cpu", footstep_walk=True)
    ids = torch.arange(4, dtype=torch.long)
    rb.add(
        ids, torch.zeros(4, 4), torch.zeros(4, 2), torch.zeros(4, 2), torch.zeros(4, 6),
        torch.zeros(4), torch.zeros(4), torch.zeros(4, dtype=torch.long),
        torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool),
        torch.ones(4, dtype=torch.bool),
        extra_state=table_with_env.extra_state_index_view(ids),
    )
    assert set(rb.extra_state.keys()) == {"path_episode_id", "path_s_cursor"}
    assert rb.extra_state["path_episode_id"].dtype == torch.int32
    assert rb.extra_state["path_s_cursor"].dtype == torch.float32
    assert sum(t.element_size() for t in rb.extra_state.values()) == 8


# ---------------------------------------------------------------------------
# 5. Zero-Dependency Subprocess Import Isolation
# ---------------------------------------------------------------------------


def _run_isolated_import(code: str) -> None:
    env = dict(os.environ)
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing}" if existing else str(SRC_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_subprocess_import_isolation_planner_and_step_outcome_buffer():
    """Fresh subprocesses verify planner has zero torch/mjlab/mujoco and step_outcome_buffer has zero mjlab/mujoco."""
    _run_isolated_import(
        "import sys, numpy as np\n"
        "import supermimic.planner.path_utils as pu\n"
        "import supermimic.planner as pl\n"
        "for mod in ('torch', 'mjlab', 'mujoco'):\n"
        "    assert mod not in sys.modules, f'unexpected import: {mod}'\n"
        "wp = pu.resample_path_local_np(np.array([[0.,0.],[1.,0.]]), np.zeros(2), np.ones(2), np.zeros(2), 0.)\n"
        "assert wp.shape == (10, 6)\n"
        "obs = pl.encode_obstacles_local_np([], np.zeros(2), 0.)\n"
        "assert obs.shape == (6, 7) and np.all(obs == 0.0)\n"
    )
    _run_isolated_import(
        "import sys\n"
        "import supermimic.data.step_outcome_buffer as sob\n"
        "for mod in ('mjlab', 'mujoco'):\n"
        "    assert mod not in sys.modules, f'unexpected import: {mod}'\n"
        "buf = sob.StepOutcomeBuffer(4, 'cpu')\n"
        "assert buf.label_source == 'real_sim'\n"
    )
    # AST check that path_generator.py itself carries zero mjlab / mujoco imports.
    tree = ast.parse((SRC_ROOT / "supermimic/envs/path_generator.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("mjlab", "mujoco")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in ("mjlab", "mujoco")
