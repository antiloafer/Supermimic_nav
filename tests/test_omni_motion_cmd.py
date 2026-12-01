"""Comprehensive pytest suite for Pillar 2 omnidirectional motion library, mirroring,
3-axis Pi_F command filter, velocity motion synthesizer, and symmetry-locked command sampler.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.data.omni_mirror import (
    BODY_PERM_NP,
    PERM,
    SIGN,
    mirror_cmd_vel,
    mirror_compact_ref,
    mirror_npz_dict,
)
from supermimic.data.vel_command_filter import (
    A_LAT_MAX,
    CMD_SCALE,
    CMD_VEL_DIM,
    DV_XY_MAX,
    STAND_ENTER_STEPS,
    TWIST_CAP,
    TWIST_WZ_WEIGHT,
    VX_MAX,
    VX_MIN,
    VY_MAX,
    WZ_MAX,
    VelCommandFilterNumpy,
    VelCommandFilterTorch,
    project_feasible_vel,
)
from supermimic.data.vel_synthesizer import (
    OMNI_GOAL_DIM,
    VelocityMotionSynthesizerNumpy,
    VelocityMotionSynthesizerTorch,
    build_omni_index,
    build_symmetric_stand_ref71,
    save_deploy_table_npz,
)
from supermimic.envs.mdp.vel_commands import (
    NUM_FEASIBLE_BINS,
    NUM_VOXEL_BINS,
    STAND_BIN_INDEX,
    AdaptiveOmniCommandSampler,
)

MAIN_LAFAN_DIR = Path("/home/genghaoyang/devel/SuperMimic-Repro-Sim2Real/data/npz/lafan1")
LOCAL_LAFAN_DIR = ROOT / "data/npz/lafan1"
LAFAN_DIR = LOCAL_LAFAN_DIR if LOCAL_LAFAN_DIR.exists() else MAIN_LAFAN_DIR


# ----------------------------------------------------------------------------- 1. Sagittal Mirroring Tests


def test_perm_and_sign_invariants():
    assert len(PERM) == 29 and len(SIGN) == 29
    # PERM must be a self-inverse involution: PERM[PERM[i]] == i, and SIGN[PERM[i]] == SIGN[i].
    p = np.asarray(PERM)
    s = np.asarray(SIGN)
    assert np.array_equal(p[p], np.arange(29))
    assert np.array_equal(s[p], s)

    # Double mirror is exact identity in both NumPy and Torch!
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((16, 71)).astype(np.float32)
    np.testing.assert_allclose(mirror_compact_ref(mirror_compact_ref(x_np)), x_np, atol=0.0)
    x_th = torch.from_numpy(x_np)
    torch.testing.assert_close(mirror_compact_ref(mirror_compact_ref(x_th)), x_th, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(mirror_compact_ref(x_th).numpy(), mirror_compact_ref(x_np), atol=0.0)

    c = np.array([[0.8, -0.4, 1.1], [-0.5, 0.2, -0.9]], dtype=np.float32)
    cm = mirror_cmd_vel(c)
    np.testing.assert_allclose(cm, np.array([[0.8, 0.4, -1.1], [-0.5, -0.2, 0.9]], dtype=np.float32))
    torch.testing.assert_close(mirror_cmd_vel(torch.from_numpy(c)), torch.from_numpy(cm))


@pytest.mark.skipif(not (LAFAN_DIR / "walk1_subject1.npz").exists(), reason="LAFAN1 walk1_subject1.npz not found")
def test_mirror_npz_fk_parity_and_zero_limit_violations():
    import mujoco

    model = load_g1_model()
    with np.load(LAFAN_DIR / "walk1_subject1.npz") as z:
        orig = {k: z[k][:120] if z[k].ndim >= 1 and z[k].shape[0] > 120 else z[k] for k in z.files}

    mirr = mirror_npz_dict(orig, model=model, recompute_fk=True)
    assert tuple(str(n) for n in mirr["joint_names"]) == G1_JOINT_NAMES

    # 1. Zero joint-limit violations across all 29 joints (notably asymmetric hip_roll & shoulder_roll).
    j_rng = model.jnt_range[1:]
    jp = mirr["joint_pos"]
    lo_viol = np.maximum(j_rng[:, 0] - jp, 0.0).max()
    hi_viol = np.maximum(jp - j_rng[:, 1], 0.0).max()
    assert lo_viol <= 1.0e-6 and hi_viol <= 1.0e-6

    # 2. Exact MuJoCo mj_forward parity (< 1e-6 m) on mirrored clip AND sagittal reflection vs original (< 1.5e-5 m CAD diff).
    data = mujoco.MjData(model)
    pel = list(mirr["body_names"]).index("pelvis")
    for t in (0, 35, 99):
        data.qpos[0:3] = mirr["body_pos_w"][t, pel]
        data.qpos[3:7] = mirr["body_quat_w"][t, pel]
        data.qpos[7:36] = mirr["joint_pos"][t]
        mujoco.mj_forward(model, data)
        fk_pos_err = np.abs(data.xpos[1:] - mirr["body_pos_w"][t]).max()
        assert fk_pos_err < 1.0e-6, fk_pos_err

    vec_flip = np.array([1.0, -1.0, 1.0], dtype=np.float32)
    ang_flip = np.array([-1.0, 1.0, -1.0], dtype=np.float32)
    refl_pos_err = np.abs(mirr["body_pos_w"] - orig["body_pos_w"][:, BODY_PERM_NP] * vec_flip).max()
    refl_vel_err = np.abs(mirr["body_lin_vel_w"] - orig["body_lin_vel_w"][:, BODY_PERM_NP] * vec_flip).max()
    refl_ang_err = np.abs(mirr["body_ang_vel_w"] - orig["body_ang_vel_w"][:, BODY_PERM_NP] * ang_flip).max()
    # Note: g1.xml has a 10 um shoulder CAD y-offset difference (0.10022 vs -0.10021); pelvis & legs match to < 1e-6 m!
    assert refl_pos_err < 1.5e-5
    assert np.abs(mirr["body_pos_w"][:, :16] - orig["body_pos_w"][:, BODY_PERM_NP[:16]] * vec_flip).max() < 1.0e-6
    assert refl_vel_err < 2.0e-4 and refl_ang_err < 2.0e-4


# ----------------------------------------------------------------------------- 2. Pi_F & Command Filter Tests


def test_pi_f_projection_constraints_and_parity():
    assert CMD_VEL_DIM == 12 and len(CMD_SCALE) == 12
    rng = np.random.default_rng(7)
    raw = rng.uniform([-2.5, -2.0, -4.0], [3.0, 2.0, 4.0], size=(5000, 3)).astype(np.float32)

    p_np = project_feasible_vel(raw)
    p_th = project_feasible_vel(torch.from_numpy(raw)).numpy()
    np.testing.assert_allclose(p_th, p_np, atol=1.0e-6)

    # Idempotence: projecting twice changes nothing.
    np.testing.assert_allclose(project_feasible_vel(p_np), p_np, atol=1.0e-6)

    vx, vy, wz = p_np[:, 0], p_np[:, 1], p_np[:, 2]
    assert (vx >= VX_MIN - 1e-6).all() and (vx <= VX_MAX + 1e-6).all()
    assert (np.abs(vy) <= VY_MAX + 1e-6).all()
    assert (np.abs(wz) <= WZ_MAX + 1e-6).all()

    vx_lim = np.where(vx >= 0.0, VX_MAX, -VX_MIN)
    ell = (vx / vx_lim) ** 2 + (vy / VY_MAX) ** 2
    assert ell.max() <= 1.0 + 1.0e-5

    twist = np.abs(vy) / VY_MAX + TWIST_WZ_WEIGHT * np.abs(wz) / WZ_MAX
    assert twist.max() <= TWIST_CAP + 1.0e-5

    cent = np.hypot(vx, vy) * np.abs(wz)
    assert cent.max() <= A_LAT_MAX + 1.0e-5


def test_vel_command_filter_coulomb_bound_schmitt_and_torch_numpy_parity():
    f_th = VelCommandFilterTorch(num_envs=1, device="cpu")
    f_np = VelCommandFilterNumpy()
    f_th.reset()
    f_np.reset()

    # Adversarial command schedule testing Schmitt hysteresis, rapid reversals, and causal 5-step preview!
    schedule: list[tuple[int, tuple[float, float, float]]] = [
        (8, (0.04, -0.03, 0.05)),   # inside enter deadzone -> stays stand-locked (m_walk=0)
        (15, (0.08, 0.0, 0.0)),     # between enter (0.06) and exit (0.10) -> Schmitt latch stays locked!
        (45, (1.80, 0.80, 2.50)),   # breakout + out-of-bounds corner -> smoothly ramps to Pi_F
        (40, (-1.20, -0.90, -2.50)),# violent 3-axis reversal -> tests slew/jerk & mu_min=0.25 cone!
        (8, (0.02, 0.01, -0.02)),   # inside deadzone for 8 steps (< 10) -> NOT locked yet!
        (60, (0.02, 0.01, -0.02)),  # crosses 10 steps -> stand-locked, decelerates smoothly over ~1.0s to m_walk=0!
    ]

    history_c_th = []
    step_idx = 0
    for steps, cmd_tuple in schedule:
        c_arr = np.array(cmd_tuple, dtype=np.float32)
        c_ten = torch.tensor([cmd_tuple], dtype=torch.float32)
        for k in range(steps):
            out_np = f_np.step(c_arr)
            out_th = f_th.step(c_ten)[0].numpy()
            np.testing.assert_allclose(out_th, out_np, atol=1.0e-5, err_msg=f"mismatch at step {step_idx}")

            v_t = out_np[0:3]
            dv_t = out_np[6:9]
            a_tan = float(np.hypot(dv_t[0], dv_t[1]))
            a_lat = float(np.hypot(v_t[0], v_t[1]) * abs(v_t[2]))
            a_tot = float(np.hypot(a_tan, a_lat))
            assert a_tan <= DV_XY_MAX + 1.0e-5
            assert a_lat <= A_LAT_MAX + 1.0e-5
            assert a_tot <= 1.921 + 1.0e-4 and a_tot < 0.25 * 9.81

            history_c_th.append((cmd_tuple, bool(f_np.stand_locked), out_np.copy()))
            step_idx += 1

    # Check Schmitt latch held during the 0.08 deadband test (steps 8..22):
    for s in range(0, 23):
        assert history_c_th[s][1] is True and history_c_th[s][2][11] == 0.0

    # Check causal 5-step preview v*_{t+5} matches realized v*_{t+5} whenever c_raw & stand_locked stay constant over t..t+5!
    for t in range(len(history_c_th) - 5):
        same_cmd = all(
            history_c_th[t + j][0] == history_c_th[t][0] and history_c_th[t + j][1] == history_c_th[t][1]
            for j in range(1, 6)
        )
        if same_cmd:
            v_preview = history_c_th[t][2][3:6]
            v_actual = history_c_th[t + 5][2][0:3]
            np.testing.assert_allclose(v_preview, v_actual, atol=1.0e-5)

    # Final step must have settled back to quiet stand (m_walk == 0, v* == 0).
    assert history_c_th[-1][1] is True and history_c_th[-1][2][11] == 0.0
    np.testing.assert_allclose(history_c_th[-1][2][0:3], np.zeros(3), atol=0.03)


# ----------------------------------------------------------------------------- 3. Synthesizer, Horizon Rollout & Torch==NumPy Parity


@pytest.fixture(scope="module")
def mini_omni_bundle(tmp_path_factory):
    """Build a compact indexed mini-library from stand + 2 LAFAN1 clips (or procedural fallback)."""
    tmp = tmp_path_factory.mktemp("omni_bundle")
    from scripts.data.prepare_omni_loco_v1 import build_omni_loco_dataset

    out_lib = tmp / "mini_loco.pt"
    out_dep = tmp / "mini_deploy.npz"
    summary = build_omni_loco_dataset(
        lafan_npz_dir=LAFAN_DIR if LAFAN_DIR.exists() else None,
        out_lib=out_lib,
        out_deploy=out_dep,
        limit_clips=2,
        procedural_fallback=True,
        mirror=True,
        workers=2,
    )
    return out_lib, out_dep, summary


def test_synthesizer_torch_numpy_parity_and_cpu_latency(mini_omni_bundle):
    out_lib, out_dep, summary = mini_omni_bundle
    assert summary["bins_ge_0p5s"] == NUM_FEASIBLE_BINS
    assert summary["max_mirror_bin_count_diff"] == 0

    with np.load(out_dep) as z:
        dep_dict = {k: z[k] for k in z.files}

    syn_np = VelocityMotionSynthesizerNumpy.from_npz(out_dep)
    syn_th = VelocityMotionSynthesizerTorch(dep_dict["ref_71"], dep_dict, num_envs=1, device="cpu", store_fp16=True)

    flt_np = VelCommandFilterNumpy()
    flt_th = VelCommandFilterTorch(1, device="cpu")
    flt_np.reset()
    flt_th.reset()
    syn_np.reset()
    syn_th.reset(deterministic=True)

    cmds = [
        (15, (0.0, 0.0, 0.0)),
        (30, (0.85, 0.0, 0.0)),
        (30, (0.60, 0.35, -0.70)),
        (30, (-0.50, -0.25, 0.80)),
        (30, (0.0, 0.0, 0.0)),
    ]
    latencies = []
    for n_steps, raw_c in cmds:
        c_np_in = np.array(raw_c, dtype=np.float32)
        c_th_in = torch.tensor([raw_c], dtype=torch.float32)
        for _ in range(n_steps):
            cc_np = flt_np.step(c_np_in)
            cc_th = flt_th.step(c_th_in)

            t0 = time.perf_counter()
            r71_np, gk_np, gl_np = syn_np.step(cc_np)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            r71_th, gk_th, gl_th = syn_th.step(cc_th, deterministic=True)
            assert gl_np.shape == (OMNI_GOAL_DIM,) and tuple(gl_th.shape) == (1, OMNI_GOAL_DIM)
            np.testing.assert_allclose(r71_th[0].numpy(), r71_np, atol=1.0e-5)
            np.testing.assert_allclose(gk_th[0].numpy(), gk_np, atol=1.0e-5)
            np.testing.assert_allclose(gl_th[0].numpy(), gl_np, atol=1.0e-5)

    median_ms = float(np.median(latencies[10:]))
    assert median_ms < 1.0, f"CPU NumPy synthesizer median latency {median_ms:.3f} ms too slow"


def test_synthesizer_rollout_horizon_and_fk_reference_frame(mini_omni_bundle):
    out_lib, _, _ = mini_omni_bundle
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B_batch = 16
    H = 32
    syn = VelocityMotionSynthesizerTorch.from_library_pt(out_lib, num_envs=B_batch, device=dev)
    flt = VelCommandFilterTorch(B_batch, device=dev)

    c_raw = torch.randn(B_batch, 3, device=dev)
    flt.reset(c_raw=c_raw, init_to_target=True)
    cc0 = flt.step(c_raw)
    syn.reset(c_cmd=cc0, deterministic=True)

    ro = syn.rollout_horizon(syn.get_state(), flt.get_state(), c_raw, cmd_filter=flt, H=H, K=10, deterministic=True)
    assert ro.goals.shape == (H + 1, B_batch, OMNI_GOAL_DIM)
    assert ro.g_kin.shape == (H + 1, B_batch, 680)
    assert ro.c_cmd.shape == (H + 1, B_batch, 12)
    assert ro.cmd_vel.shape == (H + 1, B_batch, 3)
    assert ro.walk_mask.shape == (H + 1, B_batch)
    assert ro.ref_71.shape == (H + 1, B_batch, 71)
    assert torch.isfinite(ro.goals).all() and torch.isfinite(ro.body_pos_w).all()

    rf0 = ro.ref_at(0)
    rfH = ro.ref_at(H)
    assert rf0.body_pos_w.shape == (B_batch, len(syn.tracked_body_names), 3)
    assert rfH.root_quat_w.shape == (B_batch, 4)


# ----------------------------------------------------------------------------- 4. Adaptive 313-Bin Curriculum Sampler


def test_adaptive_omni_command_sampler_symmetry_and_curriculum():
    sampler = AdaptiveOmniCommandSampler(device="cpu", stage=1)
    assert sampler.num_bins == NUM_FEASIBLE_BINS == 313
    assert NUM_VOXEL_BINS == 312 and STAND_BIN_INDEX == 312

    # Mirror involution check
    m_idx = sampler.mirror_bin_idx
    assert torch.equal(m_idx[m_idx], torch.arange(313))
    assert int(m_idx[STAND_BIN_INDEX]) == STAND_BIN_INDEX

    # Stage 1: pure 1-axis cardinal or stand -> at most 1 non-zero axis per row!
    c1, b1, h1 = sampler.sample(2048)
    nonzero_axes = (c1.abs() > 1.0e-6).sum(dim=-1)
    assert int(nonzero_axes.max()) <= 1
    assert int((b1 == STAND_BIN_INDEX).sum()) > 250  # ~20% stand

    # Stage advancement gates (milestones: 20k, 30k, 40k)
    assert sampler.STAGE_MILESTONES == (20_000, 30_000, 40_000)
    assert sampler.maybe_advance_stage(19_999, survival_rate=0.98, lin_rmse=0.06, yaw_rmse=0.09) == 1  # before m1
    assert sampler.maybe_advance_stage(20_000, survival_rate=0.80, lin_rmse=0.05, yaw_rmse=0.05) == 1  # blocked by survival
    assert sampler.maybe_advance_stage(20_000, survival_rate=0.98, lin_rmse=0.06, yaw_rmse=0.09) == 2
    c2, _, _ = sampler.sample(2048)
    assert int(((c2.abs() > 1.0e-6).sum(dim=-1) == 2).sum()) > 500  # 2-axis couplings unlocked, zero 3-axis!
    assert int(((c2.abs() > 1.0e-6).sum(dim=-1) == 3).sum()) == 0

    assert sampler.maybe_advance_stage(29_999, survival_rate=0.97, lin_rmse=0.07) == 2  # before m2
    assert sampler.maybe_advance_stage(30_000, survival_rate=0.97, lin_rmse=0.07) == 3
    assert sampler.maybe_advance_stage(39_999, survival_rate=0.97, lin_rmse=0.07) == 3  # before m3
    assert sampler.maybe_advance_stage(40_000, survival_rate=0.97, lin_rmse=0.07) == 4
    c4_prev, _, _ = sampler.sample(1024)
    c4_next, _, h4 = sampler.sample(1024, prev_cmd_raw=c4_prev)
    assert c4_next.shape == (1024, 3) and int(h4.min()) >= 75

    # Inject heavily ONE-SIDED failures on bin b=17 only, and verify exact L-R difficulty & p_hard symmetry + 0.03 cap!
    b_target = 17
    b_mirror = int(m_idx[b_target])
    assert b_target != b_mirror
    sampler.update_stats(
        bin_ids=torch.full((32,), b_target, dtype=torch.long),
        norm_returns=torch.zeros(32),
        vel_rmses=torch.full((32,), 2.0),
        fell=torch.ones(32, dtype=torch.bool),
    )
    torch.testing.assert_close(sampler.difficulty, sampler.difficulty[m_idx], atol=1.0e-7, rtol=0.0)
    p_hard = sampler.hard_distribution()
    torch.testing.assert_close(p_hard, p_hard[m_idx], atol=1.0e-7, rtol=0.0)
    assert float(p_hard.max()) <= 0.03 + 1.0e-5
    assert abs(float(p_hard.sum()) - 1.0) < 1.0e-5
    assert float(p_hard[b_target]) == pytest.approx(float(p_hard[b_mirror]), abs=1.0e-7)
    assert float(p_hard[b_target]) > float(p_hard.median())


def test_bones_seed_120hz_streaming_selector_and_converter(tmp_path):
    """Verify --bones-raw-dir filters SONIC obstacle names and converts 120 Hz BONES-SEED CSVs cleanly."""
    from scripts.data.prepare_omni_loco_v1 import build_omni_loco_dataset, select_bones_loco_csvs

    bones_dir = tmp_path / "bones_raw" / "g1"
    bones_dir.mkdir(parents=True)

    header_joints = ",".join(f"{jn}_dof" for jn in G1_JOINT_NAMES)
    header = f"Frame,root_translateX,root_translateY,root_translateZ,root_rotateX,root_rotateY,root_rotateZ,{header_joints}\n"

    # Build a valid 3.0 s (361 rows @ 120 Hz) upright walking BONES-SEED CSV (units: cm and degrees!).
    stand_ref, q0 = build_symmetric_stand_ref71()
    z_cm = float(stand_ref[2]) * 100.0
    q0_deg = np.degrees(q0)
    rows = [header]
    for f in range(361):
        t = f / 120.0
        x_cm = 45.0 * t  # 0.45 m/s forward walk
        j_str = ",".join(f"{v:.4f}" for v in q0_deg)
        rows.append(f"{f},{x_cm:.4f},0.0000,{z_cm:.4f},0.0,0.0,0.0,{j_str}\n")
    csv_text = "".join(rows)

    (bones_dir / "walk_forward_001__A001.csv").write_text(csv_text)
    (bones_dir / "walk_on_box_002__A002.csv").write_text(csv_text)  # must be excluded by 'box' filter!
    (bones_dir / "sitting_chair_003__A003.csv").write_text(csv_text)  # must be excluded!

    kept = select_bones_loco_csvs(bones_dir)
    assert [p.name for p in kept] == ["walk_forward_001__A001.csv"]

    out_lib = tmp_path / "bones_only.pt"
    out_dep = tmp_path / "bones_deploy.npz"
    rep = build_omni_loco_dataset(
        lafan_npz_dir=None,
        bones_raw_dir=bones_dir,
        bones_input_fps=120.0,
        out_lib=out_lib,
        out_deploy=out_dep,
        procedural_fallback=False,
        mirror=True,
        workers=1,
    )
    assert rep["bones_subclips"] == 1
    assert rep["clips"] == 3  # stand_symmetric + walk_forward + walk_forward_mirror
    assert out_lib.exists() and out_dep.exists()


def test_omni_velocity_motion_command_stub_env(mini_omni_bundle):
    """Drive OmniVelocityMotionCommand on a lightweight CPU stub env verifying goal(692), cmd_vel, walk_mask & ema_vel_err."""
    from types import SimpleNamespace
    from supermimic.envs.mdp.vel_commands import OmniVelocityMotionCommand, OmniVelocityMotionCommandCfg
    from supermimic.envs.tracking_env_cfg import TRACKED_BODIES

    out_lib, _, _ = mini_omni_bundle
    n_envs = 6
    nb_all = 30
    m = load_g1_model()
    all_body_names = [m.body(i).name for i in range(1, m.nbody)]
    stand_ref, q0 = build_symmetric_stand_ref71(model=m)

    robot_data = SimpleNamespace(
        default_joint_pos=torch.from_numpy(q0).unsqueeze(0).expand(n_envs, 29).clone(),
        joint_pos=torch.from_numpy(q0).unsqueeze(0).repeat(n_envs, 1),
        joint_vel=torch.zeros(n_envs, 29),
        soft_joint_pos_limits=torch.tensor(m.jnt_range[1:], dtype=torch.float32).unsqueeze(0).repeat(n_envs, 1, 1),
        body_link_pos_w=torch.zeros(n_envs, nb_all, 3),
        body_link_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).view(1, 1, 4).repeat(n_envs, nb_all, 1),
        body_link_lin_vel_w=torch.zeros(n_envs, nb_all, 3),
        body_link_ang_vel_w=torch.zeros(n_envs, nb_all, 3),
        gravity_vec_w=torch.tensor([[0.0, 0.0, -1.0]]).repeat(n_envs, 1),
    )

    class StubRobot:
        body_names = all_body_names
        joint_names = list(G1_JOINT_NAMES)
        data = robot_data

        def find_bodies(self, names, preserve_order=True):
            return [all_body_names.index(n) for n in names], list(names)

        def write_joint_state_to_sim(self, jp, jv, env_ids=None):
            self.data.joint_pos[env_ids] = jp
            self.data.joint_vel[env_ids] = jv

        def write_root_state_to_sim(self, rs, env_ids=None):
            self.data.body_link_pos_w[env_ids, 0] = rs[:, 0:3]
            self.data.body_link_quat_w[env_ids, 0] = rs[:, 3:7]
            self.data.body_link_lin_vel_w[env_ids, 0] = rs[:, 7:10]
            self.data.body_link_ang_vel_w[env_ids, 0] = rs[:, 10:13]

        def reset(self, env_ids=None):
            pass

    stub_env = SimpleNamespace(
        num_envs=n_envs,
        device=torch.device("cpu"),
        step_dt=0.02,
        cfg=SimpleNamespace(episode_length_s=10.0),
        scene={"robot": StubRobot()},
        reward_buf=torch.full((n_envs,), 0.08),
        reset_buf=torch.zeros(n_envs, dtype=torch.bool),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n_envs, dtype=torch.bool)),
    )
    # Give stub_env.scene env_origins attribute as well as dict lookup
    class StubScene(dict):
        env_origins = torch.zeros(n_envs, 3)

    stub_env.scene = StubScene(robot=StubRobot())

    cfg = OmniVelocityMotionCommandCfg(
        npz_files=[str(out_lib)],
        body_names=TRACKED_BODIES,
        device="cpu",
    ) if False else OmniVelocityMotionCommandCfg(
        npz_files=[str(out_lib)],
        body_names=TRACKED_BODIES,
    )
    cmd = OmniVelocityMotionCommand(cfg, stub_env)
    cmd._resample_command(torch.arange(n_envs))
    assert cmd.goal.shape == (n_envs, OMNI_GOAL_DIM)
    assert cmd.cmd_vel.shape == (n_envs, 3)
    assert cmd.walk_mask.shape == (n_envs,)
    assert cmd.ema_vel_err.shape == (n_envs, 3)
    assert torch.all(cmd.ema_vel_err == 0.0)

    # Step 20 times with robot root stationary -> walking envs must accumulate non-zero ema_vel_err!
    cmd.forced_cmd_raw = torch.tensor([[0.8, 0.0, 0.0]] * n_envs)
    cmd._resample_command(torch.arange(n_envs))
    for _ in range(20):
        cmd._update_command()
        cmd._update_metrics()
    assert float(cmd.ema_vel_err[:, 0].abs().mean()) > 0.05
    assert torch.isfinite(cmd.goal).all()

    sd = cmd.sampler_state()
    cmd.reset_sampler_state()
    assert "omni sampler" in cmd.load_sampler_state(sd)

