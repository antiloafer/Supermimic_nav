"""Fast CPU tests for ``scripts/deploy/sim2sim.py --cmd footstep`` and ``scripts/render_imagination.py`` footstep_walk."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

# M16: must select headless EGL backend BEFORE importing load_g1_model / mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import pytest
import torch

from supermimic.config import TrainConfig
from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.deploy import export as deploy_export
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.planner.types import (
    G1_ELLIPSOID_LIMIT,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_NOMINAL_STANCE_WIDTH,
    world_to_local_pose_np,
)
from supermimic.policy.nets import FootstepWalkPolicy
from supermimic.world_model.heads import AnalyticHeads
from supermimic.world_model.world_model import WorldModel

REPO = Path(__file__).resolve().parents[1]
SIM2SIM_PATH = REPO / "scripts" / "deploy" / "sim2sim.py"
RENDER_IMAG_PATH = REPO / "scripts" / "render_imagination.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_footstep_ckpt(path: Path) -> Path:
    torch.manual_seed(7)
    tcfg = TrainConfig(footstep_walk=True, device="cpu")
    tcfg.policy.decoder_hidden = (64, 32)
    tcfg.policy.adapt_hidden = (32, 16)
    tcfg.world_model.hidden = (64, 64)
    tcfg.world_model.term_hidden = (16,)
    policy = FootstepWalkPolicy(tcfg.policy).eval()

    c = deploy_export.constants_from_mjlab(list(G1_JOINT_NAMES))
    q0 = torch.as_tensor(c["default_joint_pos"], dtype=torch.float32)
    mj_m = load_g1_model()
    rng = torch.as_tensor(mj_m.jnt_range[1:], dtype=torch.float32)
    mid, half = rng.mean(-1), 0.5 * (rng[:, 1] - rng[:, 0])
    soft = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
    fk = G1Kinematics(mj_m, device="cpu")
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, q0)
    wm = WorldModel(tcfg.world_model, heads, "cpu").eval()

    torch.save(
        {
            "iteration": 123,
            "num_updates": 45,
            "policy": policy.state_dict(),
            "wm": wm.state_dict(),
            "config": dataclasses.asdict(tcfg),
        },
        path,
    )
    return path


def test_sim2sim_zero_torch_import_isolation() -> None:
    """``scripts/deploy/sim2sim.py`` must stay runnable without ``torch`` or ``mjlab``."""
    code = (
        "import sys; sys.modules['torch'] = None; sys.modules['mjlab'] = None; "
        f"sys.path.insert(0, {str(REPO / 'scripts' / 'deploy')!r}); "
        "import sim2sim; "
        "profs, rec = sim2sim.build_footstep_profiles(); "
        "assert 'sequence' in profs and 'planner_obstacle' in profs and rec == ['sequence']"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_sim2sim_footstep_parsers_and_anti_crossover(tmp_path: Path) -> None:
    sim2sim = _load_module("sim2sim_test_mod", SIM2SIM_PATH)

    txt_file = tmp_path / "steps.txt"
    txt_file.write_text(
        "# comment line\n"
        "L 0.25 0.24 0.0 0.10 0.42 0.05\n"
        "R 0.25 -0.24 0.0 -0.10 0.42 0.20 stop\n"
    )
    parsed_txt = sim2sim.parse_footstep_file(txt_file)
    assert parsed_txt["kind"] == "rel_queue" and len(parsed_txt["steps"]) == 2
    assert parsed_txt["steps"][1]["is_stop"] is True

    json_file = tmp_path / "planner.json"
    json_file.write_text(
        json.dumps(
            {
                "kind": "planner",
                "obj_pos_xy": [1.8, 0.1],
                "obj_yaw": 0.2,
                "obstacles": [{"pos_xy": [0.9, -0.4], "vel_xy": [0.0, 0.3], "radius": 0.2}],
            }
        )
    )
    parsed_json = sim2sim.parse_footstep_file(json_file)
    assert parsed_json["kind"] == "planner" and len(parsed_json["obstacles"]) == 1

    # Check anti-crossover, asymmetric yaw, and ellipsoid bounds across every default profile & DR scale
    profs, _ = sim2sim.build_footstep_profiles(duration_s=6.0)
    p_l0 = np.array([0.04, 0.12, 0.0])
    p_r0 = np.array([0.04, -0.12, 0.0])
    for pname, pspec in profs.items():
        if pspec["kind"] != "rel_queue":
            continue
        # Raw default step specs (scale=1.0) must not exceed asymmetric inward dpsi limit
        for sp in pspec["steps"]:
            sgn_raw = 1.0 if int(sp["foot"]) == 0 else -1.0
            sdpsi_raw = sgn_raw * float(sp.get("dpsi", 0.0))
            assert -G1_MAX_DPSI_INWARD - 1e-9 <= sdpsi_raw <= G1_MAX_DPSI_OUTWARD + 1e-9, (pname, sp)
        for scale in (0.80, 1.0, 1.15):
            targets, _ = sim2sim._materialize_rel_queue(pspec["steps"], p_l0, 0.0, p_r0, 0.0, cmd_scale=scale)
            cl, cyl = p_l0.copy(), 0.0
            cr, cyr = p_r0.copy(), 0.0
            for tg in targets:
                p_st, y_st = (cr, cyr) if tg.foot == 0 else (cl, cyl)
                sgn = 1.0 if tg.foot == 0 else -1.0
                loc_p, loc_yaw = world_to_local_pose_np(tg.pos, tg.yaw, p_st, y_st)
                assert -G1_MAX_DX_BWD - 1e-6 <= loc_p[0] <= G1_MAX_DX_FWD + 1e-6, (pname, scale, loc_p)
                assert -G1_MAX_DPSI_INWARD - 1e-6 <= sgn * loc_yaw <= G1_MAX_DPSI_OUTWARD + 1e-6, (pname, scale, loc_yaw)
                dx_lim = G1_MAX_DX_FWD if loc_p[0] >= 0.0 else G1_MAX_DX_BWD
                ell = (loc_p[0] / dx_lim) ** 2 + ((abs(loc_p[1]) - G1_NOMINAL_STANCE_WIDTH) / 0.16) ** 2 + (loc_yaw / 0.52) ** 2
                assert ell <= G1_ELLIPSOID_LIMIT + 1e-6, (pname, scale, ell)
                if tg.foot == 0:
                    cl, cyl = tg.pos.copy(), tg.yaw
                else:
                    cr, cyr = tg.pos.copy(), tg.yaw
                lr, _ = world_to_local_pose_np(cl, cyl, cr, cyr)
                rl, _ = world_to_local_pose_np(cr, cyr, cl, cyl)
                assert lr[1] > G1_MIN_ANTI_CROSSOVER_Y, (pname, scale, lr)
                assert -rl[1] > G1_MIN_ANTI_CROSSOVER_Y, (pname, scale, rl)

    # Extreme custom inward/reverse-crossing steps must be clamped asymmetrically in sim2sim
    ext_specs = [
        {"foot": 0, "dx": 0.38, "dy": 0.15, "dz": 0.0, "dpsi": -0.45, "step_duration": 0.42, "ds_duration": 0.05},
        {"foot": 1, "dx": 0.38, "dy": -0.15, "dz": 0.0, "dpsi": -0.45, "step_duration": 0.42, "ds_duration": 0.05},
    ]
    ext_targets, _ = sim2sim._materialize_rel_queue(ext_specs, p_l0, 0.0, p_r0, 0.0, cmd_scale=1.15)
    _loc0, yaw0 = world_to_local_pose_np(ext_targets[0].pos, ext_targets[0].yaw, p_r0, 0.0)
    assert yaw0 >= -G1_MAX_DPSI_INWARD - 1e-6
    rev0, _ = world_to_local_pose_np(p_r0, 0.0, ext_targets[0].pos, ext_targets[0].yaw)
    assert -rev0[1] >= G1_MIN_ANTI_CROSSOVER_Y - 1e-6
    _loc1, yaw1 = world_to_local_pose_np(ext_targets[1].pos, ext_targets[1].yaw, ext_targets[0].pos, ext_targets[0].yaw)
    assert -yaw1 <= G1_MAX_DPSI_OUTWARD + 1e-6
    rev1, _ = world_to_local_pose_np(ext_targets[0].pos, ext_targets[0].yaw, ext_targets[1].pos, ext_targets[1].yaw)
    assert rev1[1] >= G1_MIN_ANTI_CROSSOVER_Y - 1e-6


def test_sim2sim_footstep_gate_e2e_and_record_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sim2sim = _load_module("sim2sim_test_e2e", SIM2SIM_PATH)
    if not sim2sim.UNITREE_XML.exists():
        pytest.skip(f"Unitree G1 XML not present at {sim2sim.UNITREE_XML}")

    ckpt_path = _make_tiny_footstep_ckpt(tmp_path / "tiny_fs.pt")
    out_root = tmp_path / "artifacts"
    deploy_export.config(ckpts=(str(ckpt_path),), device="cpu", out_root=out_root, deploy_table=None)
    deploy_export.onnx(ckpts=(str(ckpt_path),), out_root=out_root, deploy_table=None, allow_reference_fallback=True)
    tag = deploy_export.ckpt_tag(str(ckpt_path))

    # Non-footstep bundle rejection
    bad_dir = out_root / "not_fs"
    bad_dir.mkdir(parents=True, exist_ok=True)
    bad_cfg = json.loads((out_root / tag / "deploy_config.json").read_text())
    bad_cfg["footstep_walk"] = False
    bad_cfg["free_walk"] = True
    bad_cfg["goal_dim"] = 3
    (bad_dir / "deploy_config.json").write_text(json.dumps(bad_cfg))

    monkeypatch.setattr(sim2sim, "ART", out_root)
    sim2sim.load_cfg.cache_clear()
    sim2sim.load_policy.cache_clear()

    with pytest.raises(ValueError, match="footstep_walk"):
        sim2sim.footstep_gate("not_fs", profiles_filter=["standby"], duration_s=0.3, trials=1, workers=1)

    # 1. Estimator + 1 kHz dorsal IMU mode (bit-exact parity vs recording)
    res_norec = sim2sim.footstep_gate(
        tag,
        profiles_filter=["fwd", "planner_obstacle"],
        duration_s=0.6,
        trials=1,
        workers=1,
        feedback="estimator",
        dorsal_imu=True,
    )
    assert res_norec["footstep_walk"] is True
    assert len(res_norec["rows"]) == 2
    fwd_norec = res_norec["trial_rows"][0]
    assert fwd_norec["dorsal_imu_active_frac"] > 0.5

    rec_dir = tmp_path / "videos"
    res_rec = sim2sim.footstep_gate(
        tag,
        profiles_filter=["fwd"],
        duration_s=0.6,
        trials=1,
        workers=1,
        feedback="estimator",
        dorsal_imu=True,
        record_dir=rec_dir,
        record_tag="smoke",
        record_fps=10,
        record_width=160,
        record_height=90,
    )
    fwd_rec = res_rec["trial_rows"][0]
    assert Path(fwd_rec["video"]).stat().st_size > 1000
    sidecar = json.loads(Path(fwd_rec["sidecar"]).read_text())
    assert sidecar["footstep_walk"] is True and sidecar["num_frames"] >= 1
    assert "cyan_box" in sidecar["legend"]
    # Bit-exact physics parity (recording uses isolated d_vis)
    assert fwd_rec["steps"] == fwd_norec["steps"]
    assert fwd_rec["fall_step"] == fwd_norec["fall_step"]
    np.testing.assert_allclose(fwd_rec["final_xy"], fwd_norec["final_xy"], atol=1e-12)
    assert fwd_rec["max_tilt_deg"] == pytest.approx(fwd_norec["max_tilt_deg"], abs=1e-12)

    # 2. Oracle mode + custom .txt file (verify M14: never emits OOD swing mode with phi=1.0 during DS dwell)
    txt_file = tmp_path / "custom.txt"
    txt_file.write_text(
        "L 0.22 0.24 0.0 0.0 0.30 0.05\n"
        "R 0.22 -0.24 0.0 0.0 0.30 0.20\n"
        "L 0.0 0.24 0.0 0.0 0.30 0.25 stop\n"
    )
    orc_rec_dir = tmp_path / "orc_videos"
    res_orc = sim2sim.footstep_gate(
        tag,
        footstep_file=txt_file,
        duration_s=1.4,
        trials=1,
        workers=1,
        feedback="oracle",
        push_time_s=0.2,
        push_speed=0.2,
        record_dir=orc_rec_dir,
        record_tag="orc",
        record_fps=50,
        record_width=160,
        record_height=90,
    )
    assert res_orc["profiles"] == ["custom"] and res_orc["feedback"] == "oracle"
    orc_sidecar = json.loads(Path(res_orc["trial_rows"][0]["sidecar"]).read_text())
    for m_i, phi_i in zip(orc_sidecar["mode"], orc_sidecar["phi"]):
        if int(m_i) in (0, 1):
            assert float(phi_i) < 1.0 - 1e-6, f"Oracle emitted OOD swing phi={phi_i} in mode={m_i}"
    # Mid-sequence T_DS=0.20 >= 0.15 must emit canonical MODE_DS_STOP dwell ticks between swing modes
    modes_orc = [int(x) for x in orc_sidecar["mode"]]
    first_sw = next((i for i, m_i in enumerate(modes_orc) if m_i in (0, 1)), None)
    assert first_sw is not None
    if 1 in modes_orc[first_sw:]:
        first_r = modes_orc.index(1, first_sw)
        # Short T_DS=0.05 on step 0 should NOT insert MODE_DS_STOP between L(0) and R(1)
        assert 2 not in modes_orc[first_sw:first_r]


def test_render_imagination_footstep_pure_e2e(tmp_path: Path) -> None:
    ri = _load_module("render_imagination_test_mod", RENDER_IMAG_PATH)
    ckpt_path = _make_tiny_footstep_ckpt(tmp_path / "tiny_fs_wm.pt")

    _wm, _policy, _cfg, meta = ri.load_world_model_and_policy(ckpt_path, "cpu")
    assert meta["footstep_walk"] is True
    assert meta["free_walk"] is False and meta["omni_walk"] is False
    assert meta["obs_history"] == 15
    assert meta["imag_horizon"] == 36
    assert meta["elbow_soft_upper"] is not None

    out_dir = tmp_path / "wm_out"
    summaries = ri.main(
        ckpt=ckpt_path,
        out=out_dir,
        tag="unit_fs",
        mode="pure",
        seconds=1.2,
        profiles=["standby", "fwd", "random"],
        push_time_s=0.4,
        push_speed=0.3,
        width=160,
        height=90,
        fps=10,
        device="cpu",
        seed=3,
    )
    assert len(summaries) == 3
    for s in summaries:
        assert s["footstep_walk"] is True
        assert s["free_walk"] is False
        assert s["omni_walk"] is False
        assert "cyan_box" in s["legend"]
        assert len(s["fs_mode"]) == s["num_frames"]
        assert len(s["target_u1_w"]) == s["num_frames"]
        mp4 = out_dir / f"unit_fs__{s['name']}.mp4"
        assert mp4.stat().st_size > 1000
    fwd_s = next(s for s in summaries if s["name"] == "fwd")
    assert fwd_s["wm_td_count"] >= 1
    assert fwd_s["wm_td_xy_err_mean_m"] is not None


def test_render_imagination_asymmetric_dpsi_and_ds_dwell_m13_m14() -> None:
    """M13/M14: default profiles & timeline enforce asymmetric dpsi, reverse F_land, and zero OOD (swing, phi=1.0)."""
    ri = _load_module("render_imagination_test_m13_m14", RENDER_IMAG_PATH)
    p_l0 = np.array([0.04, 0.12, 0.0])
    p_r0 = np.array([0.04, -0.12, 0.0])
    profs = ri.default_footstep_profiles(6.0)
    for pname, spec in profs.items():
        if spec["kind"] != "rel_queue":
            continue
        for sp in spec["steps"]:
            sgn_raw = 1.0 if int(sp["foot"]) == 0 else -1.0
            assert -G1_MAX_DPSI_INWARD - 1e-9 <= sgn_raw * float(sp.get("dpsi", 0.0)) <= G1_MAX_DPSI_OUTWARD + 1e-9, (pname, sp)
        for sc in (0.80, 1.0, 1.25):
            tl, trail = ri._build_scripted_fs_timeline(spec, p_l0, 0.0, p_r0, 0.0, max_steps=180, step_scale=sc)
            cl, cyl = p_l0.copy(), 0.0
            cr, cyr = p_r0.copy(), 0.0
            for ft, pw, psiw in trail:
                p_st, y_st = (cr, cyr) if ft == 0 else (cl, cyl)
                sgn = 1.0 if ft == 0 else -1.0
                _loc_p, loc_yaw = world_to_local_pose_np(pw, psiw, p_st, y_st)
                assert -G1_MAX_DPSI_INWARD - 1e-6 <= sgn * loc_yaw <= G1_MAX_DPSI_OUTWARD + 1e-6, (pname, sc, loc_yaw)
                rev_p, _ = world_to_local_pose_np(p_st, y_st, pw, psiw)
                assert (-sgn * rev_p[1]) >= G1_MIN_ANTI_CROSSOVER_Y - 1e-6, (pname, sc, rev_p)
                if ft == 0:
                    cl, cyl = pw.copy(), psiw
                else:
                    cr, cyr = pw.copy(), psiw
            sw_mask = (tl["mode"] == 0) | (tl["mode"] == 1)
            assert np.all(tl["phi"][sw_mask] < 1.0 - 1e-6), (pname, sc, float(np.max(tl["phi"][sw_mask])))
            assert np.all(tl["t_rem"][sw_mask] > 0.0), (pname, sc, float(np.min(tl["t_rem"][sw_mask])))

    # Explicit DS dwell check: short t_ds=0.05 skipped, long t_ds=0.25 emits canonical mode=2, phi=1.0, t_rem=0.0
    spec_ds = {
        "kind": "rel_queue",
        "init_dwell_s": 0.0,
        "steps": [
            {"foot": 0, "dx": 0.38, "dy": 0.15, "dz": 0.0, "dpsi": 0.45, "step_duration": 0.30, "ds_duration": 0.05, "is_stop": False},
            {"foot": 1, "dx": 0.20, "dy": -0.24, "dz": 0.0, "dpsi": 0.40, "step_duration": 0.30, "ds_duration": 0.24, "is_stop": False},
            {"foot": 0, "dx": 0.0, "dy": 0.24, "dz": 0.0, "dpsi": 0.0, "step_duration": 0.30, "ds_duration": 0.25, "is_stop": True},
        ],
    }
    tl_ds, trail_ds = ri._build_scripted_fs_timeline(spec_ds, p_l0, 0.0, p_r0, 0.0, max_steps=90, step_scale=1.0)
    # Reverse F_land anti-crossover enforced on step 0 (dx=0.38, dy=0.15, dpsi=0.45)
    rev0, _ = world_to_local_pose_np(p_r0, 0.0, trail_ds[0][1], trail_ds[0][2])
    assert -rev0[1] >= G1_MIN_ANTI_CROSSOVER_Y - 1e-6
    # Asymmetric inward yaw clamped on step 1 (right foot +0.40 -> <= +0.22)
    _, yaw1 = world_to_local_pose_np(trail_ds[1][1], trail_ds[1][2], trail_ds[0][1], trail_ds[0][2])
    assert yaw1 <= G1_MAX_DPSI_INWARD + 1e-6
    modes = tl_ds["mode"].tolist()
    first_r = modes.index(1)
    assert all(m == 0 for m in modes[:first_r])  # micro-dwell 0.05 skipped
    after_r = modes[first_r:]
    first_ds = after_r.index(2)
    second_l = after_r.index(0, first_ds)
    assert second_l - first_ds >= 10  # ~12 ticks of canonical MODE_DS_STOP for 0.24 s dwell
    for idx in range(first_r + first_ds, first_r + second_l):
        assert tl_ds["mode"][idx] == 2 and tl_ds["phi"][idx] == pytest.approx(1.0) and tl_ds["t_rem"][idx] == pytest.approx(0.0)
    sw_m = (tl_ds["mode"] == 0) | (tl_ds["mode"] == 1)
    assert np.all(tl_ds["phi"][sw_m] < 1.0 - 1e-6) and np.all(tl_ds["t_rem"][sw_m] > 0.0)

