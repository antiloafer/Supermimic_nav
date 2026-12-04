"""Unit and integration tests for multi-trial Sim2Sim velocity evaluation & choreographed sequence recording."""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "scripts/deploy") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts/deploy"))

import sim2sim as s2s

CKPT_93K = "omni_walk_v1_93k"
HAS_93K = (s2s.ART / CKPT_93K / "policy.onnx").exists() and s2s.UNITREE_XML.exists()


# ----------------------------------------------------------------------------- 1. Profiles & Sequence Segments


def test_vel_profiles_and_sequence_segments(tmp_path: Path):
    profiles, rec_profile = s2s.build_vel_profiles(duration_s=5.0, seq_duration_s=None)
    assert list(profiles.keys()) == [
        "standby",
        "fwd",
        "bwd",
        "side_L",
        "side_R",
        "turn_L",
        "turn_R",
        "compound",
        "sequence",
    ]
    assert rec_profile == "sequence"

    # Individual profiles use duration_s (5.0 s), while sequence stays at its full 26.5 s choreographed duration!
    for name in ("standby", "fwd", "bwd", "side_L", "side_R", "turn_L", "turn_R", "compound"):
        assert profiles[name]["duration_s"] == pytest.approx(5.0)
        assert profiles[name]["segments"] is None

    seq = profiles["sequence"]
    assert seq["duration_s"] == pytest.approx(26.5)
    segs = seq["segments"]
    assert [s["name"] for s in segs] == [
        "stand_start",
        "fwd",
        "bwd",
        "side_L",
        "side_R",
        "turn_L",
        "turn_R",
        "stand_end",
    ]
    assert segs[0]["t_start"] == 0.0 and segs[-1]["t_end"] == pytest.approx(26.5)
    # Contiguous non-overlapping windows with 0.5 s steady-state settle skip
    for prev, nxt in itertools.pairwise(segs):
        assert prev["t_end"] == pytest.approx(nxt["t_start"])
    for s in segs:
        assert s["settle_s"] == pytest.approx(0.5)
        assert s["steady_window"] == [pytest.approx(s["t_start"] + 0.5), pytest.approx(s["t_end"])]

    # Check choreographed velocities: stand -> fwd -> bwd -> side_L/R -> turn_L/R -> stand
    cmds = {s["name"]: s["cmd_vel"] for s in segs}
    assert cmds["stand_start"] == [0.0, 0.0, 0.0]
    assert cmds["fwd"] == [0.80, 0.0, 0.0]
    assert cmds["bwd"] == [-0.50, 0.0, 0.0]
    assert cmds["side_L"] == [0.0, 0.40, 0.0]
    assert cmds["side_R"] == [0.0, -0.40, 0.0]
    assert cmds["turn_L"] == [0.0, 0.0, 1.00]
    assert cmds["turn_R"] == [0.0, 0.0, -1.00]
    assert cmds["stand_end"] == [0.0, 0.0, 0.0]

    # Symmetric individual L/R coverage
    assert profiles["side_L"]["schedule"][0][2] == pytest.approx(-profiles["side_R"]["schedule"][0][2])
    assert profiles["turn_L"]["schedule"][0][3] == pytest.approx(-profiles["turn_R"]["schedule"][0][3])

    # Custom --vel-seq-duration scales segments proportionally and shrinks settle cleanly
    p_scaled, _ = s2s.build_vel_profiles(duration_s=8.0, seq_duration_s=1.6)
    segs_s = p_scaled["sequence"]["segments"]
    assert p_scaled["sequence"]["duration_s"] == pytest.approx(1.6)
    assert len(segs_s) == 8 and segs_s[-1]["t_end"] == pytest.approx(1.6)
    for s in segs_s:
        assert 0.0 < s["settle_s"] < (s["t_end"] - s["t_start"])

    # Custom --cmd-vel-file produces single 'custom' profile eligible for recording
    sched_file = tmp_path / "sched.txt"
    sched_file.write_text("0.0 0.5 0.0 0.0\n2.0 0.0 0.3 -0.5\n")
    p_cust, rec_cust = s2s.build_vel_profiles(duration_s=4.0, cmd_vel_file=sched_file)
    assert list(p_cust.keys()) == ["custom"]
    assert rec_cust == "custom"
    assert p_cust["custom"]["duration_s"] == pytest.approx(4.0)


# ----------------------------------------------------------------------------- 2. Multi-Trial DR Determinism & Roughness Seed


def test_vel_dr_determinism_nominal_and_axes():
    # Trial 0 is ALWAYS exact nominal baseline regardless of seed or profile
    for base_seed in (0, 7, 999):
        for prof in ("standby", "fwd", "sequence"):
            dr0 = s2s.sample_vel_dr(base_seed, prof, 0, 29, roughness="flat", friction_patches="none")
            assert dr0["nominal"] is True
            assert dr0["latency_ms"] == 5
            assert dr0["kp_scale"] == 1.0
            assert dr0["extra_mass"] == 0.0
            assert dr0["friction"] == 0.8
            assert dr0["init_yaw_rad"] == 0.0
            assert dr0["init_roll_rad"] == 0.0
            assert dr0["init_pitch_rad"] == 0.0
            assert np.allclose(dr0["init_q_noise"], 0.0)
            assert dr0["cmd_scale"] == 1.0
            assert dr0["roughness_seed"] == 0

    # Trials 1..31 on flat + none: deterministic per-(profile, trial) and covers all DR axes within bounds
    draws_a = [s2s.sample_vel_dr(0, "fwd", t, 29, "flat", "none") for t in range(1, 32)]
    draws_b = [s2s.sample_vel_dr(0, "fwd", t, 29, "flat", "none") for t in range(1, 32)]
    draws_seed1 = [s2s.sample_vel_dr(1, "fwd", t, 29, "flat", "none") for t in range(1, 32)]
    draws_other_prof = [s2s.sample_vel_dr(0, "bwd", t, 29, "flat", "none") for t in range(1, 32)]

    for da, db in zip(draws_a, draws_b):
        assert da["trial_seed"] == db["trial_seed"]
        assert da["latency_ms"] == db["latency_ms"]
        assert da["kp_scale"] == db["kp_scale"]
        assert da["extra_mass"] == db["extra_mass"]
        assert da["friction"] == db["friction"]
        assert da["cmd_scale"] == db["cmd_scale"]
        assert np.array_equal(da["init_q_noise"], db["init_q_noise"])

    assert any(a["kp_scale"] != b["kp_scale"] for a, b in zip(draws_a, draws_seed1))
    assert any(a["kp_scale"] != b["kp_scale"] for a, b in zip(draws_a, draws_other_prof))

    lats = {d["latency_ms"] for d in draws_a}
    assert lats.issubset({0, 5, 10, 15, 20}) and len(lats) >= 3
    for d in draws_a:
        assert d["nominal"] is False
        assert 0.85 <= d["kp_scale"] <= 1.15
        assert 0.0 <= d["extra_mass"] <= 1.8
        assert 0.45 <= d["friction"] <= 1.20
        assert -0.20 <= d["init_yaw_rad"] <= 0.20
        assert -0.03 <= d["init_roll_rad"] <= 0.03
        assert -0.03 <= d["init_pitch_rad"] <= 0.03
        assert float(np.abs(d["init_q_noise"]).max()) <= 0.03 + 1e-12
        assert 0.80 <= d["cmd_scale"] <= 1.15
        assert d["roughness_seed"] == 0

    # Non-zero variance across trials
    assert np.std([d["kp_scale"] for d in draws_a]) > 0.02
    assert np.std([d["extra_mass"] for d in draws_a]) > 0.2
    assert np.std([d["friction"] for d in draws_a]) > 0.05
    assert np.std([d["cmd_scale"] for d in draws_a]) > 0.02

    # Standby never scales velocity command (always 1.0)
    for t in range(1, 16):
        dsb = s2s.sample_vel_dr(0, "standby", t, 29, "flat", "none")
        assert dsb["cmd_scale"] == 1.0

    # Rough + friction patches: friction respects StepFrictionPatcher (None), roughness_seed varies
    draws_rough = [s2s.sample_vel_dr(0, "sequence", t, 29, "uniform_8mm", "split_025_120") for t in range(1, 16)]
    assert all(d["friction"] is None for d in draws_rough)
    rseeds = [d["roughness_seed"] for d in draws_rough]
    assert all(rs > 0 for rs in rseeds) and len(set(rseeds)) == len(rseeds)
    assert np.std([d["kp_scale"] for d in draws_rough]) > 0.02
    assert np.std([d["extra_mass"] for d in draws_rough]) > 0.2


@pytest.mark.skipif(not s2s.UNITREE_XML.exists(), reason="needs Unitree G1 XML")
def test_roughness_seed_produces_distinct_heightfields(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(s2s.ROUGHNESS_ENV, "uniform_8mm")
    monkeypatch.setenv(s2s.FRICTION_PATCHES_ENV, "none")
    m0 = s2s.unitree_model(0.0, 0.8, lock=False, roughness_seed=0)
    m0_again = s2s.unitree_model(0.0, 0.8, lock=False, roughness_seed=0)
    m1 = s2s.unitree_model(0.0, 0.8, lock=False, roughness_seed=12345)
    assert m0.nhfield == 1 and m1.nhfield == 1
    assert np.array_equal(m0.hfield_data, m0_again.hfield_data)
    assert not np.array_equal(m0.hfield_data, m1.hfield_data)


# ----------------------------------------------------------------------------- 3. Statistical Aggregation


def test_vel_stats_aggregation_handles_falls_and_segments():
    segs = s2s.build_vel_sequence_segments()
    prof_meta = {"duration_s": 26.5, "segments": segs}

    def _mk_trial(trial: int, fall: bool, aborts: int, lin: float, yaw: float, tilt: float, z: float, vf: float, fall_seg: int = -1):
        seg_dict = {}
        for idx, s in enumerate(segs):
            reached = (not fall) or (idx <= fall_seg)
            survived = (not fall) or (idx < fall_seg)
            seg_dict[s["name"]] = {
                "t_start": s["t_start"],
                "t_end": s["t_end"],
                "settle_s": s["settle_s"],
                "steady_window": s["steady_window"],
                "cmd_vel": s["cmd_vel"],
                "steps": 50 if reached else 0,
                "steady_steps": 25 if survived else 0,
                "reached": reached,
                "survived": survived,
                "fell": fall and idx == fall_seg,
                "lin_vel_rmse": lin if survived else float("nan"),
                "yaw_vel_rmse": yaw if survived else float("nan"),
                "max_tilt_deg": tilt if reached else float("nan"),
                "min_pelvis_z": z if reached else float("nan"),
                "mean_actual_vx": 0.5 if survived else float("nan"),
                "mean_actual_vy": 0.0 if survived else float("nan"),
                "mean_actual_wz": 0.0 if survived else float("nan"),
                "mean_cmd_vx": 0.5 if survived else float("nan"),
                "mean_cmd_vy": 0.0 if survived else float("nan"),
                "mean_cmd_wz": 0.0 if survived else float("nan"),
            }
        return {
            "profile": "sequence",
            "trial": trial,
            "duration_s": 26.5,
            "steps": 1325 if not fall else 150,
            "fall": fall,
            "fall_step": -1 if not fall else 149,
            "n_aborts": aborts,
            "first_abort": None if aborts == 0 else [10, "test"],
            "lin_vel_rmse": lin,
            "yaw_vel_rmse": yaw,
            "max_tilt_deg": tilt,
            "min_pelvis_z": z,
            "mean_actual_vx": 0.5,
            "mean_actual_vy": 0.0,
            "mean_actual_wz": 0.0,
            "mean_cmd_vx": 0.5,
            "mean_cmd_vy": 0.0,
            "mean_cmd_wz": 0.0,
            "max_vfrac": vf,
            "final_xy": [1.0, 0.0],
            "segments": seg_dict,
        }

    trs = [
        _mk_trial(0, False, 0, 0.10, 0.20, 5.0, 0.72, 0.30),
        _mk_trial(1, False, 1, 0.20, 0.30, 8.0, 0.70, 0.40),
        _mk_trial(2, False, 0, 0.30, 0.40, 11.0, 0.68, 0.50),
        # Trial 3 falls early during segment 1 ('fwd') with NaN overall RMSE -> must not inject fake 0.0!
        _mk_trial(3, True, 2, float("nan"), float("nan"), 62.0, 0.45, 0.75, fall_seg=1),
    ]
    row = s2s._aggregate_vel_profile("sequence", prof_meta, trs)
    assert row["n_trials"] == 4
    assert row["n_survived"] == 3
    assert row["survival_rate"] == pytest.approx(0.75)
    assert row["abort_free_rate"] == pytest.approx(0.50)
    assert row["fall"] is True
    assert row["lin_vel_rmse_mean"] == pytest.approx(0.20)
    assert row["lin_vel_rmse_p50"] == pytest.approx(0.20)
    assert row["lin_vel_rmse_max"] == pytest.approx(0.30)
    assert row["yaw_vel_rmse_mean"] == pytest.approx(0.30)
    assert row["max_tilt_deg_max"] == pytest.approx(62.0)
    assert row["min_pelvis_z_min"] == pytest.approx(0.45)
    assert row["max_vfrac_max"] == pytest.approx(0.75)

    # Segment survival rates: seg 0 ('stand_start') survived by all 4 (1.0), seg 1..7 survived by 3/4 (0.75)
    assert row["segments"]["stand_start"]["survival_rate"] == pytest.approx(1.0)
    assert row["segments"]["fwd"]["n_reached"] == 4
    assert row["segments"]["fwd"]["n_survived"] == 3
    assert row["segments"]["fwd"]["survival_rate"] == pytest.approx(0.75)
    assert row["segments"]["fwd"]["lin_vel_rmse_mean"] == pytest.approx(0.20)
    assert row["segments"]["stand_end"]["n_reached"] == 3
    assert row["segments"]["stand_end"]["survival_rate"] == pytest.approx(0.75)

    summary = s2s._aggregate_vel_summary([row], trs, trials_per_profile=4)
    assert summary["total_trials"] == 4
    assert summary["total_survived"] == 3
    assert summary["overall_survival_rate"] == pytest.approx(0.75)
    assert summary["overall_abort_free_rate"] == pytest.approx(0.50)
    assert summary["overall_lin_vel_rmse_mean"] == pytest.approx(0.20)
    assert summary["overall_yaw_vel_rmse_mean"] == pytest.approx(0.30)
    assert summary["overall_max_tilt_deg_max"] == pytest.approx(62.0)
    assert summary["sequence_survival_rate"] == pytest.approx(0.75)
    assert summary["survived_all"] is False

    # JSON serialization must contain zero NaNs
    payload = json.dumps(s2s.strip({"summary": summary, "rows": [row], "trial_rows": trs}), allow_nan=False)
    assert len(payload) > 100


# ----------------------------------------------------------------------------- 4. Parallel Workers & Determinism (Real 93k Bundle)


@pytest.mark.skipif(not HAS_93K, reason="needs omni_walk_v1_93k bundle + Unitree G1 XML")
def test_vel_gate_parallel_workers_determinism_and_dr_variance(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(s2s.ROUGHNESS_ENV, "flat")
    monkeypatch.setenv(s2s.FRICTION_PATCHES_ENV, "none")
    monkeypatch.delenv(s2s.WAIST_COUPLING_ENV, raising=False)
    monkeypatch.delenv(s2s.WAIST_ROLL_ENV, raising=False)
    monkeypatch.delenv(s2s.IMU_MODEL_ENV, raising=False)

    res1 = s2s.vel_gate(
        CKPT_93K,
        duration_s=0.6,
        seq_duration_s=1.6,
        trials=3,
        workers=1,
        seed=7,
        record_dir=None,
    )
    res2 = s2s.vel_gate(
        CKPT_93K,
        duration_s=0.6,
        seq_duration_s=1.6,
        trials=3,
        workers=2,
        seed=7,
        record_dir=None,
    )

    assert len(res1["rows"]) == 9
    assert len(res1["trial_rows"]) == 27
    assert res1["summary"]["total_trials"] == 27
    assert res1["summary"]["trials_per_profile"] == 3
    assert "record_dir" not in res1 and "video" not in res1

    # Bit-exact parity between workers=1 (in-process) and workers=2 (ProcessPoolExecutor)
    assert json.dumps(s2s.strip(res1), sort_keys=True, allow_nan=False) == json.dumps(
        s2s.strip(res2), sort_keys=True, allow_nan=False
    )

    # Verify non-zero DR variance across trials on moving profiles
    fwd_row = next(r for r in res1["rows"] if r["profile"] == "fwd")
    assert fwd_row["n_trials"] == 3
    assert fwd_row["lin_vel_rmse_std"] > 0.0
    assert fwd_row["max_tilt_deg_max"] > fwd_row["max_tilt_deg_mean"] - 1e-9

    # Verify sequence per-segment stats populated for all 8 segments
    seq_row = next(r for r in res1["rows"] if r["profile"] == "sequence")
    assert list(seq_row["segments"].keys()) == [
        "stand_start",
        "fwd",
        "bwd",
        "side_L",
        "side_R",
        "turn_L",
        "turn_R",
        "stand_end",
    ]
    for seg in seq_row["segments"].values():
        assert seg["n_trials"] == 3
        assert 0.0 <= seg["survival_rate"] <= 1.0
        assert seg["lin_vel_rmse_mean"] is not None and math.isfinite(seg["lin_vel_rmse_mean"])
        assert seg["yaw_vel_rmse_mean"] is not None and math.isfinite(seg["yaw_vel_rmse_mean"])
        assert seg["max_tilt_deg_max"] is not None and math.isfinite(seg["max_tilt_deg_max"])
        assert seg["min_pelvis_z_min"] is not None and math.isfinite(seg["min_pelvis_z_min"])


# ----------------------------------------------------------------------------- 5. Video Recording: Single Sequence Only, Bit-Exact Parity, Zero imageio When Off


@pytest.mark.skipif(not HAS_93K, reason="needs omni_walk_v1_93k bundle + Unitree G1 XML")
def test_record_dir_none_never_imports_imageio(tmp_path: Path):
    sched = tmp_path / "quick.txt"
    sched.write_text("0.0 0.5 0.0 0.0\n")
    code = f"""
import sys
sys.path.insert(0, {str(REPO / "src")!r})
sys.path.insert(0, {str(REPO / "scripts/deploy")!r})
import sim2sim as s2s
res = s2s.vel_gate({CKPT_93K!r}, cmd_vel_file={str(sched)!r}, duration_s=0.4, trials=1, workers=1, record_dir=None)
assert "imageio" not in sys.modules, "imageio was imported when record_dir=None!"
assert "imageio_ffmpeg" not in sys.modules, "imageio_ffmpeg was imported when record_dir=None!"
assert len(res["trial_rows"]) == 1
print("NO_IMAGEIO_OK")
"""
    env = {**os.environ, s2s.ROUGHNESS_ENV: "flat", s2s.FRICTION_PATCHES_ENV: "none"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert "NO_IMAGEIO_OK" in out.stdout


@pytest.mark.skipif(not HAS_93K, reason="needs omni_walk_v1_93k bundle + Unitree G1 XML")
def test_vel_gate_records_only_sequence_and_bit_exact_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    imageio = pytest.importorskip("imageio.v2")

    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv(s2s.ROUGHNESS_ENV, "flat")
    monkeypatch.setenv(s2s.FRICTION_PATCHES_ENV, "none")
    monkeypatch.delenv(s2s.WAIST_COUPLING_ENV, raising=False)
    monkeypatch.delenv(s2s.WAIST_ROLL_ENV, raising=False)
    monkeypatch.delenv(s2s.IMU_MODEL_ENV, raising=False)

    res_norec = s2s.vel_gate(
        CKPT_93K,
        duration_s=0.4,
        seq_duration_s=1.6,
        trials=2,
        workers=2,
        seed=0,
        record_dir=None,
    )

    rec_dir = tmp_path / "seq_vid"
    res_rec = s2s.vel_gate(
        CKPT_93K,
        duration_s=0.4,
        seq_duration_s=1.6,
        trials=2,
        workers=2,
        seed=0,
        record_dir=rec_dir,
        record_tag="parity_test",
        record_fps=25,
        record_width=320,
        record_height=192,
    )

    # STRICTLY 1 .mp4 and 1 .json in record_dir: the choreographed sequence ONLY!
    mp4s = sorted(rec_dir.glob("*.mp4"))
    jsons = sorted(rec_dir.glob("*.json"))
    assert len(mp4s) == 1, f"expected strictly 1 .mp4 (sequence only), got {mp4s}"
    assert len(jsons) == 1, f"expected strictly 1 .json sidecar, got {jsons}"
    assert mp4s[0].name == f"parity_test__{CKPT_93K}__sequence.mp4"
    assert jsons[0].name == f"parity_test__{CKPT_93K}__sequence.json"

    # Non-sequence profiles MUST NOT have video/sidecar keys
    for row in res_rec["rows"]:
        if row["profile"] == "sequence":
            assert row["video"] == str(mp4s[0])
            assert row["sidecar"] == str(jsons[0])
        else:
            assert "video" not in row and "sidecar" not in row

    # Bit-exact physics parity on trial 0 of sequence (and all other trials) vs record_dir=None
    seq0_norec = next(t for t in res_norec["trial_rows"] if t["profile"] == "sequence" and t["trial"] == 0)
    seq0_rec = next(t for t in res_rec["trial_rows"] if t["profile"] == "sequence" and t["trial"] == 0)
    for k in (
        "steps",
        "fall",
        "fall_step",
        "n_aborts",
        "first_abort",
        "lin_vel_rmse",
        "yaw_vel_rmse",
        "max_tilt_deg",
        "min_pelvis_z",
        "mean_actual_vx",
        "mean_actual_vy",
        "mean_actual_wz",
        "mean_cmd_vx",
        "mean_cmd_vy",
        "mean_cmd_wz",
        "max_vfrac",
        "final_xy",
        "segments",
    ):
        assert s2s.strip(seq0_rec[k]) == s2s.strip(seq0_norec[k]), f"physics mismatch on key {k!r}"

    # Verify sidecar contents
    sidecar = json.loads(jsons[0].read_text())
    n_frames = sidecar["num_frames"]
    assert n_frames > 0
    assert sidecar["profile"] == "sequence" and sidecar["trial"] == 0
    assert len(sidecar["segments_schedule"]) == 8
    for arr_k in ("t", "segment", "cmd_vel", "actual_vel", "pelvis_z", "tilt_deg"):
        assert len(sidecar[arr_k]) == n_frames, f"sidecar {arr_k} length mismatch"
    assert set(sidecar["segment"]).issubset({s["name"] for s in sidecar["segments_schedule"]})
    assert len(set(sidecar["segment"])) == 8  # all 8 choreographed segments captured

    # Decode video cleanly (without list(reader)!) and verify frame count, shape, and non-blank content
    reader = imageio.get_reader(mp4s[0])
    decoded_frames = 0
    first_frame = None
    last_frame = None
    try:
        for frame in reader:
            if first_frame is None:
                first_frame = frame
            last_frame = frame
            decoded_frames += 1
    finally:
        reader.close()
    assert decoded_frames == n_frames
    assert first_frame is not None and first_frame.shape == (192, 320, 3)
    assert float(np.std(first_frame)) > 1.0 and float(np.std(last_frame)) > 1.0


@pytest.mark.skipif(not HAS_93K, reason="needs omni_walk_v1_93k bundle + Unitree G1 XML")
def test_vel_gate_custom_cmd_vel_file_records_single_custom_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("imageio.v2")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv(s2s.ROUGHNESS_ENV, "flat")
    monkeypatch.setenv(s2s.FRICTION_PATCHES_ENV, "none")

    sched = tmp_path / "custom_sched.txt"
    sched.write_text("0.0 0.6 0.0 0.0\n0.3 0.0 0.0 0.5\n")
    rec_dir = tmp_path / "custom_vid"

    res = s2s.vel_gate(
        CKPT_93K,
        cmd_vel_file=sched,
        duration_s=0.6,
        trials=2,
        workers=1,
        seed=0,
        record_dir=rec_dir,
        record_tag="cust",
        record_fps=25,
        record_width=320,
        record_height=192,
    )
    assert res["profiles"] == ["custom"]
    assert len(res["trial_rows"]) == 2
    mp4s = sorted(rec_dir.glob("*.mp4"))
    jsons = sorted(rec_dir.glob("*.json"))
    assert [p.name for p in mp4s] == [f"cust__{CKPT_93K}__custom.mp4"]
    assert [p.name for p in jsons] == [f"cust__{CKPT_93K}__custom.json"]
    sidecar = json.loads(jsons[0].read_text())
    assert sidecar["profile"] == "custom" and sidecar["trial"] == 0
    assert len(sidecar["segment"]) == sidecar["num_frames"] and all(s == "custom" for s in sidecar["segment"])


# ----------------------------------------------------------------------------- 6. CLI Flags Check


def test_sim2sim_cli_help_includes_vel_flags():
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts/deploy/sim2sim.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in (
        "--vel-trials",
        "--vel-seed",
        "--vel-duration",
        "--vel-seq-duration",
        "--record-dir",
        "--roughness",
        "--friction-patches",
    ):
        assert flag in out.stdout, f"missing CLI flag {flag}"
