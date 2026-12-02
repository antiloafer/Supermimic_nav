"""Unit and smoke tests for scripts/render_imagination.py (World Model rollout video renderer)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "render_imagination.py"
OMNI_CKPT = ROOT / "deploy_artifacts" / "ckpts" / "omni_walk_v1_93k.pt"
OMNI_TABLE = ROOT / "deploy_artifacts" / "omni_walk_v1_93k" / "loco_v1_deploy_table.npz"
OMNI_LIB = ROOT / "data" / "library" / "loco_v1_compact.pt"
LAFAN_CKPT = ROOT / "logs" / "lafan1_paper_2gpu" / "ckpt_latest.pt"
LAFAN_CLIP = ROOT / "data" / "npz" / "lafan1" / "dance1_subject1.npz"


def _load_script():
    spec = importlib.util.spec_from_file_location("render_imagination", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_imagination"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_schedule_parsing_and_sanitize():
    ri = _load_script()
    sched = ri.parse_cmd_vel_schedule("# comment\n0.0 0.5 0.1 -0.2\n2.5 0.0 0.0 0.0\n")
    assert sched == [(0.0, 0.5, 0.1, -0.2), (2.5, 0.0, 0.0, 0.0)]
    assert ri.eval_cmd_vel_schedule(sched, 0.0) == (0.5, 0.1, -0.2)
    assert ri.eval_cmd_vel_schedule(sched, 2.49) == (0.5, 0.1, -0.2)
    assert ri.eval_cmd_vel_schedule(sched, 2.5) == (0.0, 0.0, 0.0)

    q_bad = np.zeros(36, dtype=np.float64)
    q_bad[0] = np.nan
    q_bad[1] = 1e6
    q_bad[3:7] = 0.0
    q_bad[7] = 100.0
    q_clean = ri._sanitize_qpos(q_bad)
    assert np.all(np.isfinite(q_clean))
    assert np.isclose(np.linalg.norm(q_clean[3:7]), 1.0)
    assert abs(q_clean[1]) <= 1e3
    assert abs(q_clean[7]) <= 2.0 * np.pi + 1e-6


def test_invalid_mode_combinations_raise(tmp_path: Path):
    ri = _load_script()
    with pytest.raises(ValueError, match="reanchor-steps"):
        ri.main(ckpt=OMNI_CKPT, out=tmp_path, mode="pure", reanchor_steps=32)
    with pytest.raises(ValueError, match="open_loop"):
        ri.main(ckpt=OMNI_CKPT, out=tmp_path, mode="pure", action_mode="open_loop")


@pytest.mark.skipif(not (OMNI_CKPT.exists() and OMNI_TABLE.exists()), reason="93k omni_walk ckpt/deploy table not present")
def test_omni_pure_imagination_render(tmp_path: Path):
    ri = _load_script()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    summaries = ri.main(
        ckpt=OMNI_CKPT,
        out=tmp_path,
        tag="test_pure",
        mode="pure",
        seconds=1.0,
        profiles=["fwd"],
        library=OMNI_TABLE,
        width=160,
        height=96,
        fps=25,
        device=dev,
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s["mode"] == "pure"
    assert s["omni_walk"] is True
    assert s["steps"] == 50
    assert s["min_imag_pelvis_z"] > 0.55
    assert s["wm_term_prob_max"] < 0.5

    mp4 = tmp_path / "test_pure__fwd.mp4"
    js = tmp_path / "test_pure__fwd.json"
    assert mp4.exists() and mp4.stat().st_size > 1000
    assert js.exists()
    meta = json.loads(js.read_text())
    assert meta["legend"] == {"solid": "world_model_imagination", "blue_ghost": "reference"}

    with imageio.get_reader(mp4) as reader:
        frames = [frame for frame in reader]
    assert len(frames) == meta["num_frames"] == 26
    assert frames[0].shape == (96, 160, 3)
    assert np.std(frames[0].astype(np.float32)) > 5.0
    assert np.mean(np.abs(frames[-1].astype(np.float32) - frames[0].astype(np.float32))) > 1.0


@pytest.mark.skipif(
    not (torch.cuda.is_available() and OMNI_CKPT.exists() and OMNI_LIB.exists()),
    reason="CUDA + 93k omni_walk ckpt/library required",
)
def test_omni_compare_imagination_render(tmp_path: Path):
    ri = _load_script()
    summaries = ri.main(
        ckpt=OMNI_CKPT,
        out=tmp_path,
        tag="test_cmp",
        mode="compare",
        reanchor_steps=20,
        seconds=1.0,
        profiles=["fwd"],
        library=OMNI_LIB,
        width=160,
        height=96,
        fps=25,
        device="cuda:0",
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s["mode"] == "compare"
    assert s["real_fail_step"] == -1
    assert s["reanchor_frames"] == [20, 40]
    assert s["mean_nse"] < 0.5
    assert s["mean_xy_err_m"] < 0.15
    assert s["legend"] == {"solid": "real_sim", "blue_ghost": "world_model_imagination"}

    mp4 = tmp_path / "test_cmp__fwd.mp4"
    assert mp4.exists() and mp4.stat().st_size > 1000
    with imageio.get_reader(mp4) as reader:
        frames = [frame for frame in reader]
    assert len(frames) == s["num_frames"] == 26
    assert frames[0].shape == (96, 160, 3)


@pytest.mark.skipif(not (LAFAN_CKPT.exists() and LAFAN_CLIP.exists()), reason="lafan1 ckpt/clip not present")
def test_lafan1_pure_imagination_render(tmp_path: Path):
    ri = _load_script()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    summaries = ri.main(
        ckpt=LAFAN_CKPT,
        out=tmp_path,
        tag="test_lafan",
        mode="pure",
        seconds=1.0,
        clips=["dance1_subject1"],
        npz_dir=LAFAN_CLIP.parent,
        width=160,
        height=96,
        fps=25,
        device=dev,
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s["omni_walk"] is False
    assert s["steps"] == 50
    mp4 = tmp_path / "test_lafan__dance1_subject1.mp4"
    assert mp4.exists() and mp4.stat().st_size > 1000
    with imageio.get_reader(mp4) as reader:
        frames = [frame for frame in reader]
    assert len(frames) == s["num_frames"] == 26
