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
FOOTSTEP_CKPT = ROOT / "logs" / "footstep_walk_gen2_stable_2gpu" / "ckpt_0060000.pt"
LAFAN_CKPT = ROOT / "logs" / "lafan1_paper_2gpu" / "ckpt_latest.pt"
LAFAN_CLIP = ROOT / "data" / "npz" / "lafan1" / "dance1_subject1.npz"


def _load_script():
    spec = importlib.util.spec_from_file_location("render_imagination", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_imagination"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_footstep_schedule_parsing_and_sanitize(tmp_path: Path):
    ri = _load_script()
    f = tmp_path / "steps.txt"
    f.write_text("# comment\nL 0.25 0.24 0.0 0.0 0.42 0.05 0\nR 0.0 -0.24 0.0 0.0 0.42 0.25 1\n")
    parsed = ri.parse_footstep_schedule_file(f)
    assert parsed["kind"] == "rel_queue"
    assert len(parsed["steps"]) == 2
    assert parsed["steps"][0]["foot"] == 0 and parsed["steps"][0]["is_stop"] is False
    assert parsed["steps"][1]["foot"] == 1 and parsed["steps"][1]["is_stop"] is True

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
        ri.main(ckpt=FOOTSTEP_CKPT, out=tmp_path, mode="pure", reanchor_steps=32)
    with pytest.raises(ValueError, match="open_loop"):
        ri.main(ckpt=FOOTSTEP_CKPT, out=tmp_path, mode="pure", action_mode="open_loop")


@pytest.mark.skipif(not FOOTSTEP_CKPT.exists(), reason="footstep_walk ckpt not present")
def test_footstep_pure_imagination_render(tmp_path: Path):
    ri = _load_script()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    summaries = ri.main(
        ckpt=FOOTSTEP_CKPT,
        out=tmp_path,
        tag="test_fs_pure",
        mode="pure",
        seconds=1.0,
        profiles=["fwd"],
        width=160,
        height=96,
        fps=25,
        device=dev,
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s["mode"] == "pure"
    assert s["footstep_walk"] is True
    assert s["steps"] == 50
    assert s["min_imag_pelvis_z"] > 0.55

    mp4 = tmp_path / "test_fs_pure__fwd.mp4"
    js = tmp_path / "test_fs_pure__fwd.json"
    assert mp4.exists() and mp4.stat().st_size > 1000
    assert js.exists()
    meta = json.loads(js.read_text())
    assert meta["legend"]["solid"] == "world_model_imagination"

    with imageio.get_reader(mp4) as reader:
        frames = [frame for frame in reader]
    assert len(frames) == meta["num_frames"] == 26
    assert frames[0].shape == (96, 160, 3)
    assert np.std(frames[0].astype(np.float32)) > 5.0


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
    assert s["footstep_walk"] is False
    assert s["steps"] == 50
    mp4 = tmp_path / "test_lafan__dance1_subject1.mp4"
    assert mp4.exists() and mp4.stat().st_size > 1000
    with imageio.get_reader(mp4) as reader:
        frames = [frame for frame in reader]
    assert len(frames) == s["num_frames"] == 26
