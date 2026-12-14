"""Check the Gen2 8000–16000 validation run before resuming to 60000."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from supermimic.training.stability import named_tensors

# All distances in TensorBoard are meters.
MINIMUM = {
    "train/episode_len": 400,
    "train/episode_norm_return": 0.215,
    "policy/imag_survival_H": 0.97,
}
MAXIMUM = {
    "footstep/error_td_xy": 0.065,
    "footstep/error_td_xy_p90": 0.14,
    "wm/online_nse_8step": 0.016,
}


def interval(events, start=9500, end=10700):
    def series(tag):
        values = {x.step: x.value for x in events.Scalars(tag) if start <= x.step <= end}
        if not values or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Missing or nonfinite {tag} between {start} and {end}")
        return values

    result = {tag: median(series(tag).values()) for tag in (*MINIMUM, *MAXIMUM)}
    hours = series("time/hours")
    result["iterations_per_second"] = (end - start) / ((hours[end] - hours[start]) * 3600)
    return result


def validate(run, baseline):
    prior = interval(EventAccumulator(str(baseline / "tb")).Reload())
    events = EventAccumulator(str(run / "tb")).Reload()
    current = interval(events)
    # The loop applies curriculum at the start of each step, so 15000 still logs phase 1.
    phase2 = interval(events, 15050, 16000)
    failed = [tag for tag, limit in MINIMUM.items() if current[tag] < limit]
    failed.extend(tag for tag, limit in MAXIMUM.items() if current[tag] > limit)
    speed_ratio = current["iterations_per_second"] / prior["iterations_per_second"]
    if speed_ratio < 0.90:
        failed.append("throughput")
    for tag in (
        "health/skipped_updates",
        "replay/skipped_updates",
        "replay/empty_streak",
        "health/nonfinite_wm",
        "health/nonfinite_actor",
        "health/nonfinite_critic",
    ):
        values = {x.step: x.value for x in events.Scalars(tag)}
        if any(values.get(step) != 0 for step in range(8050, 16001, 50)):
            failed.append(tag)
    if any((run / "diagnostics").glob("*")):
        failed.append("diagnostics require review")
    phases = {x.step: x.value for x in events.Scalars("curriculum/phase")}
    if phases.get(15000) != 1 or phases.get(15050) != 2:
        failed.append("curriculum transition")
    ck = torch.load(run / "ckpt_0016000.pt", map_location="cpu", weights_only=False)
    if ck["iteration"] != 16000 or ck["config"]["schedule"]["total_iterations"] != 60000:
        failed.append("schedule")
    failed.extend(key for key, x in named_tensors(ck) if not torch.isfinite(x).all())
    return {
        "baseline_9500_10700": prior,
        "validation_9500_10700": current,
        "phase2_15050_16000": phase2,
        "throughput_ratio": speed_ratio,
        "failures": failed,
        "passed": not failed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, default=Path("logs/footstep_walk_gen2_2gpu"))
    args = parser.parse_args()
    report = validate(args.run, args.baseline)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.run / "validation.json").write_text(text + "\n")
    print(text)
    raise SystemExit(0 if report["passed"] else 1)
