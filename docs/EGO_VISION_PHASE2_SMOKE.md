# Ego-vision footstep planner Phase 2 smoke report

Phase 2 is opt-in through `--footstep-planner hybrid --ego-teacher-npz`. The Teacher accepts `VEL_HEADING` and `LOCAL_GOAL`, proposes six steps, and passes four steps to the DCM QP. The frozen locomotion policy consumes the existing 17-D command for the first two steps.

## Training and export

The CPU smoke used seed 19 and two vectorized `mjlab` environments. Collection produced four eight-touchdown demonstrations with 36 planning decisions, including four mid-swing events. Training scene seeds were 19 and 119. Validation used seeds 219 and 319. One BC update produced a training loss of 2.482804 and a validation loss of 2.525546.

One PPO update produced a loss of 1.391647 and a value loss of 2.861421. The `LOCAL_GOAL` environment completed the eight-touchdown segment and contributed three mid-swing decisions. The `VEL_HEADING` environment terminated after one touchdown. Neither environment recorded obstacle contact at a control tick. The PPO report includes the sampled actions and their log probabilities, executed touchdown poses, committed plans, reward components, and frozen tensor hashes. Policy, the 170-D world model, its target critic, and Landability passed the before-and-after checksum checks. The world model used a 36-tick shaping horizon.

The exported Teacher passed three consecutive recurrent inference calls at batch sizes 1 and 3. ONNX IR was 8. The maximum absolute differences against Torch were `2.98e-8` for NumPy and `1.49e-8` for ONNX.

| Asset | SHA-256 |
| --- | --- |
| `footstep_walk_v3_60k` training checkpoint | `bd1121aea2e309a61eba7e5a73a5a1f90e4061a451078eda8681713cd10902e2` |
| `LandabilityHead_0` training checkpoint | `9da1be32e5901334e059a0de1f655387eabef19f2371406bc90e1fe0df6c11e4` |
| PPO smoke Teacher NumPy weights | `6c78db7ca59753fff7f966768af61bbc37537672de8947aff093c9ac194df7bc` |

## Physical evaluation

The cruise trials used the PPO smoke weights, both sensors, and one trial per profile at seed 0. The goal for each trial was 1.25 m. RealG1 used `uniform_8mm`, `split_025_120`, waist coupling, ankle IMUs, and sensor degradation.

| Configuration | Profile | Forward progress | Touchdowns | Obstacle contacts | Crossovers | Completed |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Flat | Narrow gate | 1.311 m | 13 | 0 | 0 | Yes |
| Flat | Moving pillar | 0.777 m | 19 | 1 | 1 | No |
| RealG1 with sensor degradation | Narrow gate | 0.817 m | 22 | 0 | 0 | No |
| RealG1 with sensor degradation | Moving pillar | 0.634 m | 20 | 0 | 0 | No |

All cruise trials survived. The Flat moving-pillar trial used A* six times and Capture-Stop 24 times. The RealG1 moving-pillar trial used A* 15 times and Capture-Stop 17 times. Main planning p50 across the four trials ranged from 11.58 to 18.99 ms on this CPU. The trial JSON contains per-module p50, p95, and p99, with separate timing fields for raycasts and video. These trials ran without video. A separate 12-frame recording confirmed that the video timing field was populated in `video_timing.json`.

The four `LOCAL_GOAL` trials used deterministic fixture weights and measured the target pose relative to a simulated fixed marker. They all held `DS-stop` for 1.50 s after touchdown with zero physical obstacle contacts and zero crossovers.

| Trial | Result |
| --- | --- |
| Direct goal | Final position error 0.019 m and heading error 0.13° |
| Goal behind one pillar | Final position error 0.004 m and heading error 1.21° |
| Early stop at `phi=0.3684` | `u_1` shifted 0.121 m. The immediate landing became a stop step. |
| Late stop at `phi=0.7368` | `u_1` position, yaw, duration, and stop flag stayed identical. The next landing was marked to stop. |

The two goal approaches satisfied the planner tolerances of 0.08 m and 8°. The stop-request trials measured the stop transition and target lock. Their position and heading errors relative to the original goal are saved in the trial JSON.

## Reproducing the smoke

Run from the repository root with the project environment active.

```bash
out=deploy_artifacts/reports/ego_phase2_smoke
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME=/tmp/supermimic-ego-cache MPLCONFIGDIR=/tmp/supermimic-mpl
python scripts/train/train_ego_footstep_teacher.py collect --out "$out" --device cpu \
  --sequences 4 --min-steps 8 --max-steps 8 --seed 19
python scripts/train/train_ego_footstep_teacher.py bc --out "$out" --device cpu \
  --dataset "$out/demonstrations.npz" --updates 1 --seed 19
python scripts/train/train_ego_footstep_teacher.py rl --out "$out" --device cpu \
  --checkpoint "$out/stage1.pt" --batch 2 --steps 8 --updates 1 --epochs 1 --no-sensor-dr --seed 19
python scripts/train/train_ego_footstep_teacher.py export --out "$out/fixture" \
  --device cpu --behavior-fixture

python scripts/deploy/sim2sim.py --cmd footstep --ckpt footstep_walk_v3_60k \
  --footstep-planner hybrid --ego-teacher-npz "$out/teacher.npz" \
  --footstep-profiles ego_smoke_gate ego_smoke_dynamic --footstep-trials 1 \
  --footstep-out-json "$out/flat.json"
python scripts/deploy/sim2sim.py --cmd footstep --ckpt footstep_walk_v3_60k \
  --footstep-planner hybrid --ego-teacher-npz "$out/teacher.npz" \
  --footstep-profiles ego_smoke_gate ego_smoke_dynamic --footstep-trials 1 \
  --ego-sensor-dr --roughness uniform_8mm --friction-patches split_025_120 \
  --waist-coupling --footstep-dorsal-imu --footstep-out-json "$out/realg1_dr.json"
python scripts/deploy/sim2sim.py --cmd footstep --ckpt footstep_walk_v3_60k \
  --footstep-planner hybrid --ego-teacher-npz "$out/fixture/teacher.npz" \
  --footstep-profiles ego_goal_direct ego_goal_pillar ego_goal_stop_early ego_goal_stop_late \
  --footstep-trials 1 --footstep-out-json "$out/local_goal.json"
```

## Verification and pending gates

The Phase 2 tests exercised 34-D and 40-D export, recurrent state lifecycle and both intent modes, plan-tail reconnection, occupied-region and locked-target QP fallback, dynamic-cell ownership, fixed-cylinder grid parity, and dependency isolation. The Torch rasterizer and NumPy deployment grid agreed on CPU. This host could load the CUDA build of Torch, but its NVIDIA driver was unavailable. The GPU smoke, full training, paired five-scene acceptance, and Orin NX latency measurement remain pending.

The Phase 1 and Phase 2 regression checks returned 57 passes and one skip across two runs. The live UDP bridge test passed on a separate run with local UDP socket access. The files changed for Phase 2 passed Ruff. A repository-wide Ruff scan reported 355 findings outside that set.
