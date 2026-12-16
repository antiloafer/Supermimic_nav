"""Sim2sim gates for the G1 deployment of the BONES-SEED tracking policy (CPU MuJoCo + onnxruntime, no torch).

Runs in the robot-side deploy venv ($G1_DEPLOY_HOME/env.sh, python3.10); every policy-related computation goes
through supermimic.deploy.core.DeployCore (imported by putting <repo>/src on sys.path).

Gates (round 2: core defaults soft-limit clamp off, torque clamp 1.5 x effort)
  g1  same-model: dumped training MJCF (position actuators = training PD), dt 0.005, policy every 4 substeps,
      benchmark init (clip frame 0 incl. reference velocities). Compared with training-env rollouts written by
      scripts/deploy/sim2sim_ref.py (training venv) to deploy_artifacts/reports/sim2sim/ref_<ckpt>_<tf32|no-tf32>.npz.
      Variants: torque clamp factor 1.5 / 1.0 / 0.5, no clamps, soft clamp on (reference).
  g2  realistic: Unitree's official G1 29-DoF MJCF (torque motors); PD computed here at 1 kHz from the latest
      (delayed) q_target with training kp/kd, clipped to the effort limit; robot starts at rest on the ground in
      the clip's frame-0 pose. Variants (G2_VARIANTS): core defaults (full sweep latency/kp/mass/friction for the
      recommended ckpt), 0.5 s settle, targets clipped to the hard joint range, hip-roll effort 88 Nm, torque clamp
      factor 1.0 / 0.5 / off.
  g3  transitions (runner protocol): q0 stand -> 4 s cosine interpolation to frame 0 (stand gains) -> 1 s HOLD ->
      POLICY (training gains) -> END blend (1 s ramp to stand gains / last-frame pose, effort clamp) -> 2 s hold;
      gantry spring on the pelvis; plus staged abort thresholds (air / feet / slack) on the SAFE clips.
  margins  |a| and |dq|/velocity_limit along the fp32 training-env reference rollouts.
  g5  timing of DeployCore.step (incl. ONNX), single thread.
  compare  Unitree MJCF vs training MJCF: masses, inertias, armature, damping, friction loss, ranges, effort.
  report   deploy_artifacts/reports/sim2sim_<ckpt>.json -> deploy_artifacts/reports/SIM2SIM.md
  standby  runner policy standby (STANDBY_PRE -> motion -> STANDBY_POST without support), Unitree MJCF, slack/ground profiles,
      latency 0/10/20 ms x mu 0.6/1.0 x kp 0.85/1.0/1.15 x torso +0/+1.8 kg -> sim2sim_standby_<ckpt>.json / SIM2SIM_standby_<ckpt>.md
      python scripts/deploy/sim2sim.py --cmd standby --ckpt ckpt_0116000 --workers 16
      R1+X is pressed at --standby-pre-s and the motion starts only once the runner's check passes (STANDBY_PRE >= 3 s, last 3 s
      tilt err < 8 deg and max|dq| < 1 rad/s; --standby-r1x-*), re-pressed for up to --standby-r1x-cap-s, else no motion ('never').
  --waist-coupling  (default off) real-G1 waist roll/pitch coupling |roll| + k |pitch| <= c (k 1.4, c 0.95 fitted on the real
      logs; supermimic.deploy.waist_coupling) as two limited fixed tendons in every gate model; or export SM_WAIST_COUPLING=k,c.
  --waist-roll-range R / --waist-roll-damping D / --waist-roll-friction F  (default off; or export
      SM_WAIST_ROLL="range=0.72,damping=1.8,friction=2") real-G1 waist roll (supermimic.deploy.waist_roll): waist_roll_joint
      range +-R in every gate model (G1 training MJCF and the Unitree MJCF; the coupling tendons are unchanged); waist-roll
      dof_damping += D [Nm s/rad] and frictionloss = F [Nm] in the Unitree G2/G3/standby models only (G1 stays a parity check
      against the training env, whose reference must have the same range: sim2sim_ref.py under the same SM_WAIST_ROLL).
      Reports get a _wr suffix after _wc (_wc_wr_imu) and record the setting.
  --lock-waist  "G1 29dof with waist locked" (the real robot: motors 13/14 absent, lowstate q = dq = 0): waist_roll/pitch
      joints, actuators and sensors are deleted from BOTH MJCFs (bodies welded at q = 0, as Unitree's
      g1_29dof_lock_waist.xml), q = dq = 0 reported to DeployCore, actions 13/14 computed but never applied.
      Applies to g1/g2/g3 (results -> sim2sim_lw_<ckpt>.json).
  --imu-model  (default off) real-G1 pelvis IMU (supermimic.deploy.imu_model): gyro clipped at +-500 deg/s per axis, quaternion
      = gyro-only attitude integrated at the physics rate from the clipped gyro (no accelerometer correction); applied to
      G1/G2/G3/standby; or export SM_IMU_MODEL=1. Reports get an _imu suffix (after _wc: _wc_imu), JSON records imu_model true,
      rows get imu_sat_z_frames / imu_grav_err_max_deg (+ _frame) / imu_rot_lost_z_rad.
  lw / lw_robust  locked vs unlocked twins on the same grid (G1-style training MJCF + G2 nominal latency 0/10/20 ms,
      mu 0.6/1.0; lw_robust: kp 0.85/1.15, +1.8 kg) -> deploy_artifacts/reports/sim2sim_lockwaist.json
      python scripts/deploy/sim2sim.py --cmd lw --ckpt ckpt_0116000 ckpt_0100000 ckpt_0140000 ckpt_0144000 --workers 16

  source $G1_DEPLOY_HOME/env.sh   # default ~/workspace/g1_deploy
  python scripts/deploy/sim2sim.py --cmd all --workers 10

Env: G1_UNITREE_XML (Unitree G1 29-DoF scene; default $G1_DEPLOY_HOME/unitree_mujoco/unitree_robots/g1/scene_29dof.xml,
G1_DEPLOY_HOME default ~/workspace/g1_deploy).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext, suppress
from functools import cache, lru_cache
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if any(arg == "--record-dir" or arg.startswith("--record-dir=") for arg in sys.argv[1:]) or not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import g1_common as gc
import mujoco
import numpy as np
import sim_sensors as ss

from supermimic.deploy.core import (
    Clip,
    DeployConfig,
    DeployCore,
    FootstepGoalSource,
    FreeVelGoalSource,
    OmniVelGoalSource,
    OnnxPolicy,
    SafetyCfg,
    interpolate_pose,
    projected_gravity,
)
from supermimic.deploy.imu_model import ENV_VAR as IMU_MODEL_ENV
from supermimic.deploy.imu_model import ImuModel, imu_model_from_env
from supermimic.deploy.stance_estimator import (
    _BODY_POS_T,
    _BODY_ROT_T,
    _JNT_AXIS_CODE,
    _SOLE_CX,
    _SOLE_CZ,
    FOOT_LEFT,
    FOOT_RIGHT,
    MODE_DS_STOP,
    MODE_L_SWING,
    MODE_R_SWING,
    SOLE_CENTER_OFFSET,
    _quat_to_rot9,
    quat_apply_inverse_np,
)
from supermimic.deploy.stance_estimator import GRAVITY as FS_GRAVITY
from supermimic.deploy.stance_estimator import OMEGA_0 as FS_OMEGA_0
from supermimic.deploy.waist_coupling import (
    ENV_VAR as WAIST_COUPLING_ENV,
)
from supermimic.deploy.waist_coupling import (
    WAIST_COUPLING_C,
    WAIST_COUPLING_K,
    add_waist_coupling,
    coupling_from_env,
)
from supermimic.deploy.waist_roll import ENV_VAR as WAIST_ROLL_ENV
from supermimic.deploy.waist_roll import (
    apply_actuator_model,
    set_waist_roll_range,
    waist_roll_from_env,
)
from supermimic.deploy.waist_roll import env_string as waist_roll_env_string
from supermimic.planner.path_utils import SE2Path, cache_se2_knots, project_se2_cursor_np
from supermimic.planner.types import (
    G1_FOOT_COLLISION_RADIUS,
    G1_LOW_OBS_HEIGHT_MAX,
    G1_MAX_DPSI_INWARD,
    G1_MAX_DPSI_OUTWARD,
    G1_MAX_DX_BWD,
    G1_MAX_DX_FWD,
    G1_MAX_LATERAL_Y,
    G1_MIN_ANTI_CROSSOVER_Y,
    G1_NOMINAL_STANCE_WIDTH,
    G1_STEP_T_MAX,
    G1_STEP_T_MIN,
    G1_UPPER_BODY_RADIUS,
    DynamicObstacleTube,
    FootstepTarget,
    clamp_u1_local_np,
    decode_g_step_np,
    encode_g_step_np,
    local_to_world_pose_np,
    world_to_local_pose_np,
    wrap_to_pi_np,
)

ROUGHNESS_ENV = "SM_ROUGHNESS"
FRICTION_PATCHES_ENV = "SM_FRICTION_PATCHES"

ART = REPO / "deploy_artifacts"
REPORTS = ART / "reports"
TRAIN_XML = ART / "models" / "g1_train_scene.xml"
_DEFAULT_UNITREE_XML = (
    Path(os.environ.get("G1_DEPLOY_HOME", Path.home() / "workspace/g1_deploy")).expanduser()
    / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
)
_LOCAL_UNITREE_XML = ART / "unitree_mujoco/unitree_robots/g1/scene_29dof.xml"
UNITREE_XML = Path(
    os.environ["G1_UNITREE_XML"]
    if "G1_UNITREE_XML" in os.environ
    else (_LOCAL_UNITREE_XML if (not _DEFAULT_UNITREE_XML.exists() and _LOCAL_UNITREE_XML.exists()) else _DEFAULT_UNITREE_XML)
)
CKPTS = ("ckpt_0100000", "ckpt_0116000")
SAFE = ("neutral_idle_loop_001__A081", "idle_loop_002__A060", "shoulder_clap_004__A041_M", "itching_left_arm_R_003__A121", "walk_sideway_090_stop_003__A037")
HARDER = ("wave_R_001__A431", "jog_sideway_045_loop_002__A025", "dance_hiphop_alt_stump_R_fast_001__A318_M")
CLIPS = SAFE + HARDER
IDLE = "neutral_idle_loop_001__A081"

FALL_HEIGHT = 0.5  # pelvis height [m]
FALL_TILT = np.radians(float(os.environ.get("SM_FALL_TILT_DEG", "60")))  # override only for diagnostics
TRAIN_HEIGHT_DEV, TRAIN_TILT_DEV = 0.25, 0.8  # training terminations (pelvis height / gravity-z vs reference)
DIVERGE_Q_RMS, DIVERGE_XY = 0.05, 0.10  # sim2sim vs training-env robot trajectories

# Stand gains (order hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll | waist | arms)
STAND_LEG_KP, STAND_LEG_KD = (100, 100, 100, 150, 40, 40), (2, 2, 2, 4, 2, 2)
STAND_WAIST_KP, STAND_WAIST_KD = 200.0, 5.0
STAND_ARM_KP, STAND_ARM_KD = 40.0, 10.0

G2_LATENCY_MS = (0, 5, 10, 20)
G2_KP_SCALE = (0.85, 1.0, 1.15)
G2_EXTRA_MASS = (0.0, 1.8)
G2_FRICTION = (0.6, 1.0)
BAND_K, BAND_D = 2000.0, 200.0  # G3 gantry spring on the pelvis [N/m], damper [N s/m]
AIR_K, AIR_D, AIR_CLEARANCE = 20000.0, 1500.0, 0.05  # hung from the torso COM, feet 5 cm above the ground
# Staged runner abort thresholds (max_vel_frac, max_abs_action): stages 5.3/5.4 (air, feet on ground + gantry), 5.5+ (gantry slack)
STAGES = {"air/feet": (0.3, 10.0), "slack": (0.5, 15.0)}
# "G1 29dof with waist locked": waist roll/pitch (motors 13/14) are mechanically locked; the real lowstate reports
# q = dq = 0 for them and no motor answers. --lock-waist removes these joints (and their actuators/sensors) from
# the MJCF, which welds torso to pelvis at q = 0 exactly as Unitree's g1_29dof_lock_waist.xml does.
LOCKED_WAIST = ("waist_roll_joint", "waist_pitch_joint")
VEL_CHECK_1KHZ_ENV = "SM_VEL_CHECK_1KHZ"  # "1": G2 also aborts on 1 kHz |dq| samples over the core threshold (--vel-check-1khz)
WRP = (13, 14)  # motor indices of the locked joints


def load_model(
    xml: Path,
    lock: bool = False,
    actuator_model: bool = False,
    roughness_seed: int = 0,
    *,
    ego_obstacles: tuple[ss.EgoSceneObstacle, ...] | None = None,
    rough_bounds: tuple[tuple[float, float], float, float] | None = None,
    roughness: str | None = None,
    friction_patches: str | None = None,
    waist_coupling: tuple[float, float] | None = None,
    waist_coupling_disabled: bool = False,
) -> mujoco.MjModel:
    """MJCF -> MjModel; with lock=True, LOCKED_WAIST joints are deleted (child bodies welded at q = 0).

    With SM_WAIST_COUPLING set (--waist-coupling, default off) the real-robot waist roll/pitch coupling tendons
    |roll| + k |pitch| <= c are added (supermimic.deploy.waist_coupling); with SM_WAIST_ROLL range=R set (--waist-roll-range,
    default off) the waist_roll_joint range becomes +-R (supermimic.deploy.waist_roll); every gate model (G1 training MJCF,
    G2/G3/standby Unitree MJCF) goes through here. actuator_model=True (the Unitree gate models) also applies the
    SM_WAIST_ROLL damping / friction."""
    wc = None if waist_coupling_disabled else (waist_coupling if waist_coupling is not None else coupling_from_env())
    wr = waist_roll_from_env()
    rough = (os.environ.get(ROUGHNESS_ENV, "flat") or "flat") if roughness is None else (roughness or "flat")
    fpatch = (os.environ.get(FRICTION_PATCHES_ENV, "none") or "none") if friction_patches is None else (friction_patches or "none")
    need_rough = rough != "flat" or fpatch != "none"
    has_ego_obs = bool(ego_obstacles)
    rb_center, rb_hx, rb_hy = ((0.0, 0.0), 4.0, 4.0) if rough_bounds is None else rough_bounds
    rng = None if wr is None else wr["range"]
    act = actuator_model and wr is not None and (wr["damping"] or wr["friction"] is not None)
    if lock and (wr is not None):
        raise SystemExit("--waist-roll-* / SM_WAIST_ROLL cannot be combined with --lock-waist")
    if not lock and wc is None and rng is None and not need_rough and not has_ego_obs:
        m = mujoco.MjModel.from_xml_path(str(xml))
        return apply_actuator_model(m, wr["damping"], wr["friction"]) if act else m
    spec = mujoco.MjSpec.from_file(str(xml))
    if not lock:
        if wc is not None:
            add_waist_coupling(spec, *wc)
        if rng is not None:
            set_waist_roll_range(spec, rng)
        if need_rough:
            gc.apply_mjcf_roughness_and_condim6(
                spec,
                roughness=rough,
                enable_condim6=True,
                seed=int(roughness_seed),
                center_xy=rb_center,
                half_x=rb_hx,
                half_y=rb_hy,
            )
        if has_ego_obs and ego_obstacles is not None:
            ss.inject_obstacles_into_spec(spec, ego_obstacles)
        m = spec.compile()
        return apply_actuator_model(m, wr["damping"], wr["friction"]) if act else m
    if wc is not None:
        raise SystemExit("--waist-coupling / SM_WAIST_COUPLING cannot be combined with --lock-waist")
    for a in list(spec.actuators):
        if short(a.target) in LOCKED_WAIST:
            spec.delete(a)
    for s in list(spec.sensors):
        if short(s.objname) in LOCKED_WAIST:
            spec.delete(s)
    for k in list(spec.keys):  # keyframes have the unlocked qpos size
        spec.delete(k)
    for j in list(spec.joints):
        if short(j.name) in LOCKED_WAIST:
            spec.delete(j)
    if need_rough:
        gc.apply_mjcf_roughness_and_condim6(
            spec,
            roughness=rough,
            enable_condim6=True,
            seed=int(roughness_seed),
            center_xy=rb_center,
            half_x=rb_hx,
            half_y=rb_hy,
        )
    if has_ego_obs and ego_obstacles is not None:
        ss.inject_obstacles_into_spec(spec, ego_obstacles)
    m = spec.compile()
    left = [short(m.joint(i).name) for i in range(m.njnt)]
    assert not set(LOCKED_WAIST) & set(left) and m.nu == 27, (left, m.nu)
    return m


# ============================================================================================ helpers


def short(name: str) -> str:
    return name.split("/")[-1]


@cache
def load_cfg(ckpt: str) -> DeployConfig:
    return DeployConfig.load(ART / ckpt / "deploy_config.json")


@cache
def load_clip(name: str) -> Clip:
    return Clip.load(ART / "clips" / f"{name}.npz")


@cache
def load_clip_raw(name: str) -> dict:
    with np.load(ART / "clips" / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


@cache
def load_policy(ckpt: str) -> OnnxPolicy:
    return OnnxPolicy(ART / ckpt / "policy.onnx", threads=1)


@cache
def load_vel_source(ckpt: str) -> OmniVelGoalSource | FreeVelGoalSource:
    cfg = load_cfg(ckpt)
    if cfg.free_walk:
        return FreeVelGoalSource(cfg)
    tbl = ART / ckpt / "loco_v1_deploy_table.npz"
    if not tbl.exists():
        tbl = ART / "loco_v1_deploy_table.npz"
    return OmniVelGoalSource.load(tbl, cfg) if tbl.exists() else OmniVelGoalSource.from_stand_pose(cfg)


class Recorder:
    """Wraps the policy to keep the (obs, goal) the core fed it (for the step-1 comparison)."""

    def __init__(self, policy):
        self.policy, self.obs, self.goal = policy, None, None

    def __call__(self, obs, goal):
        self.obs, self.goal = obs.copy(), goal.copy()
        return self.policy(obs, goal)


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def tilt_of(quat_wxyz) -> float:
    g = projected_gravity(np.asarray(quat_wxyz, float))
    return float(np.arccos(np.clip(-g[2], -1.0, 1.0)))


class Robot:
    """MuJoCo model + the state extraction a real G1 gives us (motor-order q/dq, pelvis IMU gyro + quaternion)."""

    def __init__(self, model: mujoco.MjModel, joint_names: list[str]):
        self.m, self.d = model, mujoco.MjData(model)
        m = model
        names = [short(m.joint(i).name) for i in range(m.njnt)]
        # Joints missing from the model are locked (see LOCKED_WAIST): reported as q = dq = 0, no torque applied.
        self.nj = len(joint_names)
        self.locked = np.array([n not in names for n in joint_names])
        self.live = ~self.locked
        assert all(joint_names[i] in LOCKED_WAIST for i in np.nonzero(self.locked)[0]), "unexpected missing joints"
        self.jid = np.array([names.index(n) for n in joint_names if n in names])
        assert all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in self.jid)
        self.qadr, self.dadr = m.jnt_qposadr[self.jid], m.jnt_dofadr[self.jid]
        free = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free) == 1
        self.fq, self.fv = m.jnt_qposadr[free[0]], m.jnt_dofadr[free[0]]
        self.pelvis = m.jnt_bodyid[free[0]]
        assert short(m.body(self.pelvis).name) == "pelvis"
        act_j = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
        self.act = np.array([act_j.index(j) for j in self.jid])  # actuator index per live motor-order joint
        self.range = np.tile([-np.inf, np.inf], (self.nj, 1))
        self.range[self.live] = m.jnt_range[self.jid]

    # -------------------------------------------------------------- motor-order (29) accessors; locked joints read 0
    def jq(self, qpos=None) -> np.ndarray:
        q = np.zeros(self.nj)
        q[self.live] = (self.d.qpos if qpos is None else qpos)[self.qadr]
        return q

    def jdq(self) -> np.ndarray:
        dq = np.zeros(self.nj)
        dq[self.live] = self.d.qvel[self.dadr]
        return dq

    def set_ctrl(self, u) -> None:
        self.d.ctrl[self.act] = np.asarray(u)[self.live]  # locked joints: nothing to actuate

    # -------------------------------------------------------------- state as the robot reports it
    def state(self):
        d = self.d
        q, dq = self.jq(), self.jdq()
        quat = d.qpos[self.fq + 3 : self.fq + 7].copy()
        gyro = d.qvel[self.fv + 3 : self.fv + 6].copy()  # free joint: angular velocity in the body (pelvis) frame
        return q, dq, gyro, quat

    def gyro_check(self) -> float:
        """|qvel[3:6] - pelvis angular velocity in pelvis frame (mj_objectVelocity, local)|."""
        d2 = copy.copy(self.d)  # after mj_step cvel is stale (pre-integration); recompute on a copy
        mujoco.mj_forward(self.m, d2)
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d2, mujoco.mjtObj.mjOBJ_XBODY, self.pelvis, v, 1)  # XBODY = body frame (BODY = inertial frame)
        return float(np.abs(v[:3] - d2.qvel[self.fv + 3 : self.fv + 6]).max())

    def root(self):
        return self.d.qpos[self.fq : self.fq + 3].copy(), self.d.qpos[self.fq + 3 : self.fq + 7].copy()

    def set_state(self, root_pos, root_quat, q, root_lin_w=None, root_ang_w=None, dq=None):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.fq : self.fq + 3] = root_pos
        d.qpos[self.fq + 3 : self.fq + 7] = root_quat
        d.qpos[self.qadr] = np.asarray(q)[self.live]
        if root_lin_w is not None:
            d.qvel[self.fv : self.fv + 3] = root_lin_w  # free joint linear velocity: world frame
        if root_ang_w is not None:
            d.qvel[self.fv + 3 : self.fv + 6] = quat_to_mat(root_quat).T @ np.asarray(root_ang_w)  # body frame
        if dq is not None:
            d.qvel[self.dadr] = np.asarray(dq)[self.live]
        mujoco.mj_forward(self.m, d)

    def foot_clearance(self) -> float:
        """Lowest point of the ankle-roll-link collision geoms (z)."""
        m, d = self.m, self.d
        low = np.inf
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if "ankle_roll" not in short(m.body(m.geom_bodyid[g]).name):
                continue
            r = m.geom_size[g, 0]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                low = min(low, d.geom_xpos[g, 2] - r)
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g, 1]
                low = min(low, d.geom_xpos[g, 2] - abs(ax[2]) - r)
        return float(low)

    def place_on_ground(self) -> float:
        dz = -self.foot_clearance()
        self.d.qpos[self.fq + 2] += dz
        mujoco.mj_forward(self.m, self.d)
        return dz


def rms(x) -> float:
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")


def rms_ex_wrp(err) -> float:
    """Joint RMSE over the 27 joints that are not WRP (waist roll/pitch), for locked vs unlocked comparisons."""
    e = np.asarray(err)
    return rms(np.delete(e, list(WRP), axis=1)) if e.size else float("nan")


def make_imu(rob: Robot, o: dict) -> ImuModel | None:
    """--imu-model / SM_IMU_MODEL=1 (default off): saturating gyro + gyro-only attitude, started at the current true pelvis
    quaternion. The caller integrates it every physics step (PDSim.imu or by hand) and reads the policy's gyro / quat from
    ImuModel.observe; physics, falls, tilt errors in the reports stay on the TRUE state."""
    if not o.get("imu_model", imu_model_from_env()):
        return None
    return ImuModel(rob.root()[1])


def with_effort(cfg: DeployConfig, hip_roll_effort: float | None) -> DeployConfig:
    """Deploy config with the hip-roll effort limit replaced (used by the core's torque clamp and the simulated motor)."""
    if hip_roll_effort is None:
        return cfg
    eff = cfg.effort_limit.copy()
    eff[[i for i, n in enumerate(cfg.joint_names) if "hip_roll" in n]] = hip_roll_effort
    return dataclasses.replace(cfg, effort_limit=eff)


def clip_segments(raw: dict) -> list[tuple[str, int, int]] | None:
    """Frame segments of a combo clip (segment_* keys written by make_combo_clip.py, copied by the exporter), else None."""
    if "segment_names" not in raw:
        return None
    return [(str(n), int(a), int(b)) for n, a, b in zip(raw["segment_names"], raw["segment_start"], raw["segment_end"])]


def safety(o: dict) -> SafetyCfg:
    """SafetyCfg from the run options; anything not given keeps the current core default."""
    kw = {}
    for k_opt, k_cfg in (("soft", "clamp_soft_limits"), ("torque", "clamp_torque"), ("factor", "torque_clamp_factor"), ("max_vel_frac", "max_vel_frac"), ("max_abs_action", "max_abs_action")):
        if o.get(k_opt) is not None:
            kw[k_cfg] = o[k_opt]
    return SafetyCfg(**kw)


class StepStats:
    """Per policy step: raw action size, sampled |dq|/velocity_limit (what the core's abort check sees), clamped joints."""

    def __init__(self, cfg: DeployConfig, segments: list[tuple[str, int, int]] | None = None):
        self.cfg = cfg
        self.amax, self.vfrac, self.vjoint, self.clamped = [], [], [], []
        self.segments = segments  # (name, start, end) frame ranges of a combo clip (make_combo_clip.py), else None
        self.frame, self.terr, self.jmse = [], [], []  # per policy step (mark): reference frame at the step, tilt error [rad], joint MSE
        self.wrist = [i for i, n in enumerate(cfg.joint_names) if "wrist" in n]
        self.a_wrp, self.tau_wrp = [], []  # raw actions 13/14 and |kp (q_t - q) - kd dq| / effort the PD would ask of them

    def add(self, dq, r, q=None) -> None:
        c = self.cfg
        v = np.abs(np.asarray(dq)) / c.velocity_limit
        w = list(WRP)
        self.a_wrp.append(np.asarray(r.action)[w])
        if q is not None:
            self.tau_wrp.append(np.abs(c.kp[w] * (r.q_target[w] - np.asarray(q)[w]) - c.kd[w] * np.asarray(dq)[w]) / c.effort_limit[w])
        self.amax.append(float(np.abs(r.action).max()))
        self.vfrac.append(float(v.max()))
        self.vjoint.append(int(np.argmax(v)))
        raw = r.action * c.action_scale + c.default_joint_pos
        self.clamped.append(np.abs(r.q_target - raw) > 1e-9)

    def mark(self, frame: int, tilt_err: float, jmse: float | None = None) -> None:
        """Once per policy step (with add): the reference frame the step started at, tilt error vs the reference, joint MSE."""
        self.frame.append(int(frame))
        self.terr.append(float(tilt_err))
        self.jmse.append(np.nan if jmse is None else float(jmse))

    def segment_summary(self) -> dict:
        n = min(len(self.amax), len(self.frame))
        a, v, f = np.array(self.amax[:n]), np.array(self.vfrac[:n]), np.array(self.frame[:n])
        te, je, vj = np.array(self.terr[:n]), np.array(self.jmse[:n]), np.array(self.vjoint[:n])
        out = {}
        for name, s0, s1 in self.segments:
            m = (f >= s0) & (f < s1)
            if not m.any():
                out[name] = {"steps": 0}
                continue
            i = int(np.argmax(np.where(m, v, -1)))
            out[name] = {"steps": int(m.sum()), "max_abs_a": float(a[m].max()), "max_vfrac": float(v[m].max()), "max_vfrac_joint": self.cfg.joint_names[vj[i]],
                         "max_tilt_err_deg": float(np.degrees(te[m].max())),
                         "rmse": float(np.sqrt(np.nanmean(je[m]))) if np.isfinite(je[m]).any() else None,
                         "stage_trips": {s: int(((v[m] > vt) | (a[m] > at)).sum()) for s, (vt, at) in STAGES.items()}}
        return out

    def summary(self) -> dict:
        if not self.amax:
            return {}
        a, v, cl = np.array(self.amax), np.array(self.vfrac), np.array(self.clamped)
        names = self.cfg.joint_names
        per = cl.mean(0)
        return {
            "max_abs_a": float(a.max()), "p99_abs_a": float(np.percentile(a, 99)),
            "n_a_gt10": int((a > 10).sum()), "n_a_gt15": int((a > 15).sum()), "policy_steps": len(a),
            "max_vfrac": float(v.max()), "max_vfrac_joint": names[self.vjoint[int(np.argmax(v))]],
            "stage_trips": {s: int(((v > vt) | (a > at)).sum()) for s, (vt, at) in STAGES.items()},
            "n_clamped_mean": float(cl.sum(1).mean()), "frac_steps_any_clamp": float(cl.any(1).mean()),
            "wrist_clamp_frac_any": float(cl[:, self.wrist].any(1).mean()), "wrist_clamp_frac_max_joint": float(per[self.wrist].max()),
            "clamp_frac_by_joint": {names[j]: round(float(per[j]), 4) for j in np.nonzero(per)[0]},
            **self._wrp(),
            **({"segments": self.segment_summary()} if self.segments and self.frame else {}),
        }

    def _wrp(self) -> dict:
        aw = np.abs(np.array(self.a_wrp))
        out = {"wrp_abs_a_max": aw.max(0).tolist(), "wrp_abs_a_mean": aw.mean(0).tolist(), "wrp_abs_a_p99": np.percentile(aw, 99, axis=0).tolist(),
               "wrp_q_target_max_rad": (aw.max(0) * self.cfg.action_scale[list(WRP)]).tolist()}
        if self.tau_wrp:
            t = np.array(self.tau_wrp)
            out |= {"wrp_tau_req_ratio_max": t.max(0).tolist(), "wrp_frac_tau_req_gt1": (t > 1.0).mean(0).tolist()}
        return out


# ============================================================================================ G1


def g1_run(ckpt: str, clip_name: str, o: dict) -> dict:
    cfg, clip, raw = load_cfg(ckpt), load_clip(clip_name), load_clip_raw(clip_name)
    m = load_model(TRAIN_XML, o.get("lock", False))
    assert abs(m.opt.timestep - 0.005) < 1e-12
    rob = Robot(m, cfg.joint_names)
    # Actuator gains in the dumped model must be the deploy-config gains.
    kp_m, kd_m = m.actuator_gainprm[rob.act, 0], -m.actuator_biasprm[rob.act, 2]
    gain_err = float(max(np.abs(kp_m - cfg.kp[rob.live]).max(), np.abs(kd_m - cfg.kd[rob.live]).max()))
    q0 = np.clip(raw["joint_pos"][0].astype(np.float64), cfg.soft_lower, cfg.soft_upper)  # as _write_reference_state_to_sim
    rob.set_state(raw["root_pos"][0], raw["root_quat_wxyz"][0], q0, raw["root_lin_vel_w"][0], raw["root_ang_vel_w"][0], raw["joint_vel"][0])
    rec = Recorder(load_policy(ckpt))
    core = DeployCore(cfg, rec, clip, safety(o))
    core.reset(0)
    imu = make_imu(rob, o)
    stats = StepStats(cfg, clip_segments(raw))
    T = clip.num_frames
    qs, acts, aborts, gyro_err = [], [], [], 0.0
    qs.append(rob.d.qpos.copy())
    fail_step, obs0, goal0, max_tilt, max_tilt_err = -1, None, None, 0.0, 0.0
    for k in range(T + 5):
        q, dq, gyro, quat = rob.state()
        gyro_err = max(gyro_err, rob.gyro_check())
        if imu is not None:
            gyro, quat = imu.observe(gyro, quat, core.frame)
        r = core.step(q, dq, gyro, quat)
        stats.add(dq, r, q)
        if k == 0:
            obs0, goal0 = rec.obs, rec.goal
        acts.append(r.action)
        if r.abort:
            aborts.append((k, r.abort))
        rob.set_ctrl(r.q_target)
        for _ in range(4):
            if imu is not None:
                imu.integrate(rob.d.qvel[rob.fv + 3 : rob.fv + 6], m.opt.timestep)
            mujoco.mj_step(m, rob.d)
        qs.append(rob.d.qpos.copy())
        f = min(r.frame, T - 1)
        z = rob.d.qpos[rob.fq + 2]
        gz_ref = clip.proj_grav[f][2]
        gz = projected_gravity(rob.d.qpos[rob.fq + 3 : rob.fq + 7])[2]
        max_tilt = max(max_tilt, tilt_of(rob.d.qpos[rob.fq + 3 : rob.fq + 7]))
        g_r = projected_gravity(rob.d.qpos[rob.fq + 3 : rob.fq + 7])
        te = float(np.arccos(np.clip(np.dot(g_r, clip.proj_grav[f]) / (np.linalg.norm(clip.proj_grav[f]) + 1e-9), -1, 1)))
        max_tilt_err = max(max_tilt_err, te)
        stats.mark(r.frame - 1, te, float(np.mean((rob.jq() - clip.joint_pos[f]) ** 2)))
        if abs(raw["root_pos"][f][2] - z) > TRAIN_HEIGHT_DEV or abs(gz_ref - gz) > TRAIN_TILT_DEV:
            fail_step = k + 1
            break
        if r.done:
            break
    qs = np.array(qs)
    n = len(qs)
    jq = np.array([rob.jq(x) for x in qs])
    jerr = jq - clip.joint_pos[np.minimum(np.arange(n), T - 1)]
    return {
        "clip": clip_name, "steps": n - 1, "fail_step": fail_step, "gain_err": gain_err, "gyro_qvel_vs_objvel": gyro_err,
        "track_rmse": rms(jerr[1:]), "track_rmse_ex_wrp": rms_ex_wrp(jerr[1:]), "max_tilt_deg": float(np.degrees(max_tilt)),
        "max_tilt_err_deg": float(np.degrees(max_tilt_err)), "aborts": aborts[:5], "n_aborts": len(aborts), "stats": stats.summary(),
        **(imu.summary() if imu is not None else {}),
        "_qpos": qs, "_act": np.array(acts), "_obs0": obs0, "_goal0": goal0, "_jq": jq,
    }


def g1_gate(ckpt: str, o: dict, clips=CLIPS, safe=SAFE, ref_prefix: str = "") -> dict:
    """clips / safe / ref_prefix: clip set, the clips the pass rule covers, reference file ref_<prefix><ckpt>_<p>.npz."""
    refs = {}
    for p in ("no-tf32", "tf32"):
        f = REPORTS / "sim2sim" / f"ref_{ref_prefix}{ckpt}_{p}.npz"
        if f.exists():
            refs[p] = dict(np.load(f))
    if "no-tf32" not in refs:
        raise FileNotFoundError(f"run scripts/deploy/sim2sim_ref.py first ({ckpt})")
    wc = coupling_from_env()
    for p, r in refs.items():  # G1 compares like with like: the reference must have the same waist coupling (key absent = off)
        rwc = tuple(float(x) for x in r["waist_coupling"]) if "waist_coupling" in r else None
        if (rwc is None) != (wc is None) or (wc is not None and not np.allclose(rwc, wc)):
            raise SystemExit(f"G1 {ckpt}: reference ref_{ref_prefix}{ckpt}_{p}.npz has waist coupling {rwc}, this run {wc}; "
                             f"re-run scripts/deploy/sim2sim_ref.py with the same {WAIST_COUPLING_ENV}")
    wr = waist_roll_from_env()
    wr_rng = None if wr is None else wr["range"]
    for p, r in refs.items():  # same for the waist-roll range (key absent = MJCF +-0.52)
        rwr = float(r["waist_roll_range"]) if "waist_roll_range" in r else None
        if (rwr is None) != (wr_rng is None) or (wr_rng is not None and not np.isclose(rwr, wr_rng)):
            raise SystemExit(f"G1 {ckpt}: reference ref_{ref_prefix}{ckpt}_{p}.npz has waist roll range {rwr}, this run {wr_rng}; "
                             f"re-run scripts/deploy/sim2sim_ref.py with the same {WAIST_ROLL_ENV} range")
    ref = refs["no-tf32"]
    clip_order = [str(c) for c in ref["clips"]]
    rows = []
    for c in clips:
        i = clip_order.index(c)
        s = g1_run(ckpt, c, o)
        rq = ref[f"{c}/robot_q"]
        clip = load_clip(c)
        T = clip.num_frames
        env_err = rq[:, 7:] - clip.joint_pos[np.minimum(np.arange(len(rq)), T - 1)]  # robot_q[:, 7:] = motor order
        env_rmse = rms(env_err[1:])
        env_fail = int(ref["fail_step"][i])
        sq = s["_qpos"]
        L = min(len(sq), len(rq))
        dq_rms = np.sqrt(np.mean((s["_jq"][:L] - rq[:L, 7:]) ** 2, axis=1))
        dxy = np.linalg.norm(sq[:L, :2] - rq[:L, :2], axis=1)
        bad = np.where((dq_rms > DIVERGE_Q_RMS) | (dxy > DIVERGE_XY))[0]
        div = int(bad[0]) if len(bad) else -1
        row = {
            "clip": c, "safe": c in safe, "frames": T,
            "env_fail_step": env_fail, "s2s_fail_step": s["fail_step"],
            "fail_agree": (env_fail >= 0) == (s["fail_step"] >= 0),
            "env_rmse": env_rmse, "s2s_rmse": s["track_rmse"], "rmse_ratio": s["track_rmse"] / env_rmse,
            "diverge_step": div, "diverge_s": div * 0.02 if div >= 0 else None,
            "traj_q_rms_mean": float(dq_rms.mean()), "traj_xy_final": float(dxy[-1]),
            "action_step1_absdiff": float(np.abs(s["_act"][0] - ref[f"{c}/action"][0]).max()),
            "n_aborts": s["n_aborts"], "aborts": s["aborts"], "stats": s["stats"],
            "gyro_qvel_vs_objvel": s["gyro_qvel_vs_objvel"], "gain_err": s["gain_err"],
            **{k: v for k, v in s.items() if k.startswith("imu_")},
        }
        row["obs_step1_absdiff"] = float(np.abs(s["_obs0"] - ref["obs0"][i]).max())
        row["goal_step1_absdiff"] = float(np.abs(s["_goal0"] - ref["goal0"][i]).max())
        if "tf32" in refs:  # intrinsic sensitivity: same env, TF32 vs fp32 matmuls
            r2 = refs["tf32"][f"{c}/robot_q"]
            L2 = min(len(r2), len(rq))
            d2 = np.sqrt(np.mean((r2[:L2, 7:] - rq[:L2, 7:]) ** 2, axis=1))
            dx2 = np.linalg.norm(r2[:L2, :2] - rq[:L2, :2], axis=1)
            b2 = np.where((d2 > DIVERGE_Q_RMS) | (dx2 > DIVERGE_XY))[0]
            row["env_tf32_vs_fp32_diverge_step"] = int(b2[0]) if len(b2) else -1
        rows.append(row)
        print(f"  G1 {ckpt} {o} {c[:30]:30s} fail env {env_fail:4d} s2s {s['fail_step']:4d} | rmse env {env_rmse:.4f} s2s {s['track_rmse']:.4f} "
              f"({row['rmse_ratio']:.2f}x) | diverge {div} | clamp {s['stats']['n_clamped_mean']:.2f} wrist {s['stats']['wrist_clamp_frac_any']:.3f}", flush=True)
    safe = [r for r in rows if r["safe"]]
    passed = all(r["fail_agree"] for r in safe) and all(r["rmse_ratio"] <= 1.2 for r in safe)
    return {"opts": o, "rows": rows, "pass": passed,
            "criteria": "SAFE clips: same fail outcome as the fp32 training env and s2s joint RMSE <= 1.2 x env RMSE"}


# ============================================================================================ G2 / G3 physics


@lru_cache(maxsize=32)
def _unitree_base_cached(
    lock: bool,
    rough: str,
    fpatch: str,
    wc: tuple[float, float] | None,
    wr_key: tuple[float | None, float, float | None] | None,
    roughness_seed: int,
    ego_obs_tuple: tuple[ss.EgoSceneObstacle, ...] | None = None,
    rough_bounds: tuple[tuple[float, float], float, float] | None = None,
) -> mujoco.MjModel:
    m = load_model(
        UNITREE_XML,
        lock,
        actuator_model=True,
        roughness_seed=roughness_seed,
        ego_obstacles=ego_obs_tuple,
        rough_bounds=rough_bounds,
        roughness=rough,
        friction_patches=fpatch,
        waist_coupling=wc,
        waist_coupling_disabled=(wc is None),
    )
    m.opt.timestep = 0.001
    return m


def unitree_base(
    lock: bool = False,
    roughness_seed: int = 0,
    *,
    ego_obstacles: Sequence[ss.EgoSceneObstacle] | None = None,
    rough_bounds: tuple[tuple[float, float], float, float] | None = None,
    roughness: str | None = None,
    friction_patches: str | None = None,
    waist_coupling: tuple[float, float] | None = None,
    waist_coupling_disabled: bool = False,
    use_cache: bool = True,
) -> mujoco.MjModel:
    rough = (os.environ.get(ROUGHNESS_ENV, "flat") or "flat") if roughness is None else (roughness or "flat")
    fpatch = (os.environ.get(FRICTION_PATCHES_ENV, "none") or "none") if friction_patches is None else (friction_patches or "none")
    wc = None if waist_coupling_disabled else (waist_coupling if waist_coupling is not None else coupling_from_env())
    wr = waist_roll_from_env()
    wr_key = None if wr is None else (wr["range"], wr["damping"], wr["friction"])
    eff_seed = int(roughness_seed) if rough != "flat" else 0
    obs_tup = tuple(ego_obstacles) if ego_obstacles else None
    rb_key = rough_bounds if (rough != "flat" or fpatch != "none") else None
    if not use_cache:
        m = load_model(
            UNITREE_XML,
            bool(lock),
            actuator_model=True,
            roughness_seed=eff_seed,
            ego_obstacles=obs_tup,
            rough_bounds=rb_key,
            roughness=rough,
            friction_patches=fpatch,
            waist_coupling=wc,
            waist_coupling_disabled=(wc is None),
        )
        m.opt.timestep = 0.001
        return m
    return _unitree_base_cached(bool(lock), rough, fpatch, wc, wr_key, eff_seed, obs_tup, rb_key)


def unitree_model(
    extra_mass: float,
    friction: float | None,
    lock: bool = False,
    roughness_seed: int = 0,
    *,
    ego_obstacles: Sequence[ss.EgoSceneObstacle] | None = None,
    rough_bounds: tuple[tuple[float, float], float, float] | None = None,
    roughness: str | None = None,
    friction_patches: str | None = None,
    waist_coupling: tuple[float, float] | None = None,
    waist_coupling_disabled: bool = False,
    use_cache: bool = True,
) -> mujoco.MjModel:
    base = unitree_base(
        lock,
        roughness_seed=roughness_seed,
        ego_obstacles=ego_obstacles,
        rough_bounds=rough_bounds,
        roughness=roughness,
        friction_patches=friction_patches,
        waist_coupling=waist_coupling,
        waist_coupling_disabled=waist_coupling_disabled,
        use_cache=use_cache,
    )
    m = base if not use_cache else copy.deepcopy(base)
    if extra_mass:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        m0 = m.body_mass[b]
        m.body_mass[b] = m0 + extra_mass
        m.body_inertia[b] *= (m0 + extra_mass) / m0
    if friction is not None:
        # Whitelist ego_obs_* geoms so injected obstacles keep physical friction (§4.3.1(2))
        for gid in range(int(m.ngeom)):
            gn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").split("/")[-1]
            if not gn.startswith("ego_obs_"):
                m.geom_friction[gid, 0] = friction
    return m


class PeakTracker:
    """Per-joint max |dq| [rad/s] over the 1 kHz physics samples, with the reference frame and ms of each peak.

    With `thr` (DeployCore's abort threshold max_vel_frac * velocity_limit) it also counts the 1 kHz samples over it:
    `first_over` / `step_over` = (ms, frame, joint, dq) of the first such sample in the run / since the caller cleared
    step_over. DeployCore itself (sim gates AND the real runner, whose core.step runs in the 50 Hz policy loop on the latest
    lowstate) only checks the one sample per policy step, so a 1 kHz peak between two policy steps is missed there."""

    def __init__(self, names, thr=None):
        self.names = list(names)
        self.thr = None if thr is None else np.asarray(thr, float)
        self.reset()

    def reset(self) -> None:
        n = len(self.names)
        self.peak, self.frame, self.ms = np.zeros(n), np.full(n, -1), np.full(n, -1)
        self.n_over, self.first_over, self.step_over = 0, None, None

    def add(self, dq, frame: int, ms: int) -> None:
        dq = np.asarray(dq, float)
        a = np.abs(dq)
        up = a > self.peak
        if up.any():
            self.peak[up], self.frame[up], self.ms[up] = a[up], frame, ms
        if self.thr is not None:
            over = a > self.thr
            if over.any():
                j = int(np.argmax(np.where(over, a / self.thr, -1.0)))
                hit = (int(ms), int(frame), self.names[j], float(dq[j]))
                self.n_over += 1
                self.first_over = self.first_over or hit
                self.step_over = self.step_over or hit

    def summary(self, per_joint: bool = True) -> dict:
        kn = [i for i, n in enumerate(self.names) if "knee" in n]
        jk = max(kn, key=lambda i: self.peak[i]) if kn else int(np.argmax(self.peak))
        j = int(np.argmax(self.peak))
        out = {"knee_peak_1khz": float(self.peak[jk]), "knee_peak_1khz_joint": self.names[jk], "knee_peak_1khz_frame": int(self.frame[jk]),
               "peak_joint_1khz": [self.names[j], float(self.peak[j]), int(self.frame[j])],
               "vel_over_1khz_ms": self.n_over, "first_vel_over_1khz": self.first_over}
        if per_joint:
            out["dq_peak_1khz"] = {n: [round(float(p), 3), int(f)] for n, p, f in zip(self.names, self.peak, self.frame)}
        return out


class PDSim:
    """1 kHz PD on a torque-motor model; targets (and optional gains) become active `latency_ms` after they were sent.

    The PD torque is clipped to `effort` (the motor limit we assume); MuJoCo additionally clips it to the Unitree MJCF
    ctrlrange (counted in n_model_sat)."""

    def __init__(
        self,
        rob: Robot,
        cfg: DeployConfig,
        effort: np.ndarray,
        *,
        friction_patches: str | None = None,
    ):
        self.rob, self.cfg, self.effort = rob, cfg, effort
        self.kp, self.kd = cfg.kp.copy(), cfg.kd.copy()
        self.q_t = None
        self.pending: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
        self.ms = 0
        self.tau_prev = np.zeros(29)
        self.log_tau_ratio, self.log_tau = [], []
        self.ctrlrange = np.full(29, np.inf)
        self.ctrlrange[rob.live] = rob.m.actuator_ctrlrange[rob.act, 1]
        self.n_model_sat = np.zeros(29, int)
        self.vmax = 0.0  # max |dq| / velocity_limit at 1 kHz (recorded steps)
        self.frame = -1  # reference frame tag of the 1 kHz peaks; the caller sets it every policy step
        self.peaks = PeakTracker(cfg.joint_names)
        self.imu: ImuModel | None = None  # --imu-model: integrated with the body-frame pelvis rate before every physics step
        fpatch = (
            (os.environ.get(FRICTION_PATCHES_ENV, "none") or "none")
            if friction_patches is None
            else (friction_patches or "none")
        )
        self.patcher = gc.StepFrictionPatcher(rob.m, mode=fpatch) if fpatch != "none" else None

    def command(self, q_t, latency_ms: int, kp=None, kd=None):
        self.pending.append((self.ms + latency_ms, np.asarray(q_t, float).copy(), None if kp is None else np.asarray(kp, float).copy(), None if kd is None else np.asarray(kd, float).copy()))

    def step_ms(self, record=True):
        while self.pending and self.pending[0][0] <= self.ms:
            _, self.q_t, kp, kd = self.pending.pop(0)
            if kp is not None:
                self.kp, self.kd = kp, kd
        d = self.rob.d
        q, dq = self.rob.jq(), self.rob.jdq()
        tau_d = self.kp * (self.q_t - q) - self.kd * dq
        tau_d[self.rob.locked] = 0.0  # locked joints: no motor, no torque
        tau = np.clip(tau_d, -self.effort, self.effort)
        self.rob.set_ctrl(tau)
        if record:
            self.log_tau_ratio.append(np.abs(tau_d) / self.effort)
            self.log_tau.append(tau)
            self.n_model_sat += np.abs(tau) > self.ctrlrange + 1e-9
            self.vmax = max(self.vmax, float((np.abs(dq) / self.cfg.velocity_limit).max()))
            self.peaks.add(dq, self.frame, self.ms)
        self.tau_prev = tau
        if self.patcher is not None:
            self.patcher.step(d)
        if self.imu is not None:
            self.imu.integrate(d.qvel[self.rob.fv + 3 : self.rob.fv + 6], self.rob.m.opt.timestep)
        mujoco.mj_step(self.rob.m, d)
        self.ms += 1


def stand_gains(cfg: DeployConfig) -> tuple[np.ndarray, np.ndarray]:
    kp, kd = np.zeros(29), np.zeros(29)
    for i, n in enumerate(cfg.joint_names):
        if n.startswith(("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle")):
            j = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll").index(n.split("_", 1)[1].replace("_joint", ""))
            kp[i], kd[i] = STAND_LEG_KP[j], STAND_LEG_KD[j]
        elif n.startswith("waist"):
            kp[i], kd[i] = STAND_WAIST_KP, STAND_WAIST_KD
        else:
            kp[i], kd[i] = STAND_ARM_KP, STAND_ARM_KD
    return kp, kd


def fell(rob: Robot) -> bool:
    return rob.d.qpos[rob.fq + 2] < FALL_HEIGHT or tilt_of(rob.d.qpos[rob.fq + 3 : rob.fq + 7]) > FALL_TILT


def g2_run(o: dict) -> dict:
    ckpt, clip_name, lat, kps, mass, fric = o["ckpt"], o["clip"], o["lat"], o["kps"], o["mass"], o["fric"]
    settle_ms = o.get("settle_ms", 0)
    cfg = with_effort(load_cfg(ckpt), o.get("hr_effort"))
    clip, raw = load_clip(clip_name), load_clip_raw(clip_name)
    m = unitree_model(mass, fric, o.get("lock", False))
    rob = Robot(m, cfg.joint_names)
    pose0 = np.clip(clip.joint_pos[0], cfg.soft_lower, cfg.soft_upper)
    rob.set_state(raw["root_pos"][0], raw["root_quat_wxyz"][0], pose0)
    dz = rob.place_on_ground()
    sim = PDSim(rob, cfg, cfg.effort_limit)
    imu = sim.imu = make_imu(rob, o)
    kp = cfg.kp * kps
    sim.command(pose0, 0, kp, cfg.kd.copy())
    for _ in range(settle_ms):  # optional settle holding the frame-0 pose with the policy gains
        sim.step_ms(record=False)
    settle_fall = fell(rob)
    tilt_at_start = float(np.degrees(tilt_of(rob.d.qpos[rob.fq + 3 : rob.fq + 7])))
    sfg = safety(o)
    core = DeployCore(cfg, load_policy(ckpt), clip, sfg)
    core.reset(0)
    sim.peaks.thr = sfg.max_vel_frac * cfg.velocity_limit
    # vel_check_1khz: also abort on any 1 kHz sample over DeployCore's |dq| threshold (worst case over the sampling phase);
    # off = DeployCore's own check on the one sample per 50 Hz policy step, which is what the real runner does
    vel_1khz = bool(o.get("vel_check_1khz", os.environ.get(VEL_CHECK_1KHZ_ENV) == "1"))
    stats = StepStats(cfg, clip_segments(raw))
    T = clip.num_frames
    fall_step, aborts, jerr, lim_hits, steps, n_hard = -1, [], [], 0, 0, 0
    max_tilt, min_h, train_term, max_tilt_err = 0.0, 9.0, -1, 0.0
    near = 0.01
    while True:
        q, dq, gyro, quat = rob.state()
        if imu is not None:
            gyro, quat = imu.observe(gyro, quat, core.frame)
        r = core.step(q, dq, gyro, quat)
        stats.add(dq, r, q)
        q_send = r.q_target
        if o.get("hard_clip"):  # what a motor firmware that clips position targets to the joint range would do
            qc = np.clip(q_send, cfg.joint_lower, cfg.joint_upper)
            n_hard += int(np.any(qc != q_send))
            q_send = qc
        sim.command(q_send, lat)
        if r.abort:
            aborts.append((steps, r.abort))
        sim.frame, sim.peaks.step_over = r.frame - 1, None  # frame the step started at (StepStats.mark convention)
        for _ in range(20):
            sim.step_ms()
        if vel_1khz and sim.peaks.step_over and not r.abort:
            _, f1, jn, v1 = sim.peaks.step_over
            aborts.append((steps, f"joint velocity {jn} {v1:.1f} rad/s (1 kHz, frame {f1})"))
        steps += 1
        q = rob.jq()
        f = min(r.frame, T - 1)
        jerr.append(q - clip.joint_pos[f])
        lim_hits += int(np.any((q < rob.range[:, 0] + near) | (q > rob.range[:, 1] - near)))
        quat = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
        max_tilt, min_h = max(max_tilt, tilt_of(quat)), min(min_h, float(rob.d.qpos[rob.fq + 2]))
        g_r, g_ref = projected_gravity(quat), clip.proj_grav[f]
        te = float(np.arccos(np.clip(np.dot(g_r, g_ref) / (np.linalg.norm(g_r) * np.linalg.norm(g_ref) + 1e-9), -1, 1)))
        max_tilt_err = max(max_tilt_err, te)
        stats.mark(r.frame - 1, te, float(np.mean(jerr[-1] ** 2)))
        if train_term < 0:
            gz, gz_ref = projected_gravity(quat)[2], clip.proj_grav[f][2]
            if abs(raw["root_pos"][f][2] - rob.d.qpos[rob.fq + 2]) > TRAIN_HEIGHT_DEV or abs(gz - gz_ref) > TRAIN_TILT_DEV:
                train_term = steps
        if fell(rob):
            fall_step = steps
            break
        if r.done:
            break
    disp = rob.d.qpos[rob.fq : rob.fq + 2] - (raw["root_pos"][0][:2])  # pelvis xy travelled (start = frame-0 root xy)
    ref_disp = raw["root_pos"][min(steps, T - 1)][:2] - raw["root_pos"][0][:2]
    ratio = np.array(sim.log_tau_ratio)
    tau = np.abs(np.array(sim.log_tau))
    w = tau[lat : lat + 20]  # first policy target active (recording starts at the first policy step)
    first_abort = aborts[0] if aborts else None
    abort_fp = bool(aborts) and fall_step < 0  # we keep running the policy after an abort; FP = no fall followed
    worst_j = int(np.argmax(ratio.max(0)))
    return {
        **{k: v for k, v in o.items()}, "tilt_at_policy_start_deg": tilt_at_start,
        "place_dz": dz, "settle_fall": settle_fall, "steps": steps, "frames": T, "completed": fall_step < 0 and steps >= T - 1,
        "fall": fall_step >= 0, "fall_step": fall_step, "train_term_step": train_term,
        "max_tilt_deg": float(np.degrees(max_tilt)), "max_tilt_err_deg": float(np.degrees(max_tilt_err)), "min_height": min_h,
        "n_abort_steps": len(aborts), "first_abort": first_abort, "abort_reasons": sorted({" ".join(a[1].split(" ")[:2]) for a in aborts}),
        "abort_fp": abort_fp,
        "max_tau_ratio": float(ratio.max()), "worst_joint": cfg.joint_names[worst_j],
        "frac_tau_gt_0p9": float(np.mean(ratio.max(1) > 0.9)),
        "first_step_tau_max_Nm": float(w.max()), "first_step_tau_joint": cfg.joint_names[int(np.argmax(w.max(0)))],
        "first_step_tau_ratio_max": float((w / cfg.effort_limit).max()),
        "model_sat_ms": {cfg.joint_names[j]: int(sim.n_model_sat[j]) for j in np.nonzero(sim.n_model_sat)[0]},
        "joint_limit_hit_steps": lim_hits, "hard_clip_steps": n_hard, "vfrac_1khz_max": sim.vmax,
        "vel_check_1khz": vel_1khz, **sim.peaks.summary(), **(imu.summary() if imu is not None else {}),
        "track_rmse": rms(np.array(jerr)), "track_rmse_ex_wrp": rms_ex_wrp(np.array(jerr)), "stats": stats.summary(),
        "disp_xy": disp.tolist(), "ref_disp_xy": ref_disp.tolist(), "disp_err_m": float(np.linalg.norm(disp - ref_disp)),
    }


FULL = {"clips": CLIPS, "lat": G2_LATENCY_MS, "kps": G2_KP_SCALE, "mass": G2_EXTRA_MASS, "fric": G2_FRICTION}
NOM = {"clips": CLIPS, "lat": G2_LATENCY_MS, "kps": (1.0,), "mass": (0.0,), "fric": G2_FRICTION}
REC = "ckpt_0116000"
# key -> (description, run options, {ckpt: grid}); every variant also gets the SAFE-nominal pass rule
G2_VARIANTS = {
    "g2": ("core defaults (soft clamp off, torque clamp 1.5x effort), policy starts at rest", {}, {REC: FULL, "ckpt_0100000": NOM}),
    "g2_settle500": ("core defaults, 0.5 s settle holding frame 0 with training gains before the policy (as originally specified)", {"settle_ms": 500}, {REC: NOM, "ckpt_0100000": NOM}),
    "g2_hardclip": ("core defaults + targets clipped to the HARD joint range (firmware-clip hypothesis)", {"hard_clip": True},
                    {REC: {**NOM, "clips": SAFE, "lat": (0, 20)}}),
    "g2_hr88": ("core defaults, hip-roll effort 88 Nm (core torque clamp and simulated motor limit)", {"hr_effort": 88.0}, {REC: {**NOM, "kps": (1.0, 0.85)}}),
    "g2_f1.0": ("torque clamp factor 1.0", {"factor": 1.0}, {REC: NOM}),
    "g2_f0.5": ("torque clamp factor 0.5 (first hardware stages)", {"factor": 0.5}, {REC: NOM}),
    "g2_noclamp": ("no torque clamp (motor saturation only)", {"torque": False}, {REC: NOM}),
}


def g2_criteria(rows: list[dict]) -> dict:
    nom = [r for r in rows if r["kps"] == 1.0 and r["mass"] == 0.0 and r["clip"] in SAFE]
    crit = {
        "safe_nominal_falls": sum(r["fall"] for r in nom), "safe_nominal_runs": len(nom),
        "safe_nominal_abort_fp": sum(r["abort_fp"] for r in nom),
        "safe_nominal_min_frac_tau_ok": float(min(1 - r["frac_tau_gt_0p9"] for r in nom)) if nom else None,
    }
    crit["pass"] = bool(nom) and crit["safe_nominal_falls"] == 0 and crit["safe_nominal_abort_fp"] == 0 and crit["safe_nominal_min_frac_tau_ok"] >= 0.99
    return crit


def g2_all(ckpts, workers: int, keys, lock: bool = False) -> dict[str, dict]:
    jobs = []
    for key in keys:
        _, opts, grids = G2_VARIANTS[key]
        for c, g in grids.items():
            if c not in ckpts:
                continue
            jobs += [{"key": key, **opts, "lock": lock, "ckpt": c, "clip": cl, "lat": la, "kps": k, "mass": mm, "fric": fr}
                     for cl in g["clips"] for la in g["lat"] for k in g["kps"] for mm in g["mass"] for fr in g["fric"]]
    t0 = time.time()
    res = []
    with Pool(workers) as p:
        for i, r in enumerate(p.imap_unordered(g2_run, jobs, chunksize=1)):
            res.append(r)
            if (i + 1) % 50 == 0:
                print(f"  G2 {i + 1}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    out: dict[str, dict] = {c: {} for c in ckpts}
    for key in keys:
        for c in ckpts:
            rows = sorted([r for r in res if r["key"] == key and r["ckpt"] == c], key=lambda r: (CLIPS.index(r["clip"]), r["lat"], r["kps"], r["mass"], r["fric"]))
            if rows:
                out[c][key] = {"desc": G2_VARIANTS[key][0], "rows": rows, "criteria": g2_criteria(rows),
                               "pass_rule": "SAFE clips, kp 1.0, +0 kg, all simulated latencies, both frictions: 0 falls, 0 abort false positives, |tau|<=0.9 limit in >=99% of 1 kHz steps"}
                print(f"  {key} {c}: {out[c][key]['criteria']}", flush=True)
    return out


# ============================================================================================ G3


def g3_run(o: dict) -> dict:
    """q0 stand -> 4 s cosine interpolation to frame 0 (stand gains) -> 1 s HOLD -> POLICY (training gains, first target
    and gains switch together) -> END.

    support: "none" | "band" (gantry spring on the pelvis until the policy starts, re-engaged at END)
             | "feet" (pelvis band on throughout, feet loaded) | "air" (torso hung, feet ~5 cm above the ground, throughout)
    end:     "blend" (runner fix: from the last target with training gains, `blend_s` ramp of kp/kd to stand gains and of
             the target to the soft-clipped last-frame pose, target re-clamped to |kp(t)(q_cmd - q)| <= effort every
             `blend_dt_ms`, then stand-gain hold of that pose with the same clamp)
             | "switch_pose" (round-1 sim2sim: stand gains + soft-clipped last-frame pose at once)
             | "switch_last" (round-1 runner: stand gains at the last policy target at once)
    """
    ckpt, lat = o["ckpt"], o["lat"]
    clip_name = o.get("clip", IDLE)
    support, end = o.get("support", "band"), o.get("end", "blend")
    end_support = o.get("end_support", support != "none")
    blend_s, blend_dt, shape = o.get("blend_s", 1.0), o.get("blend_dt_ms", 2), o.get("blend_shape", "linear")
    cfg, clip = load_cfg(ckpt), load_clip(clip_name)
    m = unitree_model(0.0, None, o.get("lock", False))
    rob = Robot(m, cfg.joint_names)
    q0 = cfg.default_joint_pos.copy()
    rob.set_state(np.array([0.0, 0.0, 0.8]), np.array([1.0, 0, 0, 0]), q0)
    dz = rob.place_on_ground()
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    weight = float(m.body_subtreemass[0] * 9.81)
    if support == "air":
        rob.d.qpos[rob.fq + 2] += AIR_CLEARANCE
        mujoco.mj_forward(m, rob.d)
        band = {"on": True, "body": torso, "k": AIR_K, "d": AIR_D, "anchor": rob.d.xipos[torso].copy() + np.array([0, 0, weight / AIR_K])}
    else:
        band = {"on": support in ("band", "feet"), "body": rob.pelvis, "k": BAND_K, "d": BAND_D, "anchor": rob.d.qpos[rob.fq : rob.fq + 3].copy()}
    sim = PDSim(rob, cfg, cfg.effort_limit)
    imu = sim.imu = make_imu(rob, o)  # the real IMU integrates through stand / interp / HOLD as well
    skp, skd = stand_gains(cfg)
    pose0 = np.clip(clip.joint_pos[0], cfg.soft_lower, cfg.soft_upper)
    upright = True
    max_tilt, min_h = 0.0, 9.0
    tau_hist = []
    phase, fall_phase, tilt_end, fall_ms = "interp", None, {}, None
    v6 = np.zeros(6)

    def band_pv():
        if band["body"] == rob.pelvis:
            return rob.d.qpos[rob.fq : rob.fq + 3], rob.d.qvel[rob.fv : rob.fv + 3]
        mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_BODY, band["body"], v6, 0)  # COM frame, world orientation
        return rob.d.xipos[band["body"]], v6[3:]

    def run_ms(n):
        nonlocal upright, max_tilt, min_h, fall_phase, fall_ms
        for _ in range(n):
            rob.d.xfrc_applied[:, :3] = 0.0
            if band["on"]:  # gantry: 3-D spring-damper toward the anchor, applied at the body's COM
                p, v = band_pv()
                rob.d.xfrc_applied[band["body"], :3] = band["k"] * (band["anchor"] - p) - band["d"] * v
            sim.step_ms()
            if fall_ms is None and fell(rob):
                fall_ms = sim.ms
            tau_hist.append(sim.tau_prev.copy())
        quat = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
        max_tilt, min_h = max(max_tilt, tilt_of(quat)), min(min_h, float(rob.d.qpos[rob.fq + 2]))
        tilt_end[phase] = float(np.degrees(tilt_of(quat)))
        if fell(rob) and upright:
            upright, fall_phase = False, phase

    # stand -> interpolate 4 s -> HOLD 1 s (stand gains, 50 Hz target updates)
    sim.command(q0, 0, skp, skd)
    for k in range(200):
        sim.command(interpolate_pose(q0, pose0, (k + 1) * 0.02, 4.0), 0)
        run_ms(20)
    phase = "hold"
    n_ramp = round(o.get("hold_ramp_s", 0.0) / 0.02)  # optional: ramp stand -> training gains over the end of HOLD
    for k in range(50):
        if k >= 50 - n_ramp:
            s = (k - (50 - n_ramp) + 1) / n_ramp
            sim.command(pose0, 0, (1 - s) * skp + s * cfg.kp, (1 - s) * skd + s * cfg.kd)
        else:
            sim.command(pose0, 0)
        run_ms(20)
    phase = "policy"
    if support == "band":
        band["on"] = False  # gantry slackened when the policy takes over
    s_start = sim.ms
    core = DeployCore(cfg, load_policy(ckpt), clip, safety(o))
    core.reset(0)
    stats = StepStats(cfg, clip_segments(load_clip_raw(clip_name)))
    T = clip.num_frames
    aborts, steps, wraps = [], 0, 0
    loop_s = o.get("loop_s")
    total = round(loop_s / 0.02) if loop_s else None
    q_last = pose0
    max_tilt_err = 0.0
    p0 = rob.d.qpos[rob.fq : rob.fq + 2].copy()
    while upright:
        q, dq, gyro, quat = rob.state()
        g_ref = clip.proj_grav[min(core.frame, T - 1)]  # what DeployCore's tilt abort compares with
        te = float(np.arccos(np.clip(np.dot(projected_gravity(quat), g_ref) / (np.linalg.norm(g_ref) + 1e-9), -1, 1)))
        max_tilt_err = max(max_tilt_err, te)
        stats.mark(core.frame, te)
        if imu is not None:
            gyro, quat = imu.observe(gyro, quat, core.frame)
        r = core.step(q, dq, gyro, quat)
        stats.add(dq, r, q)
        if steps == 0:
            sim.command(r.q_target, lat, cfg.kp, cfg.kd)  # gains switch together with the first policy target
        else:
            sim.command(r.q_target, lat)
        q_last = r.q_target.copy()
        if r.abort:
            aborts.append((steps, r.abort))
        run_ms(20)
        steps += 1
        if total is not None and steps >= total:
            break
        if r.done:
            if total is None:
                break
            wraps += 1
            core.frame = 0  # loop clip: keep history / last action, restart the goal table
    s_end = sim.ms
    policy_disp = (rob.d.qpos[rob.fq : rob.fq + 2] - p0).tolist()
    # ---- END
    phase = "end"
    if end_support:
        band["on"] = True
        if band["body"] == rob.pelvis:
            band["anchor"][:2] = rob.d.qpos[rob.fq : rob.fq + 2]
    else:
        band["on"] = False
    hold = np.clip(clip.joint_pos[T - 1], cfg.soft_lower, cfg.soft_upper)
    eff = cfg.effort_limit
    blend_end_ms = s_end
    if upright:
        if end == "blend":
            n = round(blend_s * 1000 / blend_dt)
            for i in range(1, n + 1):
                s = i / n
                sq = s if shape == "linear" else 0.5 - 0.5 * np.cos(np.pi * s)
                kp_t, kd_t = (1 - s) * cfg.kp + s * skp, (1 - s) * cfg.kd + s * skd
                q = rob.jq()
                q_cmd = np.clip(q_last + sq * (hold - q_last), q - eff / kp_t, q + eff / kp_t)
                sim.command(q_cmd, o.get("blend_lat", lat), kp_t, kd_t)
                run_ms(blend_dt)
                if not upright:
                    break
            blend_end_ms = sim.ms
            phase = "end_hold"
            for _ in range(100):  # 2 s stand-gain hold, same effort clamp at 50 Hz
                if not upright:
                    break
                q = rob.jq()
                sim.command(np.clip(hold, q - eff / skp, q + eff / skp), o.get("blend_lat", lat))
                run_ms(20)
        else:
            sim.pending.clear()
            sim.command(hold if end == "switch_pose" else q_last, 0, skp, skd)
            phase = "end_hold"
            run_ms(3000)
    tau = np.array(tau_hist)
    jump = np.abs(np.diff(tau, axis=0, prepend=tau[:1]))

    def win(a, b):
        a, b = max(a, 0), min(b, len(jump))
        if b <= a:
            return None, ""
        seg = jump[a:b]
        return float(seg.max()), cfg.joint_names[int(np.argmax(seg.max(0)))]

    j_start, jn_start = win(s_start - 1, s_start + lat + 40)
    # END window starts after the last policy target became active (sent at s_end - 20, active lat ms later), except for the
    # immediate switches, which drop that pending target. tau index t = torque applied in ms t; jump[t] = |tau[t] - tau[t-1]|.
    e0 = s_end if end != "blend" else max(s_end, s_end - 20 + lat + 1)
    bl = o.get("blend_lat", lat)
    j_end, jn_end = win(e0, s_end + max(lat, bl) + 40)
    j_blend, jn_blend = win(e0, blend_end_ms + bl + 20)
    j_after, jn_after = win(blend_end_ms + bl + 20, len(jump))
    steady = jump[s_start + 500 : s_end - 100] if s_end - s_start > 700 else jump[s_start:s_end]
    w = np.abs(tau[s_start + lat : s_start + lat + 20])
    pre = np.abs(tau[s_start - 20 : s_start])
    eb = np.abs(tau[s_end:blend_end_ms + lat]) if blend_end_ms > s_end else np.zeros((1, 29))
    return {
        **o, "place_dz": dz, "clip": clip_name, "support": support, "end": end, "end_support": end_support,
        "upright": upright, "fall_phase": fall_phase, "fall_time_s": fall_ms / 1000 if fall_ms else None,
        "tilt_at_phase_end_deg": tilt_end, "max_tilt_deg": float(np.degrees(max_tilt)), "min_height": min_h,
        "policy_steps": steps, "clip_wraps": wraps, "n_abort_steps": len(aborts), "first_abort": aborts[0] if aborts else None,
        "max_tilt_err_policy_deg": float(np.degrees(max_tilt_err)), "policy_disp_xy": policy_disp, "completed": upright and steps >= T - 1,
        "max_tau_jump_interp_Nm_per_ms": float(jump[1:s_start].max()) if s_start > 1 else None,
        "jump_policy_start": j_start, "jump_policy_start_joint": jn_start,
        "jump_end_switch": j_end, "jump_end_switch_joint": jn_end,
        "jump_end_blend_whole": j_blend, "jump_end_blend_whole_joint": jn_blend,
        "jump_after_blend": j_after, "jump_after_blend_joint": jn_after,
        "max_tau_jump_policy_steady_Nm_per_ms": float(steady.max()) if len(steady) else None,
        "p99_tau_jump_policy_steady_Nm_per_ms": float(np.percentile(steady.max(1), 99)) if len(steady) else None,
        "hold_tau_max_Nm": float(pre.max()) if len(pre) else None,
        "first_step_tau_max_Nm": float(w.max()) if len(w) else None, "first_step_tau_joint": cfg.joint_names[int(np.argmax(w.max(0)))] if len(w) else "",
        "first_step_tau_ratio_max": float((w / eff).max()) if len(w) else None,
        "max_tau_ratio_policy": float((np.abs(tau[s_start:s_end]) / eff).max()) if s_end > s_start else None,
        "max_tau_ratio_end_blend": float((eb / eff).max()), "vfrac_1khz_max_all": sim.vmax,
        "stats": stats.summary(), **(imu.summary() if imu is not None else {}),
    }


def g3_jobs(ckpts, rec_only: bool = True) -> list[dict]:
    jobs = []
    for c in ckpts:
        if rec_only and c != REC:
            continue
        b = {"ckpt": c}
        for f in (1.5, 1.0, 0.5):
            for la in (0, 20):
                jobs.append({**b, "tag": "main", "factor": f, "lat": la})
        for la in (0, 20):
            jobs.append({**b, "tag": "cosine", "factor": 1.5, "lat": la, "blend_shape": "cosine"})
            jobs.append({**b, "tag": "switch_pose", "factor": 1.5, "lat": la, "end": "switch_pose"})
            jobs.append({**b, "tag": "switch_last", "factor": 1.5, "lat": la, "end": "switch_last"})
            jobs.append({**b, "tag": "loop60", "factor": 1.5, "lat": la, "loop_s": 60.0})
        jobs.append({**b, "tag": "blend_unsupported_end", "factor": 1.5, "lat": 0, "end_support": False})
        for la in (0, 20):  # proposal (not in the runner): ramp stand -> training gains during the last 1 s of HOLD
            jobs.append({**b, "tag": "start_ramp", "factor": 1.5, "lat": la, "hold_ramp_s": 1.0})
        # END-blend commands come from the 500 Hz command thread (fresh state, ~2 ms), not the 20 ms-delayed policy path
        for la in (0, 20):
            jobs.append({**b, "tag": "blend_lat2", "factor": 1.5, "lat": la, "blend_lat": 2})
        jobs.append({**b, "tag": "blend_lat2_air", "clip": "idle_loop_002__A060", "support": "air", "factor": 0.5, "lat": 20, "blend_lat": 2})
        # staged abort thresholds, with the abort config actually in the core
        for clip in SAFE:
            for la in (0, 20):
                for sup, stage in (("air", "air/feet"), ("feet", "air/feet"), ("band", "slack")):
                    vt, at = STAGES[stage]
                    for f in ((0.5, 1.5) if la == 0 else (0.5,)):
                        jobs.append({**b, "tag": f"stage_{sup}", "clip": clip, "support": sup, "factor": f, "lat": la, "max_vel_frac": vt, "max_abs_action": at})
    return jobs


def g3_gate(ckpts, workers: int, lock: bool = False) -> dict[str, list]:
    jobs = [{**j, "lock": lock} for j in g3_jobs(ckpts, rec_only=not lock)]  # locked: every ckpt given
    t0 = time.time()
    res = []
    with Pool(min(workers, len(jobs))) as p:
        for r in p.imap_unordered(g3_run, jobs, chunksize=1):
            res.append(r)
            print(f"  G3 [{time.time() - t0:.0f} s] {r['tag']} {r['clip'][:20]} {r['support']} f{r['factor']} lat {r['lat']} upright {r['upright']} ({r['fall_phase']}) tilt {r['max_tilt_deg']:.1f} "
                  f"start {fmt(r['jump_policy_start'], 1)} ({r['jump_policy_start_joint']}) end {fmt(r['jump_end_switch'], 1)} ({r['jump_end_switch_joint']}) blend {fmt(r['jump_end_blend_whole'], 1)} "
                  f"first tau {fmt(r['first_step_tau_max_Nm'], 1)} aborts {r['n_abort_steps']} {r['first_abort']}", flush=True)
    key = lambda r: (r["tag"], r["clip"], r["support"], -r["factor"], r["lat"])
    return {c: sorted([r for r in res if r["ckpt"] == c], key=key) for c in ckpts}


# ============================================================================================ locked waist (G1 29dof, waist locked)
# Same policy (29 actions), model with waist roll/pitch welded at 0 (load_model(lock=True)); actions 13/14 are computed by
# the core as usual but never applied; q = dq = 0 is reported for them, as the real lowstate does. Every locked run has an
# unlocked twin with identical settings, so RMSE ratios compare like with like (RMSE over the other 27 joints).

LW_CKPTS = ("ckpt_0116000", "ckpt_0100000", "ckpt_0140000", "ckpt_0144000")
LW_LAT = (0, 10, 20)
LW_ROBUST = ((0.85, 0.0), (1.15, 0.0), (1.0, 1.8), (0.85, 1.8), (1.15, 1.8))  # (kp scale, extra torso mass)


def lw_g1_run(o: dict) -> dict:
    s = g1_run(o["ckpt"], o["clip"], o)
    return {**{k: v for k, v in s.items() if not k.startswith("_")}, "ckpt": o["ckpt"], "lock": o["lock"],
            "fall": s["fail_step"] >= 0, "abort_fp": s["n_aborts"] > 0 and s["fail_step"] < 0}


def lw_eval(ckpts, workers: int, phase: str) -> dict:
    g1, g2 = [], []
    for c in ckpts:
        for lock in (False, True):
            if phase == "nominal":
                g1 += [{"ckpt": c, "clip": cl, "lock": lock} for cl in CLIPS]
                g2 += [{"key": "lw", "ckpt": c, "clip": cl, "lat": la, "kps": 1.0, "mass": 0.0, "fric": fr, "lock": lock}
                       for cl in CLIPS for la in LW_LAT for fr in G2_FRICTION]
            else:
                g2 += [{"key": "lw", "ckpt": c, "clip": cl, "lat": la, "kps": k, "mass": mm, "fric": fr, "lock": lock}
                       for (k, mm) in LW_ROBUST for cl in CLIPS for la in LW_LAT for fr in G2_FRICTION]
    t0 = time.time()
    with Pool(workers) as p:
        r1 = list(p.imap_unordered(lw_g1_run, g1, chunksize=1)) if g1 else []
        print(f"  LW G1 {len(r1)} runs ({time.time() - t0:.0f} s)", flush=True)
        r2 = []
        for i, r in enumerate(p.imap_unordered(g2_run, g2, chunksize=1)):
            r2.append(r)
            if (i + 1) % 100 == 0:
                print(f"  LW G2 {i + 1}/{len(g2)} ({time.time() - t0:.0f} s)", flush=True)
    return {"g1": r1, "g2": r2}


def lw_summary(rows: list[dict], clips=SAFE) -> dict:
    """Aggregate over rows of `clips`: falls, abort false positives, RMSE (27 joints), max tilt, torque saturation, |a| 13/14."""
    rs = [r for r in rows if r["clip"] in clips]
    if not rs:
        return {}
    st = [r["stats"] for r in rs]
    out = {"runs": len(rs), "falls": sum(r["fall"] for r in rs), "abort_fp": sum(r["abort_fp"] for r in rs),
           "rmse_ex_wrp": _mean([r["track_rmse_ex_wrp"] for r in rs]), "rmse_all": _mean([r["track_rmse"] for r in rs]),
           "max_tilt_deg": max(r["max_tilt_deg"] for r in rs), "max_tilt_err_deg": max(r["max_tilt_err_deg"] for r in rs),
           "wrp_abs_a_max": max(max(s["wrp_abs_a_max"]) for s in st), "wrp_abs_a_mean": _mean([float(np.mean(s["wrp_abs_a_mean"])) for s in st]),
           "max_abs_a": max(s["max_abs_a"] for s in st)}
    if "frac_tau_gt_0p9" in rs[0]:
        out |= {"max_tau_ratio": max(r["max_tau_ratio"] for r in rs), "min_frac_tau_ok": min(1 - r["frac_tau_gt_0p9"] for r in rs),
                "model_sat_ms": sum(sum(r["model_sat_ms"].values()) for r in rs)}
    return out


# ============================================================================================ abort margins on the training env


def ref_margins(ckpt: str) -> dict:
    """|a| and finite-difference |dq|/velocity_limit along the deterministic fp32 training-env rollouts (sim2sim_ref.py)."""
    f = REPORTS / "sim2sim" / f"ref_{ckpt}_no-tf32.npz"
    if not f.exists():
        return {}
    ref, cfg = dict(np.load(f)), load_cfg(ckpt)
    rows = []
    for c in CLIPS:
        a = np.abs(ref[f"{c}/action"]).max(1)
        q = ref[f"{c}/robot_q"][:, 7:]
        v = (np.abs(np.diff(q, axis=0)) / 0.02 / cfg.velocity_limit).max(1)
        rows.append({"clip": c, "safe": c in SAFE, "steps": len(a), "max_abs_a": float(a.max()), "n_a_gt10": int((a > 10).sum()), "n_a_gt15": int((a > 15).sum()),
                     "max_vfrac_fd": float(v.max()), "stage_trips": {s: int(((v[: len(a)] > vt) | (a > at)).sum()) for s, (vt, at) in STAGES.items()}})
    return {"rows": rows, "note": "dq from 50 Hz finite differences of the env joint positions (a lower bound on the sampled |dq|)"}


# ============================================================================================ arbitrary clip sets (--clips)
# Gates for clips outside the built-in SAFE/HARDER set, results in their own report (sim2sim_<tag>_<ckpt>.json, SIM2SIM_<tag>.md):
#   g1   training MJCF vs training-env rollouts ref_<tag>_<ckpt>_<tf32|no-tf32>.npz (sim2sim_ref.py --clips ... --out ...),
#        core defaults and the runner's 'slack' profile
#   g2   Unitree MJCF, at rest on the ground, latency 0/10/20 ms x mu 0.6/1.0, nominal + CLIPSET_ROBUST (kp scale, torso mass),
#        for each runner stage profile in PROFILES
#   g3   runner protocol: stand -> 4 s interp -> 1 s HOLD under the gantry -> POLICY (gantry slack) -> END blend (commands at 2 ms)
#        under the gantry, latency 0/10/20 ms, each profile
# Pass rule per clip (gate_clip): G1 same fail outcome as the env, RMSE <= 1.2 x env; 'slack' G2 nominal + G3: 0 falls, 0 aborts;
# slack margins (threshold / max seen over G2 nominal + G3, sampled 50 Hz state as the core checks) >= 1.2 for |a|, dq/vlim and
# the core tilt-error abort.

# Runner --stage profiles (scripts/deploy/g1_runner.py STAGES; 'ground' = DeployCore defaults); keep in sync.
PROFILES = {"slack": {"max_vel_frac": 0.5, "max_abs_action": 15.0, "factor": 1.0},
            "ground": {"max_vel_frac": 0.8, "max_abs_action": 50.0, "factor": 1.5}}
CLIPSET_LAT = (0, 10, 20)
STAGE_OF_PROFILE = {"slack": "slack"}  # STAGES entry with the same thresholds as the profile (trip counts per segment)
CLIPSET_ROBUST = ((1.0, 0.0), (0.85, 0.0), (1.15, 0.0), (1.0, 1.8), (0.85, 1.8), (1.15, 1.8))  # (kp scale, extra torso mass); first = nominal
MARGIN_MIN = 1.2


def clipset_gates(ckpt: str, clips, tag: str, workers: int, cmds: set, res: dict) -> dict:
    clips = tuple(clips)
    res.update({"ckpt": ckpt, "clips": list(clips), "tag": tag, "profiles": PROFILES, "tilt_abort_deg": float(np.degrees(SafetyCfg().max_tilt_err))})
    if "g1" in cmds:
        for prof in ("ground", "slack"):
            o = {k: v for k, v in PROFILES[prof].items()}
            res[f"g1_{prof}"] = g1_gate(ckpt, o, clips, clips, f"{tag}_")
    jobs2, jobs3 = [], []
    for prof, po in PROFILES.items():
        for cl in clips:
            for la in CLIPSET_LAT:
                if "g2" in cmds:
                    jobs2 += [{"key": prof, **po, "ckpt": ckpt, "clip": cl, "lat": la, "kps": k, "mass": mm, "fric": fr}
                              for (k, mm) in CLIPSET_ROBUST for fr in G2_FRICTION]
                if "g3" in cmds:
                    jobs3.append({"tag": prof, **po, "ckpt": ckpt, "clip": cl, "lat": la, "support": "band", "end": "blend", "blend_lat": 2})
    t0 = time.time()
    with Pool(workers) as p:
        if jobs3:
            r3 = list(p.imap_unordered(g3_run, jobs3, chunksize=1))
            res["g3"] = sorted(r3, key=lambda r: (r["tag"], clips.index(r["clip"]), r["lat"]))
            print(f"  clipset G3 {len(r3)} runs ({time.time() - t0:.0f} s)", flush=True)
        if jobs2:
            r2 = []
            for i, r in enumerate(p.imap_unordered(g2_run, jobs2, chunksize=1)):
                r2.append(r)
                if (i + 1) % 50 == 0:
                    print(f"  clipset G2 {i + 1}/{len(jobs2)} ({time.time() - t0:.0f} s)", flush=True)
            res["g2"] = sorted(r2, key=lambda r: (r["key"], clips.index(r["clip"]), -r["kps"], r["mass"], r["lat"], r["fric"]))
    if any(k in res for k in ("g1_slack", "g2", "g3")):
        res["summary"] = {cl: clip_summary(res, cl) for cl in clips}
    return res


def _max(xs):
    xs = [x for x in xs if x is not None]
    return float(max(xs)) if xs else float("nan")


def clip_summary(res: dict, cl: str) -> dict:
    out: dict = {}
    raw = load_clip_raw(cl)
    v = np.linalg.norm(raw["root_lin_vel_w"][:, :2], axis=1)
    d = raw["root_pos"][-1, :2] - raw["root_pos"][0, :2]
    qw = raw["root_quat_wxyz"].astype(np.float64)
    yaw = np.arctan2(2 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]), 1 - 2 * (qw[:, 2] ** 2 + qw[:, 3] ** 2))
    c0, s0 = np.cos(yaw[0]), np.sin(yaw[0])
    d_h = [float(c0 * d[0] + s0 * d[1]), float(-s0 * d[0] + c0 * d[1])]  # in the frame-0 heading frame: forward, left
    out["clip_info"] = {"frames": len(v), "duration_s": round(len(v) / 50.0, 2), "disp_xy_m": d.tolist(), "dist_m": float(np.linalg.norm(d)),
                        "disp_heading_fwd_left_m": d_h, "yaw_change_deg": float(np.degrees(np.angle(np.exp(1j * (yaw[-1] - yaw[0]))))),
                        "path_m": float(np.linalg.norm(np.diff(raw["root_pos"][:, :2], axis=0), axis=1).sum()), "peak_speed_mps": float(v.max()),
                        "start_speed_mps": float(v[0]), "end_speed_mps": float(v[-1]), "max_joint_speed_rad_s": float(np.abs(raw["joint_vel"]).max())}
    for prof, po in PROFILES.items():
        g1 = res.get(f"g1_{prof}")
        if g1:
            x = next(r for r in g1["rows"] if r["clip"] == cl)
            out[f"g1_{prof}"] = {k: x[k] for k in ("env_fail_step", "s2s_fail_step", "fail_agree", "env_rmse", "s2s_rmse", "rmse_ratio", "diverge_s", "n_aborts")} | {
                "max_abs_a": x["stats"]["max_abs_a"], "max_vfrac": x["stats"]["max_vfrac"]}
        g2 = [r for r in res.get("g2", []) if r["clip"] == cl and r["key"] == prof]
        nom = [r for r in g2 if r["kps"] == 1.0 and r["mass"] == 0.0]
        rob = [r for r in g2 if not (r["kps"] == 1.0 and r["mass"] == 0.0)]
        g3 = [r for r in res.get("g3", []) if r["clip"] == cl and r["tag"] == prof]
        if nom:
            st = [r["stats"] for r in nom]
            out[f"g2_{prof}"] = {
                "runs": len(nom), "falls": sum(r["fall"] for r in nom), "abort_runs": sum(r["n_abort_steps"] > 0 for r in nom), "abort_fp": sum(r["abort_fp"] for r in nom),
                "abort_reasons": sorted({a for r in nom for a in r["abort_reasons"]}),
                "rmse_mean": _mean([r["track_rmse"] for r in nom]), "rmse_max": _max([r["track_rmse"] for r in nom]),
                "max_abs_a": _max([s["max_abs_a"] for s in st]), "max_vfrac": _max([s["max_vfrac"] for s in st]),
                "max_vfrac_joint": max(st, key=lambda s: s["max_vfrac"])["max_vfrac_joint"], "max_vfrac_1khz": _max([r["vfrac_1khz_max"] for r in nom]),
                "max_tilt_err_deg": _max([r["max_tilt_err_deg"] for r in nom]), "max_tilt_deg": _max([r["max_tilt_deg"] for r in nom]),
                "max_tau_ratio": _max([r["max_tau_ratio"] for r in nom]), "min_frac_tau_ok": float(min(1 - r["frac_tau_gt_0p9"] for r in nom)),
                "model_sat_ms": sum(sum(r["model_sat_ms"].values()) for r in nom), "first_step_tau_max_Nm": _max([r["first_step_tau_max_Nm"] for r in nom]),
                "disp_err_m_max": _max([r["disp_err_m"] for r in nom]), "disp_x_mean": _mean([r["disp_xy"][0] for r in nom]), "disp_y_mean": _mean([r["disp_xy"][1] for r in nom]),
                "train_term_runs": sum(r["train_term_step"] >= 0 for r in nom),
            }
        if rob:
            out[f"g2r_{prof}"] = {f"kp{k}_m{mm}": {"falls": sum(r["fall"] for r in rob if r["kps"] == k and r["mass"] == mm),
                                                   "abort_runs": sum(r["n_abort_steps"] > 0 for r in rob if r["kps"] == k and r["mass"] == mm),
                                                   "runs": sum(1 for r in rob if r["kps"] == k and r["mass"] == mm),
                                                   "max_abs_a": _max([r["stats"]["max_abs_a"] for r in rob if r["kps"] == k and r["mass"] == mm]),
                                                   "max_vfrac": _max([r["stats"]["max_vfrac"] for r in rob if r["kps"] == k and r["mass"] == mm]),
                                                   "max_tilt_err_deg": _max([r["max_tilt_err_deg"] for r in rob if r["kps"] == k and r["mass"] == mm])}
                                  for (k, mm) in CLIPSET_ROBUST[1:]}
        if g3:
            st = [r["stats"] for r in g3]
            out[f"g3_{prof}"] = {
                "runs": len(g3), "upright": sum(r["upright"] for r in g3), "completed": sum(r["completed"] for r in g3), "abort_runs": sum(r["n_abort_steps"] > 0 for r in g3),
                "first_aborts": [r["first_abort"] for r in g3 if r["first_abort"]],
                "max_abs_a": _max([s["max_abs_a"] for s in st]), "max_vfrac": _max([s["max_vfrac"] for s in st]), "max_vfrac_1khz": _max([r["vfrac_1khz_max_all"] for r in g3]),
                "max_tilt_err_deg": _max([r["max_tilt_err_policy_deg"] for r in g3]), "max_tilt_deg": _max([r["max_tilt_deg"] for r in g3]),
                "jump_policy_start": _max([r["jump_policy_start"] for r in g3]), "jump_end_blend": _max([r["jump_end_blend_whole"] for r in g3]),
                "max_tau_ratio_policy": _max([r["max_tau_ratio_policy"] for r in g3]), "max_tau_ratio_end_blend": _max([r["max_tau_ratio_end_blend"] for r in g3]),
                "tilt_end_hold_deg": _max([r["tilt_at_phase_end_deg"].get("end_hold") for r in g3]),
                "policy_disp_x": _mean([r["policy_disp_xy"][0] for r in g3]), "policy_disp_y": _mean([r["policy_disp_xy"][1] for r in g3]),
            }
        src = [out[k] for k in (f"g2_{prof}", f"g3_{prof}") if k in out]
        if src:
            a, vf, te = _max([x["max_abs_a"] for x in src]), _max([x["max_vfrac"] for x in src]), _max([x["max_tilt_err_deg"] for x in src])
            tl = float(np.degrees(SafetyCfg().max_tilt_err))
            out[f"margin_{prof}"] = {"max_abs_a": a, "max_vfrac": vf, "max_tilt_err_deg": te,
                                     "a": po["max_abs_action"] / a, "dq": po["max_vel_frac"] / vf, "tilt": tl / te, "source": "G2 nominal (kp 1.0, +0 kg, lat 0-20 ms, mu 0.6/1.0) + G3"}
    segs = clip_segments(raw)
    if segs:  # combo clip: per-segment maxima over the same run sets as the clip-level numbers
        for prof in PROFILES:
            sets = {"g1": [x for x in (res.get(f"g1_{prof}") or {}).get("rows", []) if x["clip"] == cl],
                    "g2_nominal": [r for r in res.get("g2", []) if r["clip"] == cl and r["key"] == prof and r["kps"] == 1.0 and r["mass"] == 0.0],
                    "g2_robust": [r for r in res.get("g2", []) if r["clip"] == cl and r["key"] == prof and not (r["kps"] == 1.0 and r["mass"] == 0.0)],
                    "g3": [r for r in res.get("g3", []) if r["clip"] == cl and r["tag"] == prof]}
            sets["g2_nominal+g3"] = sets["g2_nominal"] + sets["g3"]
            seg_out = {}
            for name, s0, s1 in segs:
                seg_out[name] = {"frames": [s0, s1]}
                for k, rows in sets.items():
                    ss = [r["stats"]["segments"][name] for r in rows if "segments" in r["stats"] and r["stats"]["segments"][name].get("steps")]
                    if not ss:
                        continue
                    seg_out[name][k] = {"runs": len(ss), "max_abs_a": _max([x["max_abs_a"] for x in ss]), "max_vfrac": _max([x["max_vfrac"] for x in ss]),
                                        "max_vfrac_joint": max(ss, key=lambda x: x["max_vfrac"])["max_vfrac_joint"],
                                        "max_tilt_err_deg": _max([x["max_tilt_err_deg"] for x in ss]), "rmse_max": _max([x["rmse"] for x in ss]),
                                        "rmse_mean": _mean([x["rmse"] for x in ss if x["rmse"] is not None]),
                                        "stage_trips": sum(x["stage_trips"][STAGE_OF_PROFILE[prof]] for x in ss) if prof in STAGE_OF_PROFILE else None}
            out[f"segments_{prof}"] = seg_out
    out["gate"] = gate_clip(out)
    return out


def gate_clip(s: dict) -> dict:
    g = {}
    if "g1_slack" in s:
        x = s["g1_slack"]
        y = s.get("g1_ground", x)
        g["g1"] = all(z["fail_agree"] and z["s2s_fail_step"] < 0 and z["rmse_ratio"] <= 1.2 for z in (x, y))
    if "g2_slack" in s:
        g["g2_slack_nominal"] = s["g2_slack"]["falls"] == 0 and s["g2_slack"]["abort_runs"] == 0
    if "g3_slack" in s:
        g["g3_slack"] = s["g3_slack"]["upright"] == s["g3_slack"]["runs"] and s["g3_slack"]["abort_runs"] == 0 and s["g3_slack"]["completed"] == s["g3_slack"]["runs"]
    if "margin_slack" in s:
        m = s["margin_slack"]
        g["margins_slack"] = min(m["a"], m["dq"], m["tilt"]) >= MARGIN_MIN
        g["min_margin_slack"] = min(m["a"], m["dq"], m["tilt"])
    g["pass"] = all(v for k, v in g.items() if k != "min_margin_slack") and len(g) >= 4
    return g


def write_clipset_md(res: dict) -> str:
    clips, ck = res["clips"], res["ckpt"]
    S = res["summary"]
    L = [f"# Sim2sim gates on a custom clip set ({res['tag']}, {ck})", "",
         f"Generated by `scripts/deploy/sim2sim.py --clips ... --tag {res['tag']}` on {time.strftime('%Y-%m-%d %H:%M')}; raw numbers in `sim2sim_{res['tag']}_{ck}.json`. Simulation only.",
         f"Profiles (runner --stage): {json.dumps(PROFILES)}; tilt-error abort {res['tilt_abort_deg']:.0f} deg in every profile.", "",
         "## Clips", "", "| clip | frames | duration [s] | net disp fwd / left (frame-0 heading) [m] | yaw change [deg] | path [m] | peak pelvis speed [m/s] | start / end speed [m/s] | max joint speed [rad/s] |", "|---|---|---|---|---|---|---|---|---|"]
    for c in clips:
        i = S[c]["clip_info"]
        L.append(f"| {c} | {i['frames']} | {i['duration_s']:.2f} | {i['disp_heading_fwd_left_m'][0]:.2f} / {i['disp_heading_fwd_left_m'][1]:.2f} | {i['yaw_change_deg']:.0f} | {i['path_m']:.2f} | {i['peak_speed_mps']:.2f} | {i['start_speed_mps']:.3f} / {i['end_speed_mps']:.3f} | {i['max_joint_speed_rad_s']:.1f} |")
    L += ["", "## Gate summary", "", f"Pass: G1 (both profiles) same fail outcome as the env, no fall, RMSE <= 1.2x env; slack G2 nominal (lat 0/10/20, mu 0.6/1.0) and G3 (lat 0/10/20): 0 falls, 0 aborts; slack margins >= {MARGIN_MIN}x for |a|, dq/vlim, tilt error.", "",
          "| clip | G1 | G2 slack nominal | G3 slack | margins slack | min margin | PASS |", "|---|---|---|---|---|---|---|"]
    for c in clips:
        g = S[c]["gate"]
        L.append(f"| {c} | {fmt(g.get('g1'))} | {fmt(g.get('g2_slack_nominal'))} | {fmt(g.get('g3_slack'))} | {fmt(g.get('margins_slack'))} | {fmt(g.get('min_margin_slack'), 2)} | **{'PASS' if g['pass'] else 'FAIL'}** |")
    for prof in ("ground", "slack"):
        if not any(f"g1_{prof}" in S[c] for c in clips):
            continue
        L += ["", f"## G1 same-model ({prof} profile)", "", "| clip | env fail | s2s fail | env RMSE | s2s RMSE | ratio | diverge [s] | aborts | max abs a | max dq/vlim |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in clips:
            x = S[c][f"g1_{prof}"]
            L.append(f"| {c} | {x['env_fail_step']} | {x['s2s_fail_step']} | {x['env_rmse']:.4f} | {x['s2s_rmse']:.4f} | {x['rmse_ratio']:.2f} | {fmt(x['diverge_s'], 2)} | {x['n_aborts']} | {x['max_abs_a']:.2f} | {x['max_vfrac']:.3f} |")
    for prof in ("slack", "ground"):
        if not any(f"g2_{prof}" in S[c] for c in clips):
            continue
        L += ["", f"## G2 nominal, {prof} profile (Unitree MJCF, at rest on the ground, kp 1.0, +0 kg, lat 0/10/20 ms x mu 0.6/1.0)", "",
              "| clip | falls / runs | abort runs | RMSE mean / max | max abs a | max dq/vlim 50 Hz (joint) | 1 kHz | max tilt err [deg] | max tilt [deg] | max tau/limit | min frac tau<=0.9 | pelvis disp x / y [m] | max |disp - ref| [m] |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in clips:
            x = S[c][f"g2_{prof}"]
            L.append(f"| {c} | {x['falls']}/{x['runs']} | {x['abort_runs']} {x['abort_reasons'] or ''} | {x['rmse_mean']:.4f} / {x['rmse_max']:.4f} | {x['max_abs_a']:.2f} | {x['max_vfrac']:.3f} ({x['max_vfrac_joint']}) | {x['max_vfrac_1khz']:.3f} | "
                     f"{x['max_tilt_err_deg']:.1f} | {x['max_tilt_deg']:.1f} | {x['max_tau_ratio']:.2f} | {x['min_frac_tau_ok']:.4f} | {x['disp_x_mean']:.2f} / {x['disp_y_mean']:.2f} | {x['disp_err_m_max']:.2f} |")
    for prof in ("slack", "ground"):
        if not any(f"g2r_{prof}" in S[c] for c in clips):
            continue
        keys = [f"kp{k}_m{mm}" for (k, mm) in CLIPSET_ROBUST[1:]]
        L += ["", f"## G2 robustness, {prof} profile: falls / abort runs / runs (lat 0/10/20 x mu 0.6/1.0); worst |a|, dq/vlim, tilt err", "",
              "| clip | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for c in clips:
            r = S[c][f"g2r_{prof}"]
            L.append(f"| {c} | " + " | ".join(f"{r[k]['falls']}/{r[k]['abort_runs']}/{r[k]['runs']}; {r[k]['max_abs_a']:.1f}, {r[k]['max_vfrac']:.2f}, {r[k]['max_tilt_err_deg']:.1f} deg" for k in keys) + " |")
    for prof in ("slack", "ground"):
        if not any(f"g3_{prof}" in S[c] for c in clips):
            continue
        L += ["", f"## G3 transitions, {prof} profile (stand -> 4 s interp -> 1 s HOLD under gantry -> POLICY gantry slack -> 1 s END blend under gantry, lat 0/10/20 ms)", "",
              "| clip | upright / completed / runs | abort runs | max abs a | max dq/vlim 50 Hz | 1 kHz | max tilt err [deg] | max tilt [deg] | jump at POLICY start [Nm/ms] | max jump END blend | max tau/limit policy / blend | tilt after END hold [deg] | pelvis disp x / y [m] |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in clips:
            x = S[c][f"g3_{prof}"]
            L.append(f"| {c} | {x['upright']}/{x['completed']}/{x['runs']} | {x['abort_runs']} {x['first_aborts'][:1] or ''} | {x['max_abs_a']:.2f} | {x['max_vfrac']:.3f} | {x['max_vfrac_1khz']:.3f} | {x['max_tilt_err_deg']:.1f} | "
                     f"{x['max_tilt_deg']:.1f} | {x['jump_policy_start']:.1f} | {x['jump_end_blend']:.2f} | {x['max_tau_ratio_policy']:.2f} / {x['max_tau_ratio_end_blend']:.2f} | {fmt(x['tilt_end_hold_deg'], 1)} | {x['policy_disp_x']:.2f} / {x['policy_disp_y']:.2f} |")
    for prof in ("slack", "ground"):
        for c in clips:
            sg = S[c].get(f"segments_{prof}")
            if not sg:
                continue
            L += ["", f"## Per segment, {c}, {prof} profile (max over runs; G2 nominal = kp 1.0, +0 kg, lat 0/10/20 x mu 0.6/1.0; robust = kp 0.85/1.15, +1.8 kg)", "",
                  "| segment | frames | G2 nominal + G3: max abs a | max dq/vlim (joint) | max tilt err [deg] | G2 nominal RMSE mean / max | G2 robust: max abs a | max dq/vlim | max tilt err [deg] | G1 max abs a / dq/vlim / tilt err / RMSE |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for name, x in sg.items():
                a, n, rb, g1 = x.get("g2_nominal+g3"), x.get("g2_nominal"), x.get("g2_robust"), x.get("g1")
                L.append(f"| {name} | {x['frames'][0]}-{x['frames'][1] - 1} | " + (f"{a['max_abs_a']:.2f} | {a['max_vfrac']:.3f} ({a['max_vfrac_joint']}) | {a['max_tilt_err_deg']:.1f} | " if a else "- | - | - | ")
                         + (f"{n['rmse_mean']:.4f} / {n['rmse_max']:.4f} | " if n else "- | ")
                         + (f"{rb['max_abs_a']:.2f} | {rb['max_vfrac']:.3f} | {rb['max_tilt_err_deg']:.1f} | " if rb else "- | - | - | ")
                         + (f"{g1['max_abs_a']:.2f} / {g1['max_vfrac']:.3f} / {g1['max_tilt_err_deg']:.1f} / {g1['rmse_max']:.4f} |" if g1 else "- |"))
    L += ["", "## Abort-threshold margins (threshold / max seen over G2 nominal + G3; 50 Hz sampled state as the core checks)", "",
          "| clip | profile | max abs a | margin a | max dq/vlim | margin dq | max tilt err [deg] | margin tilt (20 deg) |", "|---|---|---|---|---|---|---|---|"]
    for c in clips:
        for prof in ("slack", "ground"):
            m = S[c].get(f"margin_{prof}")
            if m:
                L.append(f"| {c} | {prof} | {m['max_abs_a']:.2f} | {m['a']:.2f}x | {m['max_vfrac']:.3f} | {m['dq']:.2f}x | {m['max_tilt_err_deg']:.1f} | {m['tilt']:.2f}x |")
    return "\n".join(L) + "\n"


# ============================================================================================ policy standby (runner STANDBY_PRE / STANDBY_POST)
# Runner protocol since 2026-10-24: HOLD (stand gains, gantry) -[R1+A]-> STANDBY_PRE: DeployCore on static_clip(clip, 0),
# step(advance=False), training gains -[R1+X]-> POLICY: switch_clip(clip, 0) (history kept) -> clip done -> STANDBY_POST:
# switch_clip(static_clip(clip, last)), step(advance=False). Gate: Unitree MJCF, gantry (pelvis spring) only until the
# policy takes over, then NO support for STANDBY_PRE (pre_s), the motion and STANDBY_POST (post_s).

STANDBY_CLIPS = (IDLE, "walk_forward_stop_001__A026", "combo_itch_clap_fwd_side", "ib_dodge_back_L_001__A437_M")
STANDBY_LAT = (0, 10, 20)
STANDBY_KP = (0.85, 1.0, 1.15)
STANDBY_MASS = (0.0, 1.8)
STANDBY_R1X_TILT_DEG, STANDBY_R1X_DQ = 8.0, 1.0  # runner R1+X check defaults (--standby-max-tilt-deg / --standby-max-dq)
STANDBY_R1X_WIN_S, STANDBY_R1X_MIN_S, STANDBY_R1X_CAP_S = 3.0, 3.0, 30.0  # runner --standby-window-s / --standby-min-s; retry cap
STANDBY_SMOOTH = 0.5  # pass: hand-off torque jump <= this x the HOLD->STANDBY_PRE jump of the same run


def _yaw(quat_wxyz) -> float:
    w, x, y, z = quat_wxyz
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def standby_run(o: dict) -> dict:
    from supermimic.deploy.core import static_clip

    ckpt, clip_name, lat, kps, mass, fric = o["ckpt"], o["clip"], o["lat"], o["kps"], o["mass"], o["fric"]
    pre_s, post_s = o.get("pre_s", 60.0), o.get("post_s", 30.0)
    # R1+X: the operator presses at pre_s; the motion starts at the first step at which the runner's check passes (re-pressing
    # until it does), at most r1x_cap_s later; otherwise the motion never starts (the runner keeps refusing)
    r1x_win = max(1, round(o.get("r1x_win_s", STANDBY_R1X_WIN_S) / 0.02))
    r1x_min = round(o.get("r1x_min_s", STANDBY_R1X_MIN_S) / 0.02)
    r1x_cap = round(o.get("r1x_cap_s", STANDBY_R1X_CAP_S) / 0.02)
    cfg, clip = load_cfg(ckpt), load_clip(clip_name)
    m = unitree_model(mass, fric, o.get("lock", False))
    rob = Robot(m, cfg.joint_names)
    q0 = cfg.default_joint_pos.copy()
    rob.set_state(np.array([0.0, 0.0, 0.8]), np.array([1.0, 0, 0, 0]), q0)
    rob.place_on_ground()
    band = {"on": True, "anchor": rob.d.qpos[rob.fq : rob.fq + 3].copy()}
    sim = PDSim(rob, cfg, cfg.effort_limit)
    imu = sim.imu = make_imu(rob, o)  # integrates from the stand pose on, as the real IMU
    skp, skd = stand_gains(cfg)
    skp, kp_pol = skp * kps, cfg.kp * kps  # motor gain error scales every gain we send (kd as in G2: unscaled)
    pose0 = np.clip(clip.joint_pos[0], cfg.soft_lower, cfg.soft_upper)
    tau_hist = []
    st = {"phase": "interp", "upright": True, "fall_phase": None, "fall_s": None}

    def run_ms(n):
        for _ in range(n):
            rob.d.xfrc_applied[:, :3] = 0.0
            if band["on"]:
                rob.d.xfrc_applied[rob.pelvis, :3] = BAND_K * (band["anchor"] - rob.d.qpos[rob.fq : rob.fq + 3]) - BAND_D * rob.d.qvel[rob.fv : rob.fv + 3]
            sim.step_ms()
            tau_hist.append(sim.tau_prev.copy())
            if st["upright"] and fell(rob):
                st["upright"], st["fall_phase"], st["fall_s"] = False, st["phase"], sim.ms / 1000

    sim.command(q0, 0, skp, skd)
    for k in range(200):  # 4 s interpolation, stand gains, gantry
        sim.command(interpolate_pose(q0, pose0, (k + 1) * 0.02, 4.0), 0)
        run_ms(20)
    st["phase"] = "hold"
    for _ in range(50):
        sim.command(pose0, 0)
        run_ms(20)
    band["on"] = False  # gantry slack from the moment the policy takes over
    sfg = safety(o)
    core = DeployCore(cfg, load_policy(ckpt), static_clip(clip, 0), sfg)
    core.reset(0)
    sim.peaks.thr = sfg.max_vel_frac * cfg.velocity_limit
    ph: dict[str, dict] = {}
    marks = {}
    first = [True]
    vlim = cfg.velocity_limit

    def r1x_ok(rec, k):  # runner standby_allowed() on the first k standby steps (tilt err / max|dq| over the last window)
        if k < max(r1x_min, 1) or k < r1x_win:
            return False
        return (np.degrees(max(rec["te"][k - r1x_win : k])) < STANDBY_R1X_TILT_DEG and max(rec["dq"][k - r1x_win : k]) < STANDBY_R1X_DQ)

    def policy_phase(name, n_steps, advance):
        marks[name] = sim.ms
        st["phase"] = name
        p0 = rob.d.qpos[rob.fq : rob.fq + 2].copy()
        y0 = _yaw(rob.d.qpos[rob.fq + 3 : rob.fq + 7])
        rec = {"te": [], "a": [], "vf": [], "dq": [], "dxy": [], "dyaw": [], "aborts": [], "xy": [], "ok": []}
        pre = name == "standby_pre"
        k = 0
        sim.peaks.reset()  # 1 kHz |dq| peaks per policy phase
        while st["upright"]:
            if pre:
                if k >= n_steps and rec["ok"] and rec["ok"][-1]:
                    break  # R1+X accepted
                if k >= n_steps + r1x_cap:
                    break  # never accepted within the cap
            elif n_steps is not None and k >= n_steps:
                break
            q, dq, gyro, quat = rob.state()
            g_ref = core.clip.proj_grav[min(core.frame, core.clip.num_frames - 1)]
            te = float(np.arccos(np.clip(np.dot(projected_gravity(quat), g_ref) / (np.linalg.norm(g_ref) + 1e-9), -1, 1)))
            if imu is not None:
                gyro, quat = imu.observe(gyro, quat, core.frame)
            r = core.step(q, dq, gyro, quat, advance=advance)
            sim.frame = r.frame - 1 if advance else r.frame
            if first[0]:
                sim.command(r.q_target, lat, kp_pol, cfg.kd)  # gains switch together with the first policy target
                first[0] = False
            else:
                sim.command(r.q_target, lat)
            if r.abort:
                rec["aborts"].append((k, r.abort))
            rec["te"].append(te)
            rec["a"].append(float(np.abs(r.action).max()))
            rec["vf"].append(float((np.abs(dq) / vlim)[rob.live].max()))
            rec["dq"].append(float(np.abs(dq)[rob.live].max()))
            run_ms(20)
            k += 1
            xy = rob.d.qpos[rob.fq : rob.fq + 2]
            rec["dxy"].append(float(np.linalg.norm(xy - p0)))
            rec["xy"].append(xy.copy())
            dy = float(np.degrees(np.angle(np.exp(1j * (_yaw(rob.d.qpos[rob.fq + 3 : rob.fq + 7]) - y0)))))
            prev = rec["dyaw"][-1] if rec["dyaw"] else 0.0
            rec["dyaw"].append(prev + (dy - prev + 180.0) % 360.0 - 180.0)  # unwrapped
            if pre:
                rec["ok"].append(r1x_ok(rec, k))
            if advance and r.done:
                break
        te, a, vf, dqm = (np.array(rec[x]) for x in ("te", "a", "vf", "dq"))
        out = {"steps": k, "aborts": len(rec["aborts"]), "first_abort": rec["aborts"][0] if rec["aborts"] else None,
               **sim.peaks.summary(per_joint=False)}
        if k:
            out |= {"max_tilt_err_deg": float(np.degrees(te.max())), "mean_tilt_err_deg": float(np.degrees(te.mean())),
                    "max_abs_a": float(a.max()), "max_vfrac": float(vf.max()), "max_dq": float(dqm.max()),
                    "drift_xy_max_m": float(max(rec["dxy"])), "drift_xy_final_m": rec["dxy"][-1],
                    "drift_yaw_max_deg": float(np.abs(rec["dyaw"]).max()), "drift_yaw_final_deg": rec["dyaw"][-1]}
            if pre:
                ok = np.array(rec["ok"])
                started = bool(st["upright"] and ok[-1] and k >= n_steps)
                # moving at the motion start (review definition): pelvis speed over the last 2 s > 2 cm/s or yaw rate > 2 deg/s
                mv_v = float(np.linalg.norm(rec["xy"][-1] - rec["xy"][-101]) / 2.0) if k > 100 else None
                mv_w = float(abs(rec["dyaw"][-1] - rec["dyaw"][-101]) / 2.0) if k > 100 else None
                out |= {"r1x_ok_first_s": float((np.argmax(ok) + 1) * 0.02) if ok.any() else None,
                        "r1x_ok_frac_after_min": float(ok[r1x_min:].mean()) if k > r1x_min else None, "r1x_ok_at_end": bool(ok[-1]),
                        "r1x_started": started, "r1x_never": bool(st["upright"] and not started),
                        "r1x_start_s": float(k * 0.02) if started else None,
                        "r1x_wait_s": float(k * 0.02 - pre_s) if started else None,
                        "start_speed_mps": mv_v, "start_yaw_rate_dps": mv_w,
                        "start_moving": bool(started and mv_v is not None and (mv_v > 0.02 or mv_w > 2.0))}
            if name in ("standby_pre", "standby_post") and k > 250:  # settled part: after the first 5 s
                out |= {"settled_max_tilt_err_deg": float(np.degrees(te[250:].max())), "settled_max_dq": float(dqm[250:].max()),
                        "settled_drift_xy_m": float(rec["dxy"][-1] - rec["dxy"][249]) if len(rec["dxy"]) > 250 else None}
        ph[name] = out

    policy_phase("standby_pre", round(pre_s / 0.02), False)
    if st["upright"] and ph["standby_pre"].get("r1x_started"):
        core.switch_clip(clip, 0)
        policy_phase("policy", None, True)
    if st["upright"] and "policy" in ph:  # no STANDBY_POST when R1+X was never accepted (the motion did not run)
        core.switch_clip(static_clip(clip, clip.num_frames - 1), 0)
        policy_phase("standby_post", round(post_s / 0.02), False)
    end_ms = sim.ms
    tau = np.array(tau_hist)
    jump = np.abs(np.diff(tau, axis=0, prepend=tau[:1]))

    def win(a, b):
        a, b = max(a, 0), min(b, len(jump))
        if b <= a:
            return None, ""
        seg = jump[a:b]
        return float(seg.max()), cfg.joint_names[int(np.argmax(seg.max(0)))]

    def steady(a, b):
        a, b = max(a, 0), min(b, len(jump))
        if b - a < 50:
            return None, None
        x = jump[a:b].max(1)
        return float(np.percentile(x, 99)), float(x.max())

    J = {}
    for key, nm in (("hold_to_standby", "standby_pre"), ("standby_to_policy", "policy"), ("policy_to_post", "standby_post")):
        if nm in marks:
            J[key], J[key + "_joint"] = win(marks[nm] - 1, marks[nm] + lat + 40)
    pre_end = marks.get("policy", end_ms)
    J["standby_pre_steady_p99"], J["standby_pre_steady_max"] = steady(marks["standby_pre"] + 1000, pre_end)
    if "policy" in marks:
        J["policy_steady_p99"], J["policy_steady_max"] = steady(marks["policy"] + lat + 60, marks.get("standby_post", end_ms))
    if "standby_post" in marks:
        J["standby_post_steady_p99"], J["standby_post_steady_max"] = steady(marks["standby_post"] + 1000, end_ms)
    h = J.get("hold_to_standby") or float("nan")
    smooth = all(J.get(k) is not None and J[k] <= STANDBY_SMOOTH * h for k in ("standby_to_policy", "policy_to_post"))
    n_ab = sum(p["aborts"] for p in ph.values())
    sb_te = max([ph[p].get("max_tilt_err_deg", np.inf) for p in ("standby_pre", "standby_post") if p in ph] or [np.inf])
    completed = st["upright"] and "standby_post" in ph and ph["standby_post"]["steps"] >= round(post_s / 0.02)
    sp = ph.get("standby_pre", {})
    return {**o, "upright": st["upright"], "fall_phase": st["fall_phase"], "fall_s": st["fall_s"], "completed": completed,
            "aborts": n_ab, "phases": ph, "jumps": J, "smooth": smooth, "standby_max_tilt_err_deg": sb_te,
            "r1x_never": bool(sp.get("r1x_never", False)), "r1x_wait_s": sp.get("r1x_wait_s"), "start_moving": bool(sp.get("start_moving", False)),
            **(imu.summary() if imu is not None else {}),
            "pass": bool(completed and n_ab == 0 and sb_te < STANDBY_R1X_TILT_DEG and smooth)}


def standby_gate(ckpt: str, clips, workers: int, pre_s: float, post_s: float, lock: bool = False, grid: dict | None = None,
                 r1x: dict | None = None) -> dict:
    grid = {"profiles": tuple(PROFILES), "lat": STANDBY_LAT, "fric": G2_FRICTION, "kps": STANDBY_KP, "mass": STANDBY_MASS, **(grid or {})}
    r1x = {"win_s": STANDBY_R1X_WIN_S, "min_s": STANDBY_R1X_MIN_S, "cap_s": STANDBY_R1X_CAP_S, **(r1x or {})}
    jobs = [{"tag": prof, **PROFILES[prof], "ckpt": ckpt, "clip": cl, "lat": la, "kps": k, "mass": mm, "fric": fr, "pre_s": pre_s, "post_s": post_s, "lock": lock,
             "r1x_win_s": r1x["win_s"], "r1x_min_s": r1x["min_s"], "r1x_cap_s": r1x["cap_s"]}
            for prof in grid["profiles"] for cl in clips for la in grid["lat"] for fr in grid["fric"] for k in grid["kps"] for mm in grid["mass"]]
    t0 = time.time()
    res = []
    with Pool(min(workers, len(jobs))) as p:
        for i, r in enumerate(p.imap_unordered(standby_run, jobs, chunksize=1)):
            res.append(r)
            if not r["pass"] or (i + 1) % 20 == 0:
                print(f"  standby [{time.time() - t0:.0f} s] {i + 1}/{len(jobs)} {r['tag']} {r['clip'][:22]} lat {r['lat']} mu {r['fric']} kp {r['kps']} +{r['mass']} kg: "
                      f"pass {r['pass']} r1x never/wait/moving {r['r1x_never']}/{fmt(r['r1x_wait_s'], 2)}/{r['start_moving']} upright {r['upright']} ({r['fall_phase']}) aborts {r['aborts']} sb tilt err {fmt(r['standby_max_tilt_err_deg'], 1)} "
                      f"jumps {fmt(r['jumps'].get('hold_to_standby'), 1)}/{fmt(r['jumps'].get('standby_to_policy'), 2)}/{fmt(r['jumps'].get('policy_to_post'), 2)}", flush=True)
    res.sort(key=lambda r: (r["tag"], clips.index(r["clip"]), r["lat"], r["fric"], r["kps"], r["mass"]))
    return {"ckpt": ckpt, "clips": list(clips), "pre_s": pre_s, "post_s": post_s, "profiles": {k: PROFILES[k] for k in grid["profiles"]}, "rows": res, "r1x": r1x,
            "grid": {k: grid[k] for k in ("lat", "fric", "kps", "mass")},
            "pass_rule": f"0 falls, 0 aborts, standby tilt err < {STANDBY_R1X_TILT_DEG} deg, hand-off jumps STANDBY->POLICY and POLICY->STANDBY_POST "
                         f"<= {STANDBY_SMOOTH} x HOLD->STANDBY_PRE jump of the same run"}


def standby_summary(rows: list[dict]) -> dict:
    def mx(path):
        v = []
        for r in rows:
            x = r
            for k in path:
                x = x.get(k) if isinstance(x, dict) else None
                if x is None:
                    break
            if isinstance(x, (int, float)) and x is not None:
                v.append(abs(x))
        return float(max(v)) if v else None

    def mn(path):
        v = [r["phases"]["standby_pre"].get(path) for r in rows if "standby_pre" in r["phases"]]
        v = [x for x in v if x is not None]
        return float(max(v)) if v else None

    return {
        "runs": len(rows), "pass": sum(r["pass"] for r in rows), "falls": sum(not r["upright"] for r in rows),
        "fall_phases": sorted({r["fall_phase"] for r in rows if r["fall_phase"]}), "abort_runs": sum(r["aborts"] > 0 for r in rows),
        "first_aborts": [(p, v["first_abort"]) for r in rows for p, v in r["phases"].items() if v.get("first_abort")][:5],
        **{f"{p}_{k}": mx(("phases", p, k)) for p in ("standby_pre", "standby_post") for k in
           ("max_tilt_err_deg", "drift_xy_max_m", "drift_yaw_max_deg", "max_abs_a", "max_vfrac", "max_dq", "settled_max_tilt_err_deg",
            "settled_max_dq", "settled_drift_xy_m")},
        "policy_max_tilt_err_deg": mx(("phases", "policy", "max_tilt_err_deg")), "policy_max_abs_a": mx(("phases", "policy", "max_abs_a")),
        "policy_max_vfrac": mx(("phases", "policy", "max_vfrac")),
        "r1x_ok_first_s_max": mn("r1x_ok_first_s"),
        "r1x_ok_at_end_all": all(r["phases"].get("standby_pre", {}).get("r1x_ok_at_end", False) for r in rows if r["upright"] or r["fall_phase"] != "standby_pre"),
        "r1x_never": sum(bool(r.get("r1x_never")) for r in rows),
        "r1x_wait_max_s": (max(w) if (w := [r["r1x_wait_s"] for r in rows if r.get("r1x_wait_s") is not None]) else None),
        "r1x_wait_n_delayed": sum((r.get("r1x_wait_s") or 0) > 0 for r in rows),
        "start_moving": sum(bool(r.get("start_moving")) for r in rows),
        **{f"jump_{k}": mx(("jumps", k)) for k in ("hold_to_standby", "standby_to_policy", "policy_to_post", "standby_pre_steady_p99",
                                                   "standby_pre_steady_max", "policy_steady_p99", "policy_steady_max", "standby_post_steady_p99", "standby_post_steady_max")},
        "jump_hold_to_standby_min": float(min(r["jumps"]["hold_to_standby"] for r in rows if r["jumps"].get("hold_to_standby") is not None)),
        "max_ratio_handoff_vs_hold": (max(v) if (v := [max(r["jumps"]["standby_to_policy"], r["jumps"]["policy_to_post"]) / r["jumps"]["hold_to_standby"]
                                                         for r in rows if r["jumps"].get("hold_to_standby") and r["jumps"].get("standby_to_policy") is not None
                                                         and r["jumps"].get("policy_to_post") is not None]) else None),
    }


def write_standby_md(res: dict) -> str:
    rows = res["rows"]
    L = [f"# Policy standby gate ({res['ckpt']})", "",
         (
             f"Unitree MJCF, 1 kHz PD; gantry until the policy takes over, then NO support: STANDBY_PRE {res['pre_s']:.0f} s -> motion -> "
             f"STANDBY_POST {res['post_s']:.0f} s. Grid per clip and profile: latency {list(res['grid']['lat'])} ms x mu {list(res['grid']['fric'])} x "
             f"kp {list(res['grid']['kps'])} x torso +{list(res['grid']['mass'])} kg = {len(res['grid']['lat']) * len(res['grid']['fric']) * len(res['grid']['kps']) * len(res['grid']['mass'])} runs."
         ),
         f"Pass rule: {res['pass_rule']}.",
         (
             f"R1+X check applied (runner defaults): pressed at {res['pre_s']:.0f} s, motion starts at the first step at which STANDBY_PRE >= "
             f"{res.get('r1x', {}).get('min_s', '?')} s and over the last {res.get('r1x', {}).get('win_s', '?')} s tilt err < {STANDBY_R1X_TILT_DEG} deg and max|dq| < "
             f"{STANDBY_R1X_DQ} rad/s; never within {res.get('r1x', {}).get('cap_s', '?')} s -> no motion (counted as 'never'). 'moving at start': pelvis speed over "
             "the last 2 s > 2 cm/s or yaw rate > 2 deg/s when the motion started."
         ), "",
         "| clip | profile | pass | R1+X never / delayed (max wait) / moving at start | falls (phase) | abort runs | PRE tilt err max | PRE xy drift max | PRE yaw drift max | PRE max abs a | PRE dq/vlim | POST tilt err max | POST xy drift max | POST yaw drift max | POST max abs a | POST dq/vlim | R1+X ok after (max) | jump HOLD->SB | SB->POLICY | POLICY->POST | max ratio |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cl in res["clips"]:
        for prof in res["profiles"]:
            sel = [r for r in rows if r["clip"] == cl and r["tag"] == prof]
            if not sel:
                continue
            s = standby_summary(sel)
            L.append(f"| {cl} | {prof} | {s['pass']}/{s['runs']} | {s['r1x_never']} / {s['r1x_wait_n_delayed']} ({fmt(s['r1x_wait_max_s'], 2)} s) / {s['start_moving']} | {s['falls']} {s['fall_phases'] or ''} | {s['abort_runs']} | "
                     f"{fmt(s['standby_pre_max_tilt_err_deg'], 2)} deg | {fmt((s['standby_pre_drift_xy_max_m'] or 0) * 100, 1)} cm | {fmt(s['standby_pre_drift_yaw_max_deg'], 1)} deg | "
                     f"{fmt(s['standby_pre_max_abs_a'], 2)} | {fmt(s['standby_pre_max_vfrac'], 3)} | "
                     f"{fmt(s['standby_post_max_tilt_err_deg'], 2)} deg | {fmt((s['standby_post_drift_xy_max_m'] or 0) * 100, 1)} cm | {fmt(s['standby_post_drift_yaw_max_deg'], 1)} deg | "
                     f"{fmt(s['standby_post_max_abs_a'], 2)} | {fmt(s['standby_post_max_vfrac'], 3)} | {fmt(s['r1x_ok_first_s_max'], 2)} s | "
                     f"{fmt(s['jump_hold_to_standby_min'], 1)}-{fmt(s['jump_hold_to_standby'], 1)} | {fmt(s['jump_standby_to_policy'], 2)} | {fmt(s['jump_policy_to_post'], 2)} | "
                     f"{fmt(s['max_ratio_handoff_vs_hold'], 3)} |")
    L += ["", ("Jumps: max over joints of |tau(t) - tau(t - 1 ms)| [Nm/ms] in the window [switch - 1 ms, switch + latency + 40 ms]; max over the runs "
          "(HOLD->SB: min-max). Steady baselines (max over runs of the per-run p99 / max):"), ""]
    s = standby_summary(rows)
    L.append(f"- STANDBY_PRE (after 1 s): p99 {fmt(s['jump_standby_pre_steady_p99'], 2)}, max {fmt(s['jump_standby_pre_steady_max'], 2)}; POLICY: p99 "
             f"{fmt(s['jump_policy_steady_p99'], 2)}, max {fmt(s['jump_policy_steady_max'], 2)}; STANDBY_POST (after 1 s): p99 {fmt(s['jump_standby_post_steady_p99'], 2)}, "
             f"max {fmt(s['jump_standby_post_steady_max'], 2)} Nm/ms.")
    L.append(f"- Settled standby (after the first 5 s): PRE tilt err max {fmt(s['standby_pre_settled_max_tilt_err_deg'], 2)} deg, max|dq| {fmt(s['standby_pre_settled_max_dq'], 2)} rad/s, "
             f"xy drift over the rest {fmt((s['standby_pre_settled_drift_xy_m'] or 0) * 100, 1)} cm; POST tilt err max {fmt(s['standby_post_settled_max_tilt_err_deg'], 2)} deg, "
             f"max|dq| {fmt(s['standby_post_settled_max_dq'], 2)} rad/s, xy drift {fmt((s['standby_post_settled_drift_xy_m'] or 0) * 100, 1)} cm.")
    fails = [r for r in rows if not r["pass"]]
    if fails:
        L += ["", "## Failing runs", "", "| clip | profile | lat | mu | kp | mass | R1+X never / wait / moving | upright (phase) | aborts | first abort | standby tilt err | jumps HOLD->SB / SB->POL / POL->POST |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in fails:
            fa = next((f"{p}: {v['first_abort']}" for p, v in r["phases"].items() if v.get("first_abort")), "")
            J = r["jumps"]
            L.append(f"| {r['clip']} | {r['tag']} | {r['lat']} | {r['fric']} | {r['kps']} | {r['mass']} | {r.get('r1x_never')} / {fmt(r.get('r1x_wait_s'), 2)} / {r.get('start_moving')} | {r['upright']} ({r['fall_phase']}) | {r['aborts']} | {fa} | "
                     f"{fmt(r['standby_max_tilt_err_deg'], 2)} | {fmt(J.get('hold_to_standby'), 2)} / {fmt(J.get('standby_to_policy'), 2)} / {fmt(J.get('policy_to_post'), 2)} |")
    return "\n".join(L) + "\n"


# ============================================================================================ G5


def g5_gate(ckpt: str, n: int = 5000) -> dict:
    cfg = load_cfg(ckpt)
    clip = load_clip(IDLE)
    raw = load_clip_raw(IDLE)
    pol = load_policy(ckpt)
    core = DeployCore(cfg, pol, clip)
    core.reset(0)
    rng = np.random.default_rng(0)
    T = clip.num_frames
    lat, lat_onnx = [], []
    for k in range(n + 100):
        f = k % (T - 1)
        if f == 0:
            core.reset(0)
        q = raw["joint_pos"][f] + 0.01 * rng.standard_normal(29)
        dq = raw["joint_vel"][f] + 0.1 * rng.standard_normal(29)
        gyro = 0.05 * rng.standard_normal(3)
        quat = raw["root_quat_wxyz"][f]
        t0 = time.perf_counter()
        core.step(q, dq, gyro, quat)
        t1 = time.perf_counter()
        if k >= 100:
            lat.append(t1 - t0)
    obs, goal = np.zeros(930, np.float32), np.zeros(680, np.float32)
    for k in range(n + 100):
        t0 = time.perf_counter()
        pol(obs, goal)
        if k >= 100:
            lat_onnx.append(time.perf_counter() - t0)
    ms = lambda a, p: float(np.percentile(np.array(a) * 1e3, p))
    try:
        load = os.getloadavg()
    except OSError:
        load = None
    import onnxruntime

    return {"n": n, "threads": 1, "step_p50_ms": ms(lat, 50), "step_p99_ms": ms(lat, 99), "step_max_ms": float(np.max(lat) * 1e3),
            "onnx_p50_ms": ms(lat_onnx, 50), "onnx_p99_ms": ms(lat_onnx, 99), "onnx_max_ms": float(np.max(lat_onnx) * 1e3),
            "loadavg": load, "cpu": _cpu_name(), "onnxruntime": onnxruntime.__version__, "budget_ms": 20.0,
            "note": "measured while training run e11 (1 busy CPU core + GPU) was running on the same PC"}


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


# ============================================================================================ model comparison


def compare_models(ckpt: str = CKPTS[1]) -> dict:
    cfg = load_cfg(ckpt)
    a = mujoco.MjModel.from_xml_path(str(TRAIN_XML))
    b = mujoco.MjModel.from_xml_path(str(UNITREE_XML))
    ra, rb = Robot(a, cfg.joint_names), Robot(b, cfg.joint_names)
    joints = []
    for i, n in enumerate(cfg.joint_names):
        ja, jb = ra.jid[i], rb.jid[i]
        da, db = a.jnt_dofadr[ja], b.jnt_dofadr[jb]
        joints.append({
            "joint": n,
            "armature": [float(a.dof_armature[da]), float(b.dof_armature[db])],
            "damping": [float(a.dof_damping[da]), float(b.dof_damping[db])],
            "frictionloss": [float(a.dof_frictionloss[da]), float(b.dof_frictionloss[db])],
            "range": [a.jnt_range[ja].tolist(), b.jnt_range[jb].tolist()],
            "effort": [float(a.actuator_forcerange[ra.act[i], 1]), float(b.actuator_ctrlrange[rb.act[i], 1]), float(cfg.effort_limit[i])],
        })
    bodies = []
    names_b = {short(b.body(i).name): i for i in range(b.nbody)}
    for i in range(a.nbody):
        n = short(a.body(i).name)
        if n in names_b and a.body_mass[i] > 0:
            j = names_b[n]
            bodies.append({"body": n, "mass": [float(a.body_mass[i]), float(b.body_mass[j])], "ipos": [a.body_ipos[i].tolist(), b.body_ipos[j].tolist()],
                           "inertia": [a.body_inertia[i].tolist(), b.body_inertia[j].tolist()]})
    only_b = sorted(set(names_b) - {short(a.body(i).name) for i in range(a.nbody)})
    pa, pb = Robot(a, cfg.joint_names), Robot(b, cfg.joint_names)
    pa.set_state([0, 0, 1.0], [1, 0, 0, 0], cfg.default_joint_pos)
    pb.set_state([0, 0, 1.0], [1, 0, 0, 0], cfg.default_joint_pos)
    stand_h = (1.0 - pa.foot_clearance(), 1.0 - pb.foot_clearance())
    big = [r for r in bodies if abs(r["mass"][0] - r["mass"][1]) > 0.01]
    # IMU check on the Unitree model: imu_gyro / imu_quat sensors (site on the pelvis origin) vs qvel[3:6] / qpos[3:7]
    rng = np.random.default_rng(0)
    imu_err = [0.0, 0.0]
    for _ in range(20):
        q = rng.normal(size=4)
        rb.set_state([0, 0, 1.0], q / np.linalg.norm(q), cfg.default_joint_pos, rng.normal(size=3), rng.normal(size=3), rng.normal(size=29))
        _, _, gyro, quat = rb.state()
        sg = b.sensor("imu_gyro"); sq = b.sensor("imu_quat")
        g_s = rb.d.sensordata[sg.adr[0] : sg.adr[0] + 3]
        q_s = rb.d.sensordata[sq.adr[0] : sq.adr[0] + 4]
        imu_err[0] = max(imu_err[0], float(np.abs(g_s - gyro).max()))
        imu_err[1] = max(imu_err[1], float(min(np.abs(q_s - quat).max(), np.abs(q_s + quat).max())))
    return {
        "total_mass": [float(a.body_subtreemass[0]), float(b.body_subtreemass[0])],
        "q0_pelvis_height_feet_on_ground": stand_h,
        "unitree_imu_vs_qvel_qpos_maxabs": {"gyro": imu_err[0], "quat": imu_err[1]},
        "opt": {"train": {"timestep": a.opt.timestep, "integrator": int(a.opt.integrator), "iterations": int(a.opt.iterations)},
                "unitree": {"timestep_xml": b.opt.timestep, "timestep_used": 0.001, "integrator": int(b.opt.integrator), "iterations": int(b.opt.iterations)}},
        "bodies_mass_differs": big, "bodies_only_in_unitree": only_b, "joints": joints,
        "max_range_diff": float(max(np.abs(np.array(j["range"][0]) - np.array(j["range"][1])).max() for j in joints)),
        "effort_mismatch": [j for j in joints if abs(j["effort"][1] - j["effort"][2]) > 1e-6],
        "bodies": bodies,
    }



# ============================================================================================ report


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


G1_VARIANTS = {  # key -> (description, safety options)
    "g1": ("core defaults: soft clamp off, torque clamp 1.5x", {}),
    "g1_f1.0": ("torque clamp 1.0x", {"factor": 1.0}),
    "g1_f0.5": ("torque clamp 0.5x", {"factor": 0.5}),
    "g1_noclamp": ("no clamps", {"torque": False}),
    "g1_soft": ("soft-limit clamp on + torque clamp 1.5x (round-1 default, for reference)", {"soft": True}),
}


def g3_ok(rows) -> bool:
    return all(x["upright"] and x["n_abort_steps"] == 0 for x in rows)


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def g2_summary_row(rows: list[dict], clips) -> dict:
    rs = [x for x in rows if x["clip"] in clips and x["kps"] == 1.0 and x["mass"] == 0.0]
    if not rs:
        return {}
    st = [x["stats"] for x in rs]
    return {
        "runs": len(rs), "falls": sum(x["fall"] for x in rs), "abort_fp": sum(x["abort_fp"] for x in rs),
        "rmse": _mean([x["track_rmse"] for x in rs if not x["fall"]]),
        "first_tau_max": max(x["first_step_tau_max_Nm"] for x in rs), "first_tau_joint": max(rs, key=lambda x: x["first_step_tau_max_Nm"])["first_step_tau_joint"],
        "first_tau_ratio": max(x["first_step_tau_ratio_max"] for x in rs),
        "wrist_any": _mean([s["wrist_clamp_frac_any"] for s in st]), "wrist_max_joint": max(s["wrist_clamp_frac_max_joint"] for s in st),
        "n_clamped": _mean([s["n_clamped_mean"] for s in st]), "frac_tau_ok_min": min(1 - x["frac_tau_gt_0p9"] for x in rs),
        "max_tilt": max(x["max_tilt_deg"] for x in rs),
    }


def write_md(results: dict[str, dict], cmp: dict | None) -> str:
    ck = list(results)
    L = ["# Sim2sim gates: G1 29-DoF, BONES-SEED tracking policy e11 (round 2: new core defaults)", "",
         (
             f"Generated by `scripts/deploy/sim2sim.py` on {time.strftime('%Y-%m-%d %H:%M')}; raw numbers in `sim2sim_<ckpt>.json` and `sim2sim_model_compare.json`. "
             "Core defaults now: soft-limit clamp off, torque clamp on at 1.5 x effort, IMU validity abort. Simulation only."
         ), ""]
    L += ["## Summary", "", "| gate | variant | " + " | ".join(ck) + " |", "|---|---|" + "---|" * len(ck)]
    for key, (desc, _) in G1_VARIANTS.items():
        L.append(f"| G1 same-model | {desc} | " + " | ".join(("PASS" if r[key]["pass"] else "FAIL") if r.get(key) else "not run" for r in results.values()) + " |")
    for key, (desc, _, _) in G2_VARIANTS.items():
        L.append(f"| G2 realistic | {desc} | " + " | ".join(("PASS" if r[key]["criteria"]["pass"] else "FAIL") if r.get(key) else "not run" for r in results.values()) + " |")
    for tag, desc in (("main", "HOLD (stand gains, gantry) -> POLICY -> 1 s END blend under gantry, factors 0.5/1.0/1.5, latency 0/20 ms"),
                      ("loop60", "60 s idle loop (keep history) + END blend"),
                      ("start_ramp", "proposal: 1 s stand->training gain ramp at the end of HOLD, then POLICY + END blend"),
                      ("switch_pose", "round-1 end: stand gains + last-frame pose at once (reference)"),
                      ("switch_last", "round-1 runner end: stand gains at the last policy target (reference)")):
        L.append(f"| G3 transitions | {desc} | " + " | ".join(
            (("PASS" if g3_ok(sel) else "FAIL") if (sel := [x for x in r["g3"] if x["tag"] == tag]) else "not run") if r.get("g3") else "not run" for r in results.values()) + " |")
    L.append("| G5 DeployCore.step p50 / p99 | 1 thread | " + " | ".join(f"{r['g5']['step_p50_ms']:.2f} / {r['g5']['step_p99_ms']:.2f} ms" if r.get("g5") else "not run" for r in results.values()) + " |")
    L.append("")
    notes = REPORTS / "sim2sim" / "notes.md"  # hand-written findings / recommendation, kept across regenerations
    if notes.exists():
        L += [notes.read_text().rstrip(), ""]
    for c, r in results.items():
        L += [f"## {c}", ""]
        # ---------------- G1
        for key, (desc, _) in G1_VARIANTS.items():
            if not r.get(key):
                continue
            g = r[key]
            L += [f"### G1 same-model, {desc}", "",
                  "Training MJCF on CPU MuJoCo vs the training env (GPU, fp32 matmuls). Fail = training terminations.", "",
                  "| clip | safe | env fail | s2s fail | agree | env RMSE | s2s RMSE | ratio | diverge [s] | env TF32-vs-fp32 diverge [s] | act1 diff | n_clamped mean | wrist clamp frac | max abs a |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for x in g["rows"]:
                tdiv = x.get("env_tf32_vs_fp32_diverge_step")
                s = x["stats"]
                L.append(f"| {x['clip']} | {fmt(x['safe'])} | {x['env_fail_step']} | {x['s2s_fail_step']} | {fmt(x['fail_agree'])} | {x['env_rmse']:.4f} | {x['s2s_rmse']:.4f} | {x['rmse_ratio']:.2f} | "
                         f"{fmt(x['diverge_s'], 2)} | {fmt(tdiv * 0.02 if tdiv is not None and tdiv >= 0 else None, 2)} | {x['action_step1_absdiff']:.1e} | {s['n_clamped_mean']:.2f} | {s['wrist_clamp_frac_any']:.3f} | {s['max_abs_a']:.2f} |")
            L += ["", f"Gate: **{'PASS' if g['pass'] else 'FAIL'}** ({g['criteria']}). obs1/goal1 max diff {max(x['obs_step1_absdiff'] for x in g['rows']):.1e} / {max(x['goal_step1_absdiff'] for x in g['rows']):.1e}.", ""]
        # ---------------- G2
        for key, (desc, _, _) in G2_VARIANTS.items():
            if not r.get(key):
                continue
            g = r[key]
            rows = g["rows"]
            lats = sorted({x["lat"] for x in rows})
            kpss = sorted({x["kps"] for x in rows}, reverse=True)
            L += [f"### G2 realistic, {desc}", "", "Unitree MJCF, 1 kHz PD (training kp/kd), robot on the ground at rest in the frame-0 pose.", ""]
            for kps in kpss:
                L += [f"kp x{kps}, +0 kg:", "",
                      "| clip | safe | mu | " + " | ".join(f"lat {la}" for la in lats) + " | max tilt [deg] | max tau/limit | frac tau>0.9 | runs w/ abort (FP) | first-step max tau [Nm] (joint) | wrist clamp frac | n_clamped | RMSE |",
                      "|---|---|---|" + "---|" * len(lats) + "---|---|---|---|---|---|---|---|"]
                for clip in CLIPS:
                    for fr in G2_FRICTION:
                        rs = [x for x in rows if x["clip"] == clip and x["kps"] == kps and x["mass"] == 0.0 and x["fric"] == fr]
                        if not rs:
                            continue
                        by = {x["lat"]: x for x in rs}
                        cell = lambda x: ("FALL@" + str(x["fall_step"])) if x["fall"] else "ok"
                        ok = [x["track_rmse"] for x in rs if not x["fall"]]
                        top = max(rs, key=lambda x: x["first_step_tau_max_Nm"])
                        L.append(f"| {clip} | {fmt(clip in SAFE)} | {fr} | " + " | ".join(cell(by[la]) if la in by else "-" for la in lats) +
                                 f" | {max(x['max_tilt_deg'] for x in rs):.1f} | {max(x['max_tau_ratio'] for x in rs):.2f} | {max(x['frac_tau_gt_0p9'] for x in rs):.4f} | "
                                 f"{sum(x['n_abort_steps'] > 0 for x in rs)} ({sum(x['abort_fp'] for x in rs)}) | {top['first_step_tau_max_Nm']:.1f} ({top['first_step_tau_joint']}) | "
                                 f"{np.mean([x['stats']['wrist_clamp_frac_any'] for x in rs]):.3f} | {np.mean([x['stats']['n_clamped_mean'] for x in rs]):.2f} | {(np.mean(ok) if ok else float('nan')):.4f} |")
                L.append("")
            if len({x["mass"] for x in rows}) > 1:
                L += ["Falls / runs over all latencies x friction {0.6, 1.0}:", "",
                      "| clip | " + " | ".join(f"kp x{k}, +{m} kg" for k in G2_KP_SCALE for m in G2_EXTRA_MASS) + " |", "|---|" + "---|" * 6]
                for clip in CLIPS:
                    cells = []
                    for k in G2_KP_SCALE:
                        for mm in G2_EXTRA_MASS:
                            rs = [x for x in rows if x["clip"] == clip and x["kps"] == k and x["mass"] == mm]
                            cells.append(f"{sum(x['fall'] for x in rs)}/{len(rs)}")
                    L.append(f"| {clip} | " + " | ".join(cells) + " |")
                L.append("")
            reasons, sat = {}, {}
            for x in rows:
                for a in x["abort_reasons"]:
                    reasons[a] = reasons.get(a, 0) + 1
                for j, v in x["model_sat_ms"].items():
                    sat[j] = sat.get(j, 0) + v
            extra = ""
            if key == "g2_hardclip":
                extra = f" Steps with at least one target changed by the hard-range clip: {sum(x['hard_clip_steps'] for x in rows)} of {sum(x['steps'] for x in rows)}."
            L += [f"Criteria: {json.dumps(g['criteria'])} -> **{'PASS' if g['criteria']['pass'] else 'FAIL'}**.{extra}", "",
                  f"Abort reasons (runs): {reasons or 'none'}. ms where the PD torque exceeded the Unitree MJCF ctrlrange (MuJoCo clipped it): {sat or 'none'}.", ""]
        # ---------------- torque clamp factor comparison
        fk = [k for k in ("g2_f0.5", "g2_f1.0", "g2", "g2_noclamp") if r.get(k)]
        if len(fk) > 1:
            L += ["### Torque clamp factor (G2 nominal: kp 1.0, +0 kg, latency 0-20 ms, mu 0.6/1.0)", "",
                  "| variant | clips | falls / runs | abort FP | RMSE (no-fall runs) | first-step max tau [Nm] (joint) | first-step tau/limit | wrist clamp frac (any wrist / worst wrist joint) | n_clamped mean | min frac tau<=0.9 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for k in fk:
                for nm, cl in (("SAFE", SAFE), ("HARDER", HARDER)):
                    s = g2_summary_row(r[k]["rows"], cl)
                    if s:
                        L.append(f"| {r[k]['desc'][:60]} | {nm} | {s['falls']}/{s['runs']} | {s['abort_fp']} | {s['rmse']:.4f} | {s['first_tau_max']:.1f} ({s['first_tau_joint']}) | {s['first_tau_ratio']:.2f} | "
                                 f"{s['wrist_any']:.3f} / {s['wrist_max_joint']:.3f} | {s['n_clamped']:.2f} | {s['frac_tau_ok_min']:.4f} |")
            L.append("")
        # ---------------- G3
        if r.get("g3"):
            main = [x for x in r["g3"] if not x["tag"].startswith("stage_")]
            L += ["### G3 transitions (Unitree MJCF, nominal)", "",
                  (
                      "q0 stand -> 4 s cosine interpolation (stand gains) -> 1 s HOLD -> POLICY (first target + training gains together) -> END. "
                      "Support 'band' = pelvis spring-damper gantry until the policy starts, re-engaged at END. END 'blend' = runner fix (1 s linear ramp of kp/kd to stand gains and of the target "
                      "from the last policy target to the soft-clipped last-frame pose, |kp(t)(q_cmd-q)| <= effort every 2 ms, then 2 s stand hold). Torque jumps are max |tau(t) - tau(t-1 ms)| over all joints."
                  ), "",
                  "| run | factor | latency | upright | max tilt [deg] | aborts | HOLD max tau [Nm] | first-step max tau [Nm] (joint) | jump at POLICY start [Nm/ms] (joint) | jump at END switch (joint) | max jump during END blend (joint) | jump after blend | policy steady max / p99 | max tau/limit in blend |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for x in main:
                run = x["tag"] + (f" ({x['clip_wraps']} wraps)" if x.get("loop_s") else "") + ("" if x["end_support"] else ", END unsupported") + \
                    (f", {x['clip'][:16]} {x['support']}" if x["clip"] != IDLE or x["support"] != "band" else "") + (f", blend cmd latency {x['blend_lat']} ms" if x.get("blend_lat") is not None else "")
                L.append(f"| {run} | {x['factor']} | {x['lat']} ms | {fmt(x['upright'])}{'' if x['upright'] else ' (fell in ' + str(x['fall_phase']) + ' at ' + fmt(x.get('fall_time_s'), 2) + ' s)'} | {x['max_tilt_deg']:.1f} | {x['n_abort_steps']} | "
                         f"{fmt(x['hold_tau_max_Nm'], 1)} | {fmt(x['first_step_tau_max_Nm'], 1)} ({x['first_step_tau_joint']}) | {fmt(x['jump_policy_start'], 1)} ({x['jump_policy_start_joint']}) | "
                         f"{fmt(x['jump_end_switch'], 1)} ({x['jump_end_switch_joint']}) | {fmt(x['jump_end_blend_whole'], 1)} ({x['jump_end_blend_whole_joint']}) | {fmt(x['jump_after_blend'], 1)} | "
                         f"{fmt(x['max_tau_jump_policy_steady_Nm_per_ms'], 1)} / {fmt(x['p99_tau_jump_policy_steady_Nm_per_ms'], 2)} | {fmt(x['max_tau_ratio_end_blend'], 2)} |")
            L.append("")
            stage = [x for x in r["g3"] if x["tag"].startswith("stage_")]
            if stage:
                L += ["### Staged abort thresholds (abort config set in the core; policy keeps running after an abort so trips are counted)", "",
                      (
                          f"Stages: {json.dumps({k: {'max_vel_frac': v[0], 'max_abs_action': v[1]} for k, v in STAGES.items()})}. 'air' = hung from the torso, feet {AIR_CLEARANCE * 100:.0f} cm above the ground; "
                          "'feet' = pelvis gantry on throughout, feet loaded; 'band' (slack) = gantry released at policy start. |dq| is the 50 Hz state the core checks; '1 kHz' is the max over all simulated ms."
                      ), "",
                      "| stage | clip | factor | lat | upright | abort steps (first) | max abs a | steps a>10 / a>15 | max dq/vlim (joint) | 1 kHz max dq/vlim | margin a | margin dq |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
                for x in stage:
                    s = x["stats"]
                    vt, at = x["max_vel_frac"], x["max_abs_action"]
                    L.append(f"| {x['support']} | {x['clip']} | {x['factor']} | {x['lat']} | {fmt(x['upright'])} | {x['n_abort_steps']} ({x['first_abort'][1] if x['first_abort'] else '-'}) | {s['max_abs_a']:.2f} | "
                             f"{s['n_a_gt10']} / {s['n_a_gt15']} | {s['max_vfrac']:.3f} ({s['max_vfrac_joint']}) | {x['vfrac_1khz_max_all']:.3f} | {at / s['max_abs_a']:.2f}x | {vt / s['max_vfrac']:.2f}x |")
                L.append("")
        if r.get("g2") or r.get("ref_margins"):
            L += ["### Abort-threshold margins on the unsupported runs", "",
                  "| source | clips | runs | max abs a | steps a>10 / a>15 (of all steps) | max sampled dq/vlim (joint) | max 1 kHz dq/vlim | trips air/feet (0.3/10) | trips slack (0.5/15) |", "|---|---|---|---|---|---|---|---|---|"]
            for key in ("g2", "g2_f0.5"):
                if not r.get(key):
                    continue
                for nm, cl in (("SAFE", SAFE), ("HARDER", HARDER)):
                    rs = [x for x in r[key]["rows"] if x["clip"] in cl and x["kps"] == 1.0 and x["mass"] == 0.0]
                    if not rs:
                        continue
                    st = [x["stats"] for x in rs]
                    top = max(st, key=lambda s: s["max_vfrac"])
                    L.append(f"| G2 {key} nominal | {nm} | {len(rs)} | {max(s['max_abs_a'] for s in st):.2f} | {sum(s['n_a_gt10'] for s in st)} / {sum(s['n_a_gt15'] for s in st)} (of {sum(s['policy_steps'] for s in st)}) | "
                             f"{top['max_vfrac']:.3f} ({top['max_vfrac_joint']}) | {max(x['vfrac_1khz_max'] for x in rs):.3f} | {sum(s['stage_trips']['air/feet'] for s in st)} | {sum(s['stage_trips']['slack'] for s in st)} |")
            if r.get("ref_margins"):
                for nm, flag in (("SAFE", True), ("HARDER", False)):
                    rs = [x for x in r["ref_margins"]["rows"] if x["safe"] == flag]
                    L.append(f"| training env fp32 (finite-diff dq) | {nm} | {len(rs)} | {max(x['max_abs_a'] for x in rs):.2f} | {sum(x['n_a_gt10'] for x in rs)} / {sum(x['n_a_gt15'] for x in rs)} (of {sum(x['steps'] for x in rs)}) | "
                             f"{max(x['max_vfrac_fd'] for x in rs):.3f} | - | {sum(x['stage_trips']['air/feet'] for x in rs)} | {sum(x['stage_trips']['slack'] for x in rs)} |")
            L.append("")
        if r.get("g5"):
            t = r["g5"]
            L += ["### G5 timing", "", "| n | DeployCore.step p50 | p99 | max | ONNX only p50 | p99 | CPU | onnxruntime | load avg |", "|---|---|---|---|---|---|---|---|---|",
                  (
                      f"| {t['n']} | {t['step_p50_ms']:.3f} ms | {t['step_p99_ms']:.3f} ms | {t['step_max_ms']:.2f} ms | {t['onnx_p50_ms']:.3f} ms | {t['onnx_p99_ms']:.3f} ms | {t['cpu']} | {t['onnxruntime']} | "
                      f"{', '.join(f'{v:.1f}' for v in t['loadavg']) if t['loadavg'] else '-'} |"
                  ), "", t["note"] + ".", ""]
    if cmp:
        L += ["## Unitree MJCF vs training MJCF", "",
              (
                  f"Total mass: training {cmp['total_mass'][0]:.3f} kg, Unitree {cmp['total_mass'][1]:.3f} kg. "
                  f"q0 pelvis height with the feet on the ground: training {cmp['q0_pelvis_height_feet_on_ground'][0]:.4f} m, Unitree {cmp['q0_pelvis_height_feet_on_ground'][1]:.4f} m. "
                  f"Unitree IMU sensors vs the state extraction (20 random states): |imu_gyro - qvel[3:6]| max {cmp['unitree_imu_vs_qvel_qpos_maxabs']['gyro']:.1e}, |imu_quat - qpos[3:7]| max {cmp['unitree_imu_vs_qvel_qpos_maxabs']['quat']:.1e}. "
                  f"Max joint range difference: {cmp['max_range_diff']:.2e} rad. Bodies only in the Unitree model: {cmp['bodies_only_in_unitree'] or 'none'}."
              ), "",
              "| body | mass train [kg] | mass Unitree [kg] | COM train | COM Unitree |", "|---|---|---|---|---|"]
        for x in cmp["bodies_mass_differs"]:
            L.append(f"| {x['body']} | {x['mass'][0]:.4f} | {x['mass'][1]:.4f} | {[round(v, 4) for v in x['ipos'][0]]} | {[round(v, 4) for v in x['ipos'][1]]} |")
        L += ["", "| joint | armature train / Unitree | damping | frictionloss | effort train / Unitree / deploy config |", "|---|---|---|---|---|"]
        for j in cmp["joints"]:
            L.append(f"| {j['joint']} | {j['armature'][0]:.4f} / {j['armature'][1]:.4f} | {j['damping'][0]:.3f} / {j['damping'][1]:.3f} | {j['frictionloss'][0]:.3f} / {j['frictionloss'][1]:.3f} | "
                     f"{j['effort'][0]:.0f} / {j['effort'][1]:.0f} / {j['effort'][2]:.0f} |")
        L.append("")
    return "\n".join(L)


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# ============================================================================================ V1 omnidirectional vel gate

VEL_SEQUENCE_SEGMENTS: tuple[tuple[str, float, float, float, float, float], ...] = (
    ("stand_start", 0.0, 2.0, 0.0, 0.0, 0.0),
    ("fwd", 2.0, 6.0, 0.80, 0.0, 0.0),
    ("bwd", 6.0, 10.0, -0.50, 0.0, 0.0),
    ("side_L", 10.0, 13.5, 0.0, 0.40, 0.0),
    ("side_R", 13.5, 17.0, 0.0, -0.40, 0.0),
    ("turn_L", 17.0, 20.5, 0.0, 0.0, 1.00),
    ("turn_R", 20.5, 24.0, 0.0, 0.0, -1.00),
    ("stand_end", 24.0, 26.5, 0.0, 0.0, 0.0),
)
VEL_SEQUENCE_DEFAULT_DURATION_S: float = VEL_SEQUENCE_SEGMENTS[-1][2]  # 26.5 s
VEL_SEGMENT_SETTLE_S: float = 0.5  # transition settle skipped inside each segment for steady-state RMSE
VEL_DR_LATENCY_CHOICES: tuple[int, ...] = (0, 5, 10, 15, 20)


def build_vel_sequence_segments(seq_duration_s: float | None = None) -> list[dict]:
    """Build labeled choreographed sequence segments (default 26.5 s total; scales proportionally if overridden)."""
    total = VEL_SEQUENCE_DEFAULT_DURATION_S if seq_duration_s is None else float(seq_duration_s)
    if total <= 0.0:
        raise ValueError(f"seq_duration_s must be positive, got {total}")
    scale = total / VEL_SEQUENCE_DEFAULT_DURATION_S
    segs: list[dict] = []
    for name, t0, t1, vx, vy, wz in VEL_SEQUENCE_SEGMENTS:
        s0 = round(t0 * scale, 6)
        s1 = round(t1 * scale, 6)
        seg_dur = max(s1 - s0, 0.0)
        # Default segments are all >= 2.0 s -> settle_s = exact 0.5 s; shrinks gracefully for short test durations.
        settle_s = round(min(VEL_SEGMENT_SETTLE_S, 0.25 * seg_dur), 6)
        segs.append({
            "name": name,
            "t_start": s0,
            "t_end": s1,
            "settle_s": settle_s,
            "steady_window": [round(s0 + settle_s, 6), s1],
            "cmd_vel": [float(vx), float(vy), float(wz)],
        })
    return segs


def build_vel_profiles(
    duration_s: float = 8.0,
    seq_duration_s: float | None = None,
    cmd_vel_file: Path | None = None,
) -> tuple[dict[str, dict], str]:
    """Build evaluation profile definitions and the single profile name eligible for video recording."""
    if cmd_vel_file is not None and Path(cmd_vel_file).exists():
        sched = gc.parse_cmd_vel_schedule(Path(cmd_vel_file).read_text())
        return {
            "custom": {
                "duration_s": float(duration_s),
                "schedule": sched,
                "segments": None,
            }
        }, "custom"

    dur = float(duration_s)
    seq_segs = build_vel_sequence_segments(seq_duration_s)
    seq_dur = float(seq_segs[-1]["t_end"])
    profiles: dict[str, dict] = {
        "standby": {"duration_s": dur, "schedule": [(0.0, 0.0, 0.0, 0.0)], "segments": None},
        "fwd": {"duration_s": dur, "schedule": [(0.0, 0.80, 0.0, 0.0)], "segments": None},
        "bwd": {"duration_s": dur, "schedule": [(0.0, -0.50, 0.0, 0.0)], "segments": None},
        "side_L": {"duration_s": dur, "schedule": [(0.0, 0.0, 0.40, 0.0)], "segments": None},
        "side_R": {"duration_s": dur, "schedule": [(0.0, 0.0, -0.40, 0.0)], "segments": None},
        "turn_L": {"duration_s": dur, "schedule": [(0.0, 0.0, 0.0, 1.00)], "segments": None},
        "turn_R": {"duration_s": dur, "schedule": [(0.0, 0.0, 0.0, -1.00)], "segments": None},
        "compound": {
            "duration_s": dur,
            "schedule": [(0.0, 0.70, 0.25, -0.60), (dur * 0.6, 0.0, 0.0, 0.0)],
            "segments": None,
        },
        "sequence": {
            "duration_s": seq_dur,
            "schedule": [(s["t_start"], s["cmd_vel"][0], s["cmd_vel"][1], s["cmd_vel"][2]) for s in seq_segs],
            "segments": seq_segs,
        },
    }
    return profiles, "sequence"


def _euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert ZYX intrinsic (yaw, pitch, roll) [rad] to unit quaternion ``(w, x, y, z)``."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    q = np.array(
        [
            cy * cp * cr + sy * sp * sr,
            cy * cp * sr - sy * sp * cr,
            cy * sp * cr + sy * cp * sr,
            sy * cp * cr - cy * sp * sr,
        ],
        dtype=np.float64,
    )
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _vel_trial_seed(base_seed: int, profile: str, trial: int) -> int:
    """Deterministic 31-bit seed from ``(base_seed, profile, trial)`` (independent of PYTHONHASHSEED & worker order)."""
    digest = hashlib.sha256(f"vel_dr:{int(base_seed)}:{profile}:{int(trial)}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def sample_vel_dr(
    base_seed: int,
    profile: str,
    trial: int,
    nj: int,
    roughness: str,
    friction_patches: str,
    *,
    allow_nominal_trial0: bool = True,
    friction_range: tuple[float, float] = (0.45, 1.20),
) -> dict:
    """Sample deterministic per-(profile, trial) DR settings.

    When ``allow_nominal_trial0=True`` (default), trial 0 is exact nominal baseline:
      latency_ms=5, kp_scale=1.0, extra_mass=0.0, friction=0.8 (or patcher-controlled), init_noise=0, cmd_scale=1.0, roughness_seed=0.
    Other trials (and trial 0 when ``allow_nominal_trial0=False``) draw independent seeded perturbations across
    latency, kp, torso mass, uniform friction (when ``friction_patches == 'none'``), initial pose
    (yaw/roll/pitch/joints), command magnitude scale (1.0 for standby), and roughness heightfield seed
    (when ``roughness != 'flat'``).
    """
    trial_seed = _vel_trial_seed(base_seed, profile, trial)
    if allow_nominal_trial0 and trial == 0:
        q_noise = np.zeros(nj, dtype=np.float64)
        return {
            "nominal": True,
            "trial_seed": trial_seed,
            "latency_ms": 5,
            "kp_scale": 1.0,
            "extra_mass": 0.0,
            "friction": 0.8 if friction_patches == "none" else None,
            "model_friction": 0.8,
            "init_yaw_rad": 0.0,
            "init_roll_rad": 0.0,
            "init_pitch_rad": 0.0,
            "init_q_noise": q_noise,
            "init_q_noise_max": 0.0,
            "init_q_noise_rms": 0.0,
            "cmd_scale": 1.0,
            "roughness_seed": 0,
        }

    rng = np.random.default_rng(trial_seed)
    latency_ms = int(VEL_DR_LATENCY_CHOICES[int(rng.integers(0, len(VEL_DR_LATENCY_CHOICES)))])
    kp_scale = float(rng.uniform(0.85, 1.15))
    extra_mass = float(rng.uniform(0.0, 1.8))
    friction = float(rng.uniform(float(friction_range[0]), float(friction_range[1]))) if friction_patches == "none" else None
    model_friction = friction if friction is not None else 0.8
    init_yaw_rad = float(rng.uniform(-0.20, 0.20))
    init_roll_rad = float(rng.uniform(-0.03, 0.03))
    init_pitch_rad = float(rng.uniform(-0.03, 0.03))
    q_noise = rng.uniform(-0.03, 0.03, size=nj).astype(np.float64)
    cmd_scale = 1.0 if profile == "standby" else float(rng.uniform(0.80, 1.15))
    roughness_seed = int(rng.integers(1, 2**31 - 1)) if roughness != "flat" else 0
    return {
        "nominal": False,
        "trial_seed": trial_seed,
        "latency_ms": latency_ms,
        "kp_scale": kp_scale,
        "extra_mass": extra_mass,
        "friction": friction,
        "model_friction": model_friction,
        "init_yaw_rad": init_yaw_rad,
        "init_roll_rad": init_roll_rad,
        "init_pitch_rad": init_pitch_rad,
        "init_q_noise": q_noise,
        "init_q_noise_max": float(np.abs(q_noise).max()) if q_noise.size else 0.0,
        "init_q_noise_rms": rms(q_noise),
        "cmd_scale": cmd_scale,
        "roughness_seed": roughness_seed,
    }


def _vel_mp_context():
    """Prefer ``spawn`` for ProcessPoolExecutor to avoid fork-after-threads/CUDA/ONNX/EGL deadlocks."""
    if __name__ in ("sim2sim", "__main__"):
        return mp.get_context("spawn")
    return mp.get_context("fork")


def _ensure_headless_gl() -> None:
    """Use MuJoCo EGL on headless Linux even if another module imported mujoco before MUJOCO_GL=egl was set."""
    if sys.platform != "linux":
        return
    if os.environ.get("MUJOCO_GL", "").lower().strip() != "egl" and os.environ.get("DISPLAY"):
        return
    os.environ.setdefault("MUJOCO_GL", "egl")
    with suppress(Exception):
        from mujoco.egl import GLContext as EglGLContext
        from mujoco.rendering.classic import gl_context as _mj_glc

        if getattr(_mj_glc, "GLContext", None) is not EglGLContext:
            _mj_glc.GLContext = EglGLContext


def _vel_run_trial(job: dict) -> dict:
    """Run one independent 1 kHz Sim2Sim vel-gate trial (optionally recording video for trial 0 of sequence/custom)."""
    ckpt = str(job["ckpt"])
    name = str(job["profile"])
    trial = int(job["trial"])
    base_seed = int(job["seed"])
    duration_s = float(job["duration_s"])
    sched = job["schedule"]
    segments = job.get("segments")
    lock = bool(job["lock"])
    rec_cfg = job.get("record")

    roughness = os.environ.get(ROUGHNESS_ENV, "flat") or "flat"
    friction_patches = os.environ.get(FRICTION_PATCHES_ENV, "none") or "none"

    cfg = load_cfg(ckpt)
    src = load_vel_source(ckpt)
    policy = load_policy(ckpt)
    dr = sample_vel_dr(base_seed, name, trial, len(cfg.joint_names), roughness, friction_patches)
    cmd_scale = float(dr["cmd_scale"])

    m = unitree_model(dr["extra_mass"], dr["model_friction"], lock, roughness_seed=dr["roughness_seed"])
    rob = Robot(m, cfg.joint_names)
    pose0 = np.clip(src.stand_joint_pos + dr["init_q_noise"], cfg.soft_lower, cfg.soft_upper)
    quat0 = _euler_zyx_to_quat(dr["init_roll_rad"], dr["init_pitch_rad"], dr["init_yaw_rad"])
    rob.set_state(np.array([0.0, 0.0, src.stand_height], dtype=np.float64), quat0, pose0)
    rob.place_on_ground()

    sim = PDSim(rob, cfg, cfg.effort_limit, friction_patches=friction_patches)
    imu = sim.imu = make_imu(rob, {})
    sim.command(pose0, 0, cfg.kp * dr["kp_scale"], cfg.kd.copy())
    core = DeployCore(cfg, policy, src)
    core.reset(0)

    n_steps = max(1, round(duration_s / cfg.control_dt))
    settle_steps = min(25, max(0, n_steps // 4))  # 0.50 s settle for any duration >= 2.0 s

    lin_errs: list[float] = []
    yaw_errs: list[float] = []
    aborts: list[tuple[int, str]] = []
    actual_vx: list[float] = []
    actual_vy: list[float] = []
    actual_wz: list[float] = []
    cmd_vx: list[float] = []
    cmd_vy: list[float] = []
    cmd_wz: list[float] = []
    max_tilt_deg = float(np.degrees(tilt_of(rob.d.qpos[rob.fq + 3 : rob.fq + 7])))
    min_pelvis_z = float(rob.d.qpos[rob.fq + 2])
    elbow_ids = [i for i, jn in enumerate(cfg.joint_names) if jn in ("left_elbow_joint", "right_elbow_joint")]
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    max_elbow_rad = float(np.max(rob.jq()[elbow_ids])) if elbow_ids else -math.inf
    torso_wxy_sqs: list[float] = []
    fall_step = -1
    fall_seg_idx = -1

    seg_acc: list[dict] | None = None
    cur_seg_idx = 0
    if segments:
        seg_acc = [
            {
                "name": str(s["name"]),
                "t_start": float(s["t_start"]),
                "t_end": float(s["t_end"]),
                "settle_s": float(s["settle_s"]),
                "steady_window": list(s["steady_window"]),
                "cmd_vel_nominal": [float(v) for v in s["cmd_vel"]],
                "cmd_vel": [float(v * cmd_scale) for v in s["cmd_vel"]],
                "steps": 0,
                "steady_steps": 0,
                "fell": False,
                "lin_errs": [],
                "yaw_errs": [],
                "actual_vx": [],
                "actual_vy": [],
                "actual_wz": [],
                "cmd_vx": [],
                "cmd_vy": [],
                "cmd_wz": [],
                "max_tilt_deg": -math.inf,
                "min_pelvis_z": math.inf,
                "max_elbow_rad": -math.inf,
                "torso_wxy_sqs": [],
            }
            for s in segments
        ]

    renderer = None
    d_vis = None
    cam = None
    opt = None
    look = None
    stride = 1
    actual_fps = 25.0
    mp4_path: Path | None = None
    json_path: Path | None = None
    traj_t: list[float] = []
    traj_segment: list[str] = []
    traj_cmd_vel: list[list[float]] = []
    traj_actual_vel: list[list[float]] = []
    traj_pelvis_z: list[float] = []
    traj_tilt_deg: list[float] = []

    try:
        if rec_cfg is not None:
            import imageio.v2 as imageio

            _ensure_headless_gl()
            rec_w, rec_h, rec_fps = int(rec_cfg["width"]), int(rec_cfg["height"]), int(rec_cfg["fps"])
            mp4_path = Path(rec_cfg["mp4_path"])
            json_path = Path(rec_cfg["json_path"])
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), rec_w)
            m.vis.global_.offheight = max(int(m.vis.global_.offheight), rec_h)
            stride = max(round(1.0 / (cfg.control_dt * rec_fps)), 1)
            actual_fps = 1.0 / (cfg.control_dt * stride)
            renderer = mujoco.Renderer(m, height=rec_h, width=rec_w)
            d_vis = mujoco.MjData(m)
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.azimuth = 135.0
            cam.elevation = -15.0
            cam.distance = 3.0
            opt = mujoco.MjvOption()
            writer_ctx = imageio.get_writer(
                mp4_path,
                fps=actual_fps,
                codec="libx264",
                quality=7,
                macro_block_size=8,
                pixelformat="yuv420p",
                ffmpeg_params=["-movflags", "+faststart"],
            )
        else:
            writer_ctx = nullcontext(None)

        st = 0
        with writer_ctx as writer:
            for st in range(n_steps):
                t_s = round(st * cfg.control_dt, 9)
                if seg_acc is not None:
                    while cur_seg_idx + 1 < len(seg_acc) and t_s + 1e-9 >= seg_acc[cur_seg_idx + 1]["t_start"]:
                        cur_seg_idx += 1
                    cur_seg = seg_acc[cur_seg_idx]
                    seg_name = cur_seg["name"]
                    c_raw = tuple(cur_seg["cmd_vel"])
                else:
                    cur_seg = None
                    seg_name = name
                    c0 = gc.eval_cmd_vel_schedule(sched, t_s)
                    c_raw = (c0[0] * cmd_scale, c0[1] * cmd_scale, c0[2] * cmd_scale)

                q, dq, gyro, quat = rob.state()
                if imu is not None:
                    gyro, quat = imu.observe(gyro, quat, core.frame)
                r = core.step(q, dq, gyro, quat, advance=(name != "standby"), cmd_vel=c_raw)
                sim.frame = st
                sim.command(r.q_target, dr["latency_ms"])
                if r.abort:
                    aborts.append((st, r.abort))
                for _ in range(20):
                    sim.step_ms()

                quat_now = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
                pelvis_z = float(rob.d.qpos[rob.fq + 2])
                tilt_deg = float(np.degrees(tilt_of(quat_now)))
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                min_pelvis_z = min(min_pelvis_z, pelvis_z)
                elbow_step = float(np.max(rob.jq()[elbow_ids])) if elbow_ids else float("nan")
                if math.isfinite(elbow_step):
                    max_elbow_rad = max(max_elbow_rad, elbow_step)
                torso_wxy_sq = float("nan")
                if torso_id >= 0:
                    _v6 = np.zeros(6, dtype=np.float64)
                    mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, torso_id, _v6, 1)
                    torso_wxy_sq = float(_v6[0] * _v6[0] + _v6[1] * _v6[1])
                    torso_wxy_sqs.append(torso_wxy_sq)
                vw = rob.d.qvel[rob.fv : rob.fv + 3]
                yaw = math.atan2(
                    2.0 * (quat_now[0] * quat_now[3] + quat_now[1] * quat_now[2]),
                    1.0 - 2.0 * (quat_now[2] ** 2 + quat_now[3] ** 2),
                )
                vx_h = float(math.cos(yaw) * vw[0] + math.sin(yaw) * vw[1])
                vy_h = float(-math.sin(yaw) * vw[0] + math.cos(yaw) * vw[1])
                wz_w = float(quat_to_mat(quat_now)[2] @ rob.d.qvel[rob.fv + 3 : rob.fv + 6])
                did_fall = fell(rob)

                if cur_seg is not None:
                    cur_seg["steps"] += 1
                    cur_seg["max_tilt_deg"] = max(cur_seg["max_tilt_deg"], tilt_deg)
                    cur_seg["min_pelvis_z"] = min(cur_seg["min_pelvis_z"], pelvis_z)
                    if math.isfinite(elbow_step):
                        cur_seg["max_elbow_rad"] = max(cur_seg["max_elbow_rad"], elbow_step)
                    if math.isfinite(torso_wxy_sq):
                        cur_seg["torso_wxy_sqs"].append(torso_wxy_sq)
                    if did_fall:
                        cur_seg["fell"] = True

                if writer is not None and (st % stride == 0 or did_fall):
                    d_vis.qpos[:] = rob.d.qpos
                    d_vis.time = rob.d.time
                    mujoco.mj_kinematics(m, d_vis)
                    mujoco.mj_camlight(m, d_vis)
                    target = np.array([float(rob.d.qpos[rob.fq]), float(rob.d.qpos[rob.fq + 1]), 0.8], dtype=np.float64)
                    look = target if look is None else 0.75 * look + 0.25 * target
                    cam.lookat[:] = look
                    renderer.update_scene(d_vis, camera=cam, scene_option=opt)
                    writer.append_data(renderer.render())
                    cmd_v = [0.0, 0.0, 0.0] if r.cmd_vel is None else [float(r.cmd_vel[0]), float(r.cmd_vel[1]), float(r.cmd_vel[2])]
                    traj_t.append(round((st + 1) * cfg.control_dt, 4))
                    traj_segment.append(seg_name)
                    traj_cmd_vel.append([round(x, 4) for x in cmd_v])
                    traj_actual_vel.append([round(vx_h, 4), round(vy_h, 4), round(wz_w, 4)])
                    traj_pelvis_z.append(round(pelvis_z, 4))
                    traj_tilt_deg.append(round(tilt_deg, 2))

                if did_fall:
                    fall_step = st
                    fall_seg_idx = cur_seg_idx if cur_seg is not None else -1
                    break

                if r.cmd_vel is not None:
                    lin_err = math.hypot(vx_h - r.cmd_vel[0], vy_h - r.cmd_vel[1])
                    yaw_err = abs(wz_w - r.cmd_vel[2])
                    if st >= settle_steps:
                        lin_errs.append(lin_err)
                        yaw_errs.append(yaw_err)
                        actual_vx.append(vx_h)
                        actual_vy.append(vy_h)
                        actual_wz.append(wz_w)
                        cmd_vx.append(float(r.cmd_vel[0]))
                        cmd_vy.append(float(r.cmd_vel[1]))
                        cmd_wz.append(float(r.cmd_vel[2]))
                    if cur_seg is not None and (t_s + 1e-9 >= cur_seg["t_start"] + cur_seg["settle_s"]):
                        cur_seg["steady_steps"] += 1
                        cur_seg["lin_errs"].append(lin_err)
                        cur_seg["yaw_errs"].append(yaw_err)
                        cur_seg["actual_vx"].append(vx_h)
                        cur_seg["actual_vy"].append(vy_h)
                        cur_seg["actual_wz"].append(wz_w)
                        cur_seg["cmd_vx"].append(float(r.cmd_vel[0]))
                        cur_seg["cmd_vy"].append(float(r.cmd_vel[1]))
                        cur_seg["cmd_wz"].append(float(r.cmd_vel[2]))
    finally:
        if renderer is not None:
            renderer.close()

    dr_summary = {
        "nominal": bool(dr["nominal"]),
        "trial_seed": int(dr["trial_seed"]),
        "latency_ms": int(dr["latency_ms"]),
        "kp_scale": round(float(dr["kp_scale"]), 6),
        "extra_mass": round(float(dr["extra_mass"]), 6),
        "friction": round(float(dr["friction"]), 6) if dr["friction"] is not None else None,
        "init_yaw_rad": round(float(dr["init_yaw_rad"]), 6),
        "init_roll_rad": round(float(dr["init_roll_rad"]), 6),
        "init_pitch_rad": round(float(dr["init_pitch_rad"]), 6),
        "init_q_noise_max": round(float(dr["init_q_noise_max"]), 6),
        "init_q_noise_rms": round(float(dr["init_q_noise_rms"]), 6),
        "cmd_scale": round(float(dr["cmd_scale"]), 6),
        "roughness_seed": int(dr["roughness_seed"]),
    }

    row: dict = {
        "profile": name,
        "trial": trial,
        "duration_s": duration_s,
        "dr": dr_summary,
        "steps": st + 1,
        "fall": fall_step >= 0,
        "fall_step": fall_step,
        "n_aborts": len(aborts),
        "first_abort": list(aborts[0]) if aborts else None,
        "lin_vel_rmse": float(np.sqrt(np.mean(np.square(lin_errs)))) if lin_errs else float("nan"),
        "yaw_vel_rmse": float(np.sqrt(np.mean(np.square(yaw_errs)))) if yaw_errs else float("nan"),
        "max_tilt_deg": max_tilt_deg,
        "min_pelvis_z": min_pelvis_z,
        "max_elbow_rad": max_elbow_rad if math.isfinite(max_elbow_rad) else float("nan"),
        "elbow_hyperext": bool(math.isfinite(max_elbow_rad) and max_elbow_rad > 1.57),
        "torso_ang_vel_xy_rms": float(np.sqrt(np.mean(torso_wxy_sqs))) if torso_wxy_sqs else float("nan"),
        "mean_actual_vx": float(np.mean(actual_vx)) if actual_vx else float("nan"),
        "mean_actual_vy": float(np.mean(actual_vy)) if actual_vy else float("nan"),
        "mean_actual_wz": float(np.mean(actual_wz)) if actual_wz else float("nan"),
        "mean_cmd_vx": float(np.mean(cmd_vx)) if cmd_vx else float("nan"),
        "mean_cmd_vy": float(np.mean(cmd_vy)) if cmd_vy else float("nan"),
        "mean_cmd_wz": float(np.mean(cmd_wz)) if cmd_wz else float("nan"),
        "max_vfrac": float(sim.vmax),
        "final_xy": [float(rob.d.qpos[rob.fq]), float(rob.d.qpos[rob.fq + 1])],
    }

    if seg_acc is not None:
        seg_out: dict[str, dict] = {}
        for idx, sa in enumerate(seg_acc):
            reached = sa["steps"] > 0
            survived = (fall_step < 0) or (idx < fall_seg_idx)
            seg_out[sa["name"]] = {
                "t_start": sa["t_start"],
                "t_end": sa["t_end"],
                "settle_s": sa["settle_s"],
                "steady_window": sa["steady_window"],
                "cmd_vel": sa["cmd_vel"],
                "steps": int(sa["steps"]),
                "steady_steps": int(sa["steady_steps"]),
                "reached": bool(reached),
                "survived": bool(survived),
                "fell": bool(sa["fell"]),
                "lin_vel_rmse": float(np.sqrt(np.mean(np.square(sa["lin_errs"])))) if sa["lin_errs"] else float("nan"),
                "yaw_vel_rmse": float(np.sqrt(np.mean(np.square(sa["yaw_errs"])))) if sa["yaw_errs"] else float("nan"),
                "max_tilt_deg": float(sa["max_tilt_deg"]) if reached else float("nan"),
                "min_pelvis_z": float(sa["min_pelvis_z"]) if reached else float("nan"),
                "max_elbow_rad": float(sa["max_elbow_rad"]) if reached and math.isfinite(sa["max_elbow_rad"]) else float("nan"),
                "torso_ang_vel_xy_rms": float(np.sqrt(np.mean(sa["torso_wxy_sqs"]))) if sa["torso_wxy_sqs"] else float("nan"),
                "mean_actual_vx": float(np.mean(sa["actual_vx"])) if sa["actual_vx"] else float("nan"),
                "mean_actual_vy": float(np.mean(sa["actual_vy"])) if sa["actual_vy"] else float("nan"),
                "mean_actual_wz": float(np.mean(sa["actual_wz"])) if sa["actual_wz"] else float("nan"),
                "mean_cmd_vx": float(np.mean(sa["cmd_vx"])) if sa["cmd_vx"] else float("nan"),
                "mean_cmd_vy": float(np.mean(sa["cmd_vy"])) if sa["cmd_vy"] else float("nan"),
                "mean_cmd_wz": float(np.mean(sa["cmd_wz"])) if sa["cmd_wz"] else float("nan"),
            }
        row["segments"] = seg_out

    if mp4_path is not None and json_path is not None:
        row["video"] = str(mp4_path)
        row["sidecar"] = str(json_path)
        row["video_frames"] = len(traj_t)
        row["video_fps"] = actual_fps
        sidecar = {
            "tag": str(rec_cfg["tag"]),
            "ckpt": ckpt,
            "roughness": roughness,
            "friction_patches": friction_patches,
            "fps": actual_fps,
            "width": int(rec_cfg["width"]),
            "height": int(rec_cfg["height"]),
            "num_frames": len(traj_t),
            "actual_vel_cols": ["vx_h", "vy_h", "wz_w"],
            **({"segments_schedule": segments} if segments else {}),
            **row,
            "t": traj_t,
            "segment": traj_segment,
            "cmd_vel": traj_cmd_vel,
            "actual_vel": traj_actual_vel,
            "pelvis_z": traj_pelvis_z,
            "tilt_deg": traj_tilt_deg,
        }
        json_path.write_text(json.dumps(strip(sidecar), indent=1))

    return row


def _stat_dist(vals, *, include_min: bool = False, include_p05: bool = False) -> dict[str, float | None]:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    keys = ["mean", "std", "p50", "p95", "max"]
    if include_p05:
        keys.append("p05")
    if include_min:
        keys.append("min")
    if not xs:
        return {k: None for k in keys}
    a = np.asarray(xs, dtype=np.float64)
    out: dict[str, float | None] = {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=0)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
    }
    if include_p05:
        out["p05"] = float(np.percentile(a, 5))
    if include_min:
        out["min"] = float(np.min(a))
    return out


def _finite_mean(vals) -> float | None:
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(xs)) if xs else None


def _aggregate_vel_profile(name: str, prof_meta: dict, trs: list[dict]) -> dict:
    trs = sorted(trs, key=lambda r: int(r["trial"]))
    n_tr = len(trs)
    n_surv = sum(not r["fall"] for r in trs)
    n_ab_free = sum(int(r["n_aborts"]) == 0 for r in trs)
    nom = trs[0]

    lin_s = _stat_dist([r["lin_vel_rmse"] for r in trs])
    yaw_s = _stat_dist([r["yaw_vel_rmse"] for r in trs])
    tilt_s = _stat_dist([r["max_tilt_deg"] for r in trs])
    z_s = _stat_dist([r["min_pelvis_z"] for r in trs], include_min=True, include_p05=True)
    vf_s = _stat_dist([r["max_vfrac"] for r in trs])
    elb_s = _stat_dist([r.get("max_elbow_rad") for r in trs])
    tw_s = _stat_dist([r.get("torso_ang_vel_xy_rms") for r in trs])

    row: dict = {
        "profile": name,
        "duration_s": float(prof_meta["duration_s"]),
        "n_trials": int(n_tr),
        "n_survived": int(n_surv),
        "n_falls": int(n_tr - n_surv),
        "survival_rate": float(n_surv / n_tr) if n_tr else 0.0,
        "n_abort_free": int(n_ab_free),
        "abort_free_rate": float(n_ab_free / n_tr) if n_tr else 0.0,
        "n_aborts": int(sum(int(r["n_aborts"]) for r in trs)),
        "fall": bool(n_surv < n_tr),
        "fall_step": int(nom["fall_step"]),
        "steps": int(nom["steps"]),
        "lin_vel_rmse": lin_s["mean"],
        "lin_vel_rmse_mean": lin_s["mean"],
        "lin_vel_rmse_std": lin_s["std"],
        "lin_vel_rmse_p50": lin_s["p50"],
        "lin_vel_rmse_p95": lin_s["p95"],
        "lin_vel_rmse_max": lin_s["max"],
        "yaw_vel_rmse": yaw_s["mean"],
        "yaw_vel_rmse_mean": yaw_s["mean"],
        "yaw_vel_rmse_std": yaw_s["std"],
        "yaw_vel_rmse_p50": yaw_s["p50"],
        "yaw_vel_rmse_p95": yaw_s["p95"],
        "yaw_vel_rmse_max": yaw_s["max"],
        "max_tilt_deg": tilt_s["max"],
        "max_tilt_deg_mean": tilt_s["mean"],
        "max_tilt_deg_p95": tilt_s["p95"],
        "max_tilt_deg_max": tilt_s["max"],
        "min_pelvis_z": z_s["min"],
        "min_pelvis_z_mean": z_s["mean"],
        "min_pelvis_z_p05": z_s["p05"],
        "min_pelvis_z_min": z_s["min"],
        "max_vfrac": vf_s["max"],
        "max_vfrac_mean": vf_s["mean"],
        "max_vfrac_p95": vf_s["p95"],
        "max_vfrac_max": vf_s["max"],
        "max_elbow_rad": elb_s["max"],
        "max_elbow_rad_mean": elb_s["mean"],
        "max_elbow_rad_p95": elb_s["p95"],
        "max_elbow_rad_max": elb_s["max"],
        "elbow_hyperext": bool(elb_s["max"] is not None and elb_s["max"] > 1.57),
        "torso_ang_vel_xy_rms": tw_s["mean"],
        "torso_ang_vel_xy_rms_mean": tw_s["mean"],
        "torso_ang_vel_xy_rms_p95": tw_s["p95"],
        "torso_ang_vel_xy_rms_max": tw_s["max"],
        "mean_actual_vx": _finite_mean([r["mean_actual_vx"] for r in trs]),
        "mean_actual_vy": _finite_mean([r["mean_actual_vy"] for r in trs]),
        "mean_actual_wz": _finite_mean([r["mean_actual_wz"] for r in trs]),
        "mean_cmd_vx": _finite_mean([r["mean_cmd_vx"] for r in trs]),
        "mean_cmd_vy": _finite_mean([r["mean_cmd_vy"] for r in trs]),
        "mean_cmd_wz": _finite_mean([r["mean_cmd_wz"] for r in trs]),
        "nominal_fall": bool(nom["fall"]),
        "nominal_lin_vel_rmse": nom["lin_vel_rmse"],
        "nominal_yaw_vel_rmse": nom["yaw_vel_rmse"],
        "nominal_max_tilt_deg": nom["max_tilt_deg"],
        "nominal_min_pelvis_z": nom["min_pelvis_z"],
        "nominal_max_vfrac": nom["max_vfrac"],
        "nominal_max_elbow_rad": nom.get("max_elbow_rad"),
        "nominal_torso_ang_vel_xy_rms": nom.get("torso_ang_vel_xy_rms"),
        "final_xy": nom["final_xy"],
    }

    if prof_meta.get("segments"):
        agg_segs: dict[str, dict] = {}
        for s_def in prof_meta["segments"]:
            sn = str(s_def["name"])
            seg_list = [r["segments"][sn] for r in trs if "segments" in r and sn in r["segments"]]
            n_reached = sum(bool(s["reached"]) for s in seg_list)
            n_seg_surv = sum(bool(s["survived"]) for s in seg_list)
            slin = _stat_dist([s["lin_vel_rmse"] for s in seg_list])
            syaw = _stat_dist([s["yaw_vel_rmse"] for s in seg_list])
            stilt = _stat_dist([s["max_tilt_deg"] for s in seg_list])
            sz = _stat_dist([s["min_pelvis_z"] for s in seg_list], include_min=True, include_p05=True)
            selb = _stat_dist([s.get("max_elbow_rad") for s in seg_list])
            stw = _stat_dist([s.get("torso_ang_vel_xy_rms") for s in seg_list])
            agg_segs[sn] = {
                "t_start": float(s_def["t_start"]),
                "t_end": float(s_def["t_end"]),
                "settle_s": float(s_def["settle_s"]),
                "steady_window": list(s_def["steady_window"]),
                "cmd_vel_nominal": list(s_def["cmd_vel"]),
                "n_trials": int(n_tr),
                "n_reached": int(n_reached),
                "n_survived": int(n_seg_surv),
                "survival_rate": float(n_seg_surv / n_tr) if n_tr else 0.0,
                "lin_vel_rmse": slin["mean"],
                "lin_vel_rmse_mean": slin["mean"],
                "lin_vel_rmse_std": slin["std"],
                "lin_vel_rmse_p50": slin["p50"],
                "lin_vel_rmse_p95": slin["p95"],
                "lin_vel_rmse_max": slin["max"],
                "yaw_vel_rmse": syaw["mean"],
                "yaw_vel_rmse_mean": syaw["mean"],
                "yaw_vel_rmse_std": syaw["std"],
                "yaw_vel_rmse_p50": syaw["p50"],
                "yaw_vel_rmse_p95": syaw["p95"],
                "yaw_vel_rmse_max": syaw["max"],
                "max_tilt_deg": stilt["max"],
                "max_tilt_deg_mean": stilt["mean"],
                "max_tilt_deg_p95": stilt["p95"],
                "max_tilt_deg_max": stilt["max"],
                "min_pelvis_z": sz["min"],
                "min_pelvis_z_mean": sz["mean"],
                "min_pelvis_z_p05": sz["p05"],
                "min_pelvis_z_min": sz["min"],
                "max_elbow_rad": selb["max"],
                "max_elbow_rad_max": selb["max"],
                "torso_ang_vel_xy_rms": stw["mean"],
                "torso_ang_vel_xy_rms_mean": stw["mean"],
                "mean_actual_vx": _finite_mean([s["mean_actual_vx"] for s in seg_list]),
                "mean_actual_vy": _finite_mean([s["mean_actual_vy"] for s in seg_list]),
                "mean_actual_wz": _finite_mean([s["mean_actual_wz"] for s in seg_list]),
                "mean_cmd_vx": _finite_mean([s["mean_cmd_vx"] for s in seg_list]),
                "mean_cmd_vy": _finite_mean([s["mean_cmd_vy"] for s in seg_list]),
                "mean_cmd_wz": _finite_mean([s["mean_cmd_wz"] for s in seg_list]),
            }
        row["segments"] = agg_segs

    if "video" in nom:
        row["video"] = nom["video"]
        row["sidecar"] = nom["sidecar"]
    return row


def _aggregate_vel_summary(rows: list[dict], trial_rows: list[dict], trials_per_profile: int) -> dict:
    total_trials = len(trial_rows)
    total_survived = sum(not r["fall"] for r in trial_rows)
    total_abort_free = sum(int(r["n_aborts"]) == 0 for r in trial_rows)
    all_lin = _stat_dist([r["lin_vel_rmse"] for r in trial_rows])
    all_yaw = _stat_dist([r["yaw_vel_rmse"] for r in trial_rows])
    all_tilt = _stat_dist([r["max_tilt_deg"] for r in trial_rows])
    all_z = _stat_dist([r["min_pelvis_z"] for r in trial_rows], include_min=True, include_p05=True)
    all_vf = _stat_dist([r["max_vfrac"] for r in trial_rows])
    all_elb = _stat_dist([r.get("max_elbow_rad") for r in trial_rows])
    all_tw = _stat_dist([r.get("torso_ang_vel_xy_rms") for r in trial_rows])
    seq_row = next((r for r in rows if r["profile"] == "sequence"), None)
    return {
        "n_profiles": len(rows),
        "trials_per_profile": int(trials_per_profile),
        "total_trials": int(total_trials),
        "total_survived": int(total_survived),
        "total_falls": int(total_trials - total_survived),
        "overall_survival_rate": float(total_survived / total_trials) if total_trials else 0.0,
        "overall_abort_free_rate": float(total_abort_free / total_trials) if total_trials else 0.0,
        "overall_lin_vel_rmse_mean": all_lin["mean"],
        "overall_lin_vel_rmse_std": all_lin["std"],
        "overall_lin_vel_rmse_p50": all_lin["p50"],
        "overall_lin_vel_rmse_p95": all_lin["p95"],
        "overall_lin_vel_rmse_max": all_lin["max"],
        "overall_yaw_vel_rmse_mean": all_yaw["mean"],
        "overall_yaw_vel_rmse_std": all_yaw["std"],
        "overall_yaw_vel_rmse_p50": all_yaw["p50"],
        "overall_yaw_vel_rmse_p95": all_yaw["p95"],
        "overall_yaw_vel_rmse_max": all_yaw["max"],
        "overall_max_tilt_deg_mean": all_tilt["mean"],
        "overall_max_tilt_deg_p95": all_tilt["p95"],
        "overall_max_tilt_deg_max": all_tilt["max"],
        "overall_min_pelvis_z_mean": all_z["mean"],
        "overall_min_pelvis_z_p05": all_z["p05"],
        "overall_min_pelvis_z_min": all_z["min"],
        "overall_max_vfrac_mean": all_vf["mean"],
        "overall_max_vfrac_p95": all_vf["p95"],
        "overall_max_vfrac_max": all_vf["max"],
        "overall_max_elbow_rad_mean": all_elb["mean"],
        "overall_max_elbow_rad_p95": all_elb["p95"],
        "overall_max_elbow_rad_max": all_elb["max"],
        "overall_elbow_hyperext": bool(all_elb["max"] is not None and all_elb["max"] > 1.57),
        "overall_torso_ang_vel_xy_rms_mean": all_tw["mean"],
        "overall_torso_ang_vel_xy_rms_p95": all_tw["p95"],
        "overall_torso_ang_vel_xy_rms_max": all_tw["max"],
        "sequence_survival_rate": seq_row["survival_rate"] if seq_row is not None else None,
        "survived_all": bool(total_survived == total_trials),
    }


def _print_vel_summary(res: dict, elapsed_s: float) -> None:
    s = res["summary"]
    print(
        f"\n  VEL SUMMARY {res['ckpt']} | roughness={res['roughness']} friction_patches={res['friction_patches']} "
        f"| trials={res['trials']}/profile ({s['total_trials']} total, seed={res['seed']}) | elapsed={elapsed_s:.1f}s",
        flush=True,
    )
    print(
        f"  {'profile':10s} | {'surv':>11s} | {'abFree':>6s} | {'lin_rmse mean+-std (p95)':>25s} | "
        f"{'yaw_rmse mean+-std (p95)':>25s} | {'tilt m/p95/max':>16s} | {'min_z p05/min':>13s} | {'vfrac p95/max':>13s}",
        flush=True,
    )
    print("  " + "-" * 136, flush=True)
    for r in res["rows"]:
        surv_str = f"{r['n_survived']:2d}/{r['n_trials']:<2d} ({100 * r['survival_rate']:5.1f}%)"
        lin_str = f"{fmt(r['lin_vel_rmse_mean'], 3)}+-{fmt(r['lin_vel_rmse_std'], 3)} ({fmt(r['lin_vel_rmse_p95'], 3)})"
        yaw_str = f"{fmt(r['yaw_vel_rmse_mean'], 3)}+-{fmt(r['yaw_vel_rmse_std'], 3)} ({fmt(r['yaw_vel_rmse_p95'], 3)})"
        tilt_str = f"{fmt(r['max_tilt_deg_mean'], 1)}/{fmt(r['max_tilt_deg_p95'], 1)}/{fmt(r['max_tilt_deg_max'], 1)}"
        z_str = f"{fmt(r['min_pelvis_z_p05'], 3)}/{fmt(r['min_pelvis_z_min'], 3)}"
        vf_str = f"{fmt(r['max_vfrac_p95'], 2)}/{fmt(r['max_vfrac_max'], 2)}"
        print(
            f"  {r['profile']:10s} | {surv_str:>11s} | {100 * r['abort_free_rate']:5.1f}% | {lin_str:>25s} | "
            f"{yaw_str:>25s} | {tilt_str:>16s} | {z_str:>13s} | {vf_str:>13s}",
            flush=True,
        )
    seq_row = next((r for r in res["rows"] if r["profile"] == "sequence" and "segments" in r), None)
    if seq_row is not None:
        print(
            f"\n  SEQUENCE SEGMENTS (duration={seq_row['duration_s']:.1f}s, steady-state skips initial transition settle):",
            flush=True,
        )
        print(
            f"  {'segment':11s} | {'window [s]':>13s} | {'cmd (vx,vy,wz)':>18s} | {'surv':>11s} | "
            f"{'lin_rmse mean+-std (p95)':>25s} | {'yaw_rmse mean+-std (p95)':>25s} | {'tilt m/max':>11s} | {'min_z':>6s}",
            flush=True,
        )
        print("  " + "-" * 136, flush=True)
        for sn, seg in seq_row["segments"].items():
            win = f"[{seg['t_start']:4.1f},{seg['t_end']:4.1f})"
            cv = seg["cmd_vel_nominal"]
            cmd_str = f"({cv[0]:+.2f},{cv[1]:+.2f},{cv[2]:+.2f})"
            surv_str = f"{seg['n_survived']:2d}/{seg['n_trials']:<2d} ({100 * seg['survival_rate']:5.1f}%)"
            lin_str = f"{fmt(seg['lin_vel_rmse_mean'], 3)}+-{fmt(seg['lin_vel_rmse_std'], 3)} ({fmt(seg['lin_vel_rmse_p95'], 3)})"
            yaw_str = f"{fmt(seg['yaw_vel_rmse_mean'], 3)}+-{fmt(seg['yaw_vel_rmse_std'], 3)} ({fmt(seg['yaw_vel_rmse_p95'], 3)})"
            tilt_str = f"{fmt(seg['max_tilt_deg_mean'], 1)}/{fmt(seg['max_tilt_deg_max'], 1)}"
            print(
                f"  {sn:11s} | {win:>13s} | {cmd_str:>18s} | {surv_str:>11s} | "
                f"{lin_str:>25s} | {yaw_str:>25s} | {tilt_str:>11s} | {fmt(seg['min_pelvis_z_min'], 3):>6s}",
                flush=True,
            )
    seq_surv_txt = f"{100 * s['sequence_survival_rate']:.1f}%" if s["sequence_survival_rate"] is not None else "n/a"
    print(
        f"  OVERALL: {s['total_survived']}/{s['total_trials']} survived ({100 * s['overall_survival_rate']:.1f}%), "
        f"abort-free {100 * s['overall_abort_free_rate']:.1f}%, "
        f"lin_rmse mean={fmt(s['overall_lin_vel_rmse_mean'], 3)} p95={fmt(s['overall_lin_vel_rmse_p95'], 3)}, "
        f"yaw_rmse mean={fmt(s['overall_yaw_vel_rmse_mean'], 3)} p95={fmt(s['overall_yaw_vel_rmse_p95'], 3)}, "
        f"tilt p95={fmt(s['overall_max_tilt_deg_p95'], 1)} max={fmt(s['overall_max_tilt_deg_max'], 1)}deg, "
        f"torso_wxy mean={fmt(s.get('overall_torso_ang_vel_xy_rms_mean'), 3)}, "
        f"elbow max={fmt(s.get('overall_max_elbow_rad_max'), 3)}rad, "
        f"sequence_surv={seq_surv_txt}, survived_all={s['survived_all']}",
        flush=True,
    )


def vel_gate(
    ckpt: str,
    cmd_vel_file: Path | None = None,
    duration_s: float = 8.0,
    lock: bool = False,
    record_dir: Path | str | None = None,
    record_tag: str = "vel",
    record_fps: int = 25,
    record_width: int = 800,
    record_height: int = 450,
    trials: int = 16,
    workers: int = 8,
    seed: int = 0,
    seq_duration_s: float | None = None,
) -> dict:
    """V1 omnidirectional velocity-mode Sim2Sim gate on 1 kHz torque-PD Unitree G1 MJCF.

    Evaluates symmetric individual velocity profiles (standby, fwd, bwd, side_L/R, turn_L/R, compound) plus a
    choreographed multi-action ``sequence`` profile over ``trials`` independent rollouts each (trial 0 = exact nominal
    baseline; trials 1..trials-1 = deterministic per-(profile, trial) seeded DR). When ``record_dir`` is provided,
    records ONLY the single choreographed ``sequence`` video (or ``custom`` when ``cmd_vel_file`` is given) on nominal
    trial 0 with an isolated ``d_vis`` for bit-exact physics parity vs ``record_dir=None``.
    """
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if seq_duration_s is not None and seq_duration_s <= 0.0:
        raise ValueError(f"seq_duration_s must be positive, got {seq_duration_s}")

    rec_dir = Path(record_dir) if record_dir is not None else None
    if rec_dir is not None:
        if record_fps <= 0 or record_width <= 0 or record_height <= 0:
            raise ValueError(f"record_fps/width/height must be positive, got {record_fps}/{record_width}x{record_height}")
        rec_dir.mkdir(parents=True, exist_ok=True)

    roughness = os.environ.get(ROUGHNESS_ENV, "flat") or "flat"
    friction_patches = os.environ.get(FRICTION_PATCHES_ENV, "none") or "none"
    profiles, record_profile = build_vel_profiles(
        duration_s=duration_s,
        seq_duration_s=seq_duration_s,
        cmd_vel_file=cmd_vel_file,
    )
    profile_order = list(profiles.keys())

    pool_jobs: list[dict] = []
    rec_job: dict | None = None
    for name in profile_order:
        meta = profiles[name]
        for trial in range(int(trials)):
            rec_cfg = None
            if rec_dir is not None and name == record_profile and trial == 0:
                rec_cfg = {
                    "mp4_path": str(rec_dir / f"{record_tag}__{ckpt}__{name}.mp4"),
                    "json_path": str(rec_dir / f"{record_tag}__{ckpt}__{name}.json"),
                    "tag": record_tag,
                    "fps": int(record_fps),
                    "width": int(record_width),
                    "height": int(record_height),
                }
            job = {
                "ckpt": ckpt,
                "profile": name,
                "trial": trial,
                "seed": int(seed),
                "duration_s": float(meta["duration_s"]),
                "schedule": meta["schedule"],
                "segments": meta["segments"],
                "lock": bool(lock),
                "record": rec_cfg,
            }
            if rec_cfg is not None:
                rec_job = job
            else:
                pool_jobs.append(job)

    total_jobs = len(pool_jobs) + (1 if rec_job is not None else 0)
    t0 = time.time()
    raw_results: list[dict] = []
    use_pool = int(workers) > 1 and len(pool_jobs) > 1
    progress_every = max(1, total_jobs // 6) if total_jobs >= 12 else total_jobs + 1

    if use_pool:
        n_workers = min(int(workers), len(pool_jobs))
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=_vel_mp_context()) as ex:
            futures = [ex.submit(_vel_run_trial, job) for job in pool_jobs]
            try:
                if rec_job is not None:
                    r_rec = _vel_run_trial(rec_job)
                    raw_results.append(r_rec)
                    print(
                        f"  VEL video -> {r_rec['video']} ({r_rec.get('video_frames', '?')} frames @ {r_rec.get('video_fps', record_fps):.1f} fps)",
                        flush=True,
                    )
                for fut in as_completed(futures):
                    raw_results.append(fut.result())
                    done = len(raw_results)
                    if done % progress_every == 0 or done == total_jobs:
                        print(f"  VEL [{time.time() - t0:.0f} s] {done}/{total_jobs} trials done", flush=True)
            except Exception:
                for fut in futures:
                    fut.cancel()
                raise
    else:
        all_jobs = ([rec_job] if rec_job is not None else []) + pool_jobs
        for job in all_jobs:
            r = _vel_run_trial(job)
            raw_results.append(r)
            if "video" in r:
                print(
                    f"  VEL video -> {r['video']} ({r.get('video_frames', '?')} frames @ {r.get('video_fps', record_fps):.1f} fps)",
                    flush=True,
                )

    prof_idx = {name: i for i, name in enumerate(profile_order)}
    trial_rows = sorted(raw_results, key=lambda r: (prof_idx[r["profile"]], int(r["trial"])))
    by_prof: dict[str, list[dict]] = {name: [] for name in profile_order}
    for r in trial_rows:
        by_prof[r["profile"]].append(r)

    rows = [_aggregate_vel_profile(name, profiles[name], by_prof[name]) for name in profile_order]
    summary = _aggregate_vel_summary(rows, trial_rows, int(trials))

    seq_dur_out = float(profiles["sequence"]["duration_s"]) if "sequence" in profiles else float(duration_s)
    res: dict = {
        "ckpt": ckpt,
        "free_walk": bool(load_cfg(ckpt).free_walk),
        "duration_s": float(duration_s),
        "seq_duration_s": seq_dur_out,
        "trials": int(trials),
        "seed": int(seed),
        "roughness": roughness,
        "friction_patches": friction_patches,
        "profiles": profile_order,
        "summary": summary,
        "rows": rows,
        "trial_rows": trial_rows,
        "survived_all": summary["survived_all"],
    }
    if rec_dir is not None:
        res["record_dir"] = str(rec_dir)
        rec_row = next((r for r in rows if "video" in r), None)
        if rec_row is not None:
            res["video"] = rec_row["video"]
            res["sidecar"] = rec_row["sidecar"]

    _print_vel_summary(res, time.time() - t0)
    return res


# ====================================================================================== Footstep-Walk Gate

FOOTSTEP_DEFAULT_PROFILES: tuple[str, ...] = (
    "standby",
    "fwd",
    "bwd",
    "side_L",
    "side_R",
    "turn_L",
    "turn_R",
    "sequence",
    "planner_goal",
    "planner_obstacle",
)
FOOTSTEP_PATH_PROFILES: tuple[str, ...] = (
    "path_straight",
    "path_arc",
    "path_scurve",
    "path_obs_static",
    "path_obs_dynamic",
    "path_terminal_stop",
)
FOOTSTEP_EGO_PROFILES: tuple[str, ...] = (
    "ego_random_forest",
)
FOOTSTEP_PATH_PROFILE_ALIASES: dict[str, str] = {
    "path_curve": "path_arc",
}
FOOTSTEP_DEFAULT_SAMPLER_NPZ: Path = REPO / "logs" / "footstep_sampler_rl_m3_v2" / "sampler_rl_np.npz"
FOOTSTEP_DEFAULT_LANDABILITY_NPZ: Path = REPO / "logs" / "landability_v3_gen0b_nopw" / "landability_np.npz"
FOOTSTEP_PLANNER_TIERS: tuple[str, ...] = (
    "sampler_qp",
    "astar_qp",
    "capture_stop",
    "ds_stop",
    "closing_snap",
    "cached_qp",
    "hold_step",
)
_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
FOOTSTEP_SOLE_HALF_SIZE = np.array([0.08, 0.035, 0.003], dtype=np.float64)
FOOTSTEP_TOE_HALF_SIZE = np.array([0.012, 0.036, 0.0045], dtype=np.float64)


def _resolve_npz_path_arg(raw: str | Path | None) -> str | None:
    """Resolve an optional ``.npz`` artifact CLI argument (``""`` / ``"none"`` disables loading)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "null", "off", "false"):
        return None
    p = Path(s)
    if not p.is_absolute() and not p.exists() and (REPO / p).exists():
        p = REPO / p
    return str(p)


def _capture_thread_env() -> dict[str, str | None]:
    """Capture BLAS/OpenMP thread environment variables for timing reproducibility."""
    return {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}


def _timing_stats_ms(vals: list[float]) -> dict[str, float | int | None]:
    """Compute med/p95/p99/mean/max latency stats [ms] for a list of timing samples."""
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not xs:
        return {"count": 0, "med": None, "p50": None, "p95": None, "p99": None, "mean": None, "max": None}
    a = np.asarray(xs, dtype=np.float64)
    p50 = float(np.percentile(a, 50))
    return {
        "count": int(a.size),
        "med": p50,
        "p50": p50,
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "mean": float(np.mean(a)),
        "max": float(np.max(a)),
    }


def _fs_transform_se2_path(knots: list[list[float]], mid0_xy: np.ndarray, yaw0: float) -> SE2Path:
    """Transform trial-local ``(K, 4)`` ``[x, y, psi, v_ref]`` knots into world ``SE2Path``."""
    arr = np.asarray(knots, dtype=np.float64)
    c, s = math.cos(float(yaw0)), math.sin(float(yaw0))
    xw = float(mid0_xy[0]) + c * arr[:, 0] - s * arr[:, 1]
    yw = float(mid0_xy[1]) + s * arr[:, 0] + c * arr[:, 1]
    psiw = np.asarray(wrap_to_pi_np(float(yaw0) + arr[:, 2]), dtype=np.float64)
    vref = arr[:, 3].astype(np.float64, copy=True)
    return SE2Path(xy=np.stack([xw, yw], axis=1), psi=psiw, v_ref=vref)


def _fs_terminal_v_profile(u: np.ndarray, v_cruise: float, decel_frac: float = 0.22) -> np.ndarray:
    """Smooth cosine deceleration ramp tapering to ``0.0`` at the terminal knot."""
    rem = np.clip((1.0 - u) / max(float(decel_frac), 1e-3), 0.0, 1.0)
    v = float(v_cruise) * 0.5 * (1.0 - np.cos(math.pi * rem))
    v[-1] = 0.0
    return v


def _fs_make_straight_path_knots(
    length_m: float,
    *,
    v_cruise: float = 0.55,
    decel_frac: float = 0.22,
    num_knots: int = 45,
) -> list[list[float]]:
    u = np.linspace(0.0, 1.0, max(8, int(num_knots)), dtype=np.float64)
    x = u * float(length_m)
    y = np.zeros_like(u)
    psi = np.zeros_like(u)
    v = _fs_terminal_v_profile(u, v_cruise, decel_frac=decel_frac)
    return [[float(x[i]), float(y[i]), float(psi[i]), float(v[i])] for i in range(u.size)]


def _fs_make_arc_path_knots(
    length_m: float,
    turn_deg: float,
    *,
    v_cruise: float = 0.50,
    decel_frac: float = 0.22,
    num_knots: int = 49,
) -> list[list[float]]:
    u = np.linspace(0.0, 1.0, max(8, int(num_knots)), dtype=np.float64)
    su = u * float(length_m)
    kappa = math.radians(float(turn_deg)) / max(float(length_m), 1e-3)
    th = kappa * su
    if abs(kappa) > 1e-5:
        x = np.sin(th) / kappa
        y = (1.0 - np.cos(th)) / kappa
    else:
        x = su
        y = np.zeros_like(u)
    v = _fs_terminal_v_profile(u, v_cruise, decel_frac=decel_frac)
    return [[float(x[i]), float(y[i]), float(th[i]), float(v[i])] for i in range(u.size)]


def _fs_make_scurve_path_knots(
    length_m: float,
    half_turn_deg: float = 36.0,
    *,
    v_cruise: float = 0.48,
    decel_frac: float = 0.20,
    num_knots: int = 57,
) -> list[list[float]]:
    u = np.linspace(0.0, 1.0, max(9, int(num_knots)), dtype=np.float64)
    su = u * float(length_m)
    phi_half = math.radians(float(half_turn_deg))
    kappa = (2.0 * phi_half) / max(float(length_m), 1e-3)
    x_m = math.sin(phi_half) / kappa
    y_m = (1.0 - math.cos(phi_half)) / kappa
    first = u <= 0.5
    th1 = kappa * su
    th2 = kappa * (float(length_m) - su)
    psi = np.where(first, th1, th2)
    x = np.where(first, np.sin(th1) / kappa, x_m + (math.sin(phi_half) - np.sin(th2)) / kappa)
    y = np.where(first, (1.0 - np.cos(th1)) / kappa, y_m + (np.cos(th2) - math.cos(phi_half)) / kappa)
    v = _fs_terminal_v_profile(u, v_cruise, decel_frac=decel_frac)
    return [[float(x[i]), float(y[i]), float(psi[i]), float(v[i])] for i in range(u.size)]


def _fs_sole_pose_mj(d: mujoco.MjData, body_id: int) -> tuple[np.ndarray, float]:
    """World-frame canonical sole center ``(3,)`` and heading yaw ``psi`` of an ``ankle_roll_link``."""
    rmat = d.xmat[body_id].reshape(3, 3)
    pos = d.xpos[body_id] + rmat @ SOLE_CENTER_OFFSET
    q = d.xquat[body_id]
    yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
    return pos.astype(np.float64, copy=True), float(yaw)


def _fs_mj_add_footprint(
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    yaw: float,
    rgba: tuple[float, float, float, float],
    *,
    z_offset: float = 0.003,
    with_toe_bar: bool = True,
) -> None:
    """Append a decorative sole rectangle (plus optional front toe-direction strip) to a MuJoCo scene."""
    if scn.ngeom >= scn.maxgeom:
        return
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    p = np.array([float(pos[0]), float(pos[1]), float(pos[2]) + z_offset], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_BOX,
        FOOTSTEP_SOLE_HALF_SIZE,
        p,
        rot,
        np.asarray(rgba, dtype=np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    if with_toe_bar and scn.ngeom < scn.maxgeom:
        p_toe = np.array(
            [p[0] + 0.068 * c, p[1] + 0.068 * s, p[2] + 0.0015],
            dtype=np.float64,
        )
        toe_rgba = np.array(
            [min(1.0, rgba[0] * 1.15 + 0.15), min(1.0, rgba[1] * 1.15 + 0.15), min(1.0, rgba[2] * 1.15 + 0.15), min(1.0, rgba[3] + 0.15)],
            dtype=np.float32,
        )
        gt = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(gt, mujoco.mjtGeom.mjGEOM_BOX, FOOTSTEP_TOE_HALF_SIZE, p_toe, rot, toe_rgba)
        gt.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1


def _fs_mj_add_cylinder(
    scn: mujoco.MjvScene,
    pos_xy: np.ndarray,
    radius: float,
    height: float,
    rgba: tuple[float, float, float, float],
    *,
    z_base: float = 0.0,
) -> None:
    """Append a decorative vertical cylinder (dynamic obstacle or manipulation goal marker)."""
    if scn.ngeom >= scn.maxgeom or radius <= 0.0 or height <= 0.0:
        return
    p = np.array([float(pos_xy[0]), float(pos_xy[1]), float(z_base) + 0.5 * float(height)], dtype=np.float64)
    sz = np.array([float(radius), 0.5 * float(height), 0.0], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        sz,
        p,
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


def _fs_mj_add_path_polyline(
    scn: mujoco.MjvScene,
    path_xy: np.ndarray,
    rgba: tuple[float, float, float, float] = (0.12, 0.85, 0.62, 0.55),
    *,
    z_offset: float = 0.005,
    half_width: float = 0.012,
    max_segments: int = 24,
) -> None:
    """Append a decorative polyline strip for an ``SE2Path`` onto a MuJoCo debug scene."""
    pts = np.asarray(path_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2 or scn.ngeom >= scn.maxgeom:
        return
    n_pts = pts.shape[0]
    stride = max(1, (n_pts - 1 + max_segments - 1) // max(1, int(max_segments)))
    idx = list(range(0, n_pts, stride))
    if idx[-1] != n_pts - 1:
        idx.append(n_pts - 1)
    rgba_arr = np.asarray(rgba, dtype=np.float32)
    for a_i, b_i in pairwise(idx):
        if scn.ngeom >= scn.maxgeom:
            break
        pa = pts[a_i]
        pb = pts[b_i]
        dx = float(pb[0] - pa[0])
        dy = float(pb[1] - pa[1])
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        ang = math.atan2(dy, dx)
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        mid = np.array([0.5 * (float(pa[0]) + float(pb[0])), 0.5 * (float(pa[1]) + float(pb[1])), float(z_offset)], dtype=np.float64)
        sz = np.array([0.5 * seg_len, float(half_width), 0.0025], dtype=np.float64)
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, sz, mid, rot, rgba_arr)
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1
    if scn.ngeom < scn.maxgeom:
        _fs_mj_add_cylinder(scn, pts[-1], 0.055, 0.015, (0.15, 0.92, 0.45, 0.65), z_base=0.0)


def _fs_mj_add_segment_bar(
    scn: mujoco.MjvScene,
    pa: Sequence[float] | np.ndarray,
    pb: Sequence[float] | np.ndarray,
    rgba: tuple[float, float, float, float],
    *,
    z_offset: float = 0.004,
    half_width: float = 0.008,
) -> None:
    """Append a thin decorative connecting bar between two 2D/3D step positions."""
    if scn.ngeom >= scn.maxgeom:
        return
    dx = float(pb[0]) - float(pa[0])
    dy = float(pb[1]) - float(pa[1])
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-4:
        return
    ang = math.atan2(dy, dx)
    c, s = math.cos(ang), math.sin(ang)
    rot = np.array([c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    mid = np.array(
        [0.5 * (float(pa[0]) + float(pb[0])), 0.5 * (float(pa[1]) + float(pb[1])), float(z_offset)],
        dtype=np.float64,
    )
    sz = np.array([0.5 * seg_len, float(half_width), 0.002], dtype=np.float64)
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, sz, mid, rot, np.asarray(rgba, dtype=np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1


def _fs_mj_add_point_cloud(
    scn: mujoco.MjvScene,
    pts_w: np.ndarray,
    rgba: tuple[float, float, float, float],
    *,
    radius: float = 0.016,
    max_points: int = 120,
) -> None:
    """Append subsampled 3D raycast hit points onto ``MjvScene`` (§4.3.4)."""
    arr = np.asarray(pts_w, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or scn.ngeom >= scn.maxgeom:
        return
    n_pts = int(arr.shape[0])
    stride_p = max(1, (n_pts + max_points - 1) // max(1, int(max_points)))
    sz = np.array([float(radius), 0.0, 0.0], dtype=np.float64)
    ident = np.eye(3, dtype=np.float64).reshape(-1)
    rgba_f = np.asarray(rgba, dtype=np.float32)
    for idx in range(0, n_pts, stride_p):
        if scn.ngeom >= scn.maxgeom - 24:
            break
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, sz, arr[idx, :3], ident, rgba_f)
        g.category = mujoco.mjtCatBit.mjCAT_DECOR
        scn.ngeom += 1


def _fs_project_corridor(
    pt_xy: np.ndarray,
    corridor_xy: np.ndarray,
    corridor_s: np.ndarray,
    s_cur: float,
) -> tuple[float, float, float, tuple[float, float]]:
    """Project ``pt_xy`` onto piecewise-linear corridor centerline within local monotonic window.

    Returns ``(s_proj, lat_dist_m, seg_compass_psi_rad, seg_unit_tangent_xy)``.
    """
    px, py = float(pt_xy[0]), float(pt_xy[1])
    s_min_w = max(0.0, float(s_cur) - 0.50)
    s_max_w = min(float(corridor_s[-1]), float(s_cur) + 2.20)

    best_d2 = float("inf")
    best_s = float(s_cur)
    best_psi = 0.0
    best_tan = (1.0, 0.0)
    n_seg = int(corridor_xy.shape[0]) - 1
    for i in range(max(1, n_seg)):
        s0 = float(corridor_s[i])
        s1 = float(corridor_s[i + 1])
        if s1 < s_min_w - 1e-6 or s0 > s_max_w + 1e-6:
            continue
        ax, ay = float(corridor_xy[i, 0]), float(corridor_xy[i, 1])
        bx, by = float(corridor_xy[i + 1, 0]), float(corridor_xy[i + 1, 1])
        dx = bx - ax
        dy = by - ay
        seg_len = max(s1 - s0, math.hypot(dx, dy))
        if seg_len < 1e-6:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        t_raw = (px - ax) * ux + (py - ay) * uy
        t_lo = max(0.0, s_min_w - s0)
        t_hi = min(seg_len, s_max_w - s0)
        if t_lo > t_hi:
            t_c = float(np.clip(t_raw, 0.0, seg_len))
        else:
            t_c = float(np.clip(t_raw, t_lo, t_hi))
        qx = ax + t_c * ux
        qy = ay + t_c * uy
        d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = s0 + t_c
            best_psi = math.atan2(dy, dx)
            best_tan = (ux, uy)
    return best_s, math.sqrt(max(0.0, best_d2)), best_psi, best_tan


def _fs_scene_obs_to_gt_tubes(
    scene_obstacles: Sequence[ss.EgoSceneObstacle],
    t_eval: float,
) -> list[DynamicObstacleTube]:
    """Convert ``EgoSceneObstacle`` primitives into bounded circular ``DynamicObstacleTube``s (for clearance & ``--ego-sensor none``)."""
    tubes: list[DynamicObstacleTube] = []
    oid = 0
    for ob in scene_obstacles:
        (cx, cy), (vx, vy) = ob.eval_xy_vel(t_eval)
        if ob.shape == "cylinder":
            tubes.append(
                DynamicObstacleTube(
                    pos_xy=np.array([cx, cy], dtype=np.float64),
                    vel_xy=np.array([vx, vy], dtype=np.float64),
                    radius=float(ob.radius),
                    sigma_v=0.04 if ob.is_dynamic else 0.0,
                    t0=float(t_eval),
                    height=float(ob.height),
                    obs_id=oid,
                )
            )
            oid += 1
        else:
            hx, hy = float(ob.half_extents_xy[0]), float(ob.half_extents_xy[1])
            c_y = math.cos(float(ob.yaw))
            s_y = math.sin(float(ob.yaw))
            if hx >= hy:
                r_sub = min(0.20, max(0.07, hy))
                span = max(0.0, hx - r_sub)
                n_sub = max(1, math.ceil(2.0 * span / 0.26) + 1) if span > 0.05 else 1
                us = np.linspace(-span, span, n_sub, dtype=np.float64)
                ax_x, ax_y = c_y, s_y
            else:
                r_sub = min(0.20, max(0.07, hx))
                span = max(0.0, hy - r_sub)
                n_sub = max(1, math.ceil(2.0 * span / 0.26) + 1) if span > 0.05 else 1
                us = np.linspace(-span, span, n_sub, dtype=np.float64)
                ax_x, ax_y = -s_y, c_y
            for u_off in us:
                tubes.append(
                    DynamicObstacleTube(
                        pos_xy=np.array([cx + float(u_off) * ax_x, cy + float(u_off) * ax_y], dtype=np.float64),
                        vel_xy=np.array([vx, vy], dtype=np.float64),
                        radius=float(r_sub),
                        sigma_v=0.0,
                        t0=float(t_eval),
                        height=float(ob.height),
                        obs_id=oid,
                    )
                )
                oid += 1
    return tubes


def _fs_make_straight_se2_path(
    start_xy: Sequence[float] | np.ndarray,
    goal_xy: Sequence[float] | np.ndarray,
    *,
    step_m: float = 0.25,
    end_yaw: float | None = None,
) -> SE2Path:
    """Build a uniform straight-line ``SE2Path`` (``v_ref = 0``) from ``start_xy`` to ``goal_xy``."""
    p0 = np.asarray(start_xy, dtype=np.float64)[:2]
    p1 = np.asarray(goal_xy, dtype=np.float64)[:2]
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dist = math.hypot(dx, dy)
    yaw = math.atan2(dy, dx) if dist > 1e-9 else 0.0
    n_pts = max(2, math.ceil(dist / max(0.05, float(step_m))) + 1)
    alphas = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)[:, None]
    xy = (1.0 - alphas) * p0[None, :] + alphas * p1[None, :]
    psi = np.full((n_pts,), yaw, dtype=np.float64)
    if end_yaw is not None:
        t = np.clip(1.0 - (1.0 - alphas[:, 0]) * dist / 1.2, 0.0, 1.0)
        psi += float(wrap_to_pi_np(end_yaw - yaw)) * t**2 * (3.0 - 2.0 * t)
    v_zero = np.zeros((n_pts,), dtype=np.float64)
    return SE2Path(xy=xy, psi=psi, v_ref=v_zero)


def _fs_sample_random_forest_goal_yaw(seed: int, prof: dict) -> float:
    """Deterministically sample or resolve the terminal goal yaw in ``[-pi, pi)`` for ``ego_random_forest``."""
    if prof.get("goal_yaw_rad") is not None:
        return float(wrap_to_pi_np(float(prof["goal_yaw_rad"])))
    if not bool(prof.get("randomize_goal_yaw", False)):
        return 0.0
    lo, hi = prof.get("goal_yaw_range_rad", (-math.pi, math.pi))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x60A17A3]))
    return float(wrap_to_pi_np(float(rng.uniform(float(lo), float(hi)))))


def _fs_point_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Euclidean distance from 2D point ``(px, py)`` to segment ``[(ax, ay), (bx, by)]``."""
    vx = bx - ax
    vy = by - ay
    v2 = vx * vx + vy * vy
    if v2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / v2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _fs_check_forest_passable(
    static_xy_r: np.ndarray,
    start_xy: Sequence[float],
    goal_xy: Sequence[float],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    *,
    resolution: float = 0.25,
    margin: float = 0.45,
) -> bool:
    """Verify via coarse-grid 8-connected BFS that ``start_xy -> goal_xy`` is passable around static cylinders."""
    h = max(0.10, float(resolution))
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    xs = np.arange(x0, x1 + 0.5 * h, h, dtype=np.float64)
    ys = np.arange(y0, y1 + 0.5 * h, h, dtype=np.float64)
    nx, ny = int(xs.shape[0]), int(ys.shape[0])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    blocked = np.zeros((nx, ny), dtype=bool)
    pad = float(margin) + 0.5 * h
    if static_xy_r is not None and len(static_xy_r) > 0:
        for sx, sy, sr in static_xy_r:
            lim2 = (float(sr) + pad) ** 2
            blocked |= ((gx - float(sx)) ** 2 + (gy - float(sy)) ** 2) < lim2

    six = int(np.clip(round((float(start_xy[0]) - x0) / h), 0, nx - 1))
    siy = int(np.clip(round((float(start_xy[1]) - y0) / h), 0, ny - 1))
    gix = int(np.clip(round((float(goal_xy[0]) - x0) / h), 0, nx - 1))
    giy = int(np.clip(round((float(goal_xy[1]) - y0) / h), 0, ny - 1))
    blocked[six, siy] = False
    blocked[gix, giy] = False

    visited = np.zeros((nx, ny), dtype=bool)
    visited[six, siy] = True
    q: deque[tuple[int, int]] = deque([(six, siy)])
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while q:
        ux, uy = q.popleft()
        if ux == gix and uy == giy:
            return True
        for dx_i, dy_i in nbrs:
            vx, vy = ux + dx_i, uy + dy_i
            if vx < 0 or vx >= nx or vy < 0 or vy >= ny or visited[vx, vy] or blocked[vx, vy]:
                continue
            if dx_i != 0 and dy_i != 0 and (blocked[ux, vy] or blocked[vx, uy]):
                continue
            visited[vx, vy] = True
            q.append((vx, vy))
    return False


def _fs_generate_random_forest_obstacles(seed: int, prof: dict) -> list[ss.EgoSceneObstacle]:
    """Generate a deterministic 30x30 m random static+dynamic cylinder forest with verified passability."""
    xb = prof.get("arena_x_bounds", (-2.0, 28.0))
    yb = prof.get("arena_y_bounds", (-15.0, 15.0))
    x_min, x_max = float(xb[0]), float(xb[1])
    y_min, y_max = float(yb[0]), float(yb[1])
    gxy = prof.get("goal_xy", (26.0, 0.0))
    goal_x, goal_y = float(gxy[0]), float(gxy[1])

    n_static = int(prof.get("n_static", 180))
    n_dynamic = int(prof.get("n_dynamic", 30))
    rr = prof.get("radius_range", (0.08, 0.30))
    r_lo, r_hi = float(rr[0]), float(rr[1])
    low_frac = float(prof.get("low_frac", 0.30))
    hl = prof.get("low_height_range", (0.12, 0.20))
    ht = prof.get("tall_height_range", (0.30, 1.80))
    h_low_lo, h_low_hi = float(hl[0]), float(hl[1])
    h_tall_lo, h_tall_hi = float(ht[0]), float(ht[1])
    vr = prof.get("dyn_speed_range", (0.20, 0.55))
    v_lo, v_hi = float(vr[0]), float(vr[1])
    min_gap = float(prof.get("min_static_gap_m", 0.85))
    start_clear = float(prof.get("start_clear_m", 1.80))
    goal_clear = float(prof.get("goal_clear_m", 1.30))
    dyn_start_clear = float(prof.get("dyn_start_clear_m", 2.20))
    dyn_goal_clear = float(prof.get("dyn_goal_clear_m", 1.60))

    x_lo, x_hi = x_min + 0.40, x_max - 0.40
    y_lo, y_hi = y_min + 0.40, y_max - 0.40
    cen_x_lo = min(2.50, 0.25 * goal_x)
    cen_x_hi = max(cen_x_lo + 1.0, goal_x - 1.50)
    cen_y_lo, cen_y_hi = max(y_lo, -7.50), min(y_hi, 7.50)
    n_central = round(n_dynamic * 2.0 / 3.0)

    for attempt in range(16):
        rng = np.random.default_rng((int(seed) + attempt * 7919) & 0x7FFFFFFF)
        stat_xy = np.empty((n_static, 2), dtype=np.float64)
        stat_r = np.empty((n_static,), dtype=np.float64)
        stat_h = np.empty((n_static,), dtype=np.float64)
        s_cnt = 0
        for _ in range(12000):
            if s_cnt >= n_static:
                break
            cx = float(rng.uniform(x_lo, x_hi))
            cy = float(rng.uniform(y_lo, y_hi))
            r = float(rng.uniform(r_lo, r_hi))
            if math.hypot(cx, cy) - r < start_clear:
                continue
            if math.hypot(cx - goal_x, cy - goal_y) - r < goal_clear:
                continue
            if s_cnt > 0:
                dx = stat_xy[:s_cnt, 0] - cx
                dy = stat_xy[:s_cnt, 1] - cy
                if np.any((dx * dx + dy * dy) < (stat_r[:s_cnt] + r + min_gap) ** 2):
                    continue
            h_val = float(rng.uniform(h_low_lo, h_low_hi) if rng.random() < low_frac else rng.uniform(h_tall_lo, h_tall_hi))
            stat_xy[s_cnt, 0] = cx
            stat_xy[s_cnt, 1] = cy
            stat_r[s_cnt] = r
            stat_h[s_cnt] = h_val
            s_cnt += 1

        if s_cnt < n_static:
            continue
        static_xy_r = np.column_stack((stat_xy, stat_r))
        if not _fs_check_forest_passable(
            static_xy_r,
            (0.0, 0.0),
            (goal_x, goal_y),
            (x_min, x_max),
            (y_min, y_max),
            resolution=0.25,
            margin=0.45,
        ):
            continue

        dyn_obs: list[ss.EgoSceneObstacle] = []
        dyn_p0: list[tuple[float, float, float]] = []
        for _ in range(12000):
            if len(dyn_obs) >= n_dynamic:
                break
            in_central = len(dyn_obs) < n_central
            px = float(rng.uniform(cen_x_lo, cen_x_hi) if in_central else rng.uniform(x_lo, x_hi))
            py = float(rng.uniform(cen_y_lo, cen_y_hi) if in_central else rng.uniform(y_lo, y_hi))
            r = float(rng.uniform(r_lo, r_hi))
            spd = float(rng.uniform(v_lo, v_hi))
            ang = float(rng.uniform(-math.pi, math.pi))
            vx, vy = spd * math.cos(ang), spd * math.sin(ang)
            period = float(rng.uniform(8.0, 20.0))
            p1x = px + 0.5 * period * vx
            p1y = py + 0.5 * period * vy
            if not (x_min + r + 0.30 <= p1x <= x_max - r - 0.30 and y_min + r + 0.30 <= p1y <= y_max - r - 0.30):
                continue
            if _fs_point_to_seg_dist(0.0, 0.0, px, py, p1x, p1y) < dyn_start_clear + r:
                continue
            if _fs_point_to_seg_dist(goal_x, goal_y, px, py, p1x, p1y) < dyn_goal_clear + r:
                continue
            if s_cnt > 0:
                abx, aby = p1x - px, p1y - py
                l2 = abx * abx + aby * aby
                t_proj = np.clip(((stat_xy[:, 0] - px) * abx + (stat_xy[:, 1] - py) * aby) / max(l2, 1e-12), 0.0, 1.0)
                qx = px + t_proj * abx
                qy = py + t_proj * aby
                if np.any(((stat_xy[:, 0] - qx) ** 2 + (stat_xy[:, 1] - qy) ** 2) < (stat_r + r + 0.10) ** 2):
                    continue
            if any(math.hypot(px - ox, py - oy) < r + orad + 0.35 for ox, oy, orad in dyn_p0):
                continue
            h_val = float(rng.uniform(h_low_lo, h_low_hi) if rng.random() < low_frac else rng.uniform(h_tall_lo, h_tall_hi))
            is_stop_go = rng.random() < 0.30
            if is_stop_go:
                t_a = float(rng.uniform(3.0, 40.0))
                stop_win = (t_a, t_a + float(rng.uniform(2.0, 4.0)))
                mkind = "stop_and_go"
            else:
                stop_win = (-1.0, -1.0)
                mkind = "linear_patrol"
            j_idx = len(dyn_obs)
            dyn_obs.append(
                ss.EgoSceneObstacle(
                    name=f"dyn_{j_idx:02d}",
                    shape="cylinder",
                    pos_xy=(px, py),
                    height=h_val,
                    radius=r,
                    is_dynamic=True,
                    motion_kind=mkind,
                    vel_xy=(vx, vy),
                    patrol_period_s=period,
                    stop_window_s=stop_win,
                )
            )
            dyn_p0.append((px, py, r))

        if len(dyn_obs) < n_dynamic:
            continue

        obs_list = [
            ss.EgoSceneObstacle(
                name=f"stat_{i:03d}",
                shape="cylinder",
                pos_xy=(float(stat_xy[i, 0]), float(stat_xy[i, 1])),
                height=float(stat_h[i]),
                radius=float(stat_r[i]),
            )
            for i in range(n_static)
        ]
        obs_list.extend(dyn_obs)
        return obs_list

    raise RuntimeError(f"Failed to generate passable random forest after 16 attempts (seed={seed})")


def _fs_align_map_path_to_odom(
    path_map: SE2Path,
    p_odom_td: np.ndarray,
    psi_odom_td: float,
    p_st_map: np.ndarray,
    psi_st_map: float,
    dpsi_slip: float,
) -> SE2Path:
    """Rigidly align a world/map ``SE2Path`` into ``odom`` via ``T_odom_map = T_odom_td @ inv(T_map_td)``."""
    psi_map_td = float(wrap_to_pi_np(float(psi_st_map) - float(dpsi_slip)))
    dpsi = float(wrap_to_pi_np(float(psi_odom_td) - psi_map_td))
    c_d = math.cos(dpsi)
    s_d = math.sin(dpsi)
    dx = path_map.xy[:, 0] - float(p_st_map[0])
    dy = path_map.xy[:, 1] - float(p_st_map[1])
    xy_odom = np.column_stack(
        (
            float(p_odom_td[0]) + c_d * dx - s_d * dy,
            float(p_odom_td[1]) + s_d * dx + c_d * dy,
        )
    )
    psi_odom = np.asarray(wrap_to_pi_np(path_map.psi + dpsi), dtype=np.float64)
    return SE2Path(xy=xy_odom, psi=psi_odom, v_ref=path_map.v_ref, s=path_map.s)


def _fs_odom_pose_to_world(
    pos_odom: Sequence[float] | np.ndarray,
    yaw_odom: float,
    p_odom_ref: Sequence[float] | np.ndarray,
    psi_odom_ref: float,
    p_world_ref: Sequence[float] | np.ndarray,
    psi_world_ref: float,
) -> tuple[np.ndarray, float]:
    """Rigidly map an ``odom`` footstep/obstacle pose into MuJoCo ``world`` via a shared stance-foot anchor."""
    p_in = np.asarray(pos_odom, dtype=np.float64)
    p3 = np.array([float(p_in[0]), float(p_in[1]), float(p_in[2]) if p_in.size >= 3 else 0.0], dtype=np.float64)
    po = np.asarray(p_odom_ref, dtype=np.float64)
    po3 = np.array([float(po[0]), float(po[1]), 0.0], dtype=np.float64)
    pw_ref = np.asarray(p_world_ref, dtype=np.float64)
    pw_ref3 = np.array([float(pw_ref[0]), float(pw_ref[1]), 0.0], dtype=np.float64)
    loc_p, loc_yaw = world_to_local_pose_np(p3, float(yaw_odom), po3, float(psi_odom_ref))
    pw, psiw = local_to_world_pose_np(loc_p, loc_yaw, pw_ref3, float(psi_world_ref))
    pw[2] = p3[2]
    return pw, float(psiw)


def _fs_build_ego_profiles(*, duration_override_s: float | None = None) -> dict[str, dict]:
    """Build the single long-range 30x30 m random obstacle forest profile (``ego_random_forest``)."""
    dur_s = float(duration_override_s) if duration_override_s is not None else 180.0
    return {
        "ego_random_forest": {
            "kind": "ego",
            "random_forest": True,
            "goal_xy": [26.0, 0.0],
            "target_s_m": 26.0,
            "corridor_xy": [[0.0, 0.0], [26.0, 0.0]],
            "corridor_half_width_m": 16.0,
            "arena_x_bounds": [-2.0, 28.0],
            "arena_y_bounds": [-15.0, 15.0],
            "arena_eval_margin_m": 1.0,
            "goal_pos_tol_m": 0.50,
            "randomize_goal_yaw": True,
            "goal_yaw_range_rad": [-math.pi, math.pi],
            "goal_yaw_tol_deg": 15.0,
            "goal_yaw_rad": None,
            "v_des_mps": 0.55,
            "n_static": 180,
            "n_dynamic": 30,
            "radius_range": [0.08, 0.30],
            "low_frac": 0.30,
            "low_height_range": [0.12, 0.20],
            "tall_height_range": [0.30, 1.80],
            "dyn_speed_range": [0.20, 0.55],
            "min_static_gap_m": 0.85,
            "start_clear_m": 1.80,
            "goal_clear_m": 1.30,
            "dyn_start_clear_m": 2.20,
            "dyn_goal_clear_m": 1.60,
            "rough_bounds": ((13.0, 0.0), 16.0, 16.0),
            "always_dr": True,
            "realg1_default": True,
            "friction_range": [0.50, 1.20],
            "duration_s": dur_s,
            "init_dwell_s": 0.30,
            "post_stop_hold_s": 0.80,
        },
    }


def _fs_turn_rel(swing_foot: int, dpsi: float, width: float = G1_NOMINAL_STANCE_WIDTH) -> tuple[float, float]:
    """Relative ``(dx, dy)`` in stance frame that rotates the dual-foot pair by ``dpsi`` about its midpoint."""
    sign = 1.0 if swing_foot == FOOT_LEFT else -1.0
    hw = 0.5 * width
    return float(-sign * hw * math.sin(dpsi)), float(sign * hw * (1.0 + math.cos(dpsi)))


def _fs_alternating_steps(
    n_steps: int,
    dx: float,
    dpsi: float = 0.0,
    *,
    first_foot: int = FOOT_LEFT,
    width: float = G1_NOMINAL_STANCE_WIDTH,
    step_duration: float = 0.42,
    ds_duration: float = 0.05,
    close_stop: bool = True,
) -> list[dict]:
    """Generate alternating relative step specs ``(dx, dy, dz, dpsi)`` expressed in the supporting foot frame."""
    specs: list[dict] = []
    foot = int(first_foot)
    for _ in range(max(0, int(n_steps))):
        tx, ty = _fs_turn_rel(foot, dpsi, width=width)
        specs.append({
            "foot": foot,
            "dx": float(dx + tx),
            "dy": float(ty),
            "dz": 0.0,
            "dpsi": float(dpsi),
            "step_duration": float(step_duration),
            "ds_duration": float(ds_duration),
            "is_stop": False,
        })
        foot = 1 - foot
    if close_stop:
        sign = 1.0 if foot == FOOT_LEFT else -1.0
        specs.append({
            "foot": foot,
            "dx": 0.0,
            "dy": float(sign * width),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": 0.25,
            "is_stop": True,
        })
    return specs


def _fs_lateral_steps(
    n_pairs: int,
    direction: int,
    *,
    outward_y: float = 0.34,
    close_y: float = 0.22,
    step_duration: float = 0.44,
    ds_duration: float = 0.05,
    close_stop: bool = True,
) -> list[dict]:
    """Generate anti-crossover lateral crab-walk pairs (``direction=+1`` left, ``-1`` right)."""
    lead = FOOT_LEFT if direction > 0 else FOOT_RIGHT
    trail = 1 - lead
    s_lead = 1.0 if lead == FOOT_LEFT else -1.0
    s_trail = -s_lead
    specs: list[dict] = []
    for k in range(max(1, int(n_pairs))):
        specs.append({
            "foot": lead,
            "dx": 0.0,
            "dy": float(s_lead * outward_y),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": float(ds_duration),
            "is_stop": False,
        })
        is_last = close_stop and (k == n_pairs - 1)
        specs.append({
            "foot": trail,
            "dx": 0.0,
            "dy": float(s_trail * (G1_NOMINAL_STANCE_WIDTH if is_last else close_y)),
            "dz": 0.0,
            "dpsi": 0.0,
            "step_duration": float(step_duration),
            "ds_duration": 0.25 if is_last else float(ds_duration),
            "is_stop": bool(is_last),
        })
    return specs


def _parse_foot_token(tok: object) -> int:
    if isinstance(tok, (int, np.integer)):
        iv = int(tok)
        if iv in (FOOT_LEFT, FOOT_RIGHT):
            return iv
    s = str(tok).strip().lower()
    if s in ("l", "left", "0"):
        return FOOT_LEFT
    if s in ("r", "right", "1"):
        return FOOT_RIGHT
    raise ValueError(f"Invalid foot token {tok!r}; expected L/R, left/right, or 0/1")


def parse_footstep_file(path: Path, default_duration_s: float = 12.0) -> dict:
    """Parse a custom footstep scenario file (``.json`` or plain text ``L|R dx dy dz dpsi T_1 [T_DS [stop]]``)."""
    txt = Path(path).read_text().strip()
    if not txt:
        raise ValueError(f"Empty footstep file: {path}")
    if path.suffix.lower() == ".json" or txt.startswith(("{", "[")):
        data = json.loads(txt)
        if isinstance(data, list):
            if not data:
                raise ValueError(f"Empty step list in {path}")
            is_world = ("pos" in data[0]) or ("x" in data[0])
            data = {"kind": "world_queue" if is_world else "rel_queue", "steps": data}
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object or list in {path}, got {type(data).__name__}")
        kind = str(data.get("kind", "rel_queue")).strip().lower()
        if kind in ("planner", "terminal_stance", "path"):
            obs_raw = []
            for idx, ob in enumerate(data.get("obstacles", [])):
                obs_raw.append({
                    "pos_xy": [float(ob["pos_xy"][0]), float(ob["pos_xy"][1])],
                    "vel_xy": [float(ob.get("vel_xy", [0.0, 0.0])[0]), float(ob.get("vel_xy", [0.0, 0.0])[1])],
                    "radius": float(ob.get("radius", 0.25)),
                    "sigma_v": float(ob.get("sigma_v", 0.05)),
                    "t0": float(ob.get("t0", 0.0)),
                    "height": float(ob.get("height", 1.70)),
                    "obs_id": int(ob.get("obs_id", idx)),
                })
            out = {
                "kind": kind,
                "duration_s": float(data.get("duration_s", default_duration_s)),
                "init_dwell_s": float(data.get("init_dwell_s", 0.40 if kind == "path" else 0.20)),
                "post_stop_hold_s": float(data.get("post_stop_hold_s", 1.50)),
                "obstacles": obs_raw,
                "use_visual_reproj": bool(data.get("use_visual_reproj", False)),
            }
            if kind == "planner":
                out["obj_pos_xy"] = [float(data["obj_pos_xy"][0]), float(data["obj_pos_xy"][1])]
                out["obj_yaw"] = float(data.get("obj_yaw", 0.0))
            elif kind == "path":
                if "knots" in data:
                    knots_in = data["knots"]
                    out["knots"] = [
                        [
                            float(k[0]),
                            float(k[1]),
                            float(k[2] if len(k) > 2 else 0.0),
                            float(k[3] if len(k) > 3 else 0.50),
                        ]
                        for k in knots_in
                    ]
                else:
                    xy_in = data["xy"]
                    psi_in = data.get("psi", [0.0] * len(xy_in))
                    v_in = data.get("v_ref", [0.50] * len(xy_in))
                    out["knots"] = [
                        [float(xy_in[i][0]), float(xy_in[i][1]), float(psi_in[i]), float(v_in[i])]
                        for i in range(len(xy_in))
                    ]
                if not out["knots"]:
                    raise ValueError(f"Empty path knots in {path}")
            else:
                out["p_left"] = [float(v) for v in data["p_left"]]
                out["psi_left"] = float(data.get("psi_left", 0.0))
                out["p_right"] = [float(v) for v in data["p_right"]]
                out["psi_right"] = float(data.get("psi_right", 0.0))
            return out
        steps_in = data.get("steps", [])
        if not steps_in:
            raise ValueError(f"No steps defined in {path}")
        if kind == "world_queue":
            steps = []
            for s in steps_in:
                p = s["pos"] if "pos" in s else [s["x"], s["y"], s.get("z", 0.0)]
                steps.append({
                    "foot": _parse_foot_token(s["foot"]),
                    "pos": [float(p[0]), float(p[1]), float(p[2] if len(p) > 2 else 0.0)],
                    "yaw": float(s.get("yaw", 0.0)),
                    "step_duration": float(s.get("step_duration", 0.42)),
                    "ds_duration": float(s.get("ds_duration", 0.05)),
                    "is_stop": bool(s.get("is_stop", False)),
                })
            est_dur = sum(st["step_duration"] + st["ds_duration"] for st in steps) + 2.5
            return {
                "kind": "world_queue",
                "steps": steps,
                "duration_s": float(data.get("duration_s", max(default_duration_s, est_dur))),
                "init_dwell_s": float(data.get("init_dwell_s", 0.40)),
                "post_stop_hold_s": float(data.get("post_stop_hold_s", 1.50)),
            }
        if kind == "rel_queue":
            steps = []
            for s in steps_in:
                ft = _parse_foot_token(s["foot"])
                default_y = G1_NOMINAL_STANCE_WIDTH if ft == FOOT_LEFT else -G1_NOMINAL_STANCE_WIDTH
                steps.append({
                    "foot": ft,
                    "dx": float(s.get("dx", 0.0)),
                    "dy": float(s.get("dy", default_y)),
                    "dz": float(s.get("dz", 0.0)),
                    "dpsi": float(s.get("dpsi", 0.0)),
                    "step_duration": float(s.get("step_duration", 0.42)),
                    "ds_duration": float(s.get("ds_duration", 0.05)),
                    "is_stop": bool(s.get("is_stop", False)),
                })
            est_dur = sum(st["step_duration"] + st["ds_duration"] for st in steps) + 2.5
            return {
                "kind": "rel_queue",
                "steps": steps,
                "duration_s": float(data.get("duration_s", max(default_duration_s, est_dur))),
                "init_dwell_s": float(data.get("init_dwell_s", 0.40)),
                "post_stop_hold_s": float(data.get("post_stop_hold_s", 1.50)),
            }
        raise ValueError(f"Unsupported footstep file kind {kind!r} in {path}")

    # Plain-text relative step schedule: L|R dx dy dz dpsi T_1 [T_DS [stop]]
    steps = []
    for lineno, raw_ln in enumerate(txt.splitlines(), 1):
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) < 6:
            raise ValueError(f"{path}:{lineno}: expected 'L|R dx dy dz dpsi T_1 [T_DS [stop]]', got {raw_ln!r}")
        ft = _parse_foot_token(parts[0])
        dx, dy, dz, dpsi, t1 = (float(parts[i]) for i in range(1, 6))
        t_ds = float(parts[6]) if len(parts) >= 7 else 0.05
        is_stop = parts[7].lower() in ("1", "true", "stop", "yes") if len(parts) >= 8 else False
        steps.append({
            "foot": ft,
            "dx": dx,
            "dy": dy,
            "dz": dz,
            "dpsi": dpsi,
            "step_duration": t1,
            "ds_duration": t_ds,
            "is_stop": is_stop,
        })
    if not steps:
        raise ValueError(f"No valid footstep rows found in {path}")
    est_dur = sum(st["step_duration"] + st["ds_duration"] for st in steps) + 2.5
    return {
        "kind": "rel_queue",
        "steps": steps,
        "duration_s": float(max(default_duration_s, est_dur)),
        "init_dwell_s": 0.40,
        "post_stop_hold_s": 1.50,
    }


def _queue_steps_for_duration(duration_s: float, step_s: float, min_steps: int = 4) -> int:
    usable = max(0.0, float(duration_s) - 2.0)
    return max(min_steps, int(usable // max(step_s, 0.30)))


def build_footstep_profiles(
    duration_s: float = 8.0,
    seq_duration_s: float | None = None,
    profiles_filter: list[str] | None = None,
    footstep_file: Path | None = None,
    record_all: bool = False,
    *,
    path_suite: bool = False,
    path_duration_s: float | None = None,
    ego_suite: bool = False,
) -> tuple[dict[str, dict], list[str]]:
    """Build standard ``footstep_walk`` Sim2Sim gate scenarios and choose which profile(s) to record."""
    if footstep_file is not None:
        custom = parse_footstep_file(footstep_file, default_duration_s=duration_s)
        return {"custom": custom}, ["custom"]

    def _path_dur(default_s: float) -> float:
        if path_duration_s is not None:
            return float(path_duration_s)
        if float(duration_s) < 8.0:
            return float(duration_s)
        return float(max(duration_s, default_s))

    n_fwd = _queue_steps_for_duration(duration_s, 0.47, min_steps=6)
    n_bwd = _queue_steps_for_duration(duration_s, 0.49, min_steps=6)
    n_lat_pairs = max(3, _queue_steps_for_duration(duration_s, 0.49, min_steps=6) // 2)
    n_turn = _queue_steps_for_duration(duration_s, 0.49, min_steps=6)

    seq_steps: list[dict] = []
    seq_steps.extend(_fs_alternating_steps(4, dx=0.25, dpsi=0.0, first_foot=FOOT_LEFT, step_duration=0.42, close_stop=False))
    seq_steps.extend(_fs_alternating_steps(4, dx=0.22, dpsi=0.18, first_foot=FOOT_LEFT, step_duration=0.44, close_stop=False))
    seq_steps.extend(_fs_lateral_steps(2, direction=1, step_duration=0.44, close_stop=False))
    seq_steps.extend(_fs_alternating_steps(4, dx=0.0, dpsi=-0.18, first_foot=FOOT_LEFT, step_duration=0.44, close_stop=False))
    seq_steps.extend(_fs_alternating_steps(4, dx=-0.15, dpsi=0.0, first_foot=FOOT_LEFT, step_duration=0.44, close_stop=True))
    seq_default_dur = sum(s["step_duration"] + s["ds_duration"] for s in seq_steps) + 4.0
    seq_dur = float(seq_duration_s) if seq_duration_s is not None else float(round(seq_default_dur, 2))

    all_profiles: dict[str, dict] = {
        "standby": {
            "kind": "standby",
            "duration_s": float(duration_s),
            "init_dwell_s": 0.0,
            "post_stop_hold_s": 0.0,
        },
        "fwd": {
            "kind": "rel_queue",
            "steps": _fs_alternating_steps(n_fwd, dx=0.26, dpsi=0.0, step_duration=0.42, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "bwd": {
            "kind": "rel_queue",
            "steps": _fs_alternating_steps(n_bwd, dx=-0.16, dpsi=0.0, step_duration=0.44, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "side_L": {
            "kind": "rel_queue",
            "steps": _fs_lateral_steps(n_lat_pairs, direction=1, step_duration=0.44, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "side_R": {
            "kind": "rel_queue",
            "steps": _fs_lateral_steps(n_lat_pairs, direction=-1, step_duration=0.44, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "turn_L": {
            "kind": "rel_queue",
            "steps": _fs_alternating_steps(n_turn, dx=0.0, dpsi=0.18, step_duration=0.44, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "turn_R": {
            "kind": "rel_queue",
            "steps": _fs_alternating_steps(n_turn, dx=0.0, dpsi=-0.18, step_duration=0.44, close_stop=True),
            "duration_s": float(duration_s),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "sequence": {
            "kind": "rel_queue",
            "steps": seq_steps,
            "duration_s": seq_dur,
            "init_dwell_s": 1.00,
            "post_stop_hold_s": 2.00,
        },
        "planner_goal": {
            "kind": "planner",
            "obj_pos_xy": [2.00, 0.22],
            "obj_yaw": float(math.radians(12.0)),
            "obstacles": [],
            "use_visual_reproj": False,
            "duration_s": float(max(duration_s, 12.0)),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "planner_obstacle": {
            "kind": "planner",
            "obj_pos_xy": [2.15, 0.12],
            "obj_yaw": float(math.radians(6.0)),
            "obstacles": [
                {
                    "pos_xy": [0.98, -0.60],
                    "vel_xy": [0.0, 0.52],
                    "radius": 0.20,
                    "sigma_v": 0.03,
                    "t0": 0.0,
                    "height": 1.70,
                    "obs_id": 0,
                }
            ],
            "use_visual_reproj": False,
            "duration_s": float(max(duration_s, 14.0)),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
    }

    path_profiles: dict[str, dict] = {
        "path_straight": {
            "kind": "path",
            "knots": _fs_make_straight_path_knots(2.20, v_cruise=0.55, decel_frac=0.22, num_knots=45),
            "obstacles": [],
            "duration_s": _path_dur(12.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "path_arc": {
            "kind": "path",
            "knots": _fs_make_arc_path_knots(2.40, turn_deg=50.0, v_cruise=0.50, decel_frac=0.22, num_knots=49),
            "obstacles": [],
            "duration_s": _path_dur(14.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "path_scurve": {
            "kind": "path",
            "knots": _fs_make_scurve_path_knots(2.80, half_turn_deg=36.0, v_cruise=0.48, decel_frac=0.20, num_knots=57),
            "obstacles": [],
            "duration_s": _path_dur(16.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "path_obs_static": {
            "kind": "path",
            "knots": _fs_make_straight_path_knots(2.40, v_cruise=0.50, decel_frac=0.22, num_knots=49),
            "obstacles": [
                {
                    "pos_xy": [1.15, 0.0],
                    "vel_xy": [0.0, 0.0],
                    "radius": 0.18,
                    "sigma_v": 0.0,
                    "t0": 0.0,
                    "height": 1.70,
                    "obs_id": 0,
                }
            ],
            "duration_s": _path_dur(16.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "path_obs_dynamic": {
            "kind": "path",
            "knots": _fs_make_straight_path_knots(2.40, v_cruise=0.50, decel_frac=0.22, num_knots=49),
            "obstacles": [
                {
                    "pos_xy": [1.15, -0.78],
                    "vel_xy": [0.0, 0.34],
                    "radius": 0.18,
                    "sigma_v": 0.02,
                    "t0": 0.0,
                    "height": 1.70,
                    "obs_id": 0,
                }
            ],
            "duration_s": _path_dur(16.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 1.50,
        },
        "path_terminal_stop": {
            "kind": "path",
            "knots": _fs_make_arc_path_knots(1.65, turn_deg=35.0, v_cruise=0.46, decel_frac=0.35, num_knots=35),
            "obstacles": [],
            "duration_s": _path_dur(12.0),
            "init_dwell_s": 0.40,
            "post_stop_hold_s": 2.00,
        },
    }

    ego_profiles = _fs_build_ego_profiles(duration_override_s=path_duration_s)
    local_profiles = {}
    for name, goal, columns, phase in (
        ("ego_goal_direct", (0.72, 0.0, 0.0), [], None),
        ("ego_goal_pillar", (2.25, 0.0, 0.25), [
            ss.EgoSceneObstacle("goal_pillar", "cylinder", (1.07, 0.02), radius=0.19, height=1.7)
        ], None),
        ("ego_goal_stop_early", (2.25, 0.0, 0.0), [], 0.35),
        ("ego_goal_stop_late", (2.25, 0.0, 0.0), [], 0.73),
    ):
        local_profiles[name] = {
            "kind": "ego", "local_goal": goal, "stop_phase": phase, "ego_obstacles": columns,
            "corridor_xy": [[0.0, 0.0], list(goal[:2])], "target_s_m": goal[0],
            "duration_s": path_duration_s or 10.0,
        }
    local_profiles["ego_goal_pillar"]["duration_s"] = path_duration_s or 20.0
    short_profiles = {
        "ego_smoke_gate": [
            ss.EgoSceneObstacle("gate_left", "cylinder", (0.88, 0.73), radius=0.21, height=1.7),
            ss.EgoSceneObstacle("gate_right", "cylinder", (0.88, -0.73), radius=0.21, height=1.7),
        ],
        "ego_smoke_dynamic": [
            ss.EgoSceneObstacle("moving", "cylinder", (0.95, -0.9), radius=0.16, height=1.7,
                                vel_xy=(0.0, 0.4), is_dynamic=True, motion_kind="linear_patrol"),
        ],
    }
    smoke_profiles = {
        name: {"kind": "ego", "ego_obstacles": columns, "corridor_xy": [[0.0, 0.0], [1.8, 0.0]],
               "target_s_m": 1.25, "v_des_mps": 0.50, "duration_s": path_duration_s or 10.0}
        for name, columns in short_profiles.items()
    }
    catalog = {**all_profiles, **path_profiles, **ego_profiles, **local_profiles, **smoke_profiles}

    if profiles_filter:
        selected: dict[str, dict] = {}
        for raw_p in profiles_filter:
            p = FOOTSTEP_PATH_PROFILE_ALIASES.get(raw_p, raw_p)
            if p == "all":
                selected.update(all_profiles)
            elif p == "path_suite":
                selected.update(path_profiles)
            elif p == "ego_suite":
                selected.update(ego_profiles)
            elif p == "all_with_paths":
                selected.update({**all_profiles, **path_profiles})
            elif p in catalog:
                selected[p] = catalog[p]
            else:
                avail = list(catalog.keys()) + ["all", "path_suite", "ego_suite", "all_with_paths"]
                raise ValueError(f"Unknown footstep profile {raw_p!r}; available: {avail}")
        if record_all:
            rec_list = list(selected.keys())
        elif "all" in profiles_filter and len(profiles_filter) == 1:
            rec_list = ["sequence"]
        elif "path_suite" in profiles_filter and len(profiles_filter) == 1:
            rec_list = ["path_obs_static"] if "path_obs_static" in selected else [next(iter(selected))]
        elif "ego_suite" in profiles_filter and len(profiles_filter) == 1:
            rec_list = list(selected.keys())
        else:
            rec_list = list(selected.keys())
        return selected, rec_list

    if ego_suite:
        rec_list = list(ego_profiles.keys())
        return ego_profiles, rec_list

    if path_suite:
        rec_list = list(path_profiles.keys()) if record_all else ["path_obs_static"]
        return path_profiles, rec_list

    rec_list = list(all_profiles.keys()) if record_all else ["sequence"]
    return all_profiles, rec_list


def _materialize_rel_queue(
    rel_specs: list[dict],
    p_l0: np.ndarray,
    psi_l0: float,
    p_r0: np.ndarray,
    psi_r0: float,
    *,
    cmd_scale: float = 1.0,
) -> tuple[list[FootstepTarget], tuple[np.ndarray, float, np.ndarray, float]]:
    """Roll relative step specs into collision/crossover-safe world ``FootstepTarget``s."""
    cur_l = np.array([float(p_l0[0]), float(p_l0[1]), 0.0], dtype=np.float64)
    cur_r = np.array([float(p_r0[0]), float(p_r0[1]), 0.0], dtype=np.float64)
    cur_psi_l = float(psi_l0)
    cur_psi_r = float(psi_r0)
    targets: list[FootstepTarget] = []
    min_y = max(0.16, G1_MIN_ANTI_CROSSOVER_Y + 0.02)

    for s in rel_specs:
        ft = int(s["foot"])
        is_stop = bool(s.get("is_stop", False))
        sign = 1.0 if ft == FOOT_LEFT else -1.0
        p_st, psi_st = (cur_r, cur_psi_r) if ft == FOOT_LEFT else (cur_l, cur_psi_l)
        dx = float(s["dx"])
        dy = float(s["dy"])
        dz = float(s.get("dz", 0.0))
        dpsi = float(s.get("dpsi", 0.0))
        if is_stop:
            dx_s = float(np.clip(dx, -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
            dpsi_s = sign * float(np.clip(sign * dpsi, -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD))
            abs_y = float(np.clip(abs(dy), min_y, G1_MAX_LATERAL_Y))
        else:
            dx_s = float(np.clip(dx * cmd_scale, -G1_MAX_DX_BWD, G1_MAX_DX_FWD))
            dpsi_s = sign * float(np.clip(sign * (dpsi * cmd_scale), -G1_MAX_DPSI_INWARD, G1_MAX_DPSI_OUTWARD))
            extra_y = abs(dy) - G1_NOMINAL_STANCE_WIDTH
            abs_y = float(np.clip(G1_NOMINAL_STANCE_WIDTH + extra_y * cmd_scale, min_y, G1_MAX_LATERAL_Y))
        dy_s = sign * abs_y
        sw_mode = MODE_L_SWING if ft == FOOT_LEFT else MODE_R_SWING
        pw, psiw = local_to_world_pose_np(np.array([dx_s, dy_s, dz], dtype=np.float64), dpsi_s, p_st, psi_st)
        pw[2] = float(dz)
        # Ensure bidirectional anti-crossover (with safety margin) & ellipsoid reach even under DR scaling
        rev_p, _ = world_to_local_pose_np(p_st, psi_st, pw, psiw)
        if (-sign * rev_p[1]) < (G1_MIN_ANTI_CROSSOVER_Y + 0.01):
            dpsi_s = sign * float(np.clip(sign * dpsi_s, -G1_MAX_DPSI_INWARD, min(0.32, G1_MAX_DPSI_OUTWARD)))
            dy_s = sign * max(abs_y, G1_NOMINAL_STANCE_WIDTH)
        loc_c, dpsi_s = clamp_u1_local_np(sw_mode, np.array([dx_s, dy_s, dz], dtype=np.float64), dpsi_s)
        pw, psiw = local_to_world_pose_np(loc_c, dpsi_s, p_st, psi_st)
        pw[2] = float(dz)
        t1 = float(np.clip(float(s.get("step_duration", 0.42)), G1_STEP_T_MIN, G1_STEP_T_MAX))
        t_ds = float(max(0.0, float(s.get("ds_duration", 0.05))))
        targets.append(FootstepTarget(foot=ft, pos=pw, yaw=float(psiw), step_duration=t1, ds_duration=t_ds, is_stop=is_stop))
        if ft == FOOT_LEFT:
            cur_l, cur_psi_l = pw.copy(), float(psiw)
        else:
            cur_r, cur_psi_r = pw.copy(), float(psiw)
    return targets, (cur_l, cur_psi_l, cur_r, cur_psi_r)


def _ego_estimated_torso_pose(
    q: np.ndarray, quat: np.ndarray, est: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Place pelvis-IMU and joint FK in estimated stance odometry (fast 9-link leg+waist chain)."""
    qw = float(quat[0])
    qx = float(quat[1])
    qy = float(quat[2])
    qz = float(quat[3])
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qn > 1e-12:
        inv_qn = 1.0 / qn
        qw *= inv_qn
        qx *= inv_qn
        qy *= inv_qn
        qz *= inv_qn
    else:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot9(qw, qx, qy, qz)
    p00, p01, p02, p10, p11, p12, p20, p21, p22 = r00, r01, r02, r10, r11, r12, r20, r21, r22

    _cos = math.cos
    _sin = math.sin
    b_pos = _BODY_POS_T
    b_rot = _BODY_ROT_T
    ax_code = _JNT_AXIS_CODE

    # 1. Stance leg chain (6 links: bodies 1..6 for left, 7..12 for right)
    base_b = 1 if est.stance_foot == FOOT_LEFT else 7
    base_j = 0 if est.stance_foot == FOOT_LEFT else 6
    ax = 0.0
    ay = 0.0
    az = 0.0
    for k in range(6):
        bi = base_b + k
        ox, oy, oz = b_pos[bi]
        ax += r00 * ox + r01 * oy + r02 * oz
        ay += r10 * ox + r11 * oy + r12 * oz
        az += r20 * ox + r21 * oy + r22 * oz

        br = b_rot[bi]
        if br is not None:
            b00, b01, b02, b10, b11, b12, b20, b21, b22 = br
            m00 = r00 * b00 + r01 * b10 + r02 * b20
            m01 = r00 * b01 + r01 * b11 + r02 * b21
            m02 = r00 * b02 + r01 * b12 + r02 * b22
            m10 = r10 * b00 + r11 * b10 + r12 * b20
            m11 = r10 * b01 + r11 * b11 + r12 * b21
            m12 = r10 * b02 + r11 * b12 + r12 * b22
            m20 = r20 * b00 + r21 * b10 + r22 * b20
            m21 = r20 * b01 + r21 * b11 + r22 * b21
            m22 = r20 * b02 + r21 * b12 + r22 * b22
        else:
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = r00, r01, r02, r10, r11, r12, r20, r21, r22

        ang = float(q[base_j + k])
        c = _cos(ang)
        s = _sin(ang)
        ac = ax_code[bi]
        if ac == 0:  # X axis
            r00, r10, r20 = m00, m10, m20
            r01 = m01 * c + m02 * s
            r11 = m11 * c + m12 * s
            r21 = m21 * c + m22 * s
            r02 = -m01 * s + m02 * c
            r12 = -m11 * s + m12 * c
            r22 = -m21 * s + m22 * c
        elif ac == 1:  # Y axis
            r01, r11, r21 = m01, m11, m21
            r00 = m00 * c - m02 * s
            r10 = m10 * c - m12 * s
            r20 = m20 * c - m22 * s
            r02 = m00 * s + m02 * c
            r12 = m10 * s + m12 * c
            r22 = m20 * s + m22 * c
        else:  # Z axis
            r02, r12, r22 = m02, m12, m22
            r00 = m00 * c + m01 * s
            r10 = m10 * c + m11 * s
            r20 = m20 * c + m21 * s
            r01 = -m00 * s + m01 * c
            r11 = -m10 * s + m11 * c
            r21 = -m20 * s + m21 * c

    sx = ax + r00 * _SOLE_CX + r02 * _SOLE_CZ
    sy = ay + r10 * _SOLE_CX + r12 * _SOLE_CZ
    sz = az + r20 * _SOLE_CX + r22 * _SOLE_CZ
    yaw = math.atan2(r10, r00)

    # 2. Waist chain (3 links: bodies 13=waist_yaw, 14=waist_roll, 15=torso_link; joints 12..14)
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = p00, p01, p02, p10, p11, p12, p20, p21, p22
    tx = 0.0
    ty = 0.0
    tz = 0.0
    for k in range(3):
        bi = 13 + k
        ox, oy, oz = b_pos[bi]
        tx += r00 * ox + r01 * oy + r02 * oz
        ty += r10 * ox + r11 * oy + r12 * oz
        tz += r20 * ox + r21 * oy + r22 * oz

        br = b_rot[bi]
        if br is not None:
            b00, b01, b02, b10, b11, b12, b20, b21, b22 = br
            m00 = r00 * b00 + r01 * b10 + r02 * b20
            m01 = r00 * b01 + r01 * b11 + r02 * b21
            m02 = r00 * b02 + r01 * b12 + r02 * b22
            m10 = r10 * b00 + r11 * b10 + r12 * b20
            m11 = r10 * b01 + r11 * b11 + r12 * b21
            m12 = r10 * b02 + r11 * b12 + r12 * b22
            m20 = r20 * b00 + r21 * b10 + r22 * b20
            m21 = r20 * b01 + r21 * b11 + r22 * b21
            m22 = r20 * b02 + r21 * b12 + r22 * b22
        else:
            m00, m01, m02, m10, m11, m12, m20, m21, m22 = r00, r01, r02, r10, r11, r12, r20, r21, r22

        ang = float(q[12 + k])
        c = _cos(ang)
        s = _sin(ang)
        ac = ax_code[bi]
        if ac == 0:  # X axis
            r00, r10, r20 = m00, m10, m20
            r01 = m01 * c + m02 * s
            r11 = m11 * c + m12 * s
            r21 = m21 * c + m22 * s
            r02 = -m01 * s + m02 * c
            r12 = -m11 * s + m12 * c
            r22 = -m21 * s + m22 * c
        elif ac == 1:  # Y axis
            r01, r11, r21 = m01, m11, m21
            r00 = m00 * c - m02 * s
            r10 = m10 * c - m12 * s
            r20 = m20 * c - m22 * s
            r02 = m00 * s + m02 * c
            r12 = m10 * s + m12 * c
            r22 = m20 * s + m22 * c
        else:  # Z axis
            r02, r12, r22 = m02, m12, m22
            r00 = m00 * c + m01 * s
            r10 = m10 * c + m11 * s
            r20 = m20 * c + m21 * s
            r01 = -m00 * s + m01 * c
            r11 = -m10 * s + m11 * c
            r21 = -m20 * s + m21 * c

    dyaw = float(est.stance_yaw_odom) - yaw
    ca = _cos(dyaw)
    sa = _sin(dyaw)
    dx = tx - sx
    dy = ty - sy
    dz = tz - sz

    rt00 = ca * r00 - sa * r10
    rt01 = ca * r01 - sa * r11
    rt02 = ca * r02 - sa * r12
    rt10 = sa * r00 + ca * r10
    rt11 = sa * r01 + ca * r11
    rt12 = sa * r02 + ca * r12

    st_p = est.stance_pos_odom
    # Pure NumPy FK uses mjlab's shorter torso origin (+0.010 along torso +z).
    torso_pos = np.array(
        (
            float(st_p[0]) + ca * dx - sa * dy + rt02 * 0.010,
            float(st_p[1]) + sa * dx + ca * dy + rt12 * 0.010,
            float(st_p[2]) + dz + r22 * 0.010,
        ),
        dtype=np.float64,
    )
    torso_rot = np.array(
        (
            (rt00, rt01, rt02),
            (rt10, rt11, rt12),
            (r20, r21, r22),
        ),
        dtype=np.float64,
    )
    return torso_pos, torso_rot


def _footstep_run_trial(job: dict) -> dict:
    """Run one independent 1 kHz torque-PD Unitree G1 Sim2Sim trial for ``footstep_walk``."""
    ckpt = str(job["ckpt"])
    name = str(job["profile"])
    prof = job["prof_spec"]
    kind = str(prof["kind"])
    trial = int(job["trial"])
    base_seed = int(job["seed"])
    duration_s = float(prof["duration_s"])
    init_dwell_s = float(prof.get("init_dwell_s", 0.40))
    post_stop_hold_s = float(prof.get("post_stop_hold_s", 1.50))
    lock = bool(job["lock"])
    feedback = str(job.get("feedback", "estimator"))
    dorsal_imu = bool(job.get("dorsal_imu", False))
    planner_mode = str(job.get("planner", "astar"))
    ego_planner = str(job.get("ego_planner", "thin"))
    if ego_planner not in ("thin", "legacy"):
        raise ValueError(f"ego_planner must be 'thin' or 'legacy', got {ego_planner!r}")
    teacher_npz = _resolve_npz_path_arg(job.get("teacher_npz"))
    sensor_dr = bool(job.get("sensor_dr", False))
    sampler_npz = _resolve_npz_path_arg(job.get("sampler_npz"))
    landability_npz = _resolve_npz_path_arg(job.get("landability_npz"))
    async_astar = bool(job.get("async_astar", False))
    event_hold = bool(job.get("event_hold", False))
    ego_sensor = str(job.get("ego_sensor", "both")).strip().lower()
    mid360_upright = bool(job.get("mid360_upright", False))
    vis_raycast = bool(job.get("vis_raycast", False))
    push_spec = job.get("push")
    rec_cfg = job.get("record")

    roughness = str(job.get("roughness") or os.environ.get(ROUGHNESS_ENV, "flat") or "flat")
    friction_patches = str(job.get("friction_patches") or os.environ.get(FRICTION_PATCHES_ENV, "none") or "none")
    wc_override_raw = job.get("waist_coupling")
    wc_override = (float(wc_override_raw[0]), float(wc_override_raw[1])) if wc_override_raw is not None else None
    wc_disabled = bool(job.get("waist_coupling_disabled", False)) or lock

    cfg = load_cfg(ckpt)
    if not cfg.footstep_walk:
        raise ValueError(
            f"--cmd footstep requires a footstep_walk bundle (ckpt={ckpt!r} has footstep_walk=False, goal_dim={cfg.goal_dim})"
        )
    policy = load_policy(ckpt)
    always_dr = bool(prof.get("always_dr", False))
    raw_fr = prof.get("friction_range", (0.45, 1.20))
    friction_range = (float(raw_fr[0]), float(raw_fr[1]))
    dr = sample_vel_dr(
        base_seed,
        name,
        trial,
        len(cfg.joint_names),
        roughness,
        friction_patches,
        allow_nominal_trial0=not always_dr,
        friction_range=friction_range,
    )
    cmd_scale = 1.0 if kind in ("standby", "world_queue", "planner", "terminal_stance", "path", "ego") else float(dr["cmd_scale"])

    # Pre-compile alignment for MjSpec injected physical obstacles (§4.3.1(4))
    yaw0_pre = 0.0 if dr["nominal"] else float(dr["init_yaw_rad"])
    ego_scene_obs: list[ss.EgoSceneObstacle] = []
    rough_bounds: tuple[tuple[float, float], float, float] | None = None
    is_random_forest = bool(kind == "ego" and prof.get("random_forest", False))
    if kind == "ego":
        if is_random_forest:
            ego_scene_obs = _fs_generate_random_forest_obstacles(int(dr["trial_seed"]), prof)
            rough_bounds = prof.get("rough_bounds") or ((13.0, 0.0), 16.0, 16.0)
        else:
            raw_ego_obs = prof.get("ego_obstacles", [])
            ego_scene_obs = ss.transform_scene_obstacles(raw_ego_obs, (0.0, 0.0), yaw0_pre)
            rough_bounds = prof.get("rough_bounds") or ((7.0, 0.0), 9.0, 8.0)

    m = unitree_model(
        dr["extra_mass"],
        dr["model_friction"],
        lock,
        roughness_seed=dr["roughness_seed"],
        ego_obstacles=ego_scene_obs if ego_scene_obs else None,
        rough_bounds=rough_bounds,
        roughness=roughness,
        friction_patches=friction_patches,
        waist_coupling=wc_override,
        waist_coupling_disabled=wc_disabled,
        use_cache=not is_random_forest,
    )
    rob = Robot(m, cfg.joint_names)
    pose0 = np.clip(cfg.default_joint_pos + dr["init_q_noise"], cfg.soft_lower, cfg.soft_upper)
    quat0 = _euler_zyx_to_quat(dr["init_roll_rad"], dr["init_pitch_rad"], dr["init_yaw_rad"])
    rob.set_state(np.array([0.0, 0.0, 0.757], dtype=np.float64), quat0, pose0)
    rob.place_on_ground()

    mocap_ctrl = ss.DynamicMocapController(m, ego_scene_obs) if ego_scene_obs else None
    if mocap_ctrl is not None and mocap_ctrl.has_dynamic:
        mocap_ctrl.step(rob.d, 0.0)
        mujoco.mj_forward(m, rob.d)
    contact_tracker = ss.PhysicalObstacleContactTracker(m) if ego_scene_obs else None
    rf_goal_xy = np.asarray(prof.get("goal_xy", (26.0, 0.0)), dtype=np.float64)[:2]
    rf_goal_yaw = _fs_sample_random_forest_goal_yaw(int(dr["trial_seed"]), prof) if is_random_forest else 0.0
    rf_goal_tol_m = float(prof.get("goal_pos_tol_m", 0.50))
    rf_goal_yaw_tol_deg = float(prof.get("goal_yaw_tol_deg", 15.0))
    rf_goal_yaw_tol_rad = math.radians(rf_goal_yaw_tol_deg)
    rf_x_bounds = tuple(float(v) for v in prof.get("arena_x_bounds", (-2.0, 28.0)))
    rf_y_bounds = tuple(float(v) for v in prof.get("arena_y_bounds", (-15.0, 15.0)))
    rf_arena_margin = float(prof.get("arena_eval_margin_m", 1.0))
    n_static_obstacles = sum(1 for ob in ego_scene_obs if not ob.is_dynamic)
    n_dynamic_obstacles = sum(1 for ob in ego_scene_obs if ob.is_dynamic)
    static_cyl_xy = (
        np.asarray([ob.pos_xy for ob in ego_scene_obs if not ob.is_dynamic and ob.shape == "cylinder"], dtype=np.float64)
        if ego_scene_obs
        else np.empty((0, 2), dtype=np.float64)
    )
    static_cyl_r = (
        np.asarray([float(ob.radius) for ob in ego_scene_obs if not ob.is_dynamic and ob.shape == "cylinder"], dtype=np.float64)
        if ego_scene_obs
        else np.empty((0,), dtype=np.float64)
    )
    static_cyl_tall = (
        np.asarray([ob.height > G1_LOW_OBS_HEIGHT_MAX for ob in ego_scene_obs if not ob.is_dynamic and ob.shape == "cylinder"], dtype=bool)
        if ego_scene_obs
        else np.empty((0,), dtype=bool)
    )
    nonstatic_cyl_obs = [ob for ob in ego_scene_obs if ob.is_dynamic or ob.shape != "cylinder"]

    l_ankle_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_ankle_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if l_ankle_id < 0 or r_ankle_id < 0:
        raise RuntimeError("Unitree MJCF missing left_ankle_roll_link / right_ankle_roll_link bodies")

    p_l0, psi_l0 = _fs_sole_pose_mj(rob.d, l_ankle_id)
    p_r0, psi_r0 = _fs_sole_pose_mj(rob.d, r_ankle_id)
    mid0_xy = np.zeros(2, dtype=np.float64) if dr["nominal"] else 0.5 * (p_l0[:2] + p_r0[:2])
    yaw0 = 0.0 if dr["nominal"] else float(dr["init_yaw_rad"])
    c_y0, s_y0 = math.cos(yaw0), math.sin(yaw0)
    rot_y0 = np.array([[c_y0, -s_y0], [s_y0, c_y0]], dtype=np.float64)

    sim = PDSim(rob, cfg, cfg.effort_limit, friction_patches=friction_patches)
    imu = sim.imu = make_imu(rob, {})
    sim.command(pose0, 0, cfg.kp * dr["kp_scale"], cfg.kd.copy())

    trial_planner = None
    use_event_hold = bool(event_hold or kind == "ego")
    use_path_or_hybrid = (kind in ("path", "ego")) or (planner_mode == "hybrid" and kind in ("planner", "terminal_stance"))
    use_thin_ego_planner = bool(
        use_path_or_hybrid
        and planner_mode == "hybrid"
        and kind == "ego"
        and teacher_npz is not None
        and ego_planner == "thin"
    )
    if use_thin_ego_planner:
        from supermimic.planner.ego_path_planner import EgoPathFootstepPlanner

        trial_planner = EgoPathFootstepPlanner.from_npz(
            teacher_npz=teacher_npz,
            landability_npz=landability_npz,
            lock_waist=lock,
        )
    elif use_path_or_hybrid:
        from supermimic.planner.hybrid_planner import (
            HybridFootstepPlanner,
            PathFollowingAStarPlanner,
        )

        if planner_mode == "hybrid":
            trial_planner = HybridFootstepPlanner.from_npz(
                sampler_npz=sampler_npz,
                teacher_npz=teacher_npz if kind == "ego" else None,
                landability_npz=landability_npz,
                use_sampler=True,
                async_astar=async_astar,
                lock_waist=lock,
                step_triggered_hold=use_event_hold,
            )
        else:
            trial_planner = PathFollowingAStarPlanner(
                async_astar=async_astar,
                lock_waist=lock,
                step_triggered_hold=use_event_hold,
            )

    src = FootstepGoalSource(
        cfg,
        stand_joint_pos=cfg.default_joint_pos.copy(),
        stand_height=0.757,
        planner=(trial_planner if feedback == "estimator" else None),
        enable_slip_compensation=(feedback == "estimator"),
        enable_mid_swing_lock=(feedback == "estimator"),
        initial_stance_foot=FOOT_LEFT,
        initial_stance_pos_xy=(float(p_l0[0]), float(p_l0[1])),
        initial_stance_yaw=float(psi_l0),
        async_astar=async_astar,
        ego_planner_mode=ego_planner,
        name=f"footstep_{name}",
    )
    core = DeployCore(cfg, policy, src)

    # Configure scenario targets (world coordinates aligned with trial initial pose)
    scripted_targets: list[FootstepTarget] = []
    terminal_ref: tuple[np.ndarray, float, np.ndarray, float] | None = None
    obj_marker: tuple[np.ndarray, float] | None = None
    obstacles: list[DynamicObstacleTube] = []
    se2_path: SE2Path | None = None
    oracle_planner = trial_planner if feedback == "oracle" else None
    renderer = None
    planner_diag_raw: dict | None = None

    # Per-step latency & path tracking buffers
    planner_step_ms_samples: list[float] = []
    main_plan_ms_samples: list[float] = []
    hold_step_ms_samples: list[float] = []
    sampler_ms_samples: list[float] = []
    landability_ms_samples: list[float] = []
    qp_ms_samples: list[float] = []
    astar_ms_samples: list[float] = []
    ego_grid_ms_samples: list[float] = []
    ego_raycast_ms_samples: list[float] = []
    ego_cluster_ms_samples: list[float] = []
    video_ms_samples: list[float] = []
    ego_transitions: list[dict] = []
    executed_touchdowns: list[dict] = []
    ego_goal_world = None
    ego_stop_injection = None
    ego_stop_sent = False
    ego_goal_acceptance = None
    last_seen_diag: object | None = None

    tilt_deg_vals: list[float] = []
    path_lat_errs: list[float] = []
    path_yaw_errs_rad: list[float] = []
    actual_path_s: float = 0.0
    min_obs_env_clr: float = math.inf
    obs_collision_steps: int = 0

    # Ego-suite corridor, dual-sensor raycast & BEV clustering state (§4.3.2 & §4.3.3)
    ego_corridor_xy: np.ndarray | None = None
    ego_corridor_s: np.ndarray | None = None
    ego_target_s_m: float = float(prof.get("target_s_m", 12.0))
    ego_corridor_half_w_m: float = float(prof.get("corridor_half_width_m", 2.00))
    ego_v_des_mps: float = float(prof.get("v_des_mps", 0.55))
    ego_actual_s: float = 0.0
    ego_max_corridor_lat_m: float = 0.0
    ego_reached_target_s: bool = False
    ego_active_cruise_steps: int = 0
    ego_hesitation_steps: int = 0
    ego_prev_step_psi: float | None = None
    ego_prev_step_dpsi: float = 0.0
    ego_step_yaw_osc: bool = False
    ego_min_goal_dist_m: float = float("inf")
    ego_time_to_goal_pos_s: float | None = None
    ego_time_to_goal_s: float | None = None
    ego_escaped_arena: bool = False
    grid_builder = None
    sensor_sim: ss.G1DualSensorSimulator | None = None
    last_local_tubes: list[DynamicObstacleTube] = []
    last_ego_grid_sim_t: float = -1e9
    pelvis_pose_ring: list[tuple[float, np.ndarray, float]] = []
    ego_goal_seeded: bool = False
    ego_stop_trajectory_sent: bool = False

    try:
        core.reset(0)

        if kind == "rel_queue":
            scripted_targets, terminal_ref = _materialize_rel_queue(
                prof["steps"], p_l0, psi_l0, p_r0, psi_r0, cmd_scale=cmd_scale
            )
            if feedback == "estimator":
                src.set_footstep_queue(scripted_targets)
        elif kind == "world_queue":
            cur_l, cur_psi_l = np.array([p_l0[0], p_l0[1], 0.0]), float(psi_l0)
            cur_r, cur_psi_r = np.array([p_r0[0], p_r0[1], 0.0]), float(psi_r0)
            for s in prof["steps"]:
                ft = int(s["foot"])
                pw_rel = np.asarray(s["pos"], dtype=np.float64)
                pw = np.array([mid0_xy[0] + rot_y0[0] @ pw_rel[:2], mid0_xy[1] + rot_y0[1] @ pw_rel[:2], pw_rel[2]], dtype=np.float64)
                psiw = float(wrap_to_pi_np(yaw0 + float(s["yaw"])))
                t1 = float(np.clip(float(s["step_duration"]), 0.30, 0.55))
                t_ds = float(max(0.0, float(s["ds_duration"])))
                scripted_targets.append(
                    FootstepTarget(foot=ft, pos=pw, yaw=psiw, step_duration=t1, ds_duration=t_ds, is_stop=bool(s["is_stop"]))
                )
                if ft == FOOT_LEFT:
                    cur_l, cur_psi_l = pw.copy(), psiw
                else:
                    cur_r, cur_psi_r = pw.copy(), psiw
            terminal_ref = (cur_l, cur_psi_l, cur_r, cur_psi_r)
            if feedback == "estimator":
                src.set_footstep_queue(scripted_targets)
        elif kind in ("planner", "terminal_stance", "path"):
            for ob in prof.get("obstacles", []):
                op = mid0_xy + rot_y0 @ np.asarray(ob["pos_xy"], dtype=np.float64)
                ov = rot_y0 @ np.asarray(ob["vel_xy"], dtype=np.float64)
                obstacles.append(
                    DynamicObstacleTube(
                        pos_xy=op,
                        vel_xy=ov,
                        radius=float(ob["radius"]),
                        sigma_v=float(ob["sigma_v"]),
                        t0=float(ob["t0"]),
                        height=float(ob["height"]),
                        obs_id=int(ob.get("obs_id", 0)),
                    )
                )
            target_holder = src
            if feedback == "oracle":
                if oracle_planner is None:
                    from supermimic.planner.dcm_dcbf_qp import HierarchicalFootstepPlanner

                    oracle_planner = HierarchicalFootstepPlanner(
                        pos_stop_tol=0.035,
                        yaw_stop_tol=math.radians(4.0),
                        async_astar=async_astar,
                    )
                target_holder = oracle_planner
            if kind == "path":
                se2_path = _fs_transform_se2_path(prof["knots"], mid0_xy, yaw0)
                target_holder.set_path(se2_path)
                active_pl_init = oracle_planner if feedback == "oracle" else src.planner
                tgp = getattr(active_pl_init, "terminal_goal_pair", None)
                if tgp is not None and len(tgp) == 4:
                    terminal_ref = (
                        np.asarray(tgp[0], dtype=np.float64).copy(),
                        float(tgp[1]),
                        np.asarray(tgp[2], dtype=np.float64).copy(),
                        float(tgp[3]),
                    )
                else:
                    end_xy = se2_path.xy[-1]
                    end_psi = float(se2_path.psi[-1])
                    hw = 0.5 * G1_NOMINAL_STANCE_WIDTH
                    nx, ny = -math.sin(end_psi), math.cos(end_psi)
                    pl_t = np.array([end_xy[0] + hw * nx, end_xy[1] + hw * ny, 0.0], dtype=np.float64)
                    pr_t = np.array([end_xy[0] - hw * nx, end_xy[1] - hw * ny, 0.0], dtype=np.float64)
                    terminal_ref = (pl_t, end_psi, pr_t, end_psi)
            elif kind == "planner":
                obj_xy = mid0_xy + rot_y0 @ np.asarray(prof["obj_pos_xy"], dtype=np.float64)
                obj_yaw = float(wrap_to_pi_np(yaw0 + float(prof["obj_yaw"])))
                ts = target_holder.set_manipulation_goal(obj_xy, obj_yaw, approach_pos_xy=mid0_xy)
                terminal_ref = (ts.p_left.copy(), float(ts.psi_left), ts.p_right.copy(), float(ts.psi_right))
                obj_marker = (obj_xy.copy(), obj_yaw)
            else:
                pl_rel = np.asarray(prof["p_left"], dtype=np.float64)
                pr_rel = np.asarray(prof["p_right"], dtype=np.float64)
                pl = np.array([mid0_xy[0] + rot_y0[0] @ pl_rel[:2], mid0_xy[1] + rot_y0[1] @ pl_rel[:2], pl_rel[2] if pl_rel.size > 2 else 0.0])
                pr = np.array([mid0_xy[0] + rot_y0[0] @ pr_rel[:2], mid0_xy[1] + rot_y0[1] @ pr_rel[:2], pr_rel[2] if pr_rel.size > 2 else 0.0])
                psil = float(wrap_to_pi_np(yaw0 + float(prof["psi_left"])))
                psir = float(wrap_to_pi_np(yaw0 + float(prof["psi_right"])))
                target_holder.set_terminal_stance(pl, psil, pr, psir)
                terminal_ref = (pl.copy(), psil, pr.copy(), psir)
            if obstacles:
                target_holder.set_obstacles(obstacles)
        elif kind == "ego":
            from supermimic.planner.ego_grid import LocalEgoGridBuilder

            if is_random_forest:
                ego_corridor_xy = np.array([[0.0, 0.0], [float(rf_goal_xy[0]), float(rf_goal_xy[1])]], dtype=np.float64)
                seg_ds = np.hypot(np.diff(ego_corridor_xy[:, 0]), np.diff(ego_corridor_xy[:, 1]))
                ego_corridor_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
                se2_path = _fs_make_straight_se2_path((0.0, 0.0), rf_goal_xy, end_yaw=rf_goal_yaw)
                hw_rf = 0.5 * G1_NOMINAL_STANCE_WIDTH
                nx_rf, ny_rf = -math.sin(rf_goal_yaw), math.cos(rf_goal_yaw)
                pl_rf = np.array([rf_goal_xy[0] + hw_rf * nx_rf, rf_goal_xy[1] + hw_rf * ny_rf, 0.0], dtype=np.float64)
                pr_rf = np.array([rf_goal_xy[0] - hw_rf * nx_rf, rf_goal_xy[1] - hw_rf * ny_rf, 0.0], dtype=np.float64)
                terminal_ref = (pl_rf, float(rf_goal_yaw), pr_rf, float(rf_goal_yaw))
            else:
                raw_corr = np.asarray(prof["corridor_xy"], dtype=np.float64)
                rot_pre = np.array(
                    [[math.cos(yaw0_pre), -math.sin(yaw0_pre)], [math.sin(yaw0_pre), math.cos(yaw0_pre)]],
                    dtype=np.float64,
                )
                ego_corridor_xy = raw_corr @ rot_pre.T
                seg_ds = np.hypot(np.diff(ego_corridor_xy[:, 0]), np.diff(ego_corridor_xy[:, 1]))
                ego_corridor_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
                if "local_goal" in prof:
                    gx, gy, yaw_goal = prof["local_goal"]
                    ego_goal_world = np.array([*(mid0_xy + rot_pre @ np.array([gx, gy])), wrap_to_pi_np(yaw0_pre + yaw_goal)])
                else:
                    se2_path = _fs_make_straight_se2_path(ego_corridor_xy[0], ego_corridor_xy[-1], step_m=0.20)
            if se2_path is not None and feedback == "estimator":
                aligned0 = _fs_align_map_path_to_odom(se2_path, p_l0, psi_l0, p_l0, psi_l0, 0.0)
                src.set_path(aligned0, s_cursor=0.0, reset_state=True, is_terminal=True)
            if ego_sensor != "none":
                grid_builder = LocalEgoGridBuilder()
                if (
                    ego_planner == "thin"
                    and trial_planner is not None
                    and hasattr(trial_planner, "set_perception_provider")
                ):
                    trial_planner.set_perception_provider(grid_builder)
                mount_cfg = ss.G1HeadSensorMountCfg(mid360_inverted=(not mid360_upright))
                sensor_sim = ss.G1DualSensorSimulator(
                    m,
                    mount_cfg=mount_cfg,
                    sensor_mode=ego_sensor,
                    degradation_cfg=ss.SensorDegradationCfg(enabled=sensor_dr),
                    seed=int(dr["trial_seed"]),
                )

        metric_knots = cache_se2_knots(se2_path) if se2_path is not None else None

        # Oracle open-loop phase clock state (used only when feedback == "oracle")
        orc_q_idx = 0
        orc_phi = 0.0
        orc_ds_rem = 0.0
        orc_mode = MODE_DS_STOP
        orc_step_id = 0
        orc_t_active = 0.0
        orc_t1 = 0.42
        orc_done = False
        orc_started = False
        if feedback == "oracle" and scripted_targets:
            orc_mode = MODE_L_SWING if scripted_targets[0].foot == FOOT_LEFT else MODE_R_SWING
            orc_t1 = scripted_targets[0].step_duration
            orc_step_id = 1
            orc_started = True
        elif feedback == "oracle" and oracle_planner is not None and not hasattr(oracle_planner, "choose_initial_swing_mode"):
            orc_mode = MODE_R_SWING
            orc_step_id = 1
            orc_started = True

        # 1 kHz body velocity buffers for finite-diff accelerometer readings
        dt_ms = float(m.opt.timestep)
        v6_tmp = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, rob.pelvis, v6_tmp, 0)
        prev_v_pelvis = v6_tmp[3:6].copy()
        mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, l_ankle_id, v6_tmp, 0)
        prev_v_l = v6_tmp[3:6].copy()
        mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, r_ankle_id, v6_tmp, 0)
        prev_v_r = v6_tmp[3:6].copy()
        last_acc_pelvis = quat_apply_inverse_np(rob.d.qpos[rob.fq + 3 : rob.fq + 7], np.array([0.0, 0.0, FS_GRAVITY]))
        last_tau_mean: np.ndarray | None = None
        imu_seq = 0

        n_steps = max(1, round(duration_s / cfg.control_dt))
        dwell_steps = max(0, round(init_dwell_s / cfg.control_dt))
        post_hold_steps = max(0, round(post_stop_hold_s / cfg.control_dt))
        push_step = round(float(push_spec["time_s"]) / cfg.control_dt) if push_spec is not None else -1

        elbow_ids = [i for i, jn in enumerate(cfg.joint_names) if jn in ("left_elbow_joint", "right_elbow_joint")]
        max_tilt_deg = float(np.degrees(tilt_of(rob.d.qpos[rob.fq + 3 : rob.fq + 7])))
        min_pelvis_z = float(rob.d.qpos[rob.fq + 2])
        max_elbow_rad = float(np.max(rob.jq()[elbow_ids])) if elbow_ids else -math.inf
        torso_wxy_sqs: list[float] = []
        aborts: list[tuple[int, str]] = []
        fall_step = -1

        # Touchdown / stance-slip / clearance / obstacle trackers
        td_records: list[dict] = []
        td_local_xy_errs: list[float] = []
        td_local_yaw_errs_deg: list[float] = []
        td_world_xy_errs: list[float] = []
        td_world_yaw_errs_deg: list[float] = []
        td_z_errs: list[float] = []
        slip_xy_vals: list[float] = []
        slip_yaw_deg_vals: list[float] = []
        peak_clear_vals: list[float] = []
        anti_cross_vals: list[float] = []
        dorsal_active_ticks = 0
        min_obs_foot_clr = math.inf
        min_obs_body_clr = math.inf

        prev_sw_mode: int = MODE_DS_STOP
        prev_sw_phi: float = 1.0
        sw_u1_local: np.ndarray | None = None
        sw_u1_dpsi: float = 0.0
        sw_world_tgt_p: np.ndarray | None = None
        sw_world_tgt_yaw: float = 0.0
        sw_st_start_p: np.ndarray | None = None
        sw_st_start_yaw: float = 0.0
        sw_peak_z: float = 0.0

        ds_converged = False
        ds_converge_time_s: float | None = None
        ds_hold_count = 0

        def _record_touchdown(step_idx: int, mode_done: int, p_l: np.ndarray, psi_l: float, p_r: np.ndarray, psi_r: float) -> None:
            if mode_done not in (MODE_L_SWING, MODE_R_SWING) or sw_u1_local is None or sw_st_start_p is None:
                return
            p_sw, psi_sw = (p_l, psi_l) if mode_done == MODE_L_SWING else (p_r, psi_r)
            p_st, psi_st = (p_r, psi_r) if mode_done == MODE_L_SWING else (p_l, psi_l)
            # Local error vs commanded u_1 in true live stance frame
            rel_p, rel_yaw = world_to_local_pose_np(p_sw, psi_sw, p_st, psi_st)
            loc_xy = float(math.hypot(rel_p[0] - sw_u1_local[0], rel_p[1] - sw_u1_local[1]))
            loc_yaw = float(math.degrees(abs(wrap_to_pi_np(rel_yaw - sw_u1_dpsi))))
            td_local_xy_errs.append(loc_xy)
            td_local_yaw_errs_deg.append(loc_yaw)
            # World error vs scripted/planned target pose
            w_xy = float("nan")
            w_yaw = float("nan")
            if sw_world_tgt_p is not None:
                w_xy = float(math.hypot(p_sw[0] - sw_world_tgt_p[0], p_sw[1] - sw_world_tgt_p[1]))
                w_yaw = float(math.degrees(abs(wrap_to_pi_np(psi_sw - sw_world_tgt_yaw))))
                td_world_xy_errs.append(w_xy)
                td_world_yaw_errs_deg.append(w_yaw)
            z_err = float(abs(p_sw[2] - (sw_world_tgt_p[2] if sw_world_tgt_p is not None else 0.0)))
            td_z_errs.append(z_err)
            slip_xy = float(math.hypot(p_st[0] - sw_st_start_p[0], p_st[1] - sw_st_start_p[1]))
            slip_yaw = float(math.degrees(abs(wrap_to_pi_np(psi_st - sw_st_start_yaw))))
            slip_xy_vals.append(slip_xy)
            slip_yaw_deg_vals.append(slip_yaw)
            peak_clear_vals.append(float(sw_peak_z))
            lr_p, _ = world_to_local_pose_np(p_l, psi_l, p_r, psi_r)
            rl_p, _ = world_to_local_pose_np(p_r, psi_r, p_l, psi_l)
            anti_y = float(min(lr_p[1], -rl_p[1]))
            anti_cross_vals.append(anti_y)
            td_records.append({
                "step": int(step_idx),
                "t": round(step_idx * cfg.control_dt, 4),
                "foot": "L" if mode_done == MODE_L_SWING else "R",
                "actual_xy": [round(float(p_sw[0]), 4), round(float(p_sw[1]), 4)],
                "actual_yaw_deg": round(math.degrees(psi_sw), 2),
                "target_world_xy": None if sw_world_tgt_p is None else [round(float(sw_world_tgt_p[0]), 4), round(float(sw_world_tgt_p[1]), 4)],
                "target_world_yaw_deg": None if sw_world_tgt_p is None else round(math.degrees(sw_world_tgt_yaw), 2),
                "local_xy_err_m": round(loc_xy, 4),
                "local_yaw_err_deg": round(loc_yaw, 2),
                "world_xy_err_m": round(w_xy, 4) if math.isfinite(w_xy) else None,
                "world_yaw_err_deg": round(w_yaw, 2) if math.isfinite(w_yaw) else None,
                "stance_slip_xy_m": round(slip_xy, 4),
                "stance_slip_yaw_deg": round(slip_yaw, 2),
                "peak_clearance_m": round(float(sw_peak_z), 4),
                "anti_crossover_y_m": round(anti_y, 4),
            })

        # Optional video recorder (isolated d_vis -> bit-exact physics parity vs record_dir=None)
        d_vis = None
        cam = None
        opt = None
        look = None
        stride = 1
        actual_fps = 25.0
        mp4_path: Path | None = None
        json_path: Path | None = None
        studio_session = None
        vis_npz_path: Path | None = None
        traj_t: list[float] = []
        traj_mode: list[int] = []
        traj_phi: list[float] = []
        traj_g_step: list[list[float]] = []
        traj_pelvis_z: list[float] = []
        traj_tilt_deg: list[float] = []
        traj_l_sole: list[list[float]] = []
        traj_r_sole: list[list[float]] = []
        traj_u1_w: list[list[float]] = []

        if rec_cfg is not None:
            import imageio.v2 as imageio

            _ensure_headless_gl()
            rec_w, rec_h, rec_fps = int(rec_cfg["width"]), int(rec_cfg["height"]), int(rec_cfg["fps"])
            vis_style = str(rec_cfg.get("vis_style", "studio"))
            mp4_path = Path(rec_cfg["mp4_path"])
            json_path = Path(rec_cfg["json_path"])
            mp4_path.parent.mkdir(parents=True, exist_ok=True)
            stride = max(round(1.0 / (cfg.control_dt * rec_fps)), 1)
            actual_fps = 1.0 / (cfg.control_dt * stride)
            if vis_style == "studio":
                from footstep_vis import FootstepStudioSession, FootstepVisConfig

                wm_npz_raw = rec_cfg.get("vis_world_model_npz")
                wm_npz = Path(wm_npz_raw) if wm_npz_raw else (ART / ckpt / "world_model.npz")
                wr_cfg = waist_roll_from_env()
                vis_npz_path = mp4_path.with_suffix(".vis.npz") if bool(rec_cfg.get("vis_save_traj", True)) else None
                vis_cfg_obj = FootstepVisConfig(
                    style="studio",
                    ghosts=str(rec_cfg.get("vis_ghosts", "wm_horizon")),
                    hud=str(rec_cfg.get("vis_hud", "full")),
                    camera=str(rec_cfg.get("vis_camera", "follow_3q")),
                    world_model_npz=wm_npz if wm_npz.exists() else None,
                    wm_every=int(rec_cfg.get("vis_wm_every", 1)),
                    vis_raycast=vis_raycast,
                    raycast_style=str(rec_cfg.get("vis_raycast_style", "contours")),
                    save_traj=bool(rec_cfg.get("vis_save_traj", True)),
                    title=rec_cfg.get("vis_title"),
                    width=rec_w,
                    height=rec_h,
                    fps=round(actual_fps),
                )
                studio_session = FootstepStudioSession(
                    vis_cfg_obj,
                    unitree_xml=UNITREE_XML,
                    lock=lock,
                    joint_names=cfg.joint_names,
                    qadr=rob.qadr,
                    live_mask=rob.live,
                    fq=rob.fq,
                    ego_obstacles=ego_scene_obs if ego_scene_obs else None,
                    waist_roll_range=None if wr_cfg is None else wr_cfg["range"],
                    profile_name=name,
                    dr_info=dr,
                    roughness=roughness,
                    se2_path_xy=se2_path.xy if se2_path is not None else None,
                    ego_corridor_xy=ego_corridor_xy,
                    terminal_ref=terminal_ref if (kind in ("planner", "terminal_stance", "path") or is_random_forest) else None,
                    is_random_forest=is_random_forest,
                    rf_goal_xy=rf_goal_xy if is_random_forest else None,
                    rf_goal_yaw=rf_goal_yaw,
                    obj_marker=obj_marker,
                    vis_npz_path=vis_npz_path,
                )
            else:
                m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), rec_w)
                m.vis.global_.offheight = max(int(m.vis.global_.offheight), rec_h)
                renderer = mujoco.Renderer(m, height=rec_h, width=rec_w, max_geom=2000)
                d_vis = mujoco.MjData(m)
                cam = mujoco.MjvCamera()
                cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                cam.azimuth = 135.0
                cam.elevation = -22.0
                cam.distance = 3.1 if kind != "ego" else 3.6
                opt = mujoco.MjvOption()
                opt.geomgroup[ss.EGO_RAYCAST_GEOM_GROUP] = 1
            writer_ctx = imageio.get_writer(
                mp4_path,
                fps=actual_fps,
                codec="libx264",
                quality=7,
                macro_block_size=8,
                pixelformat="yuv420p",
                ffmpeg_params=["-movflags", "+faststart"],
            )
        else:
            writer_ctx = nullcontext(None)

        st = 0
        with writer_ctx as writer:
            for st in range(n_steps):
                if push_spec is not None and st == push_step:
                    rad = math.radians(float(push_spec["angle_deg"]))
                    spd = float(push_spec["speed"])
                    rob.d.qvel[rob.fv] += spd * math.cos(rad)
                    rob.d.qvel[rob.fv + 1] += spd * math.sin(rad)

                p_l_pre, psi_l_pre = _fs_sole_pose_mj(rob.d, l_ankle_id)
                p_r_pre, psi_r_pre = _fs_sole_pose_mj(rob.d, r_ankle_id)
                t_sim_pre = float(rob.d.time)
                pel_xy_pre = np.array([float(rob.d.qpos[rob.fq]), float(rob.d.qpos[rob.fq + 1])], dtype=np.float64)
                pel_q_pre = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
                pel_yaw_pre = math.atan2(
                    2.0 * (float(pel_q_pre[0]) * float(pel_q_pre[3]) + float(pel_q_pre[1]) * float(pel_q_pre[2])),
                    1.0 - 2.0 * (float(pel_q_pre[2]) ** 2 + float(pel_q_pre[3]) ** 2),
                )
                if kind == "ego" and (not pelvis_pose_ring or t_sim_pre > pelvis_pose_ring[-1][0] + 1e-9):
                    pelvis_pose_ring.append((t_sim_pre, pel_xy_pre, float(pel_yaw_pre)))
                    if len(pelvis_pose_ring) > 160:
                        pelvis_pose_ring.pop(0)

                q, dq, gyro, quat = rob.state()
                if imu is not None:
                    gyro, quat = imu.observe(gyro, quat, core.frame)

                advance_now = (kind != "standby") and (st >= dwell_steps)
                g_override: np.ndarray | None = None
                cur_world_u1: tuple[np.ndarray, float] | None = None
                cur_world_u2: tuple[np.ndarray, float] | None = None
                upcoming_vis: list[FootstepTarget] = []
                obs_eval_t = float(src.t_now)
                step_plan_obj = None

                if feedback == "oracle":
                    if not advance_now or orc_done or kind == "standby":
                        rel_r, rel_ry = world_to_local_pose_np(p_r_pre, psi_r_pre, p_l_pre, psi_l_pre)
                        g_override = FootstepGoalSource._canonical_ds_stop_g_step(rel_r, rel_ry)
                        cur_world_u1 = (p_r_pre.copy(), psi_r_pre)
                    elif scripted_targets:
                        s1 = scripted_targets[orc_q_idx]
                        orc_t1 = float(np.clip(s1.step_duration, G1_STEP_T_MIN, G1_STEP_T_MAX))
                        if orc_ds_rem > 1e-6:
                            # Active DS dwell (T_DS >= ds_dwell_min_s): emit canonical MODE_DS_STOP
                            # (never OOD swing e_mode with phi=1.0, t_rem=0.0).
                            rel_r, rel_ry = world_to_local_pose_np(p_r_pre, psi_r_pre, p_l_pre, psi_l_pre)
                            g_override = FootstepGoalSource._canonical_ds_stop_g_step(rel_r, rel_ry)
                            cur_world_u1 = (p_r_pre.copy(), psi_r_pre)
                            upcoming_vis = scripted_targets[orc_q_idx + 1 : orc_q_idx + 11]
                            orc_ds_rem = max(0.0, orc_ds_rem - cfg.control_dt)
                            if orc_ds_rem <= 1e-6:
                                orc_q_idx += 1
                                if orc_q_idx >= len(scripted_targets) or s1.is_stop:
                                    orc_done = True
                                    orc_mode = MODE_DS_STOP
                                    orc_phi = 1.0
                                else:
                                    orc_mode = MODE_L_SWING if scripted_targets[orc_q_idx].foot == FOOT_LEFT else MODE_R_SWING
                                    orc_phi = 0.0
                                    orc_step_id += 1
                        else:
                            p_st, psi_st = (p_r_pre, psi_r_pre) if orc_mode == MODE_L_SWING else (p_l_pre, psi_l_pre)
                            if orc_q_idx + 1 < len(scripted_targets):
                                s2 = scripted_targets[orc_q_idx + 1]
                                p_u2, psi_u2 = s2.pos, s2.yaw
                                stop2 = 1.0 if (s1.is_stop or s2.is_stop) else 0.0
                                cur_world_u2 = (s2.pos.copy(), float(s2.yaw))
                            else:
                                p_u2, psi_u2 = None, None
                                stop2 = 1.0
                            g_override = encode_g_step_np(
                                orc_mode, p_st, psi_st, s1.pos, s1.yaw,
                                phi=orc_phi, T_1=orc_t1, p_u2=p_u2, psi_u2=psi_u2, stop_flag_2=stop2,
                            )
                            cur_world_u1 = (s1.pos.copy(), float(s1.yaw))
                            upcoming_vis = scripted_targets[orc_q_idx + 2 : orc_q_idx + 12]
                            # Advance oracle phase clock (matching FootstepGoalSource ds_dwell_min_s)
                            phi_nxt = orc_phi + cfg.control_dt / orc_t1
                            if phi_nxt >= 1.0 - 1e-9:
                                if s1.ds_duration >= float(src.ds_dwell_min_s):
                                    orc_ds_rem = float(s1.ds_duration)
                                    orc_phi = 1.0
                                else:
                                    orc_q_idx += 1
                                    if orc_q_idx >= len(scripted_targets) or s1.is_stop:
                                        orc_done = True
                                        orc_mode = MODE_DS_STOP
                                        orc_phi = 1.0
                                    else:
                                        orc_mode = MODE_L_SWING if scripted_targets[orc_q_idx].foot == FOOT_LEFT else MODE_R_SWING
                                        orc_phi = 0.0
                                        orc_step_id += 1
                            else:
                                orc_phi = phi_nxt
                        orc_t_active += cfg.control_dt
                    elif oracle_planner is not None:
                        obs_eval_t = orc_t_active
                        com_xy = rob.d.subtree_com[rob.pelvis, :2].copy()
                        mujoco.mj_subtreeVel(m, rob.d)
                        v_com_xy = rob.d.subtree_linvel[rob.pelvis, :2].copy()
                        xi_dcm_true = com_xy + v_com_xy / FS_OMEGA_0
                        pel_pos_w = rob.d.qpos[rob.fq : rob.fq + 3].copy()
                        pel_quat_w = rob.d.qpos[rob.fq + 3 : rob.fq + 7].copy()
                        pel_yaw_w = math.atan2(
                            2.0 * (pel_quat_w[0] * pel_quat_w[3] + pel_quat_w[1] * pel_quat_w[2]),
                            1.0 - 2.0 * (pel_quat_w[2] * pel_quat_w[2] + pel_quat_w[3] * pel_quat_w[3]),
                        )
                        if not orc_started:
                            orc_started = True
                            if hasattr(oracle_planner, "choose_initial_swing_mode"):
                                pel_loc_0, pel_yaw_loc_0 = world_to_local_pose_np(pel_pos_w, pel_yaw_w, p_l_pre, psi_l_pre)
                                cl0, sl0 = math.cos(psi_l_pre), math.sin(psi_l_pre)
                                v_com_loc_0 = np.array(
                                    [cl0 * v_com_xy[0] + sl0 * v_com_xy[1], -sl0 * v_com_xy[0] + cl0 * v_com_xy[1]],
                                    dtype=np.float64,
                                )
                                orc_mode = int(
                                    oracle_planner.choose_initial_swing_mode(
                                        p_l_pre,
                                        psi_l_pre,
                                        p_r_pre,
                                        psi_r_pre,
                                        xi_dcm=xi_dcm_true,
                                        com_pos_xy=com_xy,
                                        com_vel_xy=v_com_xy,
                                        t_now=orc_t_active,
                                        pelvis_pos_local=pel_loc_0,
                                        pelvis_yaw_local=float(pel_yaw_loc_0),
                                        v_com_local=v_com_loc_0,
                                        swing_vel_local=np.zeros(3, dtype=np.float64),
                                        proj_grav_b=projected_gravity(quat),
                                        ang_vel_b=gyro,
                                    )
                                )
                            else:
                                orc_mode = MODE_R_SWING
                            orc_phi = 0.0
                            orc_step_id = 1

                        p_sw_true = p_l_pre if orc_mode == MODE_L_SWING else p_r_pre
                        if getattr(oracle_planner, "accepts_hybrid_state", False):
                            p_st_orc, psi_st_orc = (p_r_pre, psi_r_pre) if orc_mode == MODE_L_SWING else (p_l_pre, psi_l_pre)
                            pel_loc, pel_yaw_loc = world_to_local_pose_np(pel_pos_w, pel_yaw_w, p_st_orc, psi_st_orc)
                            c_so, s_so = math.cos(psi_st_orc), math.sin(psi_st_orc)
                            v_com_loc = np.array(
                                [c_so * v_com_xy[0] + s_so * v_com_xy[1], -s_so * v_com_xy[0] + c_so * v_com_xy[1]],
                                dtype=np.float64,
                            )
                            sw_bid_orc = l_ankle_id if orc_mode == MODE_L_SWING else r_ankle_id
                            mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, sw_bid_orc, v6_tmp, 0)
                            sw_v_w = v6_tmp[3:6]
                            sw_vel_loc = np.array(
                                [c_so * sw_v_w[0] + s_so * sw_v_w[1], -s_so * sw_v_w[0] + c_so * sw_v_w[1], sw_v_w[2]],
                                dtype=np.float64,
                            )
                            q_legs_orc, dq_legs_orc = src._extract_leg_state(q, dq)
                            orc_plan = oracle_planner.plan_step(
                                orc_mode,
                                p_l_pre,
                                psi_l_pre,
                                p_r_pre,
                                psi_r_pre,
                                phi=orc_phi,
                                xi_dcm=xi_dcm_true,
                                com_pos_xy=com_xy,
                                com_vel_xy=v_com_xy,
                                t_now=orc_t_active,
                                p_swing_est=p_sw_true,
                                step_id=orc_step_id,
                                ds_canonical_u2=True,
                                q_legs=q_legs_orc,
                                dq_legs=dq_legs_orc,
                                pelvis_pos_local=pel_loc,
                                pelvis_yaw_local=float(pel_yaw_loc),
                                v_com_local=v_com_loc,
                                swing_vel_local=sw_vel_loc,
                                proj_grav_b=projected_gravity(quat),
                                ang_vel_b=gyro,
                            )
                        else:
                            orc_plan = oracle_planner.plan_step(
                                orc_mode, p_l_pre, psi_l_pre, p_r_pre, psi_r_pre,
                                phi=orc_phi, xi_dcm=xi_dcm_true, t_now=orc_t_active,
                                p_swing_est=p_sw_true, step_id=orc_step_id, ds_canonical_u2=True,
                            )
                        step_plan_obj = orc_plan
                        g_override = orc_plan.g_step.copy()
                        if orc_plan.mode == MODE_DS_STOP:
                            orc_done = True
                            orc_mode = MODE_DS_STOP
                            orc_phi = 1.0
                            cur_world_u1 = (p_r_pre.copy(), psi_r_pre)
                        else:
                            s1 = orc_plan.steps[0]
                            orc_t1 = float(np.clip(s1.step_duration, 0.30, 0.55))
                            cur_world_u1 = (s1.pos.copy(), float(s1.yaw))
                            if len(orc_plan.steps) >= 2:
                                cur_world_u2 = (orc_plan.steps[1].pos.copy(), float(orc_plan.steps[1].yaw))
                                upcoming_vis = list(orc_plan.steps[2:10])
                            phi_nxt = orc_phi + cfg.control_dt / orc_t1
                            if phi_nxt >= 1.0 - 1e-9:
                                orc_mode = MODE_R_SWING if orc_mode == MODE_L_SWING else MODE_L_SWING
                                orc_phi = 0.0
                                orc_step_id += 1
                            else:
                                orc_phi = phi_nxt
                        orc_t_active += cfg.control_dt

                    src._external_in_touchdown_frame = False
                    r = core.step(
                        q, dq, gyro, quat,
                        advance=advance_now,
                        g_step=g_override,
                        tau_est=last_tau_mean,
                        acc_b=last_acc_pelvis,
                        t_now=float(rob.d.time),
                    )
                else:
                    # True onboard deployment stack: StanceStateEstimator (+ optional 1 kHz dorsal IMU) + FootstepGoalSource
                    vis_rel = None
                    vis_valid = None
                    if prof.get("use_visual_reproj", False) and obj_marker is not None and advance_now:
                        obj_xy_t, obj_yaw_t = obj_marker
                        p_st_v, psi_st_v = (p_r_pre, psi_r_pre) if src.active_mode == MODE_L_SWING else (p_l_pre, psi_l_pre)
                        dist_fh = max(0.0, float(math.hypot(obj_xy_t[0] - p_st_v[0], obj_xy_t[1] - p_st_v[1])) - 0.44)
                        if dist_fh > 0.35:
                            vis_rel = world_to_local_pose_np(np.array([obj_xy_t[0], obj_xy_t[1], 0.0]), obj_yaw_t, p_st_v, psi_st_v)
                            vis_valid = True
                        else:
                            vis_valid = False

                    ego_obs_override: list[DynamicObstacleTube] | None = None
                    ego_perc_cb = None
                    if kind == "ego" and ego_corridor_xy is not None and ego_corridor_s is not None:
                        mid_pre = 0.5 * (p_l_pre[:2] + p_r_pre[:2])
                        s_proj_pre, lat_pre, _, _ = _fs_project_corridor(
                            mid_pre, ego_corridor_xy, ego_corridor_s, ego_actual_s
                        )
                        if advance_now:
                            ego_actual_s = max(ego_actual_s, float(s_proj_pre))
                            ego_max_corridor_lat_m = max(ego_max_corridor_lat_m, float(lat_pre))
                            if is_random_forest:
                                if math.hypot(float(mid_pre[0] - rf_goal_xy[0]), float(mid_pre[1] - rf_goal_xy[1])) <= rf_goal_tol_m:
                                    ego_reached_target_s = True
                            elif ego_actual_s >= ego_target_s_m:
                                ego_reached_target_s = True

                        stop_phase = prof.get("stop_phase")
                        if (
                            advance_now
                            and stop_phase is not None
                            and not ego_stop_sent
                            and src.step_id >= 2
                            and src.active_mode != MODE_DS_STOP
                            and src.phi >= float(stop_phase)
                        ):
                            ego_stop_sent = True
                            ego_stop_injection = {"phi": float(src.phi), "step_id": src.step_id, "time_s": float(rob.d.time)}

                        def _publish_ego_local_goal(
                            p_base_w: np.ndarray, yaw_base_w: float, t_obs_g: float
                        ) -> None:
                            assert ego_goal_world is not None
                            g_loc, g_yaw_loc = world_to_local_pose_np(
                                np.array([float(ego_goal_world[0]), float(ego_goal_world[1]), 0.0], dtype=np.float64),
                                float(ego_goal_world[2]),
                                np.array([float(p_base_w[0]), float(p_base_w[1]), 0.0], dtype=np.float64),
                                float(yaw_base_w),
                            )
                            src.set_local_subgoal(
                                g_loc[:2],
                                yaw=float(g_yaw_loc),
                                t_obs=float(t_obs_g),
                                stop_on_arrival=True,
                                timeout_s=2.0,
                            )

                        if ego_goal_world is not None and advance_now and src.last_estimate is not None:
                            t_obs_prev, pel_xy_prev, pel_yaw_prev = (
                                pelvis_pose_ring[-2] if len(pelvis_pose_ring) >= 2 else pelvis_pose_ring[-1]
                            )
                            if ego_stop_sent:
                                if not ego_stop_trajectory_sent:
                                    src.set_local_trajectory(
                                        np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
                                        t_obs=float(t_obs_prev),
                                        is_terminal=True,
                                        stop_req=True,
                                        timeout_s=2.0,
                                    )
                                    ego_stop_trajectory_sent = True
                            elif not ego_goal_seeded or sensor_sim is None:
                                _publish_ego_local_goal(pel_xy_prev, pel_yaw_prev, t_obs_prev)
                                ego_goal_seeded = True

                        def _maybe_align_map_path_in_cb(
                            est_c,
                            p_td_c: np.ndarray,
                            psi_td_c: float,
                            pl_c: np.ndarray,
                            psil_c: float,
                            pr_c: np.ndarray,
                            psir_c: float,
                            s_cursor_c: float = actual_path_s,
                            _se2_path: SE2Path | None = se2_path,
                        ) -> None:
                            if _se2_path is not None and bool(est_c.stance_switched):
                                p_st_m, psi_st_m = (pr_c, psir_c) if int(est_c.stance_foot) == FOOT_RIGHT else (pl_c, psil_c)
                                aligned = _fs_align_map_path_to_odom(
                                    _se2_path,
                                    p_td_c,
                                    psi_td_c,
                                    p_st_m,
                                    psi_st_m,
                                    float(est_c.dpsi_slip),
                                )
                                src.set_path(
                                    aligned,
                                    s_cursor=float(s_cursor_c),
                                    reset_state=False,
                                    is_terminal=True,
                                )

                        if sensor_sim is not None and grid_builder is not None:
                            def _ego_perc_hook(
                                est_cur,
                                _p_td_cur: np.ndarray,
                                _psi_td_cur: float,
                                _t_plan_cur: float,
                                _pl: np.ndarray = p_l_pre,
                                _psil: float = psi_l_pre,
                                _pr: np.ndarray = p_r_pre,
                                _psir: float = psi_r_pre,
                                _adv: bool = advance_now,
                                _q: np.ndarray = q,
                                _quat: np.ndarray = quat,
                                _pel_xy: np.ndarray = pel_xy_pre,
                                _pel_yaw: float = pel_yaw_pre,
                                _stop_sent: bool = ego_stop_sent,
                            ) -> list[DynamicObstacleTube]:
                                nonlocal last_local_tubes, last_ego_grid_sim_t
                                p_st_true, psi_st_true = (
                                    (_pr, _psir)
                                    if int(est_cur.stance_foot) == FOOT_RIGHT
                                    else (_pl, _psil)
                                )
                                t_sim_cur = float(rob.d.time)
                                is_repeat_tick = abs(t_sim_cur - last_ego_grid_sim_t) <= 1e-9
                                last_ego_grid_sim_t = t_sim_cur
                                _maybe_align_map_path_in_cb(
                                    est_cur, _p_td_cur, _psi_td_cur, _pl, _psil, _pr, _psir
                                )
                                torso_odom = None
                                if teacher_npz is not None:
                                    torso_odom = _ego_estimated_torso_pose(_q, _quat, est_cur)
                                    p_st_true = _p_td_cur
                                    psi_st_true = _psi_td_cur + est_cur.dpsi_slip
                                if ego_goal_world is not None and not _stop_sent:
                                    _publish_ego_local_goal(_pel_xy, _pel_yaw, t_sim_cur)
                                t_g0 = time.perf_counter()
                                if (
                                    ego_planner == "thin"
                                    and teacher_npz is not None
                                    and trial_planner is not None
                                    and hasattr(trial_planner, "set_perception_provider")
                                ):
                                    tubes_loc = sensor_sim.update_ego_grid(
                                        rob.d,
                                        grid_builder,
                                        t_now=t_sim_cur,
                                        dt=0.0 if (not _adv or is_repeat_tick) else cfg.control_dt,
                                        p_stance_true_w=p_st_true,
                                        psi_stance_true_w=float(psi_st_true),
                                        dpsi_slip=float(est_cur.dpsi_slip),
                                        stance_switched=bool(est_cur.stance_switched),
                                        step_delta_xy=est_cur.last_step_delta_xy,
                                        step_delta_yaw=float(est_cur.last_step_delta_yaw),
                                        torso_odom=torso_odom,
                                        dynamic_only=True,
                                    )
                                else:
                                    tubes_loc = sensor_sim.update_ego_grid(
                                        rob.d,
                                        grid_builder,
                                        t_now=t_sim_cur,
                                        dt=0.0 if (not _adv or is_repeat_tick) else cfg.control_dt,
                                        p_stance_true_w=p_st_true,
                                        psi_stance_true_w=float(psi_st_true),
                                        dpsi_slip=float(est_cur.dpsi_slip),
                                        stance_switched=bool(est_cur.stance_switched),
                                        step_delta_xy=est_cur.last_step_delta_xy,
                                        step_delta_yaw=float(est_cur.last_step_delta_yaw),
                                        torso_odom=torso_odom,
                                    )
                                    if teacher_npz is not None:
                                        from supermimic.planner.ego_esdf import DualESDF

                                        trial_planner.set_teacher_perception(
                                            grid_builder.get_local_grid(),
                                            DualESDF(*grid_builder.get_static_dual_esdf_m()),
                                        )
                                if sensor_sim.last_ray_ms:
                                    ego_raycast_ms_samples.append(sensor_sim.last_ray_ms)
                                ego_cluster_ms_samples.append(sensor_sim.last_cluster_ms)
                                dt_grid_ms = (time.perf_counter() - t_g0) * 1e3
                                dt_grid_ms = max(0.0, dt_grid_ms - sensor_sim.last_ray_ms - sensor_sim.last_cluster_ms)
                                if is_repeat_tick and ego_grid_ms_samples:
                                    ego_grid_ms_samples[-1] += dt_grid_ms
                                else:
                                    ego_grid_ms_samples.append(dt_grid_ms)
                                last_local_tubes = tubes_loc
                                return tubes_loc

                            ego_perc_cb = _ego_perc_hook
                        else:
                            ego_obs_override = _fs_scene_obs_to_gt_tubes(ego_scene_obs, float(rob.d.time))
                            if feedback == "estimator" and se2_path is not None:
                                def _ego_align_only_hook(
                                    est_cur,
                                    _p_td_cur: np.ndarray,
                                    _psi_td_cur: float,
                                    _t_plan_cur: float,
                                    _pl: np.ndarray = p_l_pre,
                                    _psil: float = psi_l_pre,
                                    _pr: np.ndarray = p_r_pre,
                                    _psir: float = psi_r_pre,
                                ) -> None:
                                    _maybe_align_map_path_in_cb(
                                        est_cur, _p_td_cur, _psi_td_cur, _pl, _psil, _pr, _psir
                                    )

                                ego_perc_cb = _ego_align_only_hook

                    r = core.step(
                        q, dq, gyro, quat,
                        advance=advance_now,
                        tau_est=last_tau_mean,
                        acc_b=last_acc_pelvis,
                        vis_obj_rel_stance=vis_rel,
                        vis_valid=vis_valid,
                        obstacles=ego_obs_override,
                        ego_perception_cb=ego_perc_cb,
                        t_now=float(rob.d.time),
                    )
                    obs_eval_t = float(src.t_now)
                    step_plan_obj = src.last_plan
                    if src._scripted_queue:
                        s1 = src._scripted_queue[0]
                        cur_world_u1 = (s1.pos.copy(), float(s1.yaw))
                        if len(src._scripted_queue) >= 2:
                            cur_world_u2 = (src._scripted_queue[1].pos.copy(), float(src._scripted_queue[1].yaw))
                            upcoming_vis = src._scripted_queue[2:12]
                    elif src.last_plan is not None and src.last_plan.steps:
                        s1 = src.last_plan.steps[0]
                        cur_world_u1 = (s1.pos.copy(), float(s1.yaw))
                        if len(src.last_plan.steps) >= 2:
                            cur_world_u2 = (src.last_plan.steps[1].pos.copy(), float(src.last_plan.steps[1].yaw))
                            upcoming_vis = list(src.last_plan.steps[2:10])

                if kind == "ego" and advance_now:
                    next_mode = int(src.active_mode)
                    if not ego_transitions or ego_transitions[-1]["mode"] != next_mode:
                        if ego_transitions and ego_transitions[-1]["mode"] != MODE_DS_STOP:
                            landed_foot = FOOT_LEFT if ego_transitions[-1]["mode"] == MODE_L_SWING else FOOT_RIGHT
                            sole = p_l_pre if landed_foot == FOOT_LEFT else p_r_pre
                            executed_touchdowns.append({
                                "time_s": float(rob.d.time), "foot": landed_foot, "position": sole.tolist(),
                            })
                        ego_transitions.append({
                            "mode": next_mode, "time_s": float(rob.d.time), "step_id": src.step_id,
                        })

                # Record per-step hybrid/path planner latency samples when a fresh diagnostic object is produced
                active_pl_step = oracle_planner if feedback == "oracle" else src.planner
                diag_step = getattr(step_plan_obj, "diagnostics", None)
                if diag_step is None and active_pl_step is not None:
                    diag_step = getattr(active_pl_step, "last_diagnostics", None)
                if advance_now and diag_step is not None and diag_step is not last_seen_diag:
                    last_seen_diag = diag_step
                    t_tot = float(getattr(diag_step, "total_ms", float("nan")))
                    if math.isfinite(t_tot):
                        planner_step_ms_samples.append(t_tot)
                        if getattr(diag_step, "fallback_tier", None) == "hold_step":
                            hold_step_ms_samples.append(t_tot)
                        if getattr(diag_step, "replanned", False) and float(src.phi) <= 0.08:
                            grid_ms = ego_grid_ms_samples[-1] if ego_grid_ms_samples else 0.0
                            cluster_ms = ego_cluster_ms_samples[-1] if ego_cluster_ms_samples else 0.0
                            main_plan_ms_samples.append(t_tot + grid_ms + cluster_ms)
                    t_smp = float(getattr(diag_step, "sampler_ms", 0.0))
                    if t_smp > 0.0 and math.isfinite(t_smp):
                        sampler_ms_samples.append(t_smp)
                    t_lnd = float(getattr(diag_step, "landability_ms", 0.0))
                    if t_lnd > 0.0 and math.isfinite(t_lnd):
                        landability_ms_samples.append(t_lnd)
                    t_qp = float(getattr(diag_step, "qp_ms", 0.0))
                    if t_qp > 0.0 and math.isfinite(t_qp):
                        qp_ms_samples.append(t_qp)
                    t_ast = float(getattr(diag_step, "astar_ms", 0.0))
                    if t_ast > 0.0 and math.isfinite(t_ast):
                        astar_ms_samples.append(t_ast)

                g_cur = np.asarray(r.g_step, dtype=np.float64) if r.g_step is not None else src.last_g_step.copy()
                dec = decode_g_step_np(g_cur)
                exec_mode = int(dec["mode"])
                exec_phi = float(dec["phi"])

                est = src.last_estimate
                if est is not None and bool(np.all(est.dorsal_imu_active)):
                    dorsal_active_ticks += 1

                # Detect swing-step switch -> record touchdown metrics for completed swing step
                is_switch = (exec_mode != prev_sw_mode) or (
                    exec_mode in (MODE_L_SWING, MODE_R_SWING) and exec_phi < prev_sw_phi - 0.25
                )
                if is_switch:
                    if prev_sw_mode in (MODE_L_SWING, MODE_R_SWING):
                        _record_touchdown(st, prev_sw_mode, p_l_pre, psi_l_pre, p_r_pre, psi_r_pre)
                    if exec_mode in (MODE_L_SWING, MODE_R_SWING):
                        sw_st_start_p, sw_st_start_yaw = (
                            (p_r_pre.copy(), psi_r_pre) if exec_mode == MODE_L_SWING else (p_l_pre.copy(), psi_l_pre)
                        )
                        sw_peak_z = float(p_l_pre[2] if exec_mode == MODE_L_SWING else p_r_pre[2])
                    else:
                        sw_st_start_p = None
                        sw_u1_local = None
                        sw_world_tgt_p = None
                        sw_peak_z = 0.0

                if exec_mode in (MODE_L_SWING, MODE_R_SWING):
                    sw_u1_local = g_cur[3:6].copy()
                    sw_u1_dpsi = float(math.atan2(float(g_cur[7]), float(g_cur[6])))
                    if cur_world_u1 is not None:
                        sw_world_tgt_p, sw_world_tgt_yaw = cur_world_u1[0].copy(), float(cur_world_u1[1])
                    else:
                        p_st_ref, psi_st_ref = (p_r_pre, psi_r_pre) if exec_mode == MODE_L_SWING else (p_l_pre, psi_l_pre)
                        tw_p, tw_psi = local_to_world_pose_np(sw_u1_local, sw_u1_dpsi, p_st_ref, psi_st_ref)
                        sw_world_tgt_p, sw_world_tgt_yaw = tw_p, float(tw_psi)
                prev_sw_mode = exec_mode
                prev_sw_phi = exec_phi

                sim.frame = st
                sim.command(r.q_target, dr["latency_ms"])
                if r.abort:
                    aborts.append((st, r.abort))

                tau_sum = np.zeros(29, dtype=np.float64)
                acc_pelvis_sum = np.zeros(3, dtype=np.float64)
                for sub in range(20):
                    if mocap_ctrl is not None and mocap_ctrl.has_dynamic:
                        mocap_ctrl.step(rob.d, float(rob.d.time) + dt_ms)
                    sim.step_ms()
                    if contact_tracker is not None:
                        contact_tracker.step_1khz(m, rob.d, dt_ms)
                    tau_sum += sim.tau_prev
                    # Pelvis specific force
                    mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, rob.pelvis, v6_tmp, 0)
                    a_p_w = (v6_tmp[3:6] - prev_v_pelvis) / dt_ms
                    prev_v_pelvis[:] = v6_tmp[3:6]
                    r_p = rob.d.xmat[rob.pelvis].reshape(3, 3)
                    acc_p_b = np.clip(r_p.T @ (a_p_w + np.array([0.0, 0.0, FS_GRAVITY])), -157.0, 157.0)
                    acc_pelvis_sum += acc_p_b
                    if dorsal_imu:
                        imu_seq += 1
                        t_rx = float(rob.d.time)
                        ts_ns = int(t_rx * 1e9)
                        for fid, bid, prev_v in ((FOOT_LEFT, l_ankle_id, prev_v_l), (FOOT_RIGHT, r_ankle_id, prev_v_r)):
                            mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, bid, v6_tmp, 0)
                            a_f_w = (v6_tmp[3:6] - prev_v) / dt_ms
                            prev_v[:] = v6_tmp[3:6]
                            r_f = rob.d.xmat[bid].reshape(3, 3)
                            gyro_f = r_f.T @ v6_tmp[:3]
                            acc_f = np.clip(r_f.T @ (a_f_w + np.array([0.0, 0.0, FS_GRAVITY])), -157.0, 157.0)
                            src.ingest_foot_imu(fid, gyro_f, acc_f, dt=dt_ms, t_rx=t_rx, timestamp_ns=ts_ns, seq=imu_seq)
                last_tau_mean = tau_sum / 20.0
                last_acc_pelvis = acc_pelvis_sum / 20.0

                p_l_now, psi_l_now = _fs_sole_pose_mj(rob.d, l_ankle_id)
                p_r_now, psi_r_now = _fs_sole_pose_mj(rob.d, r_ankle_id)
                if exec_mode == MODE_L_SWING:
                    sw_peak_z = max(sw_peak_z, float(p_l_now[2]))
                elif exec_mode == MODE_R_SWING:
                    sw_peak_z = max(sw_peak_z, float(p_r_now[2]))

                if ego_scene_obs:
                    com_xy_now = rob.d.qpos[rob.fq : rob.fq + 2]
                    step_obs_hit = False
                    if static_cyl_xy.shape[0] > 0:
                        d_l_s = np.hypot(static_cyl_xy[:, 0] - p_l_now[0], static_cyl_xy[:, 1] - p_l_now[1]) - static_cyl_r
                        d_r_s = np.hypot(static_cyl_xy[:, 0] - p_r_now[0], static_cyl_xy[:, 1] - p_r_now[1]) - static_cyl_r
                        d_b_s = np.hypot(static_cyl_xy[:, 0] - com_xy_now[0], static_cyl_xy[:, 1] - com_xy_now[1]) - static_cyl_r
                        min_obs_foot_clr = min(min_obs_foot_clr, float(np.min(d_l_s)), float(np.min(d_r_s)))
                        min_obs_body_clr = min(min_obs_body_clr, float(np.min(d_b_s)))
                        foot_env_s = np.minimum(d_l_s, d_r_s) - G1_FOOT_COLLISION_RADIUS
                        min_obs_env_clr = min(min_obs_env_clr, float(np.min(foot_env_s)))
                        if bool(np.any(foot_env_s < 0.0)):
                            step_obs_hit = True
                        if bool(np.any(static_cyl_tall)):
                            body_env_s = d_b_s[static_cyl_tall] - G1_UPPER_BODY_RADIUS
                            min_obs_env_clr = min(min_obs_env_clr, float(np.min(body_env_s)))
                            if bool(np.any(body_env_s < 0.0)):
                                step_obs_hit = True
                    if nonstatic_cyl_obs:
                        t_obs_now = float(rob.d.time)
                        for ob in _fs_scene_obs_to_gt_tubes(nonstatic_cyl_obs, t_obs_now):
                            oc = ob.center_at(t_obs_now)
                            d_l = float(np.linalg.norm(p_l_now[:2] - oc))
                            d_r = float(np.linalg.norm(p_r_now[:2] - oc))
                            d_b = float(np.linalg.norm(com_xy_now - oc))
                            min_obs_foot_clr = min(min_obs_foot_clr, d_l - ob.radius, d_r - ob.radius)
                            min_obs_body_clr = min(min_obs_body_clr, d_b - ob.radius)
                            foot_env_clr = min(d_l, d_r) - (ob.radius + G1_FOOT_COLLISION_RADIUS)
                            body_env_clr = (
                                (d_b - (ob.radius + G1_UPPER_BODY_RADIUS))
                                if ob.height > G1_LOW_OBS_HEIGHT_MAX
                                else math.inf
                            )
                            min_obs_env_clr = min(min_obs_env_clr, foot_env_clr, body_env_clr)
                            if foot_env_clr < 0.0 or body_env_clr < 0.0:
                                step_obs_hit = True
                    if step_obs_hit:
                        obs_collision_steps += 1
                elif obstacles:
                    com_xy_now = rob.d.qpos[rob.fq : rob.fq + 2]
                    step_obs_hit = False
                    for ob in obstacles:
                        oc = ob.center_at(obs_eval_t)
                        d_l = float(np.linalg.norm(p_l_now[:2] - oc))
                        d_r = float(np.linalg.norm(p_r_now[:2] - oc))
                        d_b = float(np.linalg.norm(com_xy_now - oc))
                        min_obs_foot_clr = min(min_obs_foot_clr, d_l - ob.radius, d_r - ob.radius)
                        min_obs_body_clr = min(min_obs_body_clr, d_b - ob.radius)
                        foot_env_clr = min(d_l, d_r) - (ob.radius + G1_FOOT_COLLISION_RADIUS)
                        body_env_clr = (
                            (d_b - (ob.radius + G1_UPPER_BODY_RADIUS))
                            if ob.height > G1_LOW_OBS_HEIGHT_MAX
                            else math.inf
                        )
                        min_obs_env_clr = min(min_obs_env_clr, foot_env_clr, body_env_clr)
                        if foot_env_clr < 0.0 or body_env_clr < 0.0:
                            step_obs_hit = True
                    if step_obs_hit:
                        obs_collision_steps += 1

                quat_now = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
                pelvis_z = float(rob.d.qpos[rob.fq + 2])
                tilt_deg = float(np.degrees(tilt_of(quat_now)))
                tilt_deg_vals.append(tilt_deg)
                max_tilt_deg = max(max_tilt_deg, tilt_deg)
                min_pelvis_z = min(min_pelvis_z, pelvis_z)
                elbow_step = float(np.max(rob.jq()[elbow_ids])) if elbow_ids else float("nan")
                if math.isfinite(elbow_step):
                    max_elbow_rad = max(max_elbow_rad, elbow_step)
                if torso_id >= 0:
                    mujoco.mj_objectVelocity(m, rob.d, mujoco.mjtObj.mjOBJ_XBODY, torso_id, v6_tmp, 1)
                    torso_wxy_sqs.append(float(v6_tmp[0] * v6_tmp[0] + v6_tmp[1] * v6_tmp[1]))

                mid_xy_ego_now = 0.5 * (p_l_now[:2] + p_r_now[:2])
                mid_yaw_ego_now = math.atan2(
                    math.sin(psi_l_now) + math.sin(psi_r_now),
                    math.cos(psi_l_now) + math.cos(psi_r_now),
                )
                dist_to_goal_now = (
                    float(math.hypot(float(mid_xy_ego_now[0] - rf_goal_xy[0]), float(mid_xy_ego_now[1] - rf_goal_xy[1])))
                    if is_random_forest
                    else float("inf")
                )
                yaw_err_to_goal_now = (
                    abs(float(wrap_to_pi_np(mid_yaw_ego_now - rf_goal_yaw)))
                    if is_random_forest
                    else 0.0
                )
                if kind == "ego" and ego_corridor_xy is not None and ego_corridor_s is not None and advance_now:
                    pel_yaw_ego = math.atan2(
                        2.0 * (quat_now[0] * quat_now[3] + quat_now[1] * quat_now[2]),
                        1.0 - 2.0 * (quat_now[2] * quat_now[2] + quat_now[3] * quat_now[3]),
                    )
                    s_p_now, lat_p_now, psi_c_now, tan_c_now = _fs_project_corridor(
                        mid_xy_ego_now, ego_corridor_xy, ego_corridor_s, ego_actual_s
                    )
                    ego_actual_s = max(ego_actual_s, float(s_p_now))
                    ego_max_corridor_lat_m = max(ego_max_corridor_lat_m, float(lat_p_now))
                    if is_random_forest:
                        ego_min_goal_dist_m = min(ego_min_goal_dist_m, dist_to_goal_now)
                        if dist_to_goal_now <= rf_goal_tol_m:
                            ego_reached_target_s = True
                            if ego_time_to_goal_pos_s is None:
                                ego_time_to_goal_pos_s = round((st + 1) * cfg.control_dt, 4)
                            if yaw_err_to_goal_now <= rf_goal_yaw_tol_rad and ego_time_to_goal_s is None:
                                ego_time_to_goal_s = round((st + 1) * cfg.control_dt, 4)
                        in_x = (rf_x_bounds[0] - rf_arena_margin) <= float(mid_xy_ego_now[0]) <= (rf_x_bounds[1] + rf_arena_margin)
                        in_y = (rf_y_bounds[0] - rf_arena_margin) <= float(mid_xy_ego_now[1]) <= (rf_y_bounds[1] + rf_arena_margin)
                        if not (in_x and in_y):
                            ego_escaped_arena = True
                    elif ego_actual_s >= ego_target_s_m:
                        ego_reached_target_s = True
                    if se2_path is None:
                        path_lat_errs.append(float(lat_p_now))
                        path_yaw_errs_rad.append(abs(float(wrap_to_pi_np(pel_yaw_ego - psi_c_now))))

                    if is_switch and exec_mode in (MODE_L_SWING, MODE_R_SWING):
                        cur_st_psi = psi_r_now if exec_mode == MODE_L_SWING else psi_l_now
                        if ego_prev_step_psi is not None:
                            dpsi_step = float(wrap_to_pi_np(cur_st_psi - ego_prev_step_psi))
                            osc_thr = math.radians(15.0)
                            ego_step_yaw_osc = bool(
                                (dpsi_step * ego_prev_step_dpsi < 0.0)
                                and abs(dpsi_step) > osc_thr
                                and abs(ego_prev_step_dpsi) > osc_thr
                            )
                            ego_prev_step_dpsi = dpsi_step
                        ego_prev_step_psi = cur_st_psi

                    if not ego_reached_target_s:
                        ego_active_cruise_steps += 1
                        mujoco.mj_subtreeVel(m, rob.d)
                        v_com_ego = rob.d.subtree_linvel[rob.pelvis, :2]
                        v_fwd_corr = float(v_com_ego[0]) * tan_c_now[0] + float(v_com_ego[1]) * tan_c_now[1]
                        if v_fwd_corr < 0.08 or ego_step_yaw_osc:
                            ego_hesitation_steps += 1
                if se2_path is not None and advance_now:
                    mid_xy_now = 0.5 * (p_l_now[:2] + p_r_now[:2])
                    pelvis_yaw_now = math.atan2(
                        2.0 * (quat_now[0] * quat_now[3] + quat_now[1] * quat_now[2]),
                        1.0 - 2.0 * (quat_now[2] * quat_now[2] + quat_now[3] * quat_now[3]),
                    )
                    s_lo = max(float(se2_path.s_start), actual_path_s - 0.15)
                    s_proj, lat_err_m, yaw_err_r = project_se2_cursor_np(
                        metric_knots, mid_xy_now, pelvis_yaw_now, s_lo, actual_path_s + 1.0 - s_lo
                    )
                    actual_path_s = max(actual_path_s, s_proj)
                    path_lat_errs.append(float(lat_err_m))
                    path_yaw_errs_rad.append(float(yaw_err_r))

                did_fall = fell(rob)
                step_done = bool(orc_done and exec_mode == MODE_DS_STOP) if feedback == "oracle" else bool(r.done)
                goal_gate_ok = (not is_random_forest) or (
                    dist_to_goal_now <= rf_goal_tol_m and yaw_err_to_goal_now <= rf_goal_yaw_tol_rad
                )
                if kind != "standby" and advance_now and step_done and not did_fall and goal_gate_ok:
                    if not ds_converged:
                        ds_converged = True
                        ds_converge_time_s = round((st + 1) * cfg.control_dt, 4)
                    ds_hold_count += 1
                elif (not step_done or not goal_gate_ok) and not (ds_converged and ds_hold_count >= post_hold_steps):
                    ds_hold_count = 0
                    if is_random_forest and not goal_gate_ok:
                        ds_converged = False
                        ds_converge_time_s = None

                # Compute world u_1 marker for recording / sidecar
                p_st_now, psi_st_now = (p_r_now, psi_r_now) if exec_mode == MODE_L_SWING else (p_l_now, psi_l_now)
                odom_to_world_ref: tuple[np.ndarray, float, np.ndarray, float] | None = None
                if (
                    feedback == "estimator"
                    and (not src._scripted_queue)
                    and src.last_plan is not None
                    and src.last_estimate is not None
                ):
                    est_vis = src.last_estimate
                    st_f_vis = int(est_vis.stance_foot)
                    p_w_live_vis, psi_w_live_vis = (p_r_now, psi_r_now) if st_f_vis == FOOT_RIGHT else (p_l_now, psi_l_now)
                    odom_to_world_ref = (
                        src.estimator.stance_pos_odom,
                        float(src.estimator.stance_yaw_odom),
                        p_w_live_vis,
                        float(wrap_to_pi_np(psi_w_live_vis - float(est_vis.dpsi_slip))),
                    )
                if cur_world_u1 is not None and exec_mode in (MODE_L_SWING, MODE_R_SWING):
                    if odom_to_world_ref is not None:
                        vis_u1_p, vis_u1_yaw = _fs_odom_pose_to_world(
                            cur_world_u1[0], cur_world_u1[1], *odom_to_world_ref
                        )
                    else:
                        vis_u1_p, vis_u1_yaw = cur_world_u1
                else:
                    u1_dpsi_cur = float(math.atan2(float(g_cur[7]), float(g_cur[6])))
                    vis_u1_p, vis_u1_yaw = local_to_world_pose_np(g_cur[3:6], u1_dpsi_cur, p_st_now, psi_st_now)

                stop_hold_finished = ds_converged and ds_hold_count >= post_hold_steps
                if writer is not None and (st % stride == 0 or did_fall or stop_hold_finished):
                    video_start = time.perf_counter()
                    cur_tier_vis = str(getattr(diag_step, "fallback_tier", "")) if diag_step is not None else ""
                    u2_p: np.ndarray | None = None
                    u2_yaw: float | None = None
                    u2_dur_vis = 0.42
                    upcoming_world_vis: list[tuple[int, np.ndarray, float]] = []
                    upcoming_wm_vis: list[tuple[int, np.ndarray, float, float, bool]] = []
                    if exec_mode in (MODE_L_SWING, MODE_R_SWING):
                        if cur_world_u2 is not None:
                            if odom_to_world_ref is not None:
                                u2_p, u2_yaw = _fs_odom_pose_to_world(
                                    cur_world_u2[0], cur_world_u2[1], *odom_to_world_ref
                                )
                            else:
                                u2_p, u2_yaw = cur_world_u2
                            if src._scripted_queue and len(src._scripted_queue) >= 2:
                                u2_dur_vis = float(src._scripted_queue[1].step_duration)
                            elif src.last_plan is not None and len(src.last_plan.steps) >= 2:
                                u2_dur_vis = float(src.last_plan.steps[1].step_duration)
                        else:
                            u2_dpsi = float(math.atan2(float(g_cur[15]), float(g_cur[14])))
                            u2_p, u2_yaw = local_to_world_pose_np(g_cur[11:14], u2_dpsi, vis_u1_p, vis_u1_yaw)
                        for ft_step in upcoming_vis:
                            if odom_to_world_ref is not None:
                                up_p, up_yaw = _fs_odom_pose_to_world(
                                    ft_step.pos, ft_step.yaw, *odom_to_world_ref
                                )
                            else:
                                up_p, up_yaw = ft_step.pos, ft_step.yaw
                            up_p3 = np.array([up_p[0], up_p[1], 0.0], dtype=np.float64)
                            upcoming_world_vis.append((int(ft_step.foot), up_p3, float(up_yaw)))
                            upcoming_wm_vis.append(
                                (int(ft_step.foot), up_p3, float(up_yaw), float(ft_step.step_duration), bool(ft_step.is_stop))
                            )

                    if studio_session is not None:
                        q_vis_n, dq_vis_n, gyro_vis_n, quat_vis_n = rob.state()
                        s71_vis = np.empty(71, dtype=np.float64)
                        s71_vis[0:3] = rob.d.qpos[rob.fq : rob.fq + 3]
                        s71_vis[3:7] = rob.d.qpos[rob.fq + 3 : rob.fq + 7]
                        s71_vis[7:36] = q_vis_n
                        s71_vis[36:39] = rob.d.qvel[rob.fv : rob.fv + 3]
                        s71_vis[39:42] = rob.d.qvel[rob.fv + 3 : rob.fv + 6]
                        s71_vis[42:71] = dq_vis_n
                        obs_vis_n = core.obs_frame(q_vis_n, dq_vis_n, gyro_vis_n, quat_vis_n)
                        if core.hist is not None:
                            hist_vis_n = np.concatenate([core.hist[1:], obs_vis_n[None]], axis=0)
                        else:
                            hist_vis_n = np.repeat(obs_vis_n[None], int(cfg.obs_history), axis=0)
                        dist_vis = (
                            float(ego_actual_s)
                            if (kind == "ego" and ego_corridor_s is not None)
                            else (float(actual_path_s) if se2_path is not None else float(np.linalg.norm(s71_vis[:2])))
                        )
                        est_pip = src.last_estimate
                        steps_pip = list(step_plan_obj.steps) if (step_plan_obj is not None and step_plan_obj.steps) else []
                        frame_pkt = {
                            "sim_time": float(rob.d.time),
                            "qpos_mj": rob.d.qpos.copy(),
                            "qpos36": s71_vis[:36].copy(),
                            "s71": s71_vis,
                            "hist15x93": hist_vis_n,
                            "a_prev29": core.last_action.copy(),
                            "g_cur": g_cur.copy(),
                            "fallback_policy": policy,
                            "mocap_pos": rob.d.mocap_pos.copy() if m.nmocap > 0 else None,
                            "mocap_quat": rob.d.mocap_quat.copy() if m.nmocap > 0 else None,
                            "exec_mode": int(exec_mode),
                            "phi": float(exec_phi),
                            "t1_dur": float(src.current_step_dur if feedback == "estimator" else orc_t1),
                            "p_st_now": p_st_now.copy(),
                            "psi_st_now": float(psi_st_now),
                            "cur_tier": cur_tier_vis,
                            "vis_u1_p": vis_u1_p.copy(),
                            "vis_u1_yaw": float(vis_u1_yaw),
                            "u2_p": None if u2_p is None else u2_p.copy(),
                            "u2_yaw": u2_yaw,
                            "t2_dur": u2_dur_vis,
                            "stop2": float(dec["stop_flag_2"]),
                            "upcoming_world": upcoming_world_vis,
                            "upcoming_wm": upcoming_wm_vis,
                            "legacy_obstacles": () if ego_scene_obs else obstacles,
                            "obs_eval_t": float(obs_eval_t),
                            "mid360_hits_w": sensor_sim.last_mid360_hits_w if (vis_raycast and sensor_sim is not None) else None,
                            "d435_hits_w": sensor_sim.last_d435_hits_w if (vis_raycast and sensor_sim is not None) else None,
                            "dist_m": dist_vis,
                            "step_id": int(src.step_id if feedback == "estimator" else orc_step_id),
                            "grid_4x64x64": grid_builder.get_local_grid() if grid_builder is not None else None,
                            "local_tubes": last_local_tubes,
                            "p_td_odom": src.estimator.stance_pos_odom if grid_builder is not None else None,
                            "psi_td_odom": float(src.estimator.stance_yaw_odom) if grid_builder is not None else 0.0,
                            "p_left_odom": est_pip.left_sole_pos_odom if est_pip is not None else None,
                            "p_right_odom": est_pip.right_sole_pos_odom if est_pip is not None else None,
                            "planned_steps_odom": steps_pip,
                        }
                        studio_session.step_and_write(writer, frame_pkt)
                    else:
                        d_vis.qpos[:] = rob.d.qpos
                        if m.nmocap > 0:
                            d_vis.mocap_pos[:] = rob.d.mocap_pos
                            d_vis.mocap_quat[:] = rob.d.mocap_quat
                        d_vis.time = rob.d.time
                        mujoco.mj_kinematics(m, d_vis)
                        mujoco.mj_camlight(m, d_vis)
                        target = np.array([float(rob.d.qpos[rob.fq]), float(rob.d.qpos[rob.fq + 1]), 0.72], dtype=np.float64)
                        look = target if look is None else 0.78 * look + 0.22 * target
                        cam.lookat[:] = look
                        renderer.update_scene(d_vis, camera=cam, scene_option=opt)
                        scn = renderer.scene
                        if se2_path is not None:
                            _fs_mj_add_path_polyline(scn, se2_path.xy)
                        elif ego_corridor_xy is not None:
                            _fs_mj_add_path_polyline(scn, ego_corridor_xy, rgba=(0.18, 0.72, 0.85, 0.30), max_segments=12)

                        st_ring_rgba = (
                            (0.18, 0.90, 0.45, 0.50)
                            if cur_tier_vis == "hold_step"
                            else ((0.98, 0.72, 0.18, 0.55) if cur_tier_vis else (0.95, 0.92, 0.35, 0.35))
                        )
                        _fs_mj_add_footprint(scn, np.array([p_st_now[0], p_st_now[1], 0.0]), psi_st_now, st_ring_rgba, z_offset=0.002, with_toe_bar=False)

                        if (kind in ("planner", "terminal_stance", "path") or is_random_forest) and terminal_ref is not None:
                            term_alpha = 0.55 if is_random_forest else 0.32
                            _fs_mj_add_footprint(scn, terminal_ref[0], terminal_ref[1], (0.20, 0.85, 0.35, term_alpha), z_offset=0.0025, with_toe_bar=True)
                            _fs_mj_add_footprint(scn, terminal_ref[2], terminal_ref[3], (0.20, 0.85, 0.35, term_alpha), z_offset=0.0025, with_toe_bar=True)
                            if is_random_forest:
                                _fs_mj_add_segment_bar(
                                    scn,
                                    [float(rf_goal_xy[0]), float(rf_goal_xy[1]), 0.0],
                                    [
                                        float(rf_goal_xy[0]) + 0.55 * math.cos(rf_goal_yaw),
                                        float(rf_goal_xy[1]) + 0.55 * math.sin(rf_goal_yaw),
                                        0.0,
                                    ],
                                    (0.20, 0.95, 0.40, 0.85),
                                    z_offset=0.005,
                                    half_width=0.012,
                                )
                        if obj_marker is not None:
                            _fs_mj_add_cylinder(scn, obj_marker[0], 0.10, 0.85, (0.70, 0.25, 0.90, 0.55))

                        alpha_sched = (0.85, 0.60, 0.45, 0.35, 0.28, 0.22)
                        if exec_mode in (MODE_L_SWING, MODE_R_SWING):
                            assert u2_p is not None and u2_yaw is not None
                            u1_foot = FOOT_LEFT if exec_mode == MODE_L_SWING else FOOT_RIGHT
                            u2_foot = 1 - u1_foot
                            full_chain: list[tuple[int, np.ndarray, float]] = [
                                (u1_foot, np.array([vis_u1_p[0], vis_u1_p[1], 0.0], dtype=np.float64), float(vis_u1_yaw)),
                                (u2_foot, np.array([u2_p[0], u2_p[1], 0.0], dtype=np.float64), float(u2_yaw)),
                            ]
                            full_chain.extend(upcoming_world_vis)
                            prev_link_pt = np.array([p_st_now[0], p_st_now[1], 0.0], dtype=np.float64)
                            for k_vis, (ft_k, pos_k, yaw_k) in enumerate(full_chain):
                                a_k = alpha_sched[min(k_vis, len(alpha_sched) - 1)]
                                rgb_k = (0.15, 0.68, 1.0) if ft_k == FOOT_LEFT else (1.0, 0.48, 0.12)
                                _fs_mj_add_segment_bar(
                                    scn,
                                    prev_link_pt,
                                    pos_k,
                                    (0.75, 0.92, 0.80, max(0.20, 0.60 * a_k)),
                                    z_offset=0.0035,
                                )
                                _fs_mj_add_footprint(
                                    scn,
                                    pos_k,
                                    yaw_k,
                                    (rgb_k[0], rgb_k[1], rgb_k[2], a_k),
                                    z_offset=0.004 - 0.0003 * min(k_vis, 5),
                                    with_toe_bar=True,
                                )
                                prev_link_pt = pos_k
                        else:
                            _fs_mj_add_footprint(scn, np.array([vis_u1_p[0], vis_u1_p[1], 0.0]), float(vis_u1_yaw), (0.20, 0.85, 0.35, 0.65), z_offset=0.004, with_toe_bar=True)

                        if not ego_scene_obs:
                            for ob in obstacles:
                                _fs_mj_add_cylinder(scn, ob.center_at(obs_eval_t), ob.radius, ob.height, (0.95, 0.18, 0.18, 0.55))

                        if vis_raycast and sensor_sim is not None:
                            _fs_mj_add_point_cloud(scn, sensor_sim.last_mid360_hits_w, (0.10, 0.92, 0.78, 0.78), radius=0.016, max_points=110)
                            _fs_mj_add_point_cloud(scn, sensor_sim.last_d435_hits_w, (0.95, 0.22, 0.86, 0.78), radius=0.015, max_points=110)
                            pl_obs = getattr(active_pl_step, "_obstacles", None) or ()
                            for cl_ob in pl_obs[:10]:
                                cl_xy = (
                                    _fs_odom_pose_to_world(cl_ob.pos_xy, 0.0, *odom_to_world_ref)[0][:2]
                                    if odom_to_world_ref is not None
                                    else cl_ob.pos_xy
                                )
                                _fs_mj_add_cylinder(scn, cl_xy, cl_ob.radius, 0.03, (0.95, 0.98, 1.0, 0.28), z_base=0.005)

                        frame_rgb = renderer.render()
                        if grid_builder is not None:
                            p_td_pip = src.estimator.stance_pos_odom
                            psi_td_pip = float(src.estimator.stance_yaw_odom)
                            est_pip = src.last_estimate
                            pl_pip = est_pip.left_sole_pos_odom if est_pip is not None else None
                            pr_pip = est_pip.right_sole_pos_odom if est_pip is not None else None
                            steps_pip = list(step_plan_obj.steps) if (step_plan_obj is not None and step_plan_obj.steps) else []
                            frame_rgb = ss.render_bev_pip_onto_frame(
                                frame_rgb,
                                grid_builder.get_local_grid(),
                                local_tubes=last_local_tubes,
                                p_td_odom=p_td_pip,
                                psi_td_odom=psi_td_pip,
                                p_left_odom=pl_pip,
                                p_right_odom=pr_pip,
                                planned_steps_odom=steps_pip,
                                tier_name=cur_tier_vis,
                                pip_size=160,
                                margin_px=10,
                            )
                        writer.append_data(frame_rgb)
                    video_ms_samples.append((time.perf_counter() - video_start) * 1e3)
                    traj_t.append(round((st + 1) * cfg.control_dt, 4))
                    traj_mode.append(exec_mode)
                    traj_phi.append(round(exec_phi, 4))
                    traj_g_step.append([round(float(x), 4) for x in g_cur])
                    traj_pelvis_z.append(round(pelvis_z, 4))
                    traj_tilt_deg.append(round(tilt_deg, 2))
                    traj_l_sole.append([round(float(p_l_now[0]), 4), round(float(p_l_now[1]), 4), round(float(p_l_now[2]), 4), round(math.degrees(psi_l_now), 2)])
                    traj_r_sole.append([round(float(p_r_now[0]), 4), round(float(p_r_now[1]), 4), round(float(p_r_now[2]), 4), round(math.degrees(psi_r_now), 2)])
                    traj_u1_w.append([round(float(vis_u1_p[0]), 4), round(float(vis_u1_p[1]), 4), round(math.degrees(float(vis_u1_yaw)), 2)])

                if did_fall:
                    fall_step = st
                    break
                if stop_hold_finished:
                    break
            if studio_session is not None and writer is not None:
                studio_session.close(writer=writer)
                studio_session = None

        # Capture planner cumulative diagnostics before deterministic teardown
        if feedback == "oracle":
            if oracle_planner is not None and hasattr(oracle_planner, "get_diagnostics"):
                planner_diag_raw = oracle_planner.get_diagnostics()
        else:
            planner_diag_raw = src.get_planner_diagnostics()
    finally:
        if studio_session is not None:
            studio_session.close(writer=None)
        if renderer is not None:
            renderer.close()
        try:
            core.close()
        finally:
            if oracle_planner is not None and hasattr(oracle_planner, "close"):
                oracle_planner.close()

    # Final terminal dual-foot accuracy
    p_l_end, psi_l_end = _fs_sole_pose_mj(rob.d, l_ankle_id)
    p_r_end, psi_r_end = _fs_sole_pose_mj(rob.d, r_ankle_id)
    term_err_xy = float("nan")
    term_err_yaw_deg = float("nan")
    if terminal_ref is not None:
        tl_p, tl_y, tr_p, tr_y = terminal_ref
        term_err_xy = 0.5 * (
            float(math.hypot(p_l_end[0] - tl_p[0], p_l_end[1] - tl_p[1]))
            + float(math.hypot(p_r_end[0] - tr_p[0], p_r_end[1] - tr_p[1]))
        )
        term_err_yaw_deg = 0.5 * (
            float(math.degrees(abs(wrap_to_pi_np(psi_l_end - tl_y))))
            + float(math.degrees(abs(wrap_to_pi_np(psi_r_end - tr_y))))
        )

    # Path-following terminal & polyline metrics
    path_length_m: float | None = None
    path_progress_frac: float | None = None
    path_completed: bool | None = None
    term_path_pos_err_m: float | None = None
    term_path_yaw_err_deg: float | None = None
    if se2_path is not None:
        mid_end_xy = 0.5 * (p_l_end[:2] + p_r_end[:2])
        mid_end_yaw = math.atan2(math.sin(psi_l_end) + math.sin(psi_r_end), math.cos(psi_l_end) + math.cos(psi_r_end))
        if is_random_forest and se2_path is not None:
            path_length_m = float(se2_path.total_length)
            end_xy = rf_goal_xy
            end_psi = float(rf_goal_yaw)
            path_progress_frac = float(np.clip(ego_actual_s / max(ego_target_s_m, 1e-6), 0.0, 1.0))
        else:
            path_length_m = float(se2_path.total_length)
            end_xy = se2_path.xy[-1]
            end_psi = float(se2_path.psi[-1])
            path_progress_frac = float(np.clip(actual_path_s / max(path_length_m, 1e-6), 0.0, 1.0)) if path_length_m > 1e-6 else 1.0
        term_path_pos_err_m = float(math.hypot(float(mid_end_xy[0] - end_xy[0]), float(mid_end_xy[1] - end_xy[1])))
        term_path_yaw_err_deg = float(math.degrees(abs(wrap_to_pi_np(mid_end_yaw - end_psi))))
        pos_tol = float(prof.get("path_complete_pos_tol_m", 0.25))
        yaw_tol = float(prof.get("path_complete_yaw_tol_deg", 15.0))
        req_ds = bool(prof.get("require_ds_converged", name == "path_terminal_stop"))
        reached_end = ds_converged if req_ds else (ds_converged or path_progress_frac >= 0.95)
        path_completed = bool(
            (fall_step < 0)
            and (len(aborts) == 0)
            and reached_end
            and (term_path_pos_err_m <= pos_tol)
            and (term_path_yaw_err_deg <= yaw_tol)
        )

    n_run = st + 1
    crossover_count = int(sum(1 for y in anti_cross_vals if y < G1_MIN_ANTI_CROSSOVER_Y))
    tilt_gt_20_steps = int(sum(1 for t in tilt_deg_vals if t > 20.0))
    tilt_gt_20_rate = float(tilt_gt_20_steps / max(1, len(tilt_deg_vals)))
    tilt_p95_deg = float(np.percentile(tilt_deg_vals, 95)) if tilt_deg_vals else max_tilt_deg
    has_any_obs = bool(obstacles or ego_scene_obs)
    obs_collision_step_rate = float(obs_collision_steps / max(1, n_run)) if has_any_obs else 0.0

    # Ego-suite physical collision & process efficiency metrics (§4.3.1 & §4.3.3)
    phys_col_dict = contact_tracker.to_dict() if contact_tracker is not None else {
        "physical_contact_steps_1khz": 0,
        "physical_collision_events": 0,
        "physical_collision": False,
        "peak_normal_force_n": 0.0,
        "peak_normal_impulse_ns": 0.0,
        "total_normal_impulse_ns": 0.0,
    }
    ego_completed: bool | None = None
    ego_progress_frac: float | None = None
    contacts_per_m: float | None = None
    collision_events_per_10m: float | None = None
    forward_efficiency: float | None = None
    hesitation_time_frac: float | None = None
    final_dist_to_goal_m: float | None = None
    final_goal_yaw_err_deg: float | None = None
    if kind == "ego":
        n_col_ev = int(phys_col_dict["physical_collision_events"])
        n_col_1k = int(phys_col_dict["physical_contact_steps_1khz"])
        t_active_ego_s = max(cfg.control_dt, float(ego_active_cruise_steps) * cfg.control_dt)
        hesitation_time_frac = float(ego_hesitation_steps / max(1, ego_active_cruise_steps))
        ego_progress_frac = float(np.clip(ego_actual_s / max(ego_target_s_m, 1e-6), 0.0, 1.0))
        contacts_per_m = float(n_col_ev / max(ego_actual_s, 0.10))
        collision_events_per_10m = float(10.0 * contacts_per_m)
        forward_efficiency = float((ego_actual_s / t_active_ego_s) / max(ego_v_des_mps, 1e-3))

        if is_random_forest:
            mid_end_xy_rf = 0.5 * (p_l_end[:2] + p_r_end[:2])
            mid_end_yaw_rf = math.atan2(
                math.sin(psi_l_end) + math.sin(psi_r_end),
                math.cos(psi_l_end) + math.cos(psi_r_end),
            )
            final_dist_to_goal_m = float(
                math.hypot(float(mid_end_xy_rf[0] - rf_goal_xy[0]), float(mid_end_xy_rf[1] - rf_goal_xy[1]))
            )
            final_goal_yaw_err_deg = float(math.degrees(abs(wrap_to_pi_np(mid_end_yaw_rf - rf_goal_yaw))))
            ego_min_goal_dist_m = min(ego_min_goal_dist_m, final_dist_to_goal_m)
            ego_completed = bool(
                (fall_step < 0)
                and (len(aborts) == 0)
                and (crossover_count == 0)
                and (final_dist_to_goal_m <= rf_goal_tol_m)
                and (final_goal_yaw_err_deg <= rf_goal_yaw_tol_deg)
                and (not ego_escaped_arena)
                and (n_col_ev == 0)
                and (n_col_1k == 0)
            )
        else:
            ego_completed = bool(
                (fall_step < 0)
                and (len(aborts) == 0)
                and (crossover_count == 0)
                and (ego_actual_s >= ego_target_s_m)
                and (ego_max_corridor_lat_m <= ego_corridor_half_w_m)
                and (n_col_ev == 0)
                and (n_col_1k == 0)
            )

    # Normalize hybrid/path planner diagnostics
    tier_counts: dict[str, int] | None = None
    tier_rates: dict[str, float] | None = None
    mode_counts: dict[str, int] | None = None
    mode_distribution: dict[str, float] | None = None
    mean_p_feasible: float | None = None
    p_feasible_count: int = 0
    if isinstance(planner_diag_raw, dict):
        tc_in = planner_diag_raw.get("tier_counts") or {}
        tier_counts = {t: int(tc_in.get(t, 0)) for t in FOOTSTEP_PLANNER_TIERS}
        for k_extra, v_extra in tc_in.items():
            if k_extra not in tier_counts:
                tier_counts[str(k_extra)] = int(v_extra)
        tot_tiers = sum(tier_counts.values())
        tier_rates = {k: float(v / tot_tiers) if tot_tiers > 0 else 0.0 for k, v in tier_counts.items()}
        mc_in = planner_diag_raw.get("mode_counts") or {}
        if isinstance(mc_in, dict):
            mode_counts = {str(k): int(v) for k, v in mc_in.items()}
        elif isinstance(mc_in, (list, tuple)):
            mode_counts = {str(i): int(v) for i, v in enumerate(mc_in)}
        else:
            mode_counts = {}
        tot_modes = sum(mode_counts.values())
        mode_distribution = {k: float(v / tot_modes) if tot_modes > 0 else 0.0 for k, v in mode_counts.items()}
        mpf = planner_diag_raw.get("mean_p_feasible")
        if mpf is not None and math.isfinite(float(mpf)):
            mean_p_feasible = float(mpf)
            p_feasible_count = int(planner_diag_raw.get("sampler_calls", 0) or planner_diag_raw.get("replan_calls", 0) or 1)

    ego_goal_pose_error = None
    if ego_goal_world is not None:
        final_position = 0.5 * (p_l_end[:2] + p_r_end[:2])
        final_heading = math.atan2(
            math.sin(psi_l_end) + math.sin(psi_r_end), math.cos(psi_l_end) + math.cos(psi_r_end)
        )
        position_error = float(np.linalg.norm(final_position - ego_goal_world[:2]))
        heading_error = abs(float(wrap_to_pi_np(final_heading - ego_goal_world[2])))
        hold_start = ego_transitions[-1]["time_s"] if ego_transitions and src.active_mode == MODE_DS_STOP else None
        held_s = 0.0 if hold_start is None else float(rob.d.time - hold_start)
        ego_goal_pose_error = {
            "position_m": position_error, "heading_rad": heading_error,
            "ds_stop": bool(src.active_mode == MODE_DS_STOP), "ds_stop_hold_s": held_s,
        }
        safe_stop = bool(held_s >= 0.50 and int(n_col_ev) == 0 and crossover_count == 0 and fall_step < 0)
        if prof["stop_phase"] is None:
            ego_goal_acceptance = bool(
                safe_stop and position_error <= trial_planner.cfg.pos_stop_tol
                and heading_error <= trial_planner.cfg.yaw_stop_tol
            )
        elif ego_stop_injection is not None and trial_planner is not None and teacher_npz is not None:
            same_step = [decision for decision in trial_planner.teacher_trace
                         if decision["step_id"] == ego_stop_injection["step_id"]]
            before = next((d for d in reversed(same_step) if d["phi"] < ego_stop_injection["phi"] - 1e-6), None)
            after = next((d for d in same_step if d["phi"] >= ego_stop_injection["phi"] - 1e-6), None)
            if before is not None and after is not None:
                old, new = before["committed"][0], after["committed"][0]
                drift = float(np.linalg.norm(np.asarray(new["position"]) - old["position"]))
                yaw_drift = abs(float(wrap_to_pi_np(new["yaw"] - old["yaw"])))
                late = ego_stop_injection["phi"] > 0.65
                exact = bool(drift < 1e-6 and yaw_drift < 1e-6 and old["duration"] == new["duration"]
                             and old["stop"] == new["stop"])
                ego_stop_injection.update(
                    u1_position_change_m=drift, u1_yaw_change_rad=yaw_drift, u1_exact_lock=exact,
                    committed_stop_steps=[i+1 for i, target in enumerate(after["committed"]) if target["stop"]],
                )
                ego_goal_acceptance = bool(safe_stop and (exact if late else drift > 1e-6))
        ego_completed = ego_goal_acceptance

    planner_timing_ms = {
        "ego_raycast_ms": _timing_stats_ms(ego_raycast_ms_samples),
        "ego_cluster_ms": _timing_stats_ms(ego_cluster_ms_samples),
        "video_ms": _timing_stats_ms(video_ms_samples),
        "planner_step_ms": _timing_stats_ms(planner_step_ms_samples),
        "main_plan_ms": _timing_stats_ms(main_plan_ms_samples),
        "hold_step_ms": _timing_stats_ms(hold_step_ms_samples),
        "sampler_ms": _timing_stats_ms(sampler_ms_samples),
        "landability_ms": _timing_stats_ms(landability_ms_samples),
        "qp_ms": _timing_stats_ms(qp_ms_samples),
        "astar_ms": _timing_stats_ms(astar_ms_samples),
        "ego_grid_ms": _timing_stats_ms(ego_grid_ms_samples),
    }

    path_lat_mean = float(np.mean(path_lat_errs)) if path_lat_errs else float("nan")
    path_lat_p95 = float(np.percentile(path_lat_errs, 95)) if path_lat_errs else float("nan")
    path_lat_max = float(np.max(path_lat_errs)) if path_lat_errs else float("nan")
    path_yaw_rad_mean = float(np.mean(path_yaw_errs_rad)) if path_yaw_errs_rad else float("nan")
    path_yaw_rad_p95 = float(np.percentile(path_yaw_errs_rad, 95)) if path_yaw_errs_rad else float("nan")
    path_yaw_rad_max = float(np.max(path_yaw_errs_rad)) if path_yaw_errs_rad else float("nan")
    path_yaw_deg_mean = math.degrees(path_yaw_rad_mean) if math.isfinite(path_yaw_rad_mean) else float("nan")
    path_yaw_deg_p95 = math.degrees(path_yaw_rad_p95) if math.isfinite(path_yaw_rad_p95) else float("nan")
    path_yaw_deg_max = math.degrees(path_yaw_rad_max) if math.isfinite(path_yaw_rad_max) else float("nan")

    dr_summary = {
        "nominal": bool(dr["nominal"]),
        "trial_seed": int(dr["trial_seed"]),
        "latency_ms": int(dr["latency_ms"]),
        "kp_scale": round(float(dr["kp_scale"]), 6),
        "extra_mass": round(float(dr["extra_mass"]), 6),
        "friction": round(float(dr["friction"]), 6) if dr["friction"] is not None else None,
        "init_yaw_rad": round(float(dr["init_yaw_rad"]), 6),
        "init_roll_rad": round(float(dr["init_roll_rad"]), 6),
        "init_pitch_rad": round(float(dr["init_pitch_rad"]), 6),
        "cmd_scale": round(float(cmd_scale), 6),
        "roughness_seed": int(dr["roughness_seed"]),
    }

    row: dict = {
        "profile": name,
        "kind": kind,
        "planner": planner_mode,
        "ego_planner": ego_planner,
        "trial": trial,
        "feedback": feedback,
        "dorsal_imu": dorsal_imu,
        "duration_s": duration_s,
        "dr": dr_summary,
        "steps": n_run,
        "fall": fall_step >= 0,
        "fell": fall_step >= 0,
        "fall_step": fall_step,
        "n_aborts": len(aborts),
        "first_abort": list(aborts[0]) if aborts else None,
        "steps_commanded": len(scripted_targets) if scripted_targets else None,
        "steps_completed": len(td_records),
        "ds_converged": bool(ds_converged) if kind != "standby" else (fall_step < 0),
        "ds_converge_time_s": ds_converge_time_s,
        "path_length_m": path_length_m,
        "path_progress_frac": path_progress_frac,
        "path_completed": path_completed,
        "ego_sensor": ego_sensor if kind == "ego" else None,
        "sensor_dr": sensor_dr,
        "roughness": roughness,
        "friction_patches": friction_patches,
        "waist_coupling": None if (wc_disabled or wc_override is None) else list(wc_override),
        "n_static_obstacles": n_static_obstacles if kind == "ego" else 0,
        "n_dynamic_obstacles": n_dynamic_obstacles if kind == "ego" else 0,
        "goal_yaw_rad": round(rf_goal_yaw, 6) if is_random_forest else None,
        "goal_yaw_deg": round(math.degrees(rf_goal_yaw), 2) if is_random_forest else None,
        "final_dist_to_goal_m": round(final_dist_to_goal_m, 4) if final_dist_to_goal_m is not None else None,
        "final_goal_yaw_err_deg": round(final_goal_yaw_err_deg, 2) if final_goal_yaw_err_deg is not None else None,
        "min_dist_to_goal_m": round(ego_min_goal_dist_m, 4) if math.isfinite(ego_min_goal_dist_m) else None,
        "time_to_goal_pos_s": ego_time_to_goal_pos_s,
        "time_to_goal_s": ego_time_to_goal_s,
        "escaped_arena": bool(ego_escaped_arena) if is_random_forest else False,
        "teacher_npz": teacher_npz,
        "teacher_trace": [] if teacher_npz is None or trial_planner is None else trial_planner.teacher_trace,
        "executed_touchdowns": executed_touchdowns,
        "ego_mode_transitions": ego_transitions,
        "ego_stop_injection": ego_stop_injection,
        "ego_goal_pose_error": ego_goal_pose_error,
        "ego_goal_acceptance": ego_goal_acceptance,
        "ego_target_s_m": ego_target_s_m if kind == "ego" else None,
        "ego_actual_s_m": round(float(ego_actual_s), 4) if kind == "ego" else None,
        "ego_progress_frac": ego_progress_frac,
        "ego_max_corridor_lat_m": round(float(ego_max_corridor_lat_m), 4) if kind == "ego" else None,
        "ego_completed": ego_completed,
        "contacts_per_m": contacts_per_m,
        "collision_events_per_10m": collision_events_per_10m,
        "forward_efficiency": forward_efficiency,
        "hesitation_time_frac": hesitation_time_frac,
        **phys_col_dict,
        "terminal_path_pos_err_m": term_path_pos_err_m,
        "terminal_path_yaw_err_deg": term_path_yaw_err_deg,
        "path_lat_err_mean_m": path_lat_mean,
        "path_lat_err_p95_m": path_lat_p95,
        "path_lat_err_max_m": path_lat_max,
        "path_yaw_err_mean_rad": path_yaw_rad_mean,
        "path_yaw_err_p95_rad": path_yaw_rad_p95,
        "path_yaw_err_max_rad": path_yaw_rad_max,
        "path_yaw_err_mean_deg": path_yaw_deg_mean,
        "path_yaw_err_p95_deg": path_yaw_deg_p95,
        "path_yaw_err_max_deg": path_yaw_deg_max,
        "td_xy_err_mean_m": float(np.mean(td_local_xy_errs)) if td_local_xy_errs else float("nan"),
        "td_xy_err_p95_m": float(np.percentile(td_local_xy_errs, 95)) if td_local_xy_errs else float("nan"),
        "td_xy_err_max_m": float(np.max(td_local_xy_errs)) if td_local_xy_errs else float("nan"),
        "td_yaw_err_mean_deg": float(np.mean(td_local_yaw_errs_deg)) if td_local_yaw_errs_deg else float("nan"),
        "td_yaw_err_p95_deg": float(np.percentile(td_local_yaw_errs_deg, 95)) if td_local_yaw_errs_deg else float("nan"),
        "td_yaw_err_max_deg": float(np.max(td_local_yaw_errs_deg)) if td_local_yaw_errs_deg else float("nan"),
        "world_td_xy_err_mean_m": float(np.mean(td_world_xy_errs)) if td_world_xy_errs else float("nan"),
        "world_td_xy_err_max_m": float(np.max(td_world_xy_errs)) if td_world_xy_errs else float("nan"),
        "world_td_yaw_err_mean_deg": float(np.mean(td_world_yaw_errs_deg)) if td_world_yaw_errs_deg else float("nan"),
        "td_z_err_mean_m": float(np.mean(td_z_errs)) if td_z_errs else float("nan"),
        "stance_slip_xy_rms_m": float(np.sqrt(np.mean(np.square(slip_xy_vals)))) if slip_xy_vals else float("nan"),
        "stance_slip_xy_max_m": float(np.max(slip_xy_vals)) if slip_xy_vals else float("nan"),
        "stance_slip_yaw_max_deg": float(np.max(slip_yaw_deg_vals)) if slip_yaw_deg_vals else float("nan"),
        "swing_clearance_peak_mean_m": float(np.mean(peak_clear_vals)) if peak_clear_vals else float("nan"),
        "anti_crossover_min_y_m": float(np.min(anti_cross_vals)) if anti_cross_vals else float("nan"),
        "crossover_count": crossover_count,
        "crossover_violation": bool(crossover_count > 0),
        "terminal_err_xy_m": term_err_xy,
        "terminal_err_yaw_deg": term_err_yaw_deg,
        "min_obs_foot_clearance_m": min_obs_foot_clr if math.isfinite(min_obs_foot_clr) else None,
        "min_obs_body_clearance_m": min_obs_body_clr if math.isfinite(min_obs_body_clr) else None,
        "min_obs_clearance_m": min_obs_env_clr if math.isfinite(min_obs_env_clr) else None,
        "obs_collision_steps": int(obs_collision_steps) if has_any_obs else 0,
        "obs_collision_step_rate": obs_collision_step_rate,
        "obs_collision": bool(obs_collision_steps > 0),
        "dorsal_imu_active_frac": float(dorsal_active_ticks / max(1, n_run)),
        "tilt_p95_deg": tilt_p95_deg,
        "tilt_max_deg": max_tilt_deg,
        "max_tilt_deg": max_tilt_deg,
        "tilt_gt_20_steps": tilt_gt_20_steps,
        "tilt_gt_20_rate": tilt_gt_20_rate,
        "tilt_gt_20_trial": bool(max_tilt_deg > 20.0),
        "min_pelvis_z": min_pelvis_z,
        "max_elbow_rad": max_elbow_rad if math.isfinite(max_elbow_rad) else float("nan"),
        "elbow_hyperext": bool(math.isfinite(max_elbow_rad) and max_elbow_rad > 1.57),
        "torso_ang_vel_xy_rms": float(np.sqrt(np.mean(torso_wxy_sqs))) if torso_wxy_sqs else float("nan"),
        "max_vfrac": float(sim.vmax),
        "final_xy": [float(rob.d.qpos[rob.fq]), float(rob.d.qpos[rob.fq + 1])],
        "push": push_spec,
        "tier_counts": tier_counts,
        "tier_rates": tier_rates,
        "mode_counts": mode_counts,
        "mode_distribution": mode_distribution,
        "mean_p_feasible": mean_p_feasible,
        "planner_timing_ms": planner_timing_ms,
        "planner_diagnostics": planner_diag_raw,
        # Private pooled buffers (stripped automatically by strip() before JSON serialization)
        "_p_feasible_weight": p_feasible_count,
        "_tilt_deg_samples": tilt_deg_vals,
        "_path_lat_samples": path_lat_errs,
        "_path_yaw_rad_samples": path_yaw_errs_rad,
        "_td_xy_samples": td_local_xy_errs,
        "_td_yaw_deg_samples": td_local_yaw_errs_deg,
        "_timing_samples": {
            "planner_step_ms": planner_step_ms_samples,
            "main_plan_ms": main_plan_ms_samples,
            "hold_step_ms": hold_step_ms_samples,
            "sampler_ms": sampler_ms_samples,
            "landability_ms": landability_ms_samples,
            "qp_ms": qp_ms_samples,
            "astar_ms": astar_ms_samples,
            "ego_grid_ms": ego_grid_ms_samples,
            "ego_raycast_ms": ego_raycast_ms_samples,
            "ego_cluster_ms": ego_cluster_ms_samples,
            "video_ms": video_ms_samples,
        },
    }

    if mp4_path is not None and json_path is not None:
        row["video"] = str(mp4_path)
        row["sidecar"] = str(json_path)
        if vis_npz_path is not None and vis_npz_path.exists():
            row["vis_traj"] = str(vis_npz_path)
        row["video_frames"] = len(traj_t)
        row["video_fps"] = actual_fps
        sidecar = {
            "tag": str(rec_cfg["tag"]),
            "ckpt": ckpt,
            "footstep_walk": True,
            "planner": planner_mode,
            "roughness": roughness,
            "friction_patches": friction_patches,
            "fps": actual_fps,
            "width": int(rec_cfg["width"]),
            "height": int(rec_cfg["height"]),
            "num_frames": len(traj_t),
            "legend": {
                "cyan_box": "left_foot_target_u1 (faint=u2/trail)",
                "orange_box": "right_foot_target_u1 (faint=u2/trail)",
                "green_box": "ds_stop_or_terminal_stance",
                "yellow_box": "live_stance_sole",
                **({"teal_line": "se2_reference_path"} if se2_path is not None else {}),
                **({"red_cylinder": "dynamic_obstacle"} if obstacles else {}),
                **({"purple_cylinder": "manipulation_object"} if obj_marker is not None else {}),
            },
            **row,
            "touchdowns": td_records,
            "t": traj_t,
            "mode": traj_mode,
            "phi": traj_phi,
            "pelvis_z": traj_pelvis_z,
            "tilt_deg": traj_tilt_deg,
            "left_sole_w": traj_l_sole,
            "right_sole_w": traj_r_sole,
            "target_u1_w": traj_u1_w,
            "g_step": traj_g_step,
        }
        json_path.write_text(json.dumps(strip(sidecar), indent=1))

    return row


def _aggregate_planner_diagnostics(trs: list[dict]) -> dict:
    """Aggregate hybrid/path planner fallback tiers, mode distribution, ``P(feasible)``, and latency across trials."""
    tier_counts: dict[str, int] = {t: 0 for t in FOOTSTEP_PLANNER_TIERS}
    has_tiers = False
    mode_counts: dict[str, int] = {"0": 0, "1": 0, "2": 0}
    has_modes = False
    pf_num = 0.0
    pf_den = 0.0
    pooled_timing: dict[str, list[float]] = {
        "planner_step_ms": [],
        "main_plan_ms": [],
        "hold_step_ms": [],
        "sampler_ms": [],
        "landability_ms": [],
        "qp_ms": [],
        "astar_ms": [],
        "ego_grid_ms": [],
        "ego_raycast_ms": [],
        "ego_cluster_ms": [],
        "video_ms": [],
    }
    for r in trs:
        tc = r.get("tier_counts")
        if isinstance(tc, dict):
            has_tiers = True
            for k, v in tc.items():
                tier_counts[str(k)] = tier_counts.get(str(k), 0) + int(v)
        mc = r.get("mode_counts")
        if isinstance(mc, dict):
            has_modes = True
            for k, v in mc.items():
                mode_counts[str(k)] = mode_counts.get(str(k), 0) + int(v)
        mpf = r.get("mean_p_feasible")
        if mpf is not None and math.isfinite(float(mpf)):
            w = float(max(1, int(r.get("_p_feasible_weight", 1))))
            pf_num += float(mpf) * w
            pf_den += w
        ts = r.get("_timing_samples")
        if isinstance(ts, dict):
            for k_t, bucket in pooled_timing.items():
                vals = ts.get(k_t)
                if vals:
                    bucket.extend(vals)
    tot_t = sum(tier_counts.values())
    tier_rates = {k: (float(v / tot_t) if tot_t > 0 else 0.0) for k, v in tier_counts.items()} if has_tiers else None
    tot_m = sum(mode_counts.values())
    mode_dist = {k: (float(v / tot_m) if tot_m > 0 else 0.0) for k, v in mode_counts.items()} if has_modes else None
    return {
        "tier_counts": tier_counts if has_tiers else None,
        "tier_rates": tier_rates,
        "mode_counts": mode_counts if has_modes else None,
        "mode_distribution": mode_dist,
        "mean_p_feasible": float(pf_num / pf_den) if pf_den > 0.0 else None,
        "planner_timing_ms": {k: _timing_stats_ms(v) for k, v in pooled_timing.items()},
    }


def _aggregate_footstep_profile(name: str, prof: dict, trs: list[dict]) -> dict:
    n = len(trs)
    n_surv = sum(1 for r in trs if not r["fall"])
    n_ab_free = sum(1 for r in trs if r["n_aborts"] == 0)
    n_conv = sum(1 for r in trs if r["ds_converged"] and not r["fall"])
    nom = next((r for r in trs if r["trial"] == 0), trs[0])

    td_xy = _stat_dist([r["td_xy_err_mean_m"] for r in trs])
    td_yaw = _stat_dist([r["td_yaw_err_mean_deg"] for r in trs])
    pooled_td_xy = [v for r in trs for v in (r.get("_td_xy_samples") or ())]
    pooled_td_yaw = [v for r in trs for v in (r.get("_td_yaw_deg_samples") or ())]
    w_xy = _stat_dist([r["world_td_xy_err_mean_m"] for r in trs])
    slip = _stat_dist([r["stance_slip_xy_rms_m"] for r in trs])
    clr = _stat_dist([r["swing_clearance_peak_mean_m"] for r in trs])
    term_xy = _stat_dist([r["terminal_err_xy_m"] for r in trs])
    term_yaw = _stat_dist([r["terminal_err_yaw_deg"] for r in trs])
    tilt = _stat_dist([r["max_tilt_deg"] for r in trs])
    pooled_tilt = [v for r in trs for v in (r.get("_tilt_deg_samples") or ())]
    tilt_step_p95 = float(np.percentile(pooled_tilt, 95)) if pooled_tilt else tilt["p95"]
    tilt_gt_20_steps_tot = sum(int(r.get("tilt_gt_20_steps", 0)) for r in trs)
    tilt_steps_tot = sum(len(r.get("_tilt_deg_samples") or ()) for r in trs)
    tilt_gt_20_step_rate = float(tilt_gt_20_steps_tot / max(1, tilt_steps_tot)) if tilt_steps_tot > 0 else 0.0
    tilt_gt_20_trial_rate = float(sum(1 for r in trs if r.get("tilt_gt_20_trial")) / max(1, n))

    minz = _stat_dist([r["min_pelvis_z"] for r in trs], include_min=True, include_p05=True)
    elbow = _stat_dist([r["max_elbow_rad"] for r in trs])
    wxy = _stat_dist([r["torso_ang_vel_xy_rms"] for r in trs])
    vfrac = _stat_dist([r["max_vfrac"] for r in trs])
    anti_min = _stat_dist([r["anti_crossover_min_y_m"] for r in trs], include_min=True)
    obs_f = _stat_dist([r["min_obs_foot_clearance_m"] for r in trs], include_min=True)
    obs_b = _stat_dist([r["min_obs_body_clearance_m"] for r in trs], include_min=True)
    obs_env = _stat_dist([r.get("min_obs_clearance_m") for r in trs], include_min=True)
    has_obs = any(r.get("min_obs_clearance_m") is not None for r in trs)
    obs_col_trials = sum(1 for r in trs if r.get("obs_collision"))
    obs_col_steps_tot = sum(int(r.get("obs_collision_steps", 0)) for r in trs)
    total_run_steps = sum(int(r.get("steps", 0)) for r in trs)

    # Path-following & Ego-suite metrics
    is_path = str(prof["kind"]) == "path"
    is_ego = str(prof["kind"]) == "ego"
    path_comp_list = [r["path_completed"] for r in trs if r.get("path_completed") is not None]
    n_path_comp = sum(1 for x in path_comp_list if x)
    ego_comp_list = [r["ego_completed"] for r in trs if r.get("ego_completed") is not None]
    n_ego_comp = sum(1 for x in ego_comp_list if x)
    pooled_lat = [v for r in trs for v in (r.get("_path_lat_samples") or ())]
    pooled_yaw_rad = [v for r in trs for v in (r.get("_path_yaw_rad_samples") or ())]
    path_lat_stats = _stat_dist(pooled_lat) if pooled_lat else _stat_dist([r.get("path_lat_err_mean_m") for r in trs])
    path_yaw_rad_stats = _stat_dist(pooled_yaw_rad) if pooled_yaw_rad else _stat_dist([r.get("path_yaw_err_mean_rad") for r in trs])
    term_path_pos = _stat_dist([r.get("terminal_path_pos_err_m") for r in trs])
    term_path_yaw = _stat_dist([r.get("terminal_path_yaw_err_deg") for r in trs])

    pdiag = _aggregate_planner_diagnostics(trs)
    crossover_count_tot = int(sum(int(r.get("crossover_count", 0)) for r in trs))

    out = {
        "profile": name,
        "kind": str(prof["kind"]),
        "planner": str(nom.get("planner", "astar")),
        "ego_planner": str(nom.get("ego_planner", "thin")),
        "duration_s": float(prof["duration_s"]),
        "n_trials": n,
        "n_survived": n_surv,
        "survival_rate": float(n_surv / max(1, n)),
        "n_abort_free": n_ab_free,
        "abort_free_rate": float(n_ab_free / max(1, n)),
        "n_converged": n_conv,
        "converge_rate": float(n_conv / max(1, n)),
        "n_path_completed": int(n_path_comp) if is_path else None,
        "path_completion_rate": float(n_path_comp / max(1, len(path_comp_list))) if path_comp_list else None,
        "path_progress_frac_mean": _finite_mean([r.get("path_progress_frac") for r in trs]),
        "n_ego_completed": int(n_ego_comp) if is_ego else None,
        "ego_completion_rate": float(n_ego_comp / max(1, len(ego_comp_list))) if ego_comp_list else None,
        "ego_actual_s_mean_m": _finite_mean([r.get("ego_actual_s_m") for r in trs]) if is_ego else None,
        "ego_progress_frac_mean": _finite_mean([r.get("ego_progress_frac") for r in trs]) if is_ego else None,
        "physical_collision_trials": int(sum(1 for r in trs if r.get("physical_collision"))) if is_ego else 0,
        "physical_collision_events_total": int(sum(int(r.get("physical_collision_events", 0)) for r in trs)) if is_ego else 0,
        "physical_contact_steps_1khz_total": int(sum(int(r.get("physical_contact_steps_1khz", 0)) for r in trs)) if is_ego else 0,
        "peak_normal_impulse_max_ns": max((float(r.get("peak_normal_impulse_ns", 0.0)) for r in trs), default=0.0) if is_ego else 0.0,
        "contacts_per_m_mean": _finite_mean([r.get("contacts_per_m") for r in trs]) if is_ego else None,
        "collision_events_per_10m_mean": _finite_mean([r.get("collision_events_per_10m") for r in trs]) if is_ego else None,
        "forward_efficiency_mean": _finite_mean([r.get("forward_efficiency") for r in trs]) if is_ego else None,
        "hesitation_time_frac_mean": _finite_mean([r.get("hesitation_time_frac") for r in trs]) if is_ego else None,
        "final_dist_to_goal_mean_m": _finite_mean([r.get("final_dist_to_goal_m") for r in trs]) if is_ego else None,
        "final_goal_yaw_err_mean_deg": _finite_mean([r.get("final_goal_yaw_err_deg") for r in trs]) if is_ego else None,
        "final_goal_yaw_err_max_deg": (
            max(
                (
                    float(r["final_goal_yaw_err_deg"])
                    for r in trs
                    if r.get("final_goal_yaw_err_deg") is not None and math.isfinite(float(r["final_goal_yaw_err_deg"]))
                ),
                default=None,
            )
            if is_ego
            else None
        ),
        "min_dist_to_goal_mean_m": _finite_mean([r.get("min_dist_to_goal_m") for r in trs]) if is_ego else None,
        "time_to_goal_mean_s": _finite_mean([r.get("time_to_goal_s") for r in trs]) if is_ego else None,
        "escaped_arena_trials": int(sum(1 for r in trs if r.get("escaped_arena"))) if is_ego else 0,
        "terminal_path_pos_err_mean_m": term_path_pos["mean"],
        "terminal_path_yaw_err_mean_deg": term_path_yaw["mean"],
        "path_lat_err_mean_m": path_lat_stats["mean"],
        "path_lat_err_p95_m": path_lat_stats["p95"],
        "path_lat_err_max_m": path_lat_stats["max"],
        "path_yaw_err_mean_rad": path_yaw_rad_stats["mean"],
        "path_yaw_err_p95_rad": path_yaw_rad_stats["p95"],
        "path_yaw_err_max_rad": path_yaw_rad_stats["max"],
        "path_yaw_err_mean_deg": None if path_yaw_rad_stats["mean"] is None else math.degrees(path_yaw_rad_stats["mean"]),
        "path_yaw_err_p95_deg": None if path_yaw_rad_stats["p95"] is None else math.degrees(path_yaw_rad_stats["p95"]),
        "path_yaw_err_max_deg": None if path_yaw_rad_stats["max"] is None else math.degrees(path_yaw_rad_stats["max"]),
        "steps_completed_mean": _finite_mean([r["steps_completed"] for r in trs]),
        "steps_commanded": nom.get("steps_commanded"),
        "td_xy_err_mean_m": td_xy["mean"],
        "td_xy_err_std_m": td_xy["std"],
        "td_xy_err_p95_m": float(np.percentile(pooled_td_xy, 95)) if pooled_td_xy else td_xy["p95"],
        "td_yaw_err_mean_deg": td_yaw["mean"],
        "td_yaw_err_p95_deg": float(np.percentile(pooled_td_yaw, 95)) if pooled_td_yaw else td_yaw["p95"],
        "world_td_xy_err_mean_m": w_xy["mean"],
        "stance_slip_xy_rms_mean_m": slip["mean"],
        "swing_clearance_peak_mean_m": clr["mean"],
        "anti_crossover_min_y_m": anti_min["min"],
        "crossover_count": crossover_count_tot,
        "crossover_violations": sum(1 for r in trs if r.get("crossover_violation")),
        "terminal_err_xy_mean_m": term_xy["mean"],
        "terminal_err_yaw_mean_deg": term_yaw["mean"],
        "min_obs_foot_clearance_m": obs_f["min"],
        "min_obs_body_clearance_m": obs_b["min"],
        "min_obs_clearance_m": obs_env["min"],
        "obs_collision_trials": int(obs_col_trials) if has_obs else 0,
        "obs_collision_rate": float(obs_col_trials / max(1, n)) if has_obs else None,
        "obs_collision_step_rate": float(obs_col_steps_tot / max(1, total_run_steps)) if has_obs else None,
        "tilt_p95_deg": tilt_step_p95,
        "tilt_max_deg": tilt["max"],
        "tilt_gt_20_rate": tilt_gt_20_step_rate,
        "tilt_gt_20_step_rate": tilt_gt_20_step_rate,
        "tilt_gt_20_trial_rate": tilt_gt_20_trial_rate,
        "max_tilt_deg_mean": tilt["mean"],
        "max_tilt_deg_p95": tilt["p95"],
        "max_tilt_deg_max": tilt["max"],
        "min_pelvis_z_p05": minz["p05"],
        "min_pelvis_z_min": minz["min"],
        "max_elbow_rad_max": elbow["max"],
        "elbow_hyperext_trials": sum(1 for r in trs if r.get("elbow_hyperext")),
        "torso_ang_vel_xy_rms_mean": wxy["mean"],
        "max_vfrac_p95": vfrac["p95"],
        "max_vfrac_max": vfrac["max"],
        "nominal_fall": bool(nom["fall"]),
        "nominal_steps_completed": int(nom["steps_completed"]),
        "tier_counts": pdiag["tier_counts"],
        "tier_rates": pdiag["tier_rates"],
        "mode_counts": pdiag["mode_counts"],
        "mode_distribution": pdiag["mode_distribution"],
        "mean_p_feasible": pdiag["mean_p_feasible"],
        "planner_timing_ms": pdiag["planner_timing_ms"],
    }
    if "video" in nom:
        out["video"] = nom["video"]
        out["sidecar"] = nom["sidecar"]
    return out


def _print_footstep_summary(res: dict, elapsed_s: float) -> None:
    s = res["summary"]
    pl_tag = res.get("planner", "astar")
    ego_pl_tag = (
        f" ego_planner={res['ego_planner']}"
        if (res.get("ego_suite") or res.get("teacher_npz")) and res.get("ego_planner")
        else ""
    )
    print(
        f"\n  FOOTSTEP SUMMARY {res['ckpt']} | planner={pl_tag}{ego_pl_tag} feedback={res['feedback']} dorsal_imu={res['dorsal_imu']} "
        f"| roughness={res['roughness']} friction_patches={res['friction_patches']} "
        f"| trials={res['trials']}/profile ({s['total_trials']} total, seed={res['seed']}) | elapsed={elapsed_s:.1f}s",
        flush=True,
    )
    print(
        f"  {'profile':18s} | {'surv':>14s} | {'conv':>5s} | {'steps':>7s} | {'td_xy [m]':>12s} | "
        f"{'td_yaw[deg]':>11s} | {'w_xy [m]':>8s} | {'slip [m]':>8s} | {'clr [m]':>7s} | "
        f"{'tilt m/max':>10s} | {'min_z':>6s}",
        flush=True,
    )
    print("  " + "-" * 136, flush=True)
    for r in res["rows"]:
        surv_str = f"{r['n_survived']:2d}/{r['n_trials']:<2d} ({100 * r['survival_rate']:5.1f}%)"
        conv_str = f"{100 * r['converge_rate']:4.0f}%"
        sc_m = r["steps_completed_mean"]
        sc_t = r["steps_commanded"]
        step_str = f"{0 if sc_m is None else sc_m:4.1f}/{sc_t:<2d}" if sc_t is not None else f"{0 if sc_m is None else sc_m:7.1f}"
        td_xy_s = f"{fmt(r['td_xy_err_mean_m'], 3)}({fmt(r['td_xy_err_p95_m'], 3)})"
        td_y_s = f"{fmt(r['td_yaw_err_mean_deg'], 1)}({fmt(r['td_yaw_err_p95_deg'], 1)})"
        tilt_s = f"{fmt(r['max_tilt_deg_mean'], 1)}/{fmt(r['max_tilt_deg_max'], 1)}"
        print(
            f"  {r['profile']:18s} | {surv_str:>14s} | {conv_str:>5s} | {step_str:>7s} | {td_xy_s:>12s} | "
            f"{td_y_s:>11s} | {fmt(r['world_td_xy_err_mean_m'], 3):>8s} | {fmt(r['stance_slip_xy_rms_mean_m'], 3):>8s} | "
            f"{fmt(r['swing_clearance_peak_mean_m'], 3):>7s} | {tilt_s:>10s} | {fmt(r['min_pelvis_z_min'], 3):>6s}",
            flush=True,
        )
        if r.get("kind") == "ego":
            ecomp_s = "-" if r.get("ego_completion_rate") is None else f"{100 * r['ego_completion_rate']:.0f}%"
            eprog_s = "-" if r.get("ego_progress_frac_mean") is None else f"{100 * r['ego_progress_frac_mean']:.1f}%"
            pt = (r.get("planner_timing_ms") or {}).get("planner_step_ms") or {}
            mt = (r.get("planner_timing_ms") or {}).get("main_plan_ms") or {}
            ht = (r.get("planner_timing_ms") or {}).get("hold_step_ms") or {}
            gt = (r.get("planner_timing_ms") or {}).get("ego_grid_ms") or {}
            tc = r.get("tier_counts") or {}
            term_extra = ""
            if r.get("terminal_path_pos_err_mean_m") is not None and math.isfinite(float(r["terminal_path_pos_err_mean_m"])):
                term_extra = f" term={fmt(r['terminal_path_pos_err_mean_m'], 3)}m/{fmt(r['terminal_path_yaw_err_mean_deg'], 1)}deg"
            goal_extra = ""
            if r.get("final_dist_to_goal_mean_m") is not None and math.isfinite(float(r["final_dist_to_goal_mean_m"])):
                goal_extra += f" goal_d={fmt(r['final_dist_to_goal_mean_m'], 2)}m"
                if r.get("final_goal_yaw_err_mean_deg") is not None and math.isfinite(float(r["final_goal_yaw_err_mean_deg"])):
                    goal_extra += f"/{fmt(r['final_goal_yaw_err_mean_deg'], 1)}deg"
            if r.get("time_to_goal_mean_s") is not None and math.isfinite(float(r["time_to_goal_mean_s"])):
                goal_extra += f" t_goal={fmt(r['time_to_goal_mean_s'], 1)}s"
            if int(r.get("escaped_arena_trials", 0)) > 0:
                goal_extra += f" escaped={r['escaped_arena_trials']}"
            timing_extra = ""
            if mt.get("med") is not None:
                timing_extra += f" t_main={fmt(mt.get('med'), 2)}ms"
            if ht.get("med") is not None:
                timing_extra += f" t_hold={fmt(ht.get('med'), 3)}ms"
            print(
                f"    -> ego: comp={ecomp_s} s={fmt(r.get('ego_actual_s_mean_m'), 2)}m({eprog_s}) "
                f"phys_ev={r.get('physical_collision_events_total', 0)}({fmt(r.get('contacts_per_m_mean'), 3)}/m) "
                f"imp={fmt(r.get('peak_normal_impulse_max_ns'), 3)}Ns "
                f"eff={fmt(r.get('forward_efficiency_mean'), 3)} hes={100 * (r.get('hesitation_time_frac_mean') or 0.0):.1f}%{term_extra}{goal_extra} "
                f"| tiers(smp/hold/ast/cs)={tc.get('sampler_qp', 0)}/{tc.get('hold_step', 0)}/{tc.get('astar_qp', 0)}/{tc.get('capture_stop', 0)} "
                f"t_plan={fmt(pt.get('med'), 2)}ms t_grid={fmt(gt.get('med'), 2)}ms{timing_extra}",
                flush=True,
            )
        elif r.get("kind") == "path":
            comp_s = "-" if r.get("path_completion_rate") is None else f"{100 * r['path_completion_rate']:.0f}%"
            prog_s = "-" if r.get("path_progress_frac_mean") is None else f"{100 * r['path_progress_frac_mean']:.1f}%"
            pt = (r.get("planner_timing_ms") or {}).get("planner_step_ms") or {}
            tc = r.get("tier_counts") or {}
            obs_extra = ""
            if r.get("min_obs_clearance_m") is not None:
                obs_extra = (
                    f" | obs_col={100 * (r['obs_collision_rate'] or 0.0):.0f}% "
                    f"min_clr={fmt(r['min_obs_clearance_m'], 3)}m"
                )
            print(
                f"    -> path: comp={comp_s} prog={prog_s} lat={fmt(r['path_lat_err_mean_m'], 3)}/{fmt(r['path_lat_err_p95_m'], 3)}m "
                f"yaw={fmt(r['path_yaw_err_mean_deg'], 1)}/{fmt(r['path_yaw_err_p95_deg'], 1)}deg "
                f"term={fmt(r['terminal_path_pos_err_mean_m'], 3)}m/{fmt(r['terminal_path_yaw_err_mean_deg'], 1)}deg"
                f"{obs_extra} | tiers(smp/ast/cs/ds)={tc.get('sampler_qp', 0)}/{tc.get('astar_qp', 0)}/{tc.get('capture_stop', 0)}/{tc.get('ds_stop', 0)} "
                f"t_med={fmt(pt.get('med'), 2)}ms",
                flush=True,
            )
        elif r.get("min_obs_foot_clearance_m") is not None:
            print(
                f"    -> obstacle clearance: foot_min={fmt(r['min_obs_foot_clearance_m'], 3)}m "
                f"body_min={fmt(r['min_obs_body_clearance_m'], 3)}m | "
                f"terminal err: xy={fmt(r['terminal_err_xy_mean_m'], 3)}m yaw={fmt(r['terminal_err_yaw_mean_deg'], 1)}deg",
                flush=True,
            )
    path_extra = ""
    if s.get("overall_path_completion_rate") is not None:
        pt_all = (s.get("planner_timing_ms") or {}).get("planner_step_ms") or {}
        path_extra = (
            f", path_comp={100 * s['overall_path_completion_rate']:.1f}%, "
            f"path_lat={fmt(s['overall_path_lat_err_mean_m'], 3)}m, "
            f"tilt>20={100 * (s['overall_tilt_gt_20_step_rate'] or 0.0):.2f}%, "
            f"plan_med/p99={fmt(pt_all.get('med'), 2)}/{fmt(pt_all.get('p99'), 2)}ms"
        )
    print(
        f"  OVERALL: {s['total_survived']}/{s['total_trials']} survived ({100 * s['overall_survival_rate']:.1f}%), "
        f"converged {s['total_converged']}/{s['total_trials']}, abort-free {100 * s['overall_abort_free_rate']:.1f}%, "
        f"td_xy mean={fmt(s['overall_td_xy_err_mean_m'], 3)}m, td_yaw mean={fmt(s['overall_td_yaw_err_mean_deg'], 1)}deg, "
        f"world_xy mean={fmt(s['overall_world_td_xy_err_mean_m'], 3)}m, slip={fmt(s['overall_stance_slip_xy_rms_mean_m'], 3)}m, "
        f"tilt p95/max={fmt(s['overall_tilt_p95_deg'], 1)}/{fmt(s['overall_max_tilt_deg_max'], 1)}deg, "
        f"crossover={s['crossover_count']}, elbow max={fmt(s['overall_max_elbow_rad_max'], 3)}rad"
        f"{path_extra}, survived_all={s['survived_all']}",
        flush=True,
    )


def footstep_gate(
    ckpt: str,
    *,
    profiles_filter: list[str] | None = None,
    footstep_file: Path | None = None,
    duration_s: float = 8.0,
    seq_duration_s: float | None = None,
    path_suite: bool = False,
    path_duration_s: float | None = None,
    ego_suite: bool = False,
    ego_sensor: str = "both",
    mid360_upright: bool = False,
    event_hold: bool = False,
    vis_raycast: bool | None = None,
    vis_raycast_style: str = "contours",
    planner: str = "astar",
    ego_planner: str = "thin",
    sampler_npz: str | Path | None = None,
    teacher_npz: str | Path | None = None,
    sensor_dr: bool | None = None,
    roughness: str | None = None,
    friction_patches: str | None = None,
    waist_coupling: tuple[float, float] | None = None,
    landability_npz: str | Path | None = None,
    async_astar: bool = False,
    lock: bool = False,
    feedback: str = "estimator",
    dorsal_imu: bool = False,
    record_dir: Path | str | None = None,
    record_tag: str = "footstep",
    record_all: bool = False,
    record_fps: int = 25,
    record_width: int | None = None,
    record_height: int | None = None,
    vis_style: str = "studio",
    vis_ghosts: str = "wm_horizon",
    vis_hud: str = "full",
    vis_camera: str = "follow_3q",
    vis_world_model_npz: Path | str | None = None,
    vis_wm_every: int = 1,
    vis_save_traj: bool = True,
    vis_title: str | None = None,
    trials: int = 4,
    workers: int = 8,
    seed: int = 0,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> dict:
    """Discrete 17-D ``footstep_walk`` 1 kHz torque-PD Unitree G1 Sim2Sim gate & EGL video recorder.

    Runs through ``DeployCore`` + ``FootstepGoalSource`` (+ ``StanceStateEstimator`` and optional 1 kHz dorsal
    foot IMU in ``feedback='estimator'`` mode, or ground-truth MuJoCo sole reprojection in ``feedback='oracle'``).
    Supports both legacy profiles (``FOOTSTEP_DEFAULT_PROFILES``) and M4-A SE(2) path-following profiles
    (``FOOTSTEP_PATH_PROFILES`` / ``path_suite=True``) under ``planner='astar'`` or ``planner='hybrid'``.
    When ``record_dir`` is provided, renders decorative target ``u_1``/``u_2`` sole rectangles, SE(2) reference
    path polyline, upcoming trail, terminal stance, and dynamic obstacle cylinders onto an isolated ``d_vis``
    scene (bit-exact physics).
    """
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    if duration_s <= 0.0:
        raise ValueError(f"duration_s must be positive, got {duration_s}")
    if seq_duration_s is not None and seq_duration_s <= 0.0:
        raise ValueError(f"seq_duration_s must be positive, got {seq_duration_s}")
    if path_duration_s is not None and path_duration_s <= 0.0:
        raise ValueError(f"path_duration_s must be positive, got {path_duration_s}")
    if feedback not in ("estimator", "oracle"):
        raise ValueError(f"feedback must be 'estimator' or 'oracle', got {feedback!r}")
    if planner not in ("astar", "hybrid"):
        raise ValueError(f"planner must be 'astar' or 'hybrid', got {planner!r}")
    if ego_planner not in ("thin", "legacy"):
        raise ValueError(f"ego_planner must be 'thin' or 'legacy', got {ego_planner!r}")

    teacher_path = _resolve_npz_path_arg(teacher_npz)
    if teacher_path is not None and (planner != "hybrid" or feedback != "estimator" or ego_sensor != "both"):
        raise ValueError("Teacher evaluation requires hybrid planning, estimator feedback and both sensors")
    sampler_path = (
        _resolve_npz_path_arg(FOOTSTEP_DEFAULT_SAMPLER_NPZ)
        if (planner == "hybrid" and sampler_npz is None)
        else _resolve_npz_path_arg(sampler_npz)
    )
    landability_path = (
        _resolve_npz_path_arg(FOOTSTEP_DEFAULT_LANDABILITY_NPZ)
        if (planner == "hybrid" and landability_npz is None)
        else _resolve_npz_path_arg(landability_npz)
    )

    cfg = load_cfg(ckpt)
    if not cfg.footstep_walk:
        raise ValueError(
            f"--cmd footstep requires a footstep_walk bundle (ckpt={ckpt!r} has footstep_walk=False, goal_dim={cfg.goal_dim})"
        )

    eff_w = int(record_width) if record_width is not None else (1280 if vis_style == "studio" else 800)
    eff_h = int(record_height) if record_height is not None else (720 if vis_style == "studio" else 450)
    rec_dir = Path(record_dir) if record_dir is not None else None
    if rec_dir is not None:
        if record_fps <= 0 or eff_w <= 0 or eff_h <= 0:
            raise ValueError(f"record_fps/width/height must be positive, got {record_fps}/{eff_w}x{eff_h}")
        rec_dir.mkdir(parents=True, exist_ok=True)

    push_spec = None
    if push_time_s is not None:
        if push_time_s < 0.0:
            raise ValueError(f"push_time_s must be non-negative, got {push_time_s}")
        push_spec = {"time_s": float(push_time_s), "speed": float(push_speed), "angle_deg": float(push_angle_deg)}

    profiles, record_profiles = build_footstep_profiles(
        duration_s=duration_s,
        seq_duration_s=seq_duration_s,
        profiles_filter=profiles_filter,
        footstep_file=footstep_file,
        record_all=record_all,
        path_suite=path_suite,
        path_duration_s=path_duration_s,
        ego_suite=ego_suite,
    )
    has_realg1_default = bool(ego_suite or any(p.get("realg1_default", False) for p in profiles.values()))
    eff_roughness = str(roughness or os.environ.get(ROUGHNESS_ENV) or ("uniform_8mm" if has_realg1_default else "flat"))
    eff_fpatch = str(friction_patches or os.environ.get(FRICTION_PATCHES_ENV) or "none")
    eff_wc = (
        None
        if lock
        else (
            waist_coupling
            if waist_coupling is not None
            else (coupling_from_env() or ((WAIST_COUPLING_K, WAIST_COUPLING_C) if has_realg1_default else None))
        )
    )
    eff_sensor_dr = bool(has_realg1_default) if sensor_dr is None else bool(sensor_dr)
    eff_dorsal_imu = bool(dorsal_imu)
    roughness = eff_roughness
    friction_patches = eff_fpatch
    profile_order = list(profiles.keys())
    rec_set = set(record_profiles)

    eff_vis_raycast = (str(vis_style) == "studio") if vis_raycast is None else bool(vis_raycast)
    pool_jobs: list[dict] = []
    rec_jobs: list[dict] = []
    for name in profile_order:
        prof = profiles[name]
        for trial in range(int(trials)):
            rec_cfg = None
            if rec_dir is not None and name in rec_set and trial == 0:
                rec_cfg = {
                    "mp4_path": str(rec_dir / f"{record_tag}__{ckpt}__{name}.mp4"),
                    "json_path": str(rec_dir / f"{record_tag}__{ckpt}__{name}.json"),
                    "tag": record_tag,
                    "fps": int(record_fps),
                    "width": eff_w,
                    "height": eff_h,
                    "vis_style": str(vis_style),
                    "vis_ghosts": str(vis_ghosts),
                    "vis_hud": str(vis_hud),
                    "vis_camera": str(vis_camera),
                    "vis_world_model_npz": None if vis_world_model_npz is None else str(vis_world_model_npz),
                    "vis_wm_every": int(vis_wm_every),
                    "vis_save_traj": bool(vis_save_traj),
                    "vis_raycast_style": str(vis_raycast_style),
                    "vis_title": vis_title,
                }
            job = {
                "ckpt": ckpt,
                "profile": name,
                "prof_spec": prof,
                "trial": trial,
                "seed": int(seed),
                "lock": bool(lock),
                "feedback": feedback,
                "dorsal_imu": eff_dorsal_imu,
                "planner": planner,
                "ego_planner": ego_planner,
                "sampler_npz": sampler_path,
                "teacher_npz": teacher_path,
                "sensor_dr": eff_sensor_dr,
                "roughness": eff_roughness,
                "friction_patches": eff_fpatch,
                "waist_coupling": None if eff_wc is None else (float(eff_wc[0]), float(eff_wc[1])),
                "waist_coupling_disabled": eff_wc is None,
                "landability_npz": landability_path,
                "async_astar": bool(async_astar),
                "event_hold": bool(event_hold),
                "ego_sensor": str(ego_sensor),
                "mid360_upright": bool(mid360_upright),
                "vis_raycast": bool(eff_vis_raycast),
                "push": push_spec,
                "record": rec_cfg,
            }
            if rec_cfg is not None:
                rec_jobs.append(job)
            else:
                pool_jobs.append(job)

    total_jobs = len(pool_jobs) + len(rec_jobs)
    t0 = time.time()
    raw_results: list[dict] = []
    use_pool = int(workers) > 1 and len(pool_jobs) > 1
    progress_every = max(1, total_jobs // 6) if total_jobs >= 12 else total_jobs + 1

    if use_pool:
        n_workers = min(int(workers), len(pool_jobs))
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=_vel_mp_context()) as ex:
            futures = [ex.submit(_footstep_run_trial, job) for job in pool_jobs]
            try:
                for rj in rec_jobs:
                    r_rec = _footstep_run_trial(rj)
                    raw_results.append(r_rec)
                    print(
                        f"  FOOTSTEP video -> {r_rec['video']} ({r_rec.get('video_frames', '?')} frames @ {r_rec.get('video_fps', record_fps):.1f} fps)",
                        flush=True,
                    )
                for fut in as_completed(futures):
                    raw_results.append(fut.result())
                    done = len(raw_results)
                    if done % progress_every == 0 or done == total_jobs:
                        print(f"  FOOTSTEP [{time.time() - t0:.0f} s] {done}/{total_jobs} trials done", flush=True)
            except Exception:
                for fut in futures:
                    fut.cancel()
                raise
    else:
        for job in rec_jobs + pool_jobs:
            r = _footstep_run_trial(job)
            raw_results.append(r)
            if "video" in r:
                print(
                    f"  FOOTSTEP video -> {r['video']} ({r.get('video_frames', '?')} frames @ {r.get('video_fps', record_fps):.1f} fps)",
                    flush=True,
                )

    prof_idx = {name: i for i, name in enumerate(profile_order)}
    trial_rows = sorted(raw_results, key=lambda r: (prof_idx[r["profile"]], int(r["trial"])))
    by_prof: dict[str, list[dict]] = {name: [] for name in profile_order}
    for r in trial_rows:
        by_prof[r["profile"]].append(r)

    rows = [_aggregate_footstep_profile(name, profiles[name], by_prof[name]) for name in profile_order]
    total_trials = len(trial_rows)
    total_survived = sum(1 for r in trial_rows if not r["fall"])
    total_converged = sum(1 for r in trial_rows if r["ds_converged"] and not r["fall"])
    total_ab_free = sum(1 for r in trial_rows if r["n_aborts"] == 0)
    tilt_all = _stat_dist([r["max_tilt_deg"] for r in trial_rows])
    pooled_tilt_all = [v for r in trial_rows for v in (r.get("_tilt_deg_samples") or ())]
    tilt_p95_all = float(np.percentile(pooled_tilt_all, 95)) if pooled_tilt_all else tilt_all["p95"]
    tilt_gt_20_steps_all = sum(int(r.get("tilt_gt_20_steps", 0)) for r in trial_rows)
    tilt_gt_20_step_rate_all = float(tilt_gt_20_steps_all / max(1, len(pooled_tilt_all))) if pooled_tilt_all else 0.0
    tilt_gt_20_trial_rate_all = float(sum(1 for r in trial_rows if r.get("tilt_gt_20_trial")) / max(1, total_trials))
    elbow_all = _stat_dist([r["max_elbow_rad"] for r in trial_rows])
    pooled_td_xy_all = [v for r in trial_rows for v in (r.get("_td_xy_samples") or ())]
    pooled_td_yaw_all = [v for r in trial_rows for v in (r.get("_td_yaw_deg_samples") or ())]

    path_trials = [r for r in trial_rows if r.get("kind") == "path"]
    path_comp_trials = [r for r in path_trials if r.get("path_completed")]
    ego_trials = [r for r in trial_rows if r.get("kind") == "ego"]
    ego_comp_trials = [r for r in ego_trials if r.get("ego_completed")]
    pooled_lat_all = [v for r in path_trials for v in (r.get("_path_lat_samples") or ())]
    pooled_yaw_rad_all = [v for r in path_trials for v in (r.get("_path_yaw_rad_samples") or ())]
    path_lat_all = _stat_dist(pooled_lat_all) if pooled_lat_all else _stat_dist([r.get("path_lat_err_mean_m") for r in path_trials])
    path_yaw_all = _stat_dist(pooled_yaw_rad_all) if pooled_yaw_rad_all else _stat_dist([r.get("path_yaw_err_mean_rad") for r in path_trials])

    obs_trials = [r for r in trial_rows if r.get("min_obs_clearance_m") is not None]
    obs_env_all = _stat_dist([r["min_obs_clearance_m"] for r in obs_trials], include_min=True)
    obs_col_trials_all = sum(1 for r in obs_trials if r.get("obs_collision"))
    obs_col_steps_all = sum(int(r.get("obs_collision_steps", 0)) for r in obs_trials)
    obs_steps_tot_all = sum(int(r.get("steps", 0)) for r in obs_trials)

    pdiag_all = _aggregate_planner_diagnostics(trial_rows)

    # Strip private pooled sample lists from trial_rows so returned dict matches written JSON cleanly
    clean_trial_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in trial_rows]

    summary = {
        "total_trials": total_trials,
        "total_survived": total_survived,
        "overall_survival_rate": float(total_survived / max(1, total_trials)),
        "total_converged": total_converged,
        "overall_converge_rate": float(total_converged / max(1, total_trials)),
        "overall_abort_free_rate": float(total_ab_free / max(1, total_trials)),
        "total_path_trials": len(path_trials),
        "total_path_completed": len(path_comp_trials),
        "overall_path_completion_rate": float(len(path_comp_trials) / len(path_trials)) if path_trials else None,
        "overall_path_progress_frac_mean": _finite_mean([r.get("path_progress_frac") for r in path_trials]),
        "total_ego_trials": len(ego_trials),
        "total_ego_completed": len(ego_comp_trials),
        "overall_ego_completion_rate": float(len(ego_comp_trials) / len(ego_trials)) if ego_trials else None,
        "overall_ego_progress_frac_mean": _finite_mean([r.get("ego_progress_frac") for r in ego_trials]) if ego_trials else None,
        "overall_physical_collision_events": int(sum(int(r.get("physical_collision_events", 0)) for r in ego_trials)) if ego_trials else 0,
        "overall_physical_contact_steps_1khz": int(sum(int(r.get("physical_contact_steps_1khz", 0)) for r in ego_trials)) if ego_trials else 0,
        "overall_contacts_per_m_mean": _finite_mean([r.get("contacts_per_m") for r in ego_trials]) if ego_trials else None,
        "overall_forward_efficiency_mean": _finite_mean([r.get("forward_efficiency") for r in ego_trials]) if ego_trials else None,
        "overall_hesitation_time_frac_mean": _finite_mean([r.get("hesitation_time_frac") for r in ego_trials]) if ego_trials else None,
        "overall_final_dist_to_goal_mean_m": _finite_mean([r.get("final_dist_to_goal_m") for r in ego_trials]) if ego_trials else None,
        "overall_time_to_goal_mean_s": _finite_mean([r.get("time_to_goal_s") for r in ego_trials]) if ego_trials else None,
        "overall_path_lat_err_mean_m": path_lat_all["mean"],
        "overall_path_lat_err_p95_m": path_lat_all["p95"],
        "overall_path_lat_err_max_m": path_lat_all["max"],
        "overall_path_yaw_err_mean_rad": path_yaw_all["mean"],
        "overall_path_yaw_err_p95_rad": path_yaw_all["p95"],
        "overall_path_yaw_err_mean_deg": None if path_yaw_all["mean"] is None else math.degrees(path_yaw_all["mean"]),
        "overall_path_yaw_err_p95_deg": None if path_yaw_all["p95"] is None else math.degrees(path_yaw_all["p95"]),
        "overall_td_xy_err_mean_m": _finite_mean([r["td_xy_err_mean_m"] for r in clean_trial_rows]),
        "overall_td_xy_err_p95_m": float(np.percentile(pooled_td_xy_all, 95)) if pooled_td_xy_all else None,
        "overall_td_yaw_err_mean_deg": _finite_mean([r["td_yaw_err_mean_deg"] for r in clean_trial_rows]),
        "overall_td_yaw_err_p95_deg": float(np.percentile(pooled_td_yaw_all, 95)) if pooled_td_yaw_all else None,
        "overall_world_td_xy_err_mean_m": _finite_mean([r["world_td_xy_err_mean_m"] for r in clean_trial_rows]),
        "overall_stance_slip_xy_rms_mean_m": _finite_mean([r["stance_slip_xy_rms_m"] for r in clean_trial_rows]),
        "overall_swing_clearance_peak_mean_m": _finite_mean([r["swing_clearance_peak_mean_m"] for r in clean_trial_rows]),
        "overall_tilt_p95_deg": tilt_p95_all,
        "overall_tilt_max_deg": tilt_all["max"],
        "overall_tilt_gt_20_rate": tilt_gt_20_step_rate_all,
        "overall_tilt_gt_20_step_rate": tilt_gt_20_step_rate_all,
        "overall_tilt_gt_20_trial_rate": tilt_gt_20_trial_rate_all,
        "overall_max_tilt_deg_p95": tilt_all["p95"],
        "overall_max_tilt_deg_max": tilt_all["max"],
        "overall_max_elbow_rad_max": elbow_all["max"],
        "crossover_count": int(sum(int(r.get("crossover_count", 0)) for r in clean_trial_rows)),
        "crossover_violations": sum(1 for r in clean_trial_rows if r.get("crossover_violation")),
        "obs_collision_rate": float(obs_col_trials_all / len(obs_trials)) if obs_trials else None,
        "obs_collision_step_rate": float(obs_col_steps_all / max(1, obs_steps_tot_all)) if obs_trials else None,
        "min_obs_clearance_m": obs_env_all["min"],
        "tier_counts": pdiag_all["tier_counts"],
        "tier_rates": pdiag_all["tier_rates"],
        "mode_counts": pdiag_all["mode_counts"],
        "mode_distribution": pdiag_all["mode_distribution"],
        "mean_p_feasible": pdiag_all["mean_p_feasible"],
        "planner_timing_ms": pdiag_all["planner_timing_ms"],
        "survived_all": bool(total_survived == total_trials),
    }

    res: dict = {
        "ckpt": ckpt,
        "footstep_walk": True,
        "planner": planner,
        "ego_planner": ego_planner,
        "sampler_npz": sampler_path if planner == "hybrid" else None,
        "teacher_npz": teacher_path,
        "teacher_sha256": None if teacher_path is None else hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest(),
        "sensor_dr": eff_sensor_dr,
        "landability_npz": landability_path if planner == "hybrid" else None,
        "async_astar": bool(async_astar),
        "event_hold": bool(event_hold or ego_suite or any(r.get("event_hold") for r in trial_rows)),
        "ego_suite": bool(ego_suite),
        "ego_sensor": str(ego_sensor),
        "mid360_inverted": not bool(mid360_upright),
        "vis_raycast": bool(eff_vis_raycast),
        "feedback": feedback,
        "dorsal_imu": eff_dorsal_imu,
        "duration_s": (
            float(profiles[profile_order[0]]["duration_s"])
            if (len(profile_order) == 1 and "duration_s" in profiles[profile_order[0]])
            else float(duration_s)
        ),
        "trials": int(trials),
        "seed": int(seed),
        "roughness": eff_roughness,
        "friction_patches": eff_fpatch,
        **({"waist_coupling": list(eff_wc)} if eff_wc is not None else {}),
        "thread_env": _capture_thread_env(),
        "push": push_spec,
        "profiles": profile_order,
        "summary": summary,
        "rows": rows,
        "trial_rows": clean_trial_rows,
        "survived_all": summary["survived_all"],
    }
    if rec_dir is not None:
        res["record_dir"] = str(rec_dir)
        vids = {r["profile"]: r["video"] for r in rows if "video" in r}
        if vids:
            res["videos"] = vids
            first_k = next(iter(vids))
            res["video"] = vids[first_k]

    _print_footstep_summary(res, time.time() - t0)
    return res


def _ab_diff(h_val: float | None, a_val: float | None) -> float | None:
    if h_val is None or a_val is None:
        return None
    hf, af = float(h_val), float(a_val)
    if not (math.isfinite(hf) and math.isfinite(af)):
        return None
    return float(hf - af)


def _ab_metric_block(h_src: dict, a_src: dict, keys: Sequence[tuple[str, str]]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for out_k, src_k in keys:
        out[out_k] = _ab_diff(h_src.get(src_k), a_src.get(src_k))
    return out


def _print_footstep_ab_summary(ab: dict, elapsed_s: float) -> None:
    a_s = ab["astar"]["summary"]
    h_s = ab["hybrid"]["summary"]
    d_o = ab["delta"]["overall"]
    a_by = {r["profile"]: r for r in ab["astar"]["rows"]}
    h_by = {r["profile"]: r for r in ab["hybrid"]["rows"]}
    print(
        f"\n  FOOTSTEP A/B COMPARE (hybrid - astar) {ab['ckpt']} | feedback={ab['feedback']} "
        f"| roughness={ab['roughness']} friction_patches={ab['friction_patches']} "
        f"| trials={ab['trials']}/profile seed={ab['seed']} | elapsed={elapsed_s:.1f}s",
        flush=True,
    )
    print(
        f"  {'profile':18s} | {'surv A->H':>13s} | {'comp A->H':>13s} | {'lat[m] A->H':>15s} | "
        f"{'td_xy A->H':>13s} | {'tilt>20% A->H':>15s} | {'obsClr A->H':>15s} | {'ms(med) A->H':>14s}",
        flush=True,
    )
    print("  " + "-" * 136, flush=True)
    for prof_name in ab["profiles"]:
        ar = a_by[prof_name]
        hr = h_by[prof_name]
        surv_s = f"{100 * ar['survival_rate']:4.0f}%->{100 * hr['survival_rate']:4.0f}%"
        ac = ar.get("path_completion_rate")
        hc = hr.get("path_completion_rate")
        comp_s = f"{100 * ac:4.0f}%->{100 * hc:4.0f}%" if (ac is not None and hc is not None) else f"{100 * ar['converge_rate']:4.0f}%->{100 * hr['converge_rate']:4.0f}%"
        lat_s = f"{fmt(ar.get('path_lat_err_mean_m'), 3)}->{fmt(hr.get('path_lat_err_mean_m'), 3)}"
        td_s = f"{fmt(ar.get('td_xy_err_mean_m'), 3)}->{fmt(hr.get('td_xy_err_mean_m'), 3)}"
        t20_s = f"{100 * (ar.get('tilt_gt_20_step_rate') or 0.0):5.2f}->{100 * (hr.get('tilt_gt_20_step_rate') or 0.0):5.2f}"
        clr_s = f"{fmt(ar.get('min_obs_clearance_m'), 3)}->{fmt(hr.get('min_obs_clearance_m'), 3)}"
        ams = ((ar.get("planner_timing_ms") or {}).get("planner_step_ms") or {}).get("med")
        hms = ((hr.get("planner_timing_ms") or {}).get("planner_step_ms") or {}).get("med")
        ms_s = f"{fmt(ams, 2)}->{fmt(hms, 2)}"
        print(
            f"  {prof_name:18s} | {surv_s:>13s} | {comp_s:>13s} | {lat_s:>15s} | "
            f"{td_s:>13s} | {t20_s:>15s} | {clr_s:>15s} | {ms_s:>14s}",
            flush=True,
        )
    print(
        f"  DELTA (hybrid - astar): surv={fmt(d_o['survival_rate'], 3)}, "
        f"path_comp={fmt(d_o['path_completion_rate'], 3)}, "
        f"path_lat={fmt(d_o['path_lat_err_mean_m'], 4)}m, "
        f"td_xy={fmt(d_o['td_xy_err_mean_m'], 4)}m, "
        f"tilt>20={fmt(d_o['tilt_gt_20_step_rate'], 4)}, "
        f"obs_col={fmt(d_o['obs_collision_rate'], 3)}, "
        f"plan_med={fmt(d_o['planner_step_ms_med'], 3)}ms "
        f"(A* surv={100 * a_s['overall_survival_rate']:.1f}%, Hybrid surv={100 * h_s['overall_survival_rate']:.1f}%)",
        flush=True,
    )


def footstep_ab_compare(
    ckpt: str,
    *,
    profiles_filter: list[str] | None = None,
    footstep_file: Path | None = None,
    duration_s: float = 8.0,
    seq_duration_s: float | None = None,
    path_suite: bool = True,
    path_duration_s: float | None = None,
    ego_suite: bool = False,
    ego_sensor: str = "both",
    mid360_upright: bool = False,
    event_hold: bool = False,
    vis_raycast: bool | None = None,
    vis_raycast_style: str = "contours",
    ego_planner: str = "thin",
    sampler_npz: str | Path | None = None,
    teacher_npz: str | Path | None = None,
    sensor_dr: bool | None = None,
    roughness: str | None = None,
    friction_patches: str | None = None,
    waist_coupling: tuple[float, float] | None = None,
    landability_npz: str | Path | None = None,
    async_astar: bool = False,
    lock: bool = False,
    feedback: str = "estimator",
    dorsal_imu: bool = False,
    record_dir: Path | str | None = None,
    record_tag: str = "footstep",
    record_all: bool = False,
    record_fps: int = 25,
    record_width: int | None = None,
    record_height: int | None = None,
    vis_style: str = "studio",
    vis_ghosts: str = "wm_horizon",
    vis_hud: str = "full",
    vis_camera: str = "follow_3q",
    vis_world_model_npz: Path | str | None = None,
    vis_wm_every: int = 1,
    vis_save_traj: bool = True,
    vis_title: str | None = None,
    trials: int = 4,
    workers: int = 8,
    seed: int = 0,
    push_time_s: float | None = None,
    push_speed: float = 1.0,
    push_angle_deg: float = 90.0,
) -> dict:
    """Run matched ``astar`` vs ``hybrid`` 1 kHz Sim2Sim benchmarks on identical seeds, profiles, and physics."""
    t0 = time.time()
    use_path_suite = (
        bool(path_suite)
        if (profiles_filter is None and footstep_file is None and not ego_suite)
        else False
    )
    common_kw = {
        "profiles_filter": profiles_filter,
        "footstep_file": footstep_file,
        "duration_s": duration_s,
        "seq_duration_s": seq_duration_s,
        "path_suite": use_path_suite,
        "path_duration_s": path_duration_s,
        "ego_suite": ego_suite,
        "ego_sensor": ego_sensor,
        "sensor_dr": sensor_dr,
        "roughness": roughness,
        "friction_patches": friction_patches,
        "waist_coupling": waist_coupling,
        "mid360_upright": mid360_upright,
        "event_hold": event_hold,
        "vis_raycast": vis_raycast,
        "vis_raycast_style": vis_raycast_style,
        "ego_planner": ego_planner,
        "async_astar": async_astar,
        "lock": lock,
        "feedback": feedback,
        "dorsal_imu": dorsal_imu,
        "record_dir": record_dir,
        "record_all": record_all,
        "record_fps": record_fps,
        "record_width": record_width,
        "record_height": record_height,
        "vis_style": vis_style,
        "vis_ghosts": vis_ghosts,
        "vis_hud": vis_hud,
        "vis_camera": vis_camera,
        "vis_world_model_npz": vis_world_model_npz,
        "vis_wm_every": vis_wm_every,
        "vis_save_traj": vis_save_traj,
        "vis_title": vis_title,
        "trials": trials,
        "workers": workers,
        "seed": seed,
        "push_time_s": push_time_s,
        "push_speed": push_speed,
        "push_angle_deg": push_angle_deg,
    }
    res_astar = footstep_gate(ckpt, planner="astar", record_tag=f"{record_tag}_astar", **common_kw)
    res_hybrid = footstep_gate(
        ckpt,
        planner="hybrid",
        sampler_npz=sampler_npz,
        teacher_npz=teacher_npz,
        landability_npz=landability_npz,
        record_tag=f"{record_tag}_hybrid",
        **common_kw,
    )

    overall_keys = (
        ("survival_rate", "overall_survival_rate"),
        ("converge_rate", "overall_converge_rate"),
        ("abort_free_rate", "overall_abort_free_rate"),
        ("path_completion_rate", "overall_path_completion_rate"),
        ("path_progress_frac_mean", "overall_path_progress_frac_mean"),
        ("path_lat_err_mean_m", "overall_path_lat_err_mean_m"),
        ("path_lat_err_p95_m", "overall_path_lat_err_p95_m"),
        ("path_yaw_err_mean_deg", "overall_path_yaw_err_mean_deg"),
        ("path_yaw_err_p95_deg", "overall_path_yaw_err_p95_deg"),
        ("td_xy_err_mean_m", "overall_td_xy_err_mean_m"),
        ("td_xy_err_p95_m", "overall_td_xy_err_p95_m"),
        ("td_yaw_err_mean_deg", "overall_td_yaw_err_mean_deg"),
        ("td_yaw_err_p95_deg", "overall_td_yaw_err_p95_deg"),
        ("tilt_p95_deg", "overall_tilt_p95_deg"),
        ("tilt_max_deg", "overall_tilt_max_deg"),
        ("tilt_gt_20_step_rate", "overall_tilt_gt_20_step_rate"),
        ("tilt_gt_20_trial_rate", "overall_tilt_gt_20_trial_rate"),
        ("crossover_count", "crossover_count"),
        ("obs_collision_rate", "obs_collision_rate"),
        ("obs_collision_step_rate", "obs_collision_step_rate"),
        ("min_obs_clearance_m", "min_obs_clearance_m"),
    )
    overall_delta = _ab_metric_block(res_hybrid["summary"], res_astar["summary"], overall_keys)
    h_pt = (res_hybrid["summary"].get("planner_timing_ms") or {}).get("planner_step_ms") or {}
    a_pt = (res_astar["summary"].get("planner_timing_ms") or {}).get("planner_step_ms") or {}
    overall_delta["planner_step_ms_med"] = _ab_diff(h_pt.get("med"), a_pt.get("med"))
    overall_delta["planner_step_ms_p95"] = _ab_diff(h_pt.get("p95"), a_pt.get("p95"))
    overall_delta["planner_step_ms_p99"] = _ab_diff(h_pt.get("p99"), a_pt.get("p99"))

    prof_keys = (
        ("survival_rate", "survival_rate"),
        ("converge_rate", "converge_rate"),
        ("path_completion_rate", "path_completion_rate"),
        ("path_progress_frac_mean", "path_progress_frac_mean"),
        ("path_lat_err_mean_m", "path_lat_err_mean_m"),
        ("path_lat_err_p95_m", "path_lat_err_p95_m"),
        ("path_yaw_err_mean_deg", "path_yaw_err_mean_deg"),
        ("td_xy_err_mean_m", "td_xy_err_mean_m"),
        ("td_yaw_err_mean_deg", "td_yaw_err_mean_deg"),
        ("tilt_p95_deg", "tilt_p95_deg"),
        ("tilt_max_deg", "tilt_max_deg"),
        ("tilt_gt_20_step_rate", "tilt_gt_20_step_rate"),
        ("tilt_gt_20_trial_rate", "tilt_gt_20_trial_rate"),
        ("crossover_count", "crossover_count"),
        ("obs_collision_rate", "obs_collision_rate"),
        ("min_obs_clearance_m", "min_obs_clearance_m"),
    )
    a_by = {r["profile"]: r for r in res_astar["rows"]}
    h_by = {r["profile"]: r for r in res_hybrid["rows"]}
    by_profile_delta: dict[str, dict[str, float | None]] = {}
    for prof_name in res_hybrid["profiles"]:
        d_p = _ab_metric_block(h_by[prof_name], a_by[prof_name], prof_keys)
        hp_t = (h_by[prof_name].get("planner_timing_ms") or {}).get("planner_step_ms") or {}
        ap_t = (a_by[prof_name].get("planner_timing_ms") or {}).get("planner_step_ms") or {}
        d_p["planner_step_ms_med"] = _ab_diff(hp_t.get("med"), ap_t.get("med"))
        d_p["planner_step_ms_p95"] = _ab_diff(hp_t.get("p95"), ap_t.get("p95"))
        by_profile_delta[prof_name] = d_p

    ab_res: dict = {
        "ckpt": ckpt,
        "footstep_walk": True,
        "ab_compare": True,
        "profiles": list(res_hybrid["profiles"]),
        "trials": int(trials),
        "seed": int(seed),
        "feedback": feedback,
        "dorsal_imu": bool(dorsal_imu),
        "roughness": res_hybrid["roughness"],
        "friction_patches": res_hybrid["friction_patches"],
        "ego_planner": ego_planner,
        "sampler_npz": res_hybrid["sampler_npz"],
        "landability_npz": res_hybrid["landability_npz"],
        "async_astar": bool(async_astar),
        "thread_env": _capture_thread_env(),
        "astar": res_astar,
        "hybrid": res_hybrid,
        "delta": {
            "overall": overall_delta,
            "by_profile": by_profile_delta,
        },
    }
    _print_footstep_ab_summary(ab_res, time.time() - t0)
    return ab_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", default="all", help="g1 | g2 | g3 | g5 | vel | footstep | margins | compare | report | all (comma-separated) | standby (alone)")
    ap.add_argument("--ckpt", nargs="+", default=list(CKPTS))
    ap.add_argument("--g2", nargs="+", default=list(G2_VARIANTS), help="G2 variant keys")
    ap.add_argument("--g1", nargs="+", default=None, help="G1 variant keys (default: all for the recommended ckpt, g1/g1_noclamp otherwise)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--lock-waist", action="store_true",
                    help="G1 29dof with waist roll/pitch locked at 0: joints removed from both MJCFs, q = dq = 0 reported, actions 13/14 not "
                         "applied; g1/g2/g3 results go to sim2sim_lw_<ckpt>.json. --cmd lw / lw_robust run the locked-vs-unlocked comparison "
                         "(sim2sim_lockwaist.json)")
    ap.add_argument("--waist-coupling", action="store_true",
                    help="add the real-G1 waist roll/pitch coupling |roll| + k |pitch| <= c (two limited fixed tendons) to every gate model; "
                         "same as exporting SM_WAIST_COUPLING=k,c (inherited by the workers). Reports get a _wc suffix after the tag "
                         "(sim2sim_<tag>_wc_<ckpt>.json, SIM2SIM_standby_<tag>_wc_<ckpt>.md, sim2sim_wc_<ckpt>.json) and record (k, c); "
                         "G1 needs references made by sim2sim_ref.py under the same SM_WAIST_COUPLING")
    ap.add_argument("--imu-model", action="store_true",
                    help="real-G1 pelvis IMU in G1/G2/G3/standby: gyro clipped at +-500 deg/s per axis, quaternion integrated at the physics "
                         "rate from the clipped gyro (no accelerometer correction; supermimic.deploy.imu_model). Same as exporting "
                         f"{IMU_MODEL_ENV}=1 (inherited by the workers). Reports get an _imu suffix after _wc (sim2sim_<tag>_wc_imu_<ckpt>.json, "
                         "SIM2SIM_standby_<tag>_imu_<ckpt>.md, ...) and record imu_model true")
    ap.add_argument("--waist-roll-range", type=float, default=None,
                    help="waist_roll_joint range +-R in every gate model instead of +-0.52 (real G1 reaches 0.70; supermimic.deploy.waist_roll); "
                         f"with --waist-roll-damping / --waist-roll-friction same as exporting {WAIST_ROLL_ENV}='range=R,damping=D,friction=F'. "
                         "Reports get a _wr suffix after _wc; G1 needs references made by sim2sim_ref.py with the same range")
    ap.add_argument("--waist-roll-damping", type=float, default=0.0,
                    help="extra waist-roll dof_damping [Nm s/rad] in the Unitree G2/G3/standby models (fit on the real logs: ~1.8 = kd x2)")
    ap.add_argument("--waist-roll-friction", type=float, default=None, help="waist-roll frictionloss [Nm] in the Unitree models (MJCF 0.2)")
    ap.add_argument("--waist-coupling-k", type=float, default=WAIST_COUPLING_K)
    ap.add_argument("--waist-coupling-c", type=float, default=WAIST_COUPLING_C)
    ap.add_argument("--clips", nargs="+", default=None,
                    help="run the clip-set gates (g1/g2/g3 with the runner's slack/ground profiles, report) on these clips instead of the "
                         "built-in set; results -> sim2sim_<tag>_<ckpt>.json + SIM2SIM_<tag>.md, G1 refs ref_<tag>_<ckpt>_<p>.npz")
    ap.add_argument("--tag", default="clips", help="name of the --clips report / reference files")
    ap.add_argument("--standby-pre-s", type=float, default=60.0, help="--cmd standby: unsupported STANDBY_PRE duration")
    ap.add_argument("--standby-post-s", type=float, default=30.0, help="--cmd standby: unsupported STANDBY_POST duration")
    ap.add_argument("--standby-json", type=Path, default=None, help="--cmd standby_report: rewrite the .md of this standby json")
    ap.add_argument("--standby-profiles", nargs="+", default=None, choices=list(PROFILES), help="--cmd standby: grid override (name the report with --tag)")
    ap.add_argument("--standby-lat", nargs="+", type=int, default=None)
    ap.add_argument("--standby-kps", nargs="+", type=float, default=None)
    ap.add_argument("--standby-mass", nargs="+", type=float, default=None)
    ap.add_argument("--standby-fric", nargs="+", type=float, default=None)
    ap.add_argument("--standby-r1x-window-s", type=float, default=STANDBY_R1X_WIN_S, help="--cmd standby: R1+X check window (runner --standby-window-s)")
    ap.add_argument("--standby-r1x-min-s", type=float, default=STANDBY_R1X_MIN_S, help="--cmd standby: R1+X minimum standby (runner --standby-min-s)")
    ap.add_argument("--standby-r1x-cap-s", type=float, default=STANDBY_R1X_CAP_S, help="--cmd standby: re-press R1+X for at most this long after --standby-pre-s")
    ap.add_argument("--vel-check-1khz", action="store_true",
                    help="G2: also count an abort when any 1 kHz physics sample has |dq| > max_vel_frac * velocity_limit (worst case over "
                         "the sampling phase); default: DeployCore's check on the one sample per 50 Hz policy step, as the real runner "
                         f"(g1_runner.py calls core.step in its 50 Hz loop). Same as exporting {VEL_CHECK_1KHZ_ENV}=1. The 1 kHz peaks "
                         "(knee_peak_1khz, peak_joint_1khz, dq_peak_1khz, vel_over_1khz_ms) are recorded either way")
    ap.add_argument("--roughness", choices=gc.ROUGHNESS_PROFILES, default=None,
                    help=f"flat-ground surface roughness heightfield / tile-seam profile (same as {ROUGHNESS_ENV})")
    ap.add_argument("--friction-patches", choices=gc.FRICTION_PATCH_MODES, default=None,
                    help=f"spatial contact tribology profile (same as {FRICTION_PATCHES_ENV})")
    ap.add_argument("--cmd-vel-file", type=Path, default=None,
                    help="optional velocity schedule file ('t vx vy wz') for omnidirectional sim2sim gates")
    ap.add_argument("--vel-duration", type=float, default=8.0,
                    help="--cmd vel: duration in seconds per individual velocity profile (default: 8.0)")
    ap.add_argument("--vel-seq-duration", type=float, default=None,
                    help=f"--cmd vel: total duration in seconds for the choreographed 'sequence' profile "
                         f"(default: {VEL_SEQUENCE_DEFAULT_DURATION_S:.1f}, independent of --vel-duration)")
    ap.add_argument("--vel-trials", type=int, default=16,
                    help="--cmd vel: independent trials per profile; trial 0 is nominal baseline, trials 1..N-1 use deterministic seeded DR (default: 16)")
    ap.add_argument("--vel-seed", type=int, default=0,
                    help="--cmd vel: base RNG seed for multi-trial domain randomization (default: 0)")
    ap.add_argument("--record-dir", type=Path, default=None,
                    help="--cmd vel / footstep: directory to save headless EGL .mp4 video and .json sidecar "
                         "(nominal trial 0; default 'sequence' or selected --footstep-profiles / 'custom')")
    ap.add_argument("--record-fps", type=int, default=25,
                    help="--cmd vel / footstep --record-dir: target video frame rate (default: 25)")
    ap.add_argument("--record-width", type=int, default=None,
                    help="--cmd vel / footstep --record-dir: video frame width in pixels (default: 1280 for footstep studio, 800 otherwise)")
    ap.add_argument("--record-height", type=int, default=None,
                    help="--cmd vel / footstep --record-dir: video frame height in pixels (default: 720 for footstep studio, 450 otherwise)")
    ap.add_argument("--vis-style", choices=("studio", "legacy"), default="studio",
                    help="--cmd footstep --record-dir: visual rendering preset ('studio' architectural + holographic ghosts, or 'legacy')")
    ap.add_argument("--vis-ghosts", choices=("wm_horizon", "wm_compare", "future", "plan_ik", "off"), default="wm_horizon",
                    help="--cmd footstep --vis-style studio: holographic ghost source (default: wm_horizon)")
    ap.add_argument("--vis-hud", choices=("full", "minimal", "none"), default="full",
                    help="--cmd footstep --vis-style studio: 2D overlay mode ('full', 'minimal', 'none')")
    ap.add_argument("--vis-camera", choices=("follow_3q", "fixed"), default="follow_3q",
                    help="--cmd footstep --vis-style studio: camera tracking mode ('follow_3q' with occlusion guard or 'fixed')")
    ap.add_argument("--vis-world-model-npz", type=Path, default=None,
                    help="--cmd footstep --vis-ghosts wm_*: path to exported world_model.npz (auto-discovers deploy_artifacts/<ckpt>/world_model.npz)")
    ap.add_argument("--vis-wm-every", type=int, default=1,
                    help="--cmd footstep --vis-ghosts wm_horizon: recompute closed-loop WM rollout every N rendered frames (default: 1)")
    ap.add_argument("--vis-save-traj", action=argparse.BooleanOptionalAction, default=True,
                    help="--cmd footstep --vis-style studio: save .vis.npz sidecar alongside .mp4 for fast GPU offline rerendering")
    ap.add_argument("--vis-title", type=str, default=None,
                    help="--cmd footstep --vis-style studio: optional override for top-left title pill")
    ap.add_argument("--footstep-profiles", nargs="+", default=None,
                    help=f"--cmd footstep: subset of profiles to run (default suite: {', '.join(FOOTSTEP_DEFAULT_PROFILES)}; "
                         f"path suite: {', '.join(FOOTSTEP_PATH_PROFILES)}; ego suite: {', '.join(FOOTSTEP_EGO_PROFILES)}; "
                         "presets: all, path_suite, ego_suite, all_with_paths)")
    ap.add_argument("--footstep-path-suite", action="store_true",
                    help=f"--cmd footstep: shortcut to run all {len(FOOTSTEP_PATH_PROFILES)} SE(2) path-following profiles ({', '.join(FOOTSTEP_PATH_PROFILES)})")
    ap.add_argument("--footstep-ego-suite", action="store_true",
                    help="--cmd footstep: run the 30x30 m long-range random cylinder forest benchmark (ego_random_forest; "
                         "180 s timeout, RealG1 + uniform_8mm + mu in [0.50, 1.20] + ego-sensor-dr ON by default, dorsal IMU OFF by default)")
    ap.add_argument("--ego-sensor", choices=ss.EGO_SENSOR_MODES, default="both",
                    help="--cmd footstep: simulated head raycast sensor suite for ego_suite ('none', 'd435', 'mid360', 'both'; default: 'both')")
    ap.add_argument("--mid360-upright", action="store_true",
                    help="--cmd footstep: ablation switch mounting Livox Mid-360 upright (roll=0, [-7,+52] deg) instead of default Unitree G1 EDU inverted mount (roll=pi, [-52,+7] deg)")
    ap.add_argument("--footstep-event-hold", action="store_true",
                    help="--cmd footstep: enable touchdown-triggered step planning + HYBRID_TIER_HOLD_STEP intra-step silence lock (enabled by default on ego_suite)")
    ap.add_argument(
        "--vis-raycast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--cmd footstep --record-dir: overlay 3D raycast perception visualization "
        "(default: ON in studio mode, OFF in legacy unless specified)",
    )
    ap.add_argument(
        "--vis-raycast-style",
        choices=("contours", "rays", "fov", "dots"),
        default="contours",
        help="--cmd footstep --vis-style studio: 3D perception display style ('contours'=obstacle surface points+FOV, 'rays'=head laser rays, 'fov'=ground FOV+cluster rings, 'dots'=raw full point cloud)",
    )
    ap.add_argument("--footstep-file", type=Path, default=None,
                    help="--cmd footstep: custom scenario file (.json or text lines 'L|R dx dy dz dpsi T_1 [T_DS [stop]]')")
    ap.add_argument("--footstep-duration", type=float, default=8.0,
                    help="--cmd footstep: duration in seconds per individual footstep profile (default: 8.0)")
    ap.add_argument("--footstep-seq-duration", type=float, default=None,
                    help="--cmd footstep: total duration in seconds for the choreographed 'sequence' profile")
    ap.add_argument("--footstep-path-duration", type=float, default=None,
                    help="--cmd footstep: optional duration cap [s] overriding built-in defaults for path_* profiles")
    ap.add_argument("--footstep-trials", type=int, default=4,
                    help="--cmd footstep: independent trials per profile; trial 0 is nominal, trials 1..N-1 use seeded DR (default: 4)")
    ap.add_argument("--footstep-seed", type=int, default=0,
                    help="--cmd footstep: base RNG seed for multi-trial domain randomization (default: 0)")
    ap.add_argument("--footstep-feedback", choices=("estimator", "oracle"), default="estimator",
                    help="--cmd footstep: 'estimator' (onboard StanceStateEstimator + FootstepGoalSource, default) or "
                         "'oracle' (ground-truth MuJoCo sole reprojection + open-loop phase clock)")
    ap.add_argument("--footstep-dorsal-imu", action=argparse.BooleanOptionalAction, default=False,
                    help="--cmd footstep: toggle simulated 1 kHz left/right ankle-roll-link 6-axis IMU readings (Mode B fusion; default: OFF)")
    ap.add_argument("--footstep-planner", choices=("astar", "hybrid"), default="astar",
                    help="--cmd footstep: planner mode ('astar' default for 100%% backward compat & path-following A* baseline; "
                         "'hybrid' for M4-A Sampler + LandabilityHead + DCM-DCBF QP + A* + Capture-Stop)")
    ap.add_argument("--ego-teacher-npz", type=Path, help="Phase 2 Teacher weights for the hybrid ego planner")
    ap.add_argument(
        "--ego-planner",
        choices=("thin", "legacy"),
        default="thin",
        help="--cmd footstep: ego-vision teacher planner architecture when --ego-teacher-npz is set "
             "('thin' = EgoPathFootstepPlanner with lazy ESDF & analytic guardrail, default; "
             "'legacy' = HybridFootstepPlanner with QP/A*)",
    )
    ap.add_argument("--ego-sensor-dr", action=argparse.BooleanOptionalAction, default=None,
                    help="Toggle simulated head sensor degradation (default: ON for ego_suite, OFF otherwise)")
    ap.add_argument("--footstep-sampler-npz", type=str, default=str(FOOTSTEP_DEFAULT_SAMPLER_NPZ),
                    help=f"--cmd footstep: pure-NumPy FootstepSampler .npz weights (default: {FOOTSTEP_DEFAULT_SAMPLER_NPZ.relative_to(REPO)}; "
                         "use logs/footstep_sampler_s1_v0/sampler_np.npz for Sampler_0 ablation)")
    ap.add_argument("--footstep-landability-npz", type=str, default=str(FOOTSTEP_DEFAULT_LANDABILITY_NPZ),
                    help=f"--cmd footstep: pure-NumPy LandabilityHead .npz weights (default: {FOOTSTEP_DEFAULT_LANDABILITY_NPZ.relative_to(REPO)}; "
                         "pass 'none' or '' to disable for ablation)")
    ap.add_argument("--footstep-async-astar", action="store_true",
                    help="--cmd footstep: enable background async A* thread (deterministically joined via core.close())")
    ap.add_argument("--footstep-ab-compare", action="store_true",
                    help="--cmd footstep: run matched astar vs hybrid A/B benchmark on identical profiles, seeds, and physics conditions")
    ap.add_argument("--footstep-out-json", type=Path, default=None,
                    help="--cmd footstep: explicit output JSON report path (default: deploy_artifacts/reports/sim2sim_footstep_*.json)")
    ap.add_argument("--footstep-record-all", action="store_true",
                    help="--cmd footstep --record-dir: record nominal trial 0 of every evaluated profile (not only 'sequence')")
    ap.add_argument("--footstep-push-time", type=float, default=None,
                    help="--cmd footstep: optional horizontal pelvis velocity impulse time [s]")
    ap.add_argument("--footstep-push-speed", type=float, default=1.0,
                    help="--cmd footstep: horizontal push velocity impulse magnitude [m/s] (default: 1.0)")
    ap.add_argument("--footstep-push-angle", type=float, default=90.0,
                    help="--cmd footstep: horizontal push direction angle [deg] in world XY (default: 90.0)")
    a = ap.parse_args()
    if a.roughness:
        os.environ[ROUGHNESS_ENV] = a.roughness
    if a.friction_patches:
        os.environ[FRICTION_PATCHES_ENV] = a.friction_patches
    if a.vel_check_1khz:
        os.environ[VEL_CHECK_1KHZ_ENV] = "1"
    if a.waist_coupling:
        os.environ[WAIST_COUPLING_ENV] = f"{a.waist_coupling_k},{a.waist_coupling_c}"
    if a.imu_model:
        os.environ[IMU_MODEL_ENV] = "1"
    if a.waist_roll_range is not None or a.waist_roll_damping or a.waist_roll_friction is not None:
        os.environ[WAIST_ROLL_ENV] = waist_roll_env_string(a.waist_roll_range, a.waist_roll_damping, a.waist_roll_friction)
    wc = coupling_from_env()
    wr = waist_roll_from_env()
    imu = imu_model_from_env()
    imus = "_imu" if imu else ""
    # report-name suffix: coupled / waist-roll / IMU-model results never overwrite the plain ones
    wcs = ("" if wc is None else "_wc") + ("" if wr is None else "_wr") + imus
    cmds = set(a.cmd.split(","))
    if imu:
        print(f"  IMU model ON: gyro clipped at +-500 deg/s, gyro-only attitude; reports suffixed {imus}", flush=True)
        if cmds & {"lw", "lw_robust"}:
            raise SystemExit("--cmd lw / lw_robust (locked-vs-unlocked waist) cannot run with --imu-model / SM_IMU_MODEL")
    if wr is not None:
        print(f"  waist roll model ON: {wr} (range in every model, damping/friction in the Unitree models); reports suffixed {wcs}", flush=True)
        if a.lock_waist or cmds & {"lw", "lw_robust"}:
            raise SystemExit("--waist-roll-* / SM_WAIST_ROLL cannot be combined with --lock-waist / --cmd lw")
    if wc is not None:
        print(f"  waist coupling ON: |roll| + k |pitch| <= c with (k, c) = {wc}; reports suffixed {wcs}", flush=True)
        if a.lock_waist:
            raise SystemExit("--waist-coupling / SM_WAIST_COUPLING cannot be combined with --lock-waist")
        if cmds & {"lw", "lw_robust"}:
            raise SystemExit("--cmd lw / lw_robust (locked-vs-unlocked waist) cannot run with --waist-coupling / SM_WAIST_COUPLING")

    def wc_md(md: str) -> str:
        if imu:
            md = "> IMU model ON: gyro clipped at +-500 deg/s per axis, quaternion = gyro-only integration of the clipped gyro (supermimic.deploy.imu_model)\n\n" + md
        if wr is not None:
            md = f"> waist roll model ON: {wr} (supermimic.deploy.waist_roll)\n\n" + md
        return md if wc is None else f"> waist coupling ON: |roll| + {wc[0]} |pitch| <= {wc[1]} (supermimic.deploy.waist_coupling)\n\n" + md

    def wc_check(f: Path, res: dict) -> None:
        if res and res.get("waist_coupling") != (None if wc is None else list(wc)):
            raise SystemExit(f"{f} was written with waist coupling {res.get('waist_coupling')}, this run {wc}; use another --tag")
        if res and res.get("waist_roll") != wr:
            raise SystemExit(f"{f} was written with waist roll {res.get('waist_roll')}, this run {wr}; use another --tag")
        if res and bool(res.get("imu_model", False)) != imu:
            raise SystemExit(f"{f} was written with imu_model {bool(res.get('imu_model', False))}, this run {imu}; use another --tag")

    def mark(res: dict) -> None:  # record the model options in a result json (keys absent = off, as before)
        if wc is not None:
            res["waist_coupling"] = list(wc)
        if wr is not None:
            res["waist_roll"] = wr
        if imu:
            res["imu_model"] = True
    if "standby_report" in cmds:
        res = json.loads(a.standby_json.read_text())
        md = a.standby_json.with_name(a.standby_json.name.replace("sim2sim_", "SIM2SIM_")).with_suffix(".md")
        md.write_text(write_standby_md(res))
        print(md.read_text())
        return
    if "vel" in cmds:
        REPORTS.mkdir(parents=True, exist_ok=True)
        rec_tag = "vel" if a.tag == "clips" else a.tag
        for c in a.ckpt:
            res = vel_gate(
                c,
                cmd_vel_file=a.cmd_vel_file,
                duration_s=a.vel_duration,
                lock=a.lock_waist,
                record_dir=a.record_dir,
                record_tag=rec_tag,
                record_fps=a.record_fps,
                record_width=800 if a.record_width is None else a.record_width,
                record_height=450 if a.record_height is None else a.record_height,
                trials=a.vel_trials,
                workers=a.workers,
                seed=a.vel_seed,
                seq_duration_s=a.vel_seq_duration,
            )
            mark(res)
            f = REPORTS / f"sim2sim_vel_{a.tag}{wcs}_{c}.json"
            f.write_text(json.dumps(strip(res), indent=1))
            print(f"  wrote {f}")
        return
    if "footstep" in cmds:
        REPORTS.mkdir(parents=True, exist_ok=True)
        rec_tag = "footstep" if a.tag == "clips" else a.tag
        for c in a.ckpt:
            if a.footstep_ab_compare:
                res = footstep_ab_compare(
                    c,
                    profiles_filter=a.footstep_profiles,
                    footstep_file=a.footstep_file,
                    duration_s=a.footstep_duration,
                    seq_duration_s=a.footstep_seq_duration,
                    path_suite=bool(
                        a.footstep_path_suite
                        or (a.footstep_profiles is None and a.footstep_file is None and not a.footstep_ego_suite)
                    ),
                    path_duration_s=a.footstep_path_duration,
                    ego_suite=a.footstep_ego_suite,
                    ego_sensor=a.ego_sensor,
                    mid360_upright=a.mid360_upright,
                    event_hold=a.footstep_event_hold,
                    vis_raycast=a.vis_raycast,
                    vis_raycast_style=a.vis_raycast_style,
                    ego_planner=a.ego_planner,
                    sampler_npz=a.footstep_sampler_npz,
                    teacher_npz=a.ego_teacher_npz,
                    sensor_dr=a.ego_sensor_dr,
                    roughness=a.roughness,
                    friction_patches=a.friction_patches,
                    landability_npz=a.footstep_landability_npz,
                    async_astar=a.footstep_async_astar,
                    lock=a.lock_waist,
                    feedback=a.footstep_feedback,
                    dorsal_imu=a.footstep_dorsal_imu,
                    record_dir=a.record_dir,
                    record_tag=rec_tag,
                    record_all=a.footstep_record_all,
                    record_fps=a.record_fps,
                    record_width=a.record_width,
                    record_height=a.record_height,
                    vis_style=a.vis_style,
                    vis_ghosts=a.vis_ghosts,
                    vis_hud=a.vis_hud,
                    vis_camera=a.vis_camera,
                    vis_world_model_npz=a.vis_world_model_npz,
                    vis_wm_every=a.vis_wm_every,
                    vis_save_traj=a.vis_save_traj,
                    vis_title=a.vis_title,
                    trials=a.footstep_trials,
                    workers=a.workers,
                    seed=a.footstep_seed,
                    push_time_s=a.footstep_push_time,
                    push_speed=a.footstep_push_speed,
                    push_angle_deg=a.footstep_push_angle,
                )
                mark(res)
                mark(res["astar"])
                mark(res["hybrid"])
                default_out = REPORTS / f"sim2sim_footstep_ab_{a.tag}{wcs}_{c}.json"
            else:
                res = footstep_gate(
                    c,
                    profiles_filter=a.footstep_profiles,
                    footstep_file=a.footstep_file,
                    duration_s=a.footstep_duration,
                    seq_duration_s=a.footstep_seq_duration,
                    path_suite=a.footstep_path_suite,
                    path_duration_s=a.footstep_path_duration,
                    ego_suite=a.footstep_ego_suite,
                    ego_sensor=a.ego_sensor,
                    mid360_upright=a.mid360_upright,
                    event_hold=a.footstep_event_hold,
                    vis_raycast=a.vis_raycast,
                    vis_raycast_style=a.vis_raycast_style,
                    planner=a.footstep_planner,
                    ego_planner=a.ego_planner,
                    sampler_npz=a.footstep_sampler_npz,
                    teacher_npz=a.ego_teacher_npz,
                    sensor_dr=a.ego_sensor_dr,
                    roughness=a.roughness,
                    friction_patches=a.friction_patches,
                    landability_npz=a.footstep_landability_npz,
                    async_astar=a.footstep_async_astar,
                    lock=a.lock_waist,
                    feedback=a.footstep_feedback,
                    dorsal_imu=a.footstep_dorsal_imu,
                    record_dir=a.record_dir,
                    record_tag=rec_tag,
                    record_all=a.footstep_record_all,
                    record_fps=a.record_fps,
                    record_width=a.record_width,
                    record_height=a.record_height,
                    vis_style=a.vis_style,
                    vis_ghosts=a.vis_ghosts,
                    vis_hud=a.vis_hud,
                    vis_camera=a.vis_camera,
                    vis_world_model_npz=a.vis_world_model_npz,
                    vis_wm_every=a.vis_wm_every,
                    vis_save_traj=a.vis_save_traj,
                    vis_title=a.vis_title,
                    trials=a.footstep_trials,
                    workers=a.workers,
                    seed=a.footstep_seed,
                    push_time_s=a.footstep_push_time,
                    push_speed=a.footstep_push_speed,
                    push_angle_deg=a.footstep_push_angle,
                )
                mark(res)
                default_out = REPORTS / f"sim2sim_footstep_{a.tag}{wcs}_{c}.json"
            if a.footstep_out_json is not None:
                f = a.footstep_out_json if len(a.ckpt) == 1 else a.footstep_out_json.with_name(f"{a.footstep_out_json.stem}_{c}{a.footstep_out_json.suffix}")
                f.parent.mkdir(parents=True, exist_ok=True)
            else:
                f = default_out
            f.write_text(json.dumps(strip(res), indent=1))
            print(f"  wrote {f}")
        return
    if "standby" in cmds:
        REPORTS.mkdir(parents=True, exist_ok=True)
        clips = tuple(a.clips or STANDBY_CLIPS)
        for c in a.ckpt:
            grid = {k: tuple(v) for k, v in (("profiles", a.standby_profiles), ("lat", a.standby_lat), ("kps", a.standby_kps),
                                             ("mass", a.standby_mass), ("fric", a.standby_fric)) if v}
            res = standby_gate(c, clips, a.workers, a.standby_pre_s, a.standby_post_s, a.lock_waist, grid,
                               {"win_s": a.standby_r1x_window_s, "min_s": a.standby_r1x_min_s, "cap_s": a.standby_r1x_cap_s})
            tag = "standby" + ("" if clips == STANDBY_CLIPS and not grid and a.tag == "clips" else f"_{a.tag}") + ("_lw" if a.lock_waist else "") + wcs
            mark(res)
            f = REPORTS / f"sim2sim_{tag}_{c}.json"
            f.write_text(json.dumps(strip(res), indent=1))
            md = REPORTS / f"SIM2SIM_{tag}_{c}.md"
            md.write_text(wc_md(write_standby_md(res)))
            print(f"  wrote {f}\n  wrote {md}")
            print(md.read_text())
        return
    if "all" in cmds:
        cmds = {"g1", "g2", "g3", "g5", "margins", "compare", "report"}
    REPORTS.mkdir(parents=True, exist_ok=True)
    if a.clips:
        for c in a.ckpt:
            f = REPORTS / f"sim2sim_{a.tag}{wcs}_{c}.json"
            res = json.loads(f.read_text()) if f.exists() else {}
            if res.get("clips") not in (None, list(a.clips)):
                raise SystemExit(f"{f} holds clips {res['clips']}; use another --tag")
            wc_check(f, res)
            res = clipset_gates(c, a.clips, a.tag, a.workers, cmds, res)  # G1 refs keep the plain tag (ref_<tag>_<ckpt>_<p>.npz)
            mark(res)
            f.write_text(json.dumps(strip(res), indent=1))
            print(f"  wrote {f}")
            if "report" in cmds and "summary" in res:
                md = REPORTS / f"SIM2SIM_{a.tag}{wcs}_{c}.md"
                md.write_text(wc_md(write_clipset_md(res)))
                print(f"  wrote {md}")
        return

    def path(c):
        return REPORTS / (f"sim2sim_lw{imus}_{c}.json" if a.lock_waist else f"sim2sim{wcs}_{c}.json")

    results = {c: (json.loads(path(c).read_text()) if path(c).exists() else {"ckpt": c}) for c in a.ckpt}
    if wc is not None or wr is not None or imu:
        for c, r in results.items():
            if len(r) > 1:  # an existing result file
                wc_check(path(c), r)
            mark(r)

    def save():
        for c, r in results.items():
            path(c).write_text(json.dumps(strip(r), indent=1))

    if "compare" in cmds:
        cmp = compare_models()
        (REPORTS / "sim2sim_model_compare.json").write_text(json.dumps(strip(cmp), indent=1))
        print(f"  compare: total mass train {cmp['total_mass'][0]:.3f} Unitree {cmp['total_mass'][1]:.3f}; effort mismatch {[j['joint'] for j in cmp['effort_mismatch']]}")
    if "margins" in cmds:
        for c in a.ckpt:
            results[c]["ref_margins"] = ref_margins(c)
        save()
    if "g5" in cmds:
        for c in a.ckpt:
            results[c]["g5"] = g5_gate(c)
            print(f"  G5 {c}: {results[c]['g5']}", flush=True)
        save()
    if "g1" in cmds:
        for c in a.ckpt:
            for key in a.g1 or (list(G1_VARIANTS) if c == REC else ["g1", "g1_noclamp"]):
                results[c][key] = g1_gate(c, {**G1_VARIANTS[key][1], "lock": a.lock_waist})
            save()
    if "g2" in cmds:
        for c, v in g2_all(a.ckpt, a.workers, a.g2, a.lock_waist).items():
            results[c].update(v)
        save()
    if "g3" in cmds:
        for c, v in g3_gate(a.ckpt, a.workers, a.lock_waist).items():
            if v:
                results[c]["g3"] = v
        save()
    for phase in ("nominal", "robust"):
        if ("lw" if phase == "nominal" else "lw_robust") not in cmds:
            continue
        lwf = REPORTS / "sim2sim_lockwaist.json"
        data = json.loads(lwf.read_text()) if lwf.exists() else {}
        res = lw_eval(a.ckpt, a.workers, phase)
        for c in a.ckpt:
            for lock in (False, True):
                k = f"{phase}/{c}/{'locked' if lock else 'unlocked'}"
                data[k] = {"g1": [r for r in res["g1"] if r["ckpt"] == c and r["lock"] == lock],
                           "g2": sorted([r for r in res["g2"] if r["ckpt"] == c and r["lock"] == lock],
                                        key=lambda r: (CLIPS.index(r["clip"]), r["lat"], r["kps"], r["mass"], r["fric"]))}
                for g in ("g1", "g2"):
                    for cl, name in ((SAFE, "SAFE"), (HARDER, "HARDER")):
                        sm = lw_summary(data[k][g], cl)
                        if sm:
                            print(f"  {k} {g} {name}: " + " ".join(f"{kk} {fmt(v)}" for kk, v in sm.items()), flush=True)
        lwf.write_text(json.dumps(strip(data), indent=1))
    if "report" in cmds and a.lock_waist:
        print("  report: not written for --lock-waist (see docs/SIM2SIM.md#sim2sim-evaluation-of-the-waist-locked-g1)")
    elif "report" in cmds:
        cmpf = REPORTS / "sim2sim_model_compare.json"
        allres = {c: json.loads(path(c).read_text()) for c in CKPTS if path(c).exists()}
        md = wc_md(write_md(allres, json.loads(cmpf.read_text()) if cmpf.exists() else None))
        (REPORTS / f"SIM2SIM{wcs}.md").write_text(md)
        print(f"  wrote {REPORTS / f'SIM2SIM{wcs}.md'}")


if __name__ == "__main__":
    main()
