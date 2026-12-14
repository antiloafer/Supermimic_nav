"""Shared helpers for the G1 29-DoF real-robot tools (check_robot.py, g1_runner.py, g1_runner_bridge.py, sim_g1_mujoco.py).

Runs in the deploy venv (python3.10 on the deploy PC, python3.8 on the robot's onboard computer; set up under
$G1_DEPLOY_HOME, default ~/workspace/g1_deploy, activated by $G1_DEPLOY_HOME/env.sh): numpy + unitree_sdk2py (+ mujoco, optional).
No torch. supermimic.deploy.core is imported by adding <repo>/src to sys.path.
"""

from __future__ import annotations

import math
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from supermimic.deploy.core import VelCommandFilterDeploy, project_feasible_vel_np  # noqa: F401

NUM_JOINTS = 29
NUM_MOTORS_HG = 35
DEFAULT_ARTIFACTS = REPO / "deploy_artifacts" / "ckpt_0116000"
DEFAULT_VEL_TABLE = REPO / "deploy_artifacts" / "loco_v1_deploy_table.npz"
DEFAULT_MJCF = REPO / "deploy_artifacts" / "models" / "g1_train_scene.xml"

# ---------------------------------------------------------------------------------------------- waist-locked G1
MODE_MACHINE_FULL = 5
MODE_MACHINE_LOCK_WAIST = 6
LOCKED_WAIST_IDX = (13, 14)  # waist_roll_joint, waist_pitch_joint
WAIST_ACTIVE_Q = 0.02  # rad
LOCK_WAIST_ALLOWED_CLIPS = ("neutral_idle_loop_001__A081", "shoulder_clap_004__A041_M")
LOCK_WAIST_FORBIDDEN_CLIPS = ("wave_R_001__A431", "jog_sideway_045_loop_002__A025", "dance_hiphop_alt_stump_R_fast_001__A318_M")
LOCK_WAIST_STANDBY_ALLOWED_CLIPS: tuple[str, ...] = ()


def waist_locked_values(st, idx=LOCKED_WAIST_IDX) -> str:
    return "  ".join(f"m{i} q={st.q[i]:+.4f} dq={st.dq[i]:+.4f} temp={'/'.join(str(int(x)) for x in st.temp[i])} "
                     f"mstat=0x{int(st.motorstate[i]):x}" for i in idx)


def waist_active(st, idx=LOCKED_WAIST_IDX) -> str | None:
    """None if motors 13/14 look absent/locked (|q| <= WAIST_ACTIVE_Q, temperature 0), else a description."""
    bad = [i for i in idx if not np.isfinite(st.q[i]) or abs(st.q[i]) > WAIST_ACTIVE_Q or np.any(st.temp[i] != 0)]
    return None if not bad else waist_locked_values(st, bad)


def lock_waist_clip_check(clip_paths, allow_file=None, i_know=()) -> list[str]:
    """--lock-waist clip gate. Returns printable notes; raises SystemExit for a clip that is not allowed."""
    allowed = set(LOCK_WAIST_ALLOWED_CLIPS)
    src = "built-in list"
    if allow_file is not None:
        allowed = {ln.split("#")[0].strip() for ln in Path(allow_file).read_text().splitlines()} - {""}
        src = f"allow file {allow_file}"
    notes = []
    for p in clip_paths:
        name = Path(p).stem
        if name in LOCK_WAIST_FORBIDDEN_CLIPS:
            raise SystemExit(f"REFUSED: clip {name} is a HARDER clip and is never run with --lock-waist (sim2sim: falls / tilt "
                             "aborts on the waist-locked model). There is no override.")
        if name in allowed:
            notes.append(f"{name}: allowed ({src})")
        elif name in i_know:
            notes.append(f"{name}: NOT on the lock-waist allow list, accepted because of --i-know-clip "
                         "(sim2sim: tilt margin ~3 deg to the 20 deg abort)")
        else:
            raise SystemExit(f"REFUSED: clip {name} is not on the --lock-waist allow list ({src}: {sorted(allowed)}). Pass "
                             f"--i-know-clip {name} only with explicit approval (docs/DEPLOY_G1.md#waist-locked-g1-mode_machine--6).")
    return notes


# ---------------------------------------------------------------------------------------------- buttons & analog sticks
BUTTON_BITS = {
    "R1": 0, "L1": 1, "start": 2, "select": 3, "R2": 4, "L2": 5, "F1": 6, "F2": 7,
    "A": 8, "B": 9, "X": 10, "Y": 11, "up": 12, "right": 13, "down": 14, "left": 15,
}
STICK_DEADZONE_DEFAULT = 0.08


def remote_keys(wireless_remote) -> int:
    return int(wireless_remote[2]) | (int(wireless_remote[3]) << 8)


def remote_axes(wireless_remote) -> dict[str, float]:
    """Unpack the 5 IEEE-754 float32 analog axes ``(lx, rx, ry, l2, ly)`` from ``wireless_remote[4:24]``
    (Unitree ``xRockerBtnDataStruct`` layout; ``g1_bridge_shm.h:40`` copies all 40 bytes into ``G1BSnap``)."""
    raw = bytes(int(x) & 0xFF for x in wireless_remote[4:24]) if not isinstance(wireless_remote, (bytes, bytearray)) else bytes(wireless_remote[4:24])
    if len(raw) < 20:
        raw = bytes(wireless_remote)
        if len(raw) == 20:
            pass
        else:
            return {"lx": 0.0, "rx": 0.0, "ry": 0.0, "l2": 0.0, "ly": 0.0}
    lx, rx, ry, l2, ly = struct.unpack_from("<5f", raw, 0)
    clean = lambda v: float(np.clip(v, -1.0, 1.0)) if math.isfinite(v) else 0.0
    return {"lx": clean(lx), "rx": clean(rx), "ry": clean(ry), "l2": clean(l2), "ly": clean(ly)}


def pack_remote_axes(
    wireless_remote,
    *,
    lx: float = 0.0,
    rx: float = 0.0,
    ry: float = 0.0,
    l2: float = 0.0,
    ly: float = 0.0,
) -> None:
    """Pack float32 analog stick axes ``(lx, rx, ry, l2, ly)`` into ``wireless_remote[4:24]`` in place."""
    buf = struct.pack("<5f", float(lx), float(rx), float(ry), float(l2), float(ly))
    for i, b in enumerate(buf):
        wireless_remote[4 + i] = int(b)


def sticks_from_cmd_vel(
    vx: float,
    vy: float,
    wz: float,
    vx_pos: float = 1.40,
    vx_neg: float = 0.80,
    vy_max: float = 0.60,
    wz_max: float = 1.60,
    deadzone: float = STICK_DEADZONE_DEFAULT,
) -> tuple[float, float, float]:
    """Inverse mapping from desired ``(vx, vy, wz)`` to Unitree remote ``(lx, rx, ly)`` sticks (for ``sim_g1_mujoco``)."""
    def inv_dz(val: float, lim: float) -> float:
        if abs(val) < 1e-6 or lim <= 0.0:
            return 0.0
        u = min(1.0, abs(val) / lim)
        s = deadzone + u * (1.0 - deadzone)
        return math.copysign(min(1.0, s), val)

    ly = inv_dz(vx, vx_pos if vx >= 0.0 else vx_neg)
    lx = inv_dz(-vy, vy_max)
    rx = inv_dz(-wz, wz_max)
    return lx, rx, ly


def sticks_neutral(axes_or_wr, deadzone: float = STICK_DEADZONE_DEFAULT) -> tuple[bool, float]:
    """Return ``(is_neutral, max_abs_deflection)`` for the ``R1+X`` neutral-stick start gate."""
    ax = axes_or_wr if isinstance(axes_or_wr, dict) else remote_axes(axes_or_wr)
    m = max(abs(ax["lx"]), abs(ax["ly"]), abs(ax["rx"]), abs(ax["ry"]))
    return m < deadzone, float(m)


def _apply_deadzone(u: float, dz: float) -> float:
    if abs(u) <= dz:
        return 0.0
    return math.copysign((abs(u) - dz) / max(1.0 - dz, 1e-6), u)


def raw_vel_from_sticks(
    axes_or_wr,
    deadzone: float = STICK_DEADZONE_DEFAULT,
    vx_pos: float = 1.40,
    vx_neg: float = 0.80,
    vy_max: float = 0.60,
    wz_max: float = 1.60,
) -> np.ndarray:
    """Map Unitree remote sticks ``(ly -> +vx, -lx -> +vy, -rx -> +wz)`` with deadzone and ``Pi_F`` projection."""
    ax = axes_or_wr if isinstance(axes_or_wr, dict) else remote_axes(axes_or_wr)
    uy = _apply_deadzone(ax["ly"], deadzone)
    ux = _apply_deadzone(-ax["lx"], deadzone)
    uw = _apply_deadzone(-ax["rx"], deadzone)
    vx = uy * (vx_pos if uy >= 0.0 else vx_neg)
    vy = ux * vy_max
    wz = uw * wz_max
    return project_feasible_vel_np(np.array([vx, vy, wz], dtype=np.float64))


def pressed(keys: int) -> list[str]:
    return [n for n, b in BUTTON_BITS.items() if keys >> b & 1]


def combo_mask(*names: str) -> int:
    m = 0
    for n in names:
        m |= 1 << BUTTON_BITS[n]
    return m


def keys_from_names(names) -> tuple[int, int]:
    """(wireless_remote[2], wireless_remote[3]) for a set of button names (used by the sim to inject presses)."""
    k = combo_mask(*names) if names else 0
    return k & 0xFF, (k >> 8) & 0xFF


class ComboEdge:
    """Edge-triggered combo detector: fires once when all buttons of the combo become pressed together."""

    def __init__(self, combos: dict[str, int]):
        self.combos = combos
        self.prev = 0

    def update(self, keys: int) -> list[str]:
        fired = [name for name, m in self.combos.items() if (keys & m) == m and (self.prev & m) != m]
        self.prev = keys
        return fired


class ComboDebounce:
    """Debounced combo detector for the runner."""

    def __init__(self, combos: dict[str, int], stable_n: int = 3, release_s: float = 0.1, no_arm=("damp",)):
        self.combos, self.stable_n, self.release_s, self.no_arm = combos, stable_n, release_s, set(no_arm)
        self.cand, self.cand_n = None, 0
        self.armed = {k: False for k in combos}
        self.released_t = {k: None for k in combos}
        self.last_fire = {k: -1e9 for k in combos}

    def update(self, keys: int, t: float) -> list[str]:
        if keys == self.cand:
            self.cand_n += 1
        else:
            self.cand, self.cand_n = keys, 1
        if self.cand_n < self.stable_n:
            return []
        fired = []
        for name, m in self.combos.items():
            if (keys & m) == m:
                self.released_t[name] = None
                if name in self.no_arm:
                    if t - self.last_fire[name] >= self.release_s:
                        fired.append(name)
                        self.last_fire[name] = t
                elif self.armed[name]:
                    fired.append(name)
                    self.armed[name] = False
            else:
                if self.released_t[name] is None:
                    self.released_t[name] = t
                if t - self.released_t[name] >= self.release_s:
                    self.armed[name] = True
        return fired


# ---------------------------------------------------------------------------------------------- state
@dataclass
class G1State:
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    temp: np.ndarray
    gyro: np.ndarray
    quat: np.ndarray  # w, x, y, z
    acc: np.ndarray
    rpy: np.ndarray
    tick: int
    mode_machine: int
    mode_pr: int
    keys: int
    motorstate: np.ndarray
    axes: dict[str, float] = field(default_factory=lambda: {"lx": 0.0, "rx": 0.0, "ry": 0.0, "l2": 0.0, "ly": 0.0})


def extract_state(msg) -> G1State:
    ms = msg.motor_state
    q = np.fromiter((ms[i].q for i in range(NUM_JOINTS)), float, NUM_JOINTS)
    dq = np.fromiter((ms[i].dq for i in range(NUM_JOINTS)), float, NUM_JOINTS)
    tau = np.fromiter((ms[i].tau_est for i in range(NUM_JOINTS)), float, NUM_JOINTS)
    temp = np.array([list(ms[i].temperature) for i in range(NUM_JOINTS)], dtype=float)
    mstat = np.fromiter((ms[i].motorstate for i in range(NUM_JOINTS)), np.int64, NUM_JOINTS)
    imu = msg.imu_state
    return G1State(
        q=q, dq=dq, tau=tau, temp=temp,
        gyro=np.asarray(imu.gyroscope, float), quat=np.asarray(imu.quaternion, float),
        acc=np.asarray(imu.accelerometer, float), rpy=np.asarray(imu.rpy, float),
        tick=int(msg.tick), mode_machine=int(msg.mode_machine), mode_pr=int(msg.mode_pr),
        keys=remote_keys(msg.wireless_remote), motorstate=mstat,
        axes=remote_axes(msg.wireless_remote),
    )


def check_motion_mode(timeout: float = 2.0):
    """READ-ONLY query of Unitree's motion switcher service (MotionSwitcherClient.CheckMode, api 1001)."""
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

    c = MotionSwitcherClient()
    c.SetTimeout(timeout)
    c.Init()
    code, res = c.CheckMode()
    name = res.get("name") if isinstance(res, dict) else None
    return code, name, res


def init_dds(domain: int, iface: str | None):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    ChannelFactoryInitialize(domain, iface) if iface else ChannelFactoryInitialize(domain)


# ---------------------------------------------------------------------------------------------- sign hints
def sign_hints(cfg, mjcf: Path = DEFAULT_MJCF) -> dict[str, str]:
    """Human-readable 'what does +q do' per joint, from the training MJCF at the q0 pose."""
    try:
        import mujoco
    except Exception:  # noqa: BLE001
        return {}
    try:
        m = mujoco.MjModel.from_xml_path(str(mjcf))
    except Exception as e:  # noqa: BLE001
        print(f"[sign] cannot load {mjcf}: {e}")
        return {}
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0  # identity pelvis orientation
    names = {}
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        names[nm.split("/")[-1]] = j
    for i, jn in enumerate(cfg.joint_names):
        d.qpos[m.jnt_qposadr[names[jn]]] = cfg.default_joint_pos[i]
    mujoco.mj_forward(m, d)
    words = {0: ("forward", "backward"), 1: ("to robot-left", "to robot-right"), 2: ("up", "down")}
    out = {}
    for jn in cfg.joint_names:
        j = names[jn]
        axis, anchor = d.xaxis[j].copy(), d.xanchor[j].copy()
        b = m.jnt_bodyid[j]
        geoms = [g for g in range(m.ngeom) if _is_desc(m, m.geom_bodyid[g], b)]
        lever = lambda g, ax_cur=axis, anc_cur=anchor: np.linalg.norm(np.cross(ax_cur, d.geom_xpos[g] - anc_cur))
        tip = max(geoms, key=lever)
        tip_name = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[tip]) or "").split("/")[-1]
        tip_name = f"farthest point of {tip_name}"
        v = np.cross(axis, d.geom_xpos[tip] - anchor)
        order = np.argsort(-np.abs(v))
        parts = [words[k][0] if v[k] > 0 else words[k][1] for k in order[:2] if abs(v[k]) > 0.25 * np.abs(v).max()]
        ax = " ".join(f"{a:+.2f}" for a in axis)
        sgn = lambda k, ax_cur=axis: 1 if ax_cur[k] > 0 else -1
        rot = ""
        if abs(axis[2]) > 0.8:
            rot = " (yaw: CCW seen from above, link turns to robot-left)" if sgn(2) > 0 else " (yaw: CW seen from above)"
        elif abs(axis[1]) > 0.8:
            rot = " (pitch: link's front edge goes DOWN, back edge up)" if sgn(1) > 0 else " (pitch: front edge goes UP)"
        elif abs(axis[0]) > 0.8:
            rot = " (roll: link's LEFT side goes UP, right side down)" if sgn(0) > 0 else " (roll: left side goes DOWN)"
        out[jn] = f"axis(pelvis)=[{ax}]{rot}; +q moves {tip_name} {' & '.join(parts)}"
    return out


def _is_desc(m, k: int, b: int) -> bool:
    while k > 0:
        if k == b:
            return True
        k = m.body_parentid[k]
    return False


def now() -> float:
    return time.monotonic()


# ---------------------------------------------------------------------------------------------- MuJoCo sim2sim roughness & tribology helpers
ROUGHNESS_PROFILES = ("flat", "uniform_4mm", "uniform_8mm", "seams_6mm")
FRICTION_PATCH_MODES = ("none", "checker", "split_025_120")


def parse_cmd_vel_schedule(txt: str) -> list[tuple[float, float, float, float]]:
    """Parse ``--cmd-vel-file`` text: lines of ``vx vy wz`` (at t=0) or ``t vx vy wz``."""
    rows: list[tuple[float, float, float, float]] = []
    for ln in txt.splitlines():
        parts = ln.split("#")[0].strip().split()
        if len(parts) == 3:
            rows.append((0.0, float(parts[0]), float(parts[1]), float(parts[2])))
        elif len(parts) >= 4:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
    rows.sort(key=lambda r: r[0])
    return rows


def eval_cmd_vel_schedule(rows: list[tuple[float, float, float, float]], t: float) -> tuple[float, float, float]:
    """Piecewise-constant lookup of ``(vx, vy, wz)`` at sim time ``t``."""
    if not rows:
        return 0.0, 0.0, 0.0
    cur = rows[0][1:]
    for rt, vx, vy, wz in rows:
        if t >= rt:
            cur = (vx, vy, wz)
        else:
            break
    return cur


def apply_mjcf_roughness_and_condim6(
    spec,
    roughness: str = "flat",
    enable_condim6: bool = False,
    seed: int = 0,
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    half_x: float = 4.0,
    half_y: float = 4.0,
):
    """Add millimeter-scale surface roughness heightfield / tile seams and/or 6D elliptic foot contacts to an ``MjSpec``."""
    import mujoco

    if enable_condim6:
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 5.0
        for g in spec.geoms:
            bname = (getattr(g.parent, "name", "") or "").split("/")[-1]
            gname = (g.name or "").split("/")[-1]
            if ("foot" in gname or "ankle_roll" in bname) and (g.contype or g.conaffinity):
                g.condim = 6

    if roughness == "flat":
        return spec
    if roughness not in ROUGHNESS_PROFILES:
        raise ValueError(f"unknown roughness profile {roughness!r}; expected {ROUGHNESS_PROFILES}")

    rng = np.random.default_rng(seed)
    hx = max(0.5, float(half_x))
    hy = max(0.5, float(half_y))
    cx0 = float(center_xy[0])
    cy0 = float(center_xy[1])
    ncol = max(16, round(2.0 * hx / 0.05))
    nrow = max(16, round(2.0 * hy / 0.05))
    if roughness in ("uniform_4mm", "uniform_8mm"):
        amp = 0.004 if roughness == "uniform_4mm" else 0.008
        raw = rng.uniform(-amp, amp, size=(nrow, ncol)).astype(np.float32)
        elev = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-6)
        max_h = max(float(raw.max() - raw.min()), 0.001)
        z_off = float(raw.min())
    else:  # seams_6mm: crisp 6 mm raised/recessed tile grid with 2 cm grout seams every 0.50 m
        xs = np.linspace(cx0 - hx, cx0 + hx, ncol)
        ys = np.linspace(cy0 - hy, cy0 + hy, nrow)
        xx, yy = np.meshgrid(xs, ys)
        seam = (np.abs((xx % 0.50) - 0.25) < 0.02) | (np.abs((yy % 0.50) - 0.25) < 0.02)
        tile_ix = np.floor((xx - (cx0 - hx)) / 0.50).astype(int)
        tile_iy = np.floor((yy - (cy0 - hy)) / 0.50).astype(int)
        alt = ((tile_ix + tile_iy) % 2) * 0.004 - 0.002
        raw = np.where(seam, -0.004, alt + 0.002).astype(np.float32)
        elev = (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-6)
        max_h = max(float(raw.max() - raw.min()), 0.001)
        z_off = float(raw.min())

    hf = spec.add_hfield(
        name=f"sm_rough_{roughness}",
        size=[hx, hy, max_h, 0.05],
        nrow=nrow,
        ncol=ncol,
        userdata=elev.flatten().tolist(),
    )
    spec.worldbody.add_geom(
        name=f"sm_rough_geom_{roughness}",
        type=mujoco.mjtGeom.mjGEOM_HFIELD,
        hfieldname=hf.name,
        pos=[cx0, cy0, z_off],
        group=4,
        contype=1,
        conaffinity=1,
    )
    return spec


class StepFrictionPatcher:
    """Per-step spatial friction updater for CPU MuJoCo (``sim_g1_mujoco.py`` & ``sim2sim.py``)."""

    def __init__(self, model, mode: str = "none", r_eff: float = 0.025):
        import mujoco

        self.m = model
        self.mode = mode
        self.r_eff = float(r_eff)
        self.left_geoms: list[int] = []
        self.right_geoms: list[int] = []
        self.floor_geoms: list[int] = []
        self.left_body = -1
        self.right_body = -1
        for b in range(model.nbody):
            bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").split("/")[-1]
            if bn == "left_ankle_roll_link":
                self.left_body = b
            elif bn == "right_ankle_roll_link":
                self.right_body = b
        for g in range(model.ngeom):
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            bid = int(model.geom_bodyid[g])
            bn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "").split("/")[-1]
            gn = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").split("/")[-1]
            if "left_foot" in gn or bn == "left_ankle_roll_link":
                self.left_geoms.append(g)
            elif "right_foot" in gn or bn == "right_ankle_roll_link":
                self.right_geoms.append(g)
            elif bid == 0 and not gn.startswith("ego_obs_"):
                self.floor_geoms.append(g)
        if self.mode != "none":
            # Ensure floor geoms do not dominate MuJoCo's max-friction rule when priority==0 on both.
            for g in self.floor_geoms:
                model.geom_friction[g, 0] = 0.01
                model.geom_friction[g, 1] = 0.0001

    def mu_at(self, x: float, y: float) -> float:
        if self.mode == "checker":
            ix, iy = math.floor(x / 0.80), math.floor(y / 0.80)
            return 0.30 if ((ix + iy) % 2) else 1.15
        if self.mode == "split_025_120":
            # Lateral split near origin (y < 0 -> 0.25, y >= 0 -> 1.20) transitioning to slick forward slab at x >= 0.40 m
            if x >= 0.40 or y < 0.0:
                return 0.25
            return 1.20
        return 0.80

    def step(self, data) -> tuple[float, float]:
        if self.mode == "none" or self.left_body < 0 or self.right_body < 0:
            return 0.0, 0.0
        xl, yl = float(data.xpos[self.left_body, 0]), float(data.xpos[self.left_body, 1])
        xr, yr = float(data.xpos[self.right_body, 0]), float(data.xpos[self.right_body, 1])
        mu_l, mu_r = self.mu_at(xl, yl), self.mu_at(xr, yr)
        for g in self.left_geoms:
            self.m.geom_friction[g, 0] = mu_l
            self.m.geom_friction[g, 1] = self.r_eff * mu_l
        for g in self.right_geoms:
            self.m.geom_friction[g, 0] = mu_r
            self.m.geom_friction[g, 1] = self.r_eff * mu_r
        return mu_l, mu_r

