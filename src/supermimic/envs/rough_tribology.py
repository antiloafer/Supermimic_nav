"""Surface roughness & contact tribology physical modeling for V1 omnidirectional walking.

Addresses both physical dimensions of flat-ground surface roughness:
  1. Contact tribology randomization:
     - Upgrades all 14 foot collision capsules (``left/right_foot[1-7]_collision``) to ``condim=6``
       with elliptic friction cones (``mjCONE_ELLIPTIC``, ``impratio=5.0``) so torsional spin
       friction (``friction[1]``) and rolling friction (``friction[2]``) are physically active.
     - ``SpatialFootTribology`` (step + reset event): procedural per-env 2D tribology field
       supporting 50% uniform floors (``mu_slide in [0.20, 1.35]``), 30% spatial grid tiles
       (``0.5-1.8 m``), and 20% adversarial split-mu boundaries (``~1.20 -> ~0.22``), with
       physically coupled torsional friction ``mu_torsion = r_eff * mu_slide``
       (``r_eff in [0.015, 0.038] m``) and rolling friction ``[5e-5, 6e-4] m``, evaluated and
       written independently for left vs right foot capsules every policy step.
     - ``foot_contact_impedance``: contact stiffness/restitution DR on ``geom_solref``
       (``timeconst in [0.010, 0.035] s``, ``dampratio in [0.65, 1.35]``) and ``geom_solimp``.
  2. Micro-topographical flat-ground roughness (``+-2 mm`` to ``+-8 mm``):
     - ``build_flat_roughness_terrain_cfg``: 20% smooth flat plane, 35% uniform micro-roughness
       heightfield (``+-8 mm``), 25% Perlin undulations (``+-8 mm``), and 20% discrete tile
       seams / threshold lips (``2-7 mm``), paired with ``+9 mm`` reset Z-clearance.
     - ``foot_micro_geometry_dr``: per-capsule independent Z micro-offsets (``+-2.5 mm``) and
       contact-normal RPY perturbations (``+-0.025 rad``).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfRandomUniformTerrainCfg,
    TerrainEntityCfg,
    TerrainGeneratorCfg,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

FOOT_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"
FEET_GROUND_CONTACT_SENSOR_NAME = "feet_ground_contact"
RESET_Z_CLEARANCE_M = 0.009
ROUGHNESS_CLEARANCE_MARGIN_M = 0.002


def compute_roughness_reset_z_clearance(
    max_roughness_m: float,
    base_offset_m: float = RESET_Z_CLEARANCE_M,
) -> float:
    """Return reset Z-clearance preserving at least ``max(base_offset_m, max_roughness_m + 0.002)``."""
    return float(max(float(base_offset_m), max(0.0, float(max_roughness_m)) + ROUGHNESS_CLEARANCE_MARGIN_M))


def build_feet_ground_contact_sensor_cfg(
    name: str = FEET_GROUND_CONTACT_SENSOR_NAME,
    entity_name: str = "robot",
    terrain_body_name: str = "terrain",
) -> ContactSensorCfg:
    """Build native MuJoCo ``mjSENS_CONTACT`` sensor tracking left/right foot-ground contacts."""
    return ContactSensorCfg(
        name=name,
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity=entity_name,
        ),
        secondary=ContactMatch(mode="body", pattern=terrain_body_name),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )


class FootGroundContactTracker:
    """Zero-sync GPU tracker populating ``env._sm_foot_contacts`` ``(num_envs, 2)`` ``[L, R]`` in ``{0.0, 1.0}``.

    Reads directly from MuJoCo Warp's live ``sensordata`` views bound to the native
    ``feet_ground_contact`` ``ContactSensor`` (bypassing ``Sensor.data``'s per-step cache so
    post-``sim.forward()`` refreshes observe fresh contacts with zero GPU->CPU sync).
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.env = env
        self.sensor_name: str = str(p.get("sensor_name", FEET_GROUND_CONTACT_SENSOR_NAME))
        self.sensor = env.scene[self.sensor_name]
        n, dev = int(env.num_envs), env.device

        pnames = list(getattr(self.sensor, "primary_names", ()))
        left_idx = next((i for i, nm in enumerate(pnames) if "left" in nm), None)
        right_idx = next((i for i, nm in enumerate(pnames) if "right" in nm), None)
        if left_idx is None or right_idx is None:
            raise ValueError(
                f"FootGroundContactTracker expected left & right primary names on sensor {self.sensor_name!r}, got {pnames}"
            )
        self.left_idx: int = int(left_idx)
        self.right_idx: int = int(right_idx)
        self.num_slots: int = int(getattr(getattr(self.sensor, "cfg", None), "num_slots", 1))

        self._left_view: torch.Tensor | None = None
        self._right_view: torch.Tensor | None = None
        sim = getattr(env, "sim", None)
        mj_model = getattr(sim, "mj_model", None)
        sim_data = getattr(sim, "data", None)
        sensordata = getattr(sim_data, "sensordata", None)
        if mj_model is not None and sensordata is not None:
            l_s = mj_model.sensor(f"{self.sensor_name}_{pnames[self.left_idx]}_found")
            r_s = mj_model.sensor(f"{self.sensor_name}_{pnames[self.right_idx]}_found")
            l_adr, l_dim = int(l_s.adr[0]), int(l_s.dim[0])
            r_adr, r_dim = int(r_s.adr[0]), int(r_s.dim[0])
            self._left_view = sensordata[:, l_adr : l_adr + l_dim]
            self._right_view = sensordata[:, r_adr : r_adr + r_dim]

        self.contacts = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        env._sm_foot_contacts = self.contacts
        env._sm_foot_contact_tracker = self

    def _read_found_lr(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._left_view is not None and self._right_view is not None:
            lv = self._left_view[:, 0] if self._left_view.shape[-1] == 1 else self._left_view.amax(dim=-1)
            rv = self._right_view[:, 0] if self._right_view.shape[-1] == 1 else self._right_view.amax(dim=-1)
            return lv, rv
        extract = getattr(self.sensor, "_extract_sensor_data", None)
        cdata = extract() if callable(extract) else self.sensor.data
        found = cdata.found
        if found is None:
            z = torch.zeros(self.contacts.shape[0], dtype=torch.float32, device=self.contacts.device)
            return z, z
        if self.num_slots > 1:
            found = found.view(found.shape[0], -1, self.num_slots).amax(dim=-1)
        return found[:, self.left_idx], found[:, self.right_idx]

    def update(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Refresh ``env._sm_foot_contacts`` from live MuJoCo foot-ground contact counts (zero CPU sync)."""
        found_l, found_r = self._read_found_lr()
        dev = self.contacts.device
        if env_ids is None:
            self.contacts[:, 0] = (found_l > 0.0).to(device=dev, dtype=torch.float32)
            self.contacts[:, 1] = (found_r > 0.0).to(device=dev, dtype=torch.float32)
        else:
            ids = env_ids.to(device=dev, dtype=torch.long)
            if ids.numel() > 0:
                self.contacts[ids, 0] = (found_l[ids] > 0.0).to(device=dev, dtype=torch.float32)
                self.contacts[ids, 1] = (found_r[ids] > 0.0).to(device=dev, dtype=torch.float32)
        self.env._sm_foot_contacts = self.contacts
        return self.contacts

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.contacts.zero_()
        else:
            ids = env_ids.to(device=self.contacts.device, dtype=torch.long)
            if ids.numel() > 0:
                self.contacts[ids] = 0.0
        self.env._sm_foot_contacts = self.contacts

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **_) -> None:
        self.update(env_ids)


def apply_foot_elliptic_condim6(
    spec: mujoco.MjSpec,
    foot_geom_regex: str = FOOT_GEOM_REGEX,
    impratio: float = 5.0,
    set_option: bool = True,
) -> mujoco.MjSpec:
    """Enable 6D frictional contacts (sliding + torsional spin + rolling) and elliptic friction cone on G1 feet."""
    pat = re.compile(foot_geom_regex)
    if set_option:
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = float(impratio)
    matched = 0
    for g in spec.geoms:
        short = (g.name or "").split("/")[-1]
        if pat.match(short):
            g.condim = 6
            matched += 1
    if matched == 0:
        raise ValueError(f"apply_foot_elliptic_condim6: no geoms in MjSpec matched {foot_geom_regex!r}")
    return spec


def _tile_hash01(ix: torch.Tensor, iy: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Fast deterministic vectorized integer hash mapping 2D grid cell (ix, iy, seed) -> [0, 1]."""
    h = (ix * 73856093) ^ (iy * 19349663) ^ (seed * 83492791)
    h = ((h >> 13) ^ h) * 1274126177
    u = (h & 0xFFFF).to(torch.float32) / 65535.0
    return u


@requires_model_fields("geom_friction")
class SpatialFootTribology:
    """Per-env procedural 2D tribology manager updating left and right foot capsules independently.

    Modes per episode:
      * 0 (50%): Uniform floor with ``mu_slide ~ U[0.20, 1.35]``.
      * 1 (30%): Spatial 2D grid tiles of size ``L ~ U[0.5, 1.8] m`` with per-tile ``mu_slide ~ U[0.20, 1.35]``.
      * 2 (20%): Adversarial split-mu boundary separating high-mu (``~1.20``) from low-mu (``~0.22``) half-planes
                 (covers both lateral left/right foot split-mu and mid-stride forward slick-tile transitions).

    Exposes ``mu_slide_L``, ``mu_slide_R``, ``mu_torsion_L``, ``mu_torsion_R``, ``solref_tc``, and ``roughness_amp``
    as ``(num_envs,)`` GPU tensors for ``SimContext`` (privileged WM/Critic context only; never seen by Actor).
    """

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        p = cfg.params
        self.env = env
        self.entity_name = p.get("entity_name", "robot")
        self.robot = env.scene[self.entity_name]
        n, dev = env.num_envs, env.device

        foot_regex = p.get("foot_geom_regex", FOOT_GEOM_REGEX)
        local_ids, names = self.robot.find_geoms(foot_regex)
        left_local = [lid for lid, nm in zip(local_ids, names) if "left_foot" in nm]
        right_local = [lid for lid, nm in zip(local_ids, names) if "right_foot" in nm]
        if not left_local or not right_local:
            raise ValueError(f"SpatialFootTribology expected left & right foot geoms for {foot_regex!r}, got {names}")
        self.left_geom_ids = self.robot.indexing.geom_ids[left_local].to(device=dev, dtype=torch.long)
        self.right_geom_ids = self.robot.indexing.geom_ids[right_local].to(device=dev, dtype=torch.long)

        bnames = [nm.split("/")[-1] for nm in self.robot.body_names]
        self.left_ankle_idx = bnames.index("left_ankle_roll_link")
        self.right_ankle_idx = bnames.index("right_ankle_roll_link")

        self.mu_range: tuple[float, float] = tuple(float(x) for x in p.get("mu_range", (0.20, 1.35)))  # type: ignore[assignment]
        self.r_eff_range: tuple[float, float] = tuple(float(x) for x in p.get("r_eff_range", (0.015, 0.038)))  # type: ignore[assignment]
        self.mu_roll_range: tuple[float, float] = tuple(float(x) for x in p.get("mu_roll_range", (5e-5, 6e-4)))  # type: ignore[assignment]
        self.tile_size_range: tuple[float, float] = tuple(float(x) for x in p.get("tile_size_range", (0.50, 1.80)))  # type: ignore[assignment]
        self.split_high_range: tuple[float, float] = tuple(float(x) for x in p.get("split_high_range", (1.05, 1.35)))  # type: ignore[assignment]
        self.split_low_range: tuple[float, float] = tuple(float(x) for x in p.get("split_low_range", (0.20, 0.28)))  # type: ignore[assignment]
        probs = p.get("mode_probs", (0.50, 0.30, 0.20))
        self.p_uniform = float(probs[0])
        self.p_tiles = float(probs[0] + probs[1])
        self.max_roughness_m = float(p.get("max_roughness_m", 0.008))

        # Per-env procedural map parameters.
        self.mode = torch.zeros(n, dtype=torch.long, device=dev)
        self.mu_base = torch.full((n,), 0.75, dtype=torch.float32, device=dev)
        self.mu_high = torch.full((n,), 1.20, dtype=torch.float32, device=dev)
        self.mu_low = torch.full((n,), 0.22, dtype=torch.float32, device=dev)
        self.tile_size = torch.ones(n, dtype=torch.float32, device=dev)
        self.tile_phase = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self.tile_seed = torch.zeros(n, dtype=torch.long, device=dev)
        self.split_normal = torch.zeros((n, 2), dtype=torch.float32, device=dev)
        self.split_normal[:, 0] = 1.0
        self.split_offset = torch.zeros(n, dtype=torch.float32, device=dev)
        self.r_eff_L = torch.full((n,), 0.025, dtype=torch.float32, device=dev)
        self.r_eff_R = torch.full((n,), 0.025, dtype=torch.float32, device=dev)
        self.mu_roll_L = torch.full((n,), 2e-4, dtype=torch.float32, device=dev)
        self.mu_roll_R = torch.full((n,), 2e-4, dtype=torch.float32, device=dev)

        # Exposed state for SimContext.
        self.mu_slide_L = torch.full((n,), 0.75, dtype=torch.float32, device=dev)
        self.mu_slide_R = torch.full((n,), 0.75, dtype=torch.float32, device=dev)
        self.mu_torsion_L = self.r_eff_L * self.mu_slide_L
        self.mu_torsion_R = self.r_eff_R * self.mu_slide_R
        self.solref_tc = torch.full((n,), 0.020, dtype=torch.float32, device=dev)
        self.roughness_amp = self._init_terrain_roughness_amp()

        env._sm_tribology = self

    def _init_terrain_roughness_amp(self) -> torch.Tensor:
        n, dev = self.env.num_envs, self.env.device
        terrain = getattr(self.env.scene, "terrain", None)
        if terrain is None or getattr(terrain.cfg, "terrain_type", "plane") != "generator":
            return torch.zeros(n, dtype=torch.float32, device=dev)
        gen_cfg = terrain.cfg.terrain_generator
        if gen_cfg is None or not hasattr(terrain, "terrain_types") or not hasattr(terrain, "terrain_levels"):
            return torch.full((n,), 0.5 * self.max_roughness_m, dtype=torch.float32, device=dev)
        # First 20% of columns correspond to BoxFlatTerrainCfg (smooth 0 mm); remaining columns scale up to max_roughness_m.
        num_cols = max(int(gen_cfg.num_cols), 1)
        num_rows = max(int(gen_cfg.num_rows), 1)
        flat_cols = int(round(0.20 * num_cols))
        col = terrain.terrain_types.to(device=dev, dtype=torch.long)
        row = terrain.terrain_levels.to(device=dev, dtype=torch.float32)
        level_frac = (row + 1.0) / float(num_rows)
        amp = torch.where(col < flat_cols, torch.zeros_like(level_frac), level_frac * self.max_roughness_m)
        return amp

    def set_mu_range(self, lo: float, hi: float) -> None:
        """Curriculum hook to widen/narrow sliding friction bounds online."""
        self.mu_range = (float(lo), float(hi))

    def set_curriculum_stage(self, stage: int) -> None:
        """Align sliding friction curriculum with V1 4-stage locomotion progression."""
        if stage <= 1:
            self.set_mu_range(0.35, 1.25)
        elif stage == 2:
            self.set_mu_range(0.25, 1.35)
        else:
            self.set_mu_range(0.20, 1.35)

    def evaluate_mu_at_local_xy(self, xy_local: torch.Tensor, ids: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """Evaluate procedural sliding friction ``mu_slide`` at env-local ``(m, 2)`` XY coordinates."""
        mode = self.mode[ids]
        mu_u = self.mu_base[ids]

        # Grid tiles:
        ts = self.tile_size[ids].clamp_min(0.1)
        ph = self.tile_phase[ids]
        ix = torch.floor((xy_local[:, 0] + ph[:, 0]) / ts).to(torch.long)
        iy = torch.floor((xy_local[:, 1] + ph[:, 1]) / ts).to(torch.long)
        u_tile = _tile_hash01(ix, iy, self.tile_seed[ids])
        lo, hi = self.mu_range
        mu_tile = lo + u_tile * (hi - lo)

        # Split-mu half-plane boundary:
        proj = (xy_local * self.split_normal[ids]).sum(dim=-1)
        mu_split = torch.where(proj >= self.split_offset[ids], self.mu_low[ids], self.mu_high[ids])

        mu = torch.where(mode == 1, mu_tile, torch.where(mode == 2, mu_split, mu_u))
        return mu

    def _write_to_sim(self, ids: torch.Tensor) -> None:
        fr = self.env.sim.model.geom_friction
        if fr.dim() != 3 or ids.numel() == 0:
            return
        left_vec = torch.stack([self.mu_slide_L[ids], self.mu_torsion_L[ids], self.mu_roll_L[ids]], dim=-1)  # (m, 3)
        right_vec = torch.stack([self.mu_slide_R[ids], self.mu_torsion_R[ids], self.mu_roll_R[ids]], dim=-1)
        fr[ids[:, None], self.left_geom_ids[None, :]] = left_vec[:, None, :]
        fr[ids[:, None], self.right_geom_ids[None, :]] = right_vec[:, None, :]

    def _update_from_xy_local(self, ids: torch.Tensor, xy_l: torch.Tensor, xy_r: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        mu_l = self.evaluate_mu_at_local_xy(xy_l, ids)
        mu_r = self.evaluate_mu_at_local_xy(xy_r, ids)
        self.mu_slide_L[ids] = mu_l
        self.mu_slide_R[ids] = mu_r
        self.mu_torsion_L[ids] = self.r_eff_L[ids] * mu_l
        self.mu_torsion_R[ids] = self.r_eff_R[ids] * mu_r
        self._write_to_sim(ids)

    def _reset_foot_xy_local(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute post-reset foot XY without relying on stale pre-``sim.forward()`` ``body_link_pos_w``."""
        origins_xy = self.env.scene.env_origins[ids, :2]
        # Start from freshly written free-joint qpos when available (valid immediately after command_manager.reset(),
        # before ManagerBasedRlEnv calls sim.forward()), otherwise fall back to body_link_pos_w for lightweight mocks.
        if (
            hasattr(self.robot, "indexing")
            and hasattr(self.robot.data, "data")
            and hasattr(self.robot.data.data, "qpos")
        ):
            q_adr = self.robot.indexing.free_joint_q_adr
            qpos_root = self.robot.data.data.qpos[:][ids][:, q_adr]
            root_xy = qpos_root[:, 0:2] - origins_xy
            q = qpos_root[:, 3:7]
            w, x, y, z = q.unbind(-1)
            s = 2.0 * (w * z + x * y)
            c = 1.0 - 2.0 * (y * y + z * z)
            inv_n = torch.rsqrt(c * c + s * s + 1.0e-8)
            cy, sy = c * inv_n, s * inv_n
            # Nominal standing ankle lateral offset in pelvis heading frame: (+0.12 m L, -0.12 m R).
            off_y = 0.12
            xy_l = torch.stack([root_xy[:, 0] - sy * off_y, root_xy[:, 1] + cy * off_y], dim=-1)
            xy_r = torch.stack([root_xy[:, 0] + sy * off_y, root_xy[:, 1] - cy * off_y], dim=-1)
        else:
            pos_w = self.robot.data.body_link_pos_w[ids]
            xy_l = pos_w[:, self.left_ankle_idx, :2] - origins_xy
            xy_r = pos_w[:, self.right_ankle_idx, :2] - origins_xy

        # If FootstepWalkCommand._resample_command just computed exact FK reset sole XY on this step, prefer it.
        cached = getattr(self.env, "_sm_reset_foot_xy_local", None)
        if cached is not None:
            xy_l_all, xy_r_all, step_tags = cached
            cur_step = getattr(self.env, "_sim_step_counter", None)
            if cur_step is not None:
                fresh = (step_tags[ids] == int(cur_step)).unsqueeze(-1)
                xy_l = torch.where(fresh, xy_l_all[ids].to(device=xy_l.device, dtype=xy_l.dtype), xy_l)
                xy_r = torch.where(fresh, xy_r_all[ids].to(device=xy_r.device, dtype=xy_r.dtype), xy_r)
        return xy_l, xy_r

    def _update_from_foot_poses(self, ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        origins_xy = self.env.scene.env_origins[ids, :2]
        pos_w = self.robot.data.body_link_pos_w[ids]
        xy_l = pos_w[:, self.left_ankle_idx, :2] - origins_xy
        xy_r = pos_w[:, self.right_ankle_idx, :2] - origins_xy
        self._update_from_xy_local(ids, xy_l, xy_r)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        dev = self.env.device
        ids = torch.arange(self.env.num_envs, device=dev, dtype=torch.long) if env_ids is None else env_ids.to(device=dev, dtype=torch.long)
        m = ids.numel()
        if m == 0:
            return

        u_mode = torch.rand(m, device=dev)
        self.mode[ids] = torch.where(u_mode < self.p_uniform, 0, torch.where(u_mode < self.p_tiles, 1, 2))

        lo, hi = self.mu_range
        self.mu_base[ids] = lo + (hi - lo) * torch.rand(m, device=dev)

        t_lo, t_hi = self.tile_size_range
        self.tile_size[ids] = t_lo + (t_hi - t_lo) * torch.rand(m, device=dev)
        self.tile_phase[ids] = torch.rand((m, 2), device=dev) * self.tile_size[ids, None]
        self.tile_seed[ids] = torch.randint(1, 1 << 20, (m,), device=dev, dtype=torch.long)

        sh_lo, sh_hi = self.split_high_range
        sl_lo, sl_hi = self.split_low_range
        self.mu_high[ids] = sh_lo + (sh_hi - sh_lo) * torch.rand(m, device=dev)
        self.mu_low[ids] = sl_lo + (sl_hi - sl_lo) * torch.rand(m, device=dev)
        # Half of split-mu episodes place the boundary laterally near y=0 (immediate left-vs-right split-mu),
        # half place an arbitrary oriented seam 0.10..0.80 m ahead of spawn for mid-stride transition.
        ang = torch.rand(m, device=dev) * (2.0 * math.pi)
        lateral = torch.rand(m, device=dev) < 0.5
        lat_ang = torch.where(
            torch.rand(m, device=dev) < 0.5,
            torch.full_like(ang, 0.5 * math.pi),
            torch.full_like(ang, -0.5 * math.pi),
        )
        ang = torch.where(lateral, lat_ang, ang)
        self.split_normal[ids, 0] = torch.cos(ang)
        self.split_normal[ids, 1] = torch.sin(ang)
        self.split_offset[ids] = torch.where(
            lateral,
            (torch.rand(m, device=dev) - 0.5) * 0.06,  # right between left (+y) and right (-y) feet!
            0.10 + 0.70 * torch.rand(m, device=dev),
        )

        r_lo, r_hi = self.r_eff_range
        self.r_eff_L[ids] = r_lo + (r_hi - r_lo) * torch.rand(m, device=dev)
        self.r_eff_R[ids] = r_lo + (r_hi - r_lo) * torch.rand(m, device=dev)

        mr_lo, mr_hi = self.mu_roll_range
        self.mu_roll_L[ids] = mr_lo + (mr_hi - mr_lo) * torch.rand(m, device=dev)
        self.mu_roll_R[ids] = mr_lo + (mr_hi - mr_lo) * torch.rand(m, device=dev)

        self.roughness_amp = self._init_terrain_roughness_amp()
        xy_l, xy_r = self._reset_foot_xy_local(ids)
        self._update_from_xy_local(ids, xy_l, xy_r)

    def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **_) -> None:
        dev = env.device
        ids = torch.arange(env.num_envs, device=dev, dtype=torch.long) if env_ids is None else env_ids.to(device=dev, dtype=torch.long)
        self._update_from_foot_poses(ids)


@requires_model_fields("geom_solref", "geom_solimp")
def foot_contact_impedance(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    tc_range: tuple[float, float] = (0.010, 0.035),
    dampratio_range: tuple[float, float] = (0.65, 1.35),
    dmin_range: tuple[float, float] = (0.85, 0.93),
    dmax_range: tuple[float, float] = (0.94, 0.99),
    width_range: tuple[float, float] = (0.0005, 0.0030),
    foot_geom_regex: str = FOOT_GEOM_REGEX,
    entity_name: str = "robot",
) -> None:
    """Randomize foot contact compliance and bounce/restitution via MuJoCo ``geom_solref`` and ``geom_solimp``."""
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev, dtype=torch.long) if env_ids is None else env_ids.to(device=dev, dtype=torch.long)
    m = ids.numel()
    if m == 0:
        return
    robot = env.scene[entity_name]
    local_ids, _ = robot.find_geoms(foot_geom_regex)
    geom_ids = robot.indexing.geom_ids[local_ids].to(device=dev, dtype=torch.long)

    tc = tc_range[0] + (tc_range[1] - tc_range[0]) * torch.rand(m, device=dev)
    damp = dampratio_range[0] + (dampratio_range[1] - dampratio_range[0]) * torch.rand(m, device=dev)
    solref = torch.stack([tc, damp], dim=-1)  # (m, 2)
    env.sim.model.geom_solref[ids[:, None], geom_ids[None, :], :2] = solref[:, None, :]

    dmin = dmin_range[0] + (dmin_range[1] - dmin_range[0]) * torch.rand(m, device=dev)
    dmax = torch.maximum(dmin + 0.01, dmax_range[0] + (dmax_range[1] - dmax_range[0]) * torch.rand(m, device=dev)).clamp_max(0.999)
    width = width_range[0] + (width_range[1] - width_range[0]) * torch.rand(m, device=dev)
    solimp_head = torch.stack([dmin, dmax, width], dim=-1)  # (m, 3)
    env.sim.model.geom_solimp[ids[:, None], geom_ids[None, :], :3] = solimp_head[:, None, :]

    trib = getattr(env, "_sm_tribology", None)
    if trib is not None:
        trib.solref_tc[ids] = tc


@requires_model_fields("geom_pos", "geom_quat")
def foot_micro_geometry_dr(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    z_offset_range: tuple[float, float] = (-0.0025, 0.0025),
    tilt_rad_range: tuple[float, float] = (-0.025, 0.025),
    foot_geom_regex: str = FOOT_GEOM_REGEX,
    entity_name: str = "robot",
) -> None:
    """Per-capsule independent sole Z micro-offsets (+-2.5 mm) and contact-normal RPY perturbations (+-0.025 rad)."""
    asset_cfg = SceneEntityCfg(entity_name, geom_names=foot_geom_regex)
    dr.geom_pos(
        env,
        env_ids,
        ranges={2: z_offset_range},
        asset_cfg=asset_cfg,
        operation="add",
        axes=[2],
        shared_random=False,
    )
    dr.geom_quat(
        env,
        env_ids,
        roll_range=tilt_rad_range,
        pitch_range=tilt_rad_range,
        yaw_range=(0.0, 0.0),
        asset_cfg=asset_cfg,
    )


def roughness_reset_z_clearance(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    z_clearance_m: float = RESET_Z_CLEARANCE_M,
    entity_name: str = "robot",
) -> None:
    """Lift root spawn Z by residual clearance on reset so foot capsules clear floor roughness without double-lifting.

    When the active ``motion`` command already declares ``cfg.reset_z_offset`` (e.g. ``FootstepWalkCommand``),
    that offset is subtracted so reset clearance is never double-applied.
    """
    if hasattr(env, "command_manager") and "motion" in env.command_manager.active_terms:
        cmd = env.command_manager.get_term("motion")
        cmd_off = float(getattr(getattr(cmd, "cfg", None), "reset_z_offset", 0.0) or 0.0)
        z_clearance_m = max(0.0, float(z_clearance_m) - cmd_off)
    if z_clearance_m <= 0.0:
        return
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev, dtype=torch.long) if env_ids is None else env_ids.to(device=dev, dtype=torch.long)
    if ids.numel() == 0:
        return
    robot = env.scene[entity_name]
    pose = robot.data.root_link_pose_w[ids].clone()
    pose[:, 2] = pose[:, 2] + float(z_clearance_m)
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)


def build_flat_roughness_terrain_cfg(max_roughness_m: float = 0.008) -> TerrainEntityCfg:
    """Build millimeter-scale flat-ground micro-roughness terrain bank (+-2 mm to +-8 mm) with +9 mm Z-clearance.

    Proportions:
      * 20% smooth flat floor (0 mm baseline)
      * 35% random uniform micro-roughness (+-max_roughness_m, 1 mm step, 4 cm grid)
      * 25% smooth Perlin undulations (2 mm .. max_roughness_m)
      * 20% discrete tile seams / threshold strips (2 mm .. 7 mm pits & lips)
    """
    r = float(max(0.002, max_roughness_m))
    seam_hi = min(0.007, r)
    seam_lo = min(0.002, seam_hi)
    z_clear = r + 0.001  # +9 mm for 8 mm max roughness

    gen = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=4.0,
        num_rows=5,
        num_cols=20,
        curriculum=False,
        sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=0.20),
            "uniform_rough": HfRandomUniformTerrainCfg(
                proportion=0.35,
                noise_range=(-r, r),
                noise_step=0.001,
                horizontal_scale=0.04,
                vertical_scale=0.0005,
                scale_with_difficulty=True,
            ),
            "perlin_rough": HfPerlinNoiseTerrainCfg(
                proportion=0.25,
                height_range=(0.002, r),
                octaves=3,
                persistence=0.5,
                lacunarity=2.0,
                scale=6.0,
                horizontal_scale=0.08,
                resolution=0.04,
            ),
            "tile_seams": HfDiscreteObstaclesTerrainCfg(
                proportion=0.20,
                obstacle_height_mode="choice",
                obstacle_height_range=(seam_lo, seam_hi),
                obstacle_width_range=(0.20, 0.80),
                num_obstacles=28,
                platform_width=0.40,
                horizontal_scale=0.04,
                vertical_scale=0.0005,
                origin_z_offset=z_clear,
            ),
        },
        add_lights=True,
    )
    return TerrainEntityCfg(terrain_type="generator", terrain_generator=gen)
