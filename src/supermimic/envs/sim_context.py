"""Per-environment simulation context xi.

Default (``omni_walk=False``, paper mimic mode):
  33-d = foot friction (1) + encoder bias (29) + torso COM offset (3).

Omnidirectional walking mode (``omni_walk=True``):
  41-d = [mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp,
          kp_scale, delay_norm, encoder_bias(29), torso_com(3), torso_mass_add(1)].
"""

from __future__ import annotations

import numpy as np
import torch

DEFAULT_FOOT_GEOM_REGEX = r"^(left|right)_foot[1-7]_collision$"

XI_DIM = 33
ENC_BIAS_SLICE = slice(1, 30)

OMNI_XI_DIM = 41
OMNI_ENC_BIAS_SLICE = slice(8, 37)
OMNI_XI_OFFSET: tuple[float, ...] = (
    0.75,
    0.75,
    0.02,
    0.02,
    0.022,
    0.004,
    1.0,
    0.5,
    *([0.0] * 29),
    0.0,
    0.0,
    0.0,
    0.0,
)
OMNI_XI_SCALE: tuple[float, ...] = (
    0.50,
    0.50,
    0.015,
    0.015,
    0.010,
    0.004,
    0.15,
    0.5,
    *([0.01] * 29),
    0.05,
    0.05,
    0.05,
    1.8,
)
assert len(OMNI_XI_OFFSET) == OMNI_XI_DIM and len(OMNI_XI_SCALE) == OMNI_XI_DIM


class SimContext:
    def __init__(
        self,
        env,
        foot_geom_regex: str = DEFAULT_FOOT_GEOM_REGEX,
        com_body_name: str = "torso_link",
        entity_name: str = "robot",
        omni_walk: bool = False,
    ):
        self.env = env
        self.omni_walk = bool(omni_walk)
        self.dim = OMNI_XI_DIM if self.omni_walk else XI_DIM
        self.robot = env.scene[entity_name]
        local_ids, names = self.robot.find_geoms(foot_geom_regex)
        if len(local_ids) == 0:
            raise ValueError(f"no geoms match {foot_geom_regex}")
        self.foot_geom_global = int(self.robot.indexing.geom_ids[local_ids[0]].item())

        left_local = [lid for lid, nm in zip(local_ids, names) if "left_foot" in nm]
        right_local = [lid for lid, nm in zip(local_ids, names) if "right_foot" in nm]
        self.left_foot_geom0 = (
            int(self.robot.indexing.geom_ids[left_local[0]].item()) if left_local else self.foot_geom_global
        )
        self.right_foot_geom0 = (
            int(self.robot.indexing.geom_ids[right_local[0]].item()) if right_local else self.foot_geom_global
        )

        self.com_body_global = int(self.robot.indexing.body_ids[self.robot.body_names.index(com_body_name)].item())
        self.bias_slots = None
        if len(self.robot.joint_names) != 29:  # waist-locked robot: no encoder (bias 0) at the locked joints
            from supermimic.envs.lock_waist import joint_slots

            self.bias_slots = torch.tensor(joint_slots(self.robot.joint_names), dtype=torch.long, device=env.device)
        self.com_nominal = torch.as_tensor(
            np.array(env.sim.mj_model.body_ipos[self.com_body_global]), dtype=torch.float32, device=env.device
        )
        self.mass_nominal = float(env.sim.mj_model.body_mass[self.com_body_global])
        self.act0_global = int(self.robot.actuators[0].global_ctrl_ids[0].item()) if self.robot.actuators else 0
        self.kp0_nominal = float(env.sim.mj_model.actuator_gainprm[self.act0_global, 0]) if env.sim.mj_model.nu > 0 else 1.0

    def _read_bias_and_com(self) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.env.sim.model
        n = self.env.num_envs
        ipos = model.body_ipos
        if ipos.dim() == 3:
            com = ipos[:, self.com_body_global] - self.com_nominal
        else:
            com = (ipos[self.com_body_global] - self.com_nominal).expand(n, 3)
        bias = self.robot.data.encoder_bias
        if self.bias_slots is not None:
            from supermimic.envs.lock_waist import expand_joints

            bias = expand_joints(bias, self.bias_slots, 0.0)
        return bias, com

    def read(self) -> torch.Tensor:
        model = self.env.sim.model
        n = self.env.num_envs
        dev = self.env.device
        bias, com = self._read_bias_and_com()
        fr = model.geom_friction

        if not self.omni_walk:
            if fr.dim() == 3:  # expanded per world
                friction = fr[:, self.foot_geom_global, 0]
            else:
                friction = fr[self.foot_geom_global, 0].expand(n)
            xi = torch.cat([friction.reshape(n, 1), bias, com], dim=-1)
            assert xi.shape == (n, XI_DIM)
            return xi.clone()

        # 41-D omnidirectional context:
        # [mu_slide_L, mu_slide_R, mu_torsion_L, mu_torsion_R, solref_tc, roughness_amp,
        #  kp_scale, delay_norm, encoder_bias(29), torso_com(3), torso_mass_add(1)]
        if fr.dim() == 3:
            mu_slide_l = fr[:, self.left_foot_geom0, 0]
            mu_slide_r = fr[:, self.right_foot_geom0, 0]
            mu_tor_l = fr[:, self.left_foot_geom0, 1]
            mu_tor_r = fr[:, self.right_foot_geom0, 1]
        else:
            mu_slide_l = fr[self.left_foot_geom0, 0].expand(n)
            mu_slide_r = fr[self.right_foot_geom0, 0].expand(n)
            mu_tor_l = fr[self.left_foot_geom0, 1].expand(n)
            mu_tor_r = fr[self.right_foot_geom0, 1].expand(n)

        trib = getattr(self.env, "_sm_tribology", None)
        sr = model.geom_solref
        if sr.dim() == 3:
            solref_tc = 0.5 * (sr[:, self.left_foot_geom0, 0] + sr[:, self.right_foot_geom0, 0])
        elif trib is not None:
            solref_tc = trib.solref_tc
        else:
            solref_tc = sr[self.left_foot_geom0, 0].expand(n)

        if trib is not None:
            roughness_amp = trib.roughness_amp
        else:
            roughness_amp = torch.zeros(n, dtype=torch.float32, device=dev)

        gp = model.actuator_gainprm
        if gp.dim() == 3 and abs(self.kp0_nominal) > 1e-8:
            kp_scale = gp[:, self.act0_global, 0] / self.kp0_nominal
        else:
            kp_scale = torch.ones(n, dtype=torch.float32, device=dev)

        delay_norm = torch.zeros(n, dtype=torch.float32, device=dev)
        if hasattr(self.env, "action_manager"):
            try:
                act_term = self.env.action_manager.get_term("joint_pos")
                dmax = int(getattr(act_term, "delay_max", 0))
                if dmax > 0 and hasattr(act_term, "_delay"):
                    delay_norm = act_term._delay.to(dtype=torch.float32) / float(dmax)
            except KeyError:
                pass

        bm = model.body_mass
        if bm.dim() == 2:
            torso_mass_add = (bm[:, self.com_body_global] - self.mass_nominal).reshape(n, 1)
        else:
            torso_mass_add = torch.zeros((n, 1), dtype=torch.float32, device=dev)

        head8 = torch.stack(
            [mu_slide_l, mu_slide_r, mu_tor_l, mu_tor_r, solref_tc, roughness_amp, kp_scale, delay_norm],
            dim=-1,
        )
        xi = torch.cat([head8, bias, com, torso_mass_add], dim=-1)
        assert xi.shape == (n, OMNI_XI_DIM), (xi.shape, (n, OMNI_XI_DIM))
        return xi.clone()
