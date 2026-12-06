"""Environment layer: mjlab ManagerBasedRlEnv configured for SuperMimic."""

from supermimic.envs.rough_tribology import (  # noqa: F401
    SpatialFootTribology,
    apply_foot_elliptic_condim6,
    build_flat_roughness_terrain_cfg,
    foot_contact_impedance,
    foot_micro_geometry_dr,
    roughness_reset_z_clearance,
)
from supermimic.envs.sim_context import (  # noqa: F401
    OMNI_ENC_BIAS_SLICE,
    OMNI_XI_DIM,
    OMNI_XI_OFFSET,
    OMNI_XI_SCALE,
    XI_DIM,
    SimContext,
)
from supermimic.envs.tracking_env_cfg import (  # noqa: F401
    SuperMimicEnvCfgArgs,
    apply_elbow_soft_upper_limit,
    make_default_footstep_walk_reward_cfg,
    make_default_free_walk_reward_cfg,
    make_default_omni_reward_cfg,
    make_env,
    make_env_cfg,
)
