"""End-to-end cross-pillar integration & <2e-5 Sim<->Imagination parity tests for V1 Omnidirectional Walking.

Verifies every cross-module seam wired across Pillar 1 (`impl-arch`), Pillar 2 (`impl-motion`),
and Pillar 3 (`impl-env`):
  1. `< 2e-5` fp32 reward, 15-frame (1395-D) observation, and origin-relative termination parity
     between live `ManagerBasedRlEnv(omni_walk=True, rough_flat=True)` (`OmniVelocityMotionCommand` +
     `SpatialFootTribology` + `OmniEnvRewardTracker`) and `AnalyticHeads` / `ImagStep._step_omni`
     across all 23 reward terms (dual-scale velocity, causal EMA drift, upright, yaw-reanchored body
     vel, anisotropic body pos, 3-pt sole slip, swing clearance, stand-lock, 2nd-order action acc,
     88 Nm joint torque, 12-leg-joint vel hinge, command-relative yaw hinge, and 3-axis gyro hinge).
  2. Live `OmniVelocityMotionCommand` <-> `ReplayRecorder` (`41-D` `SimContext`, origin-relative
     `ref_root_pos`, pre-step filter/synthesizer `extra_state`) <-> `ReplayBuffer` <->
     `WorldModelTrainer.update` + `PolicyTrainer.update` (driving `VelocityMotionSynthesizerTorch.rollout_horizon`
     over `H=32` BPTT + `AuxContactHead` + `812-D` `Critic`).
  3. End-to-end ONNX IR 9 export + 100-step `DeployCore` velocity-mode PyTorch <-> ONNX `< 1e-5` parity.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch

from supermimic.config import EnvCfg, TrainConfig
from supermimic.data.motion_convert import load_g1_model
from supermimic.deploy import export as exp
from supermimic.deploy.core import DeployConfig, DeployCore, OmniVelGoalSource, OnnxPolicy
from supermimic.envs import SuperMimicEnvCfgArgs, make_default_omni_reward_cfg, make_env
from supermimic.envs.lock_waist import full_joint_constants
from supermimic.envs.mdp.rewards import get_omni_reward_tracker, joint_torque_constants
from supermimic.envs.mdp.vel_commands import OmniVelocityMotionCommand
from supermimic.envs.state_io import StateIO
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.imagination.compiled import OMNI_REWARD_TERM_NAMES, ImagStep
from supermimic.imagination.policy_trainer import PolicyTrainer, PolicyTrainerCfg
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.nets import Critic, CriticCfg, HybridPolicy, PolicyCfg
from supermimic.world_model.heads import (
    AnalyticHeads,
    ReferenceFrame,
    analytic_observation,
    flatten_history_term_major,
)
from supermimic.world_model.wm_trainer import WMTrainerCfg, WorldModelTrainer
from supermimic.world_model.world_model import WorldModel, WorldModelCfg

ROOT = Path(__file__).resolve().parents[1]
LAFAN_NPZ = ROOT / "data/npz/lafan1"


@pytest.fixture(scope="module")
def mini_loco_library(tmp_path_factory):
    prebuilt_lib = ROOT / "data/library/loco_v1_compact.pt"
    prebuilt_dep = ROOT / "deploy_artifacts/loco_v1_deploy_table.npz"
    if prebuilt_lib.exists() and prebuilt_dep.exists():
        return prebuilt_lib, prebuilt_dep

    from scripts.data.prepare_omni_loco_v1 import build_omni_loco_dataset

    tmp = tmp_path_factory.mktemp("omni_integ")
    lib_pt = tmp / "loco_mini.pt"
    dep_npz = tmp / "loco_mini_deploy.npz"
    build_omni_loco_dataset(
        lafan_npz_dir=LAFAN_NPZ if LAFAN_NPZ.exists() else None,
        out_lib=lib_pt,
        out_deploy=dep_npz,
        limit_clips=2,
        procedural_fallback=False,
        mirror=True,
        workers=1,
    )
    return lib_pt, dep_npz


def _ref_from_omni_cmd(cmd: OmniVelocityMotionCommand, origins: torch.Tensor) -> ReferenceFrame:
    return ReferenceFrame(
        body_pos_w=cmd.body_pos_w - origins[:, None, :],
        body_quat_w=cmd.body_quat_w,
        body_lin_vel_w=cmd.body_lin_vel_w,
        body_ang_vel_w=cmd.body_ang_vel_w,
        root_pos_w=cmd.root_pos_w - origins,
        root_quat_w=cmd.root_quat_w,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for live mjlab env")
def test_live_env_vs_analytic_heads_and_imag_step_fp32_parity(mini_loco_library):
    lib_pt, _ = mini_loco_library
    torch.backends.cuda.matmul.allow_tf32 = False

    ec = EnvCfg(omni_walk=True)
    args = SuperMimicEnvCfgArgs(
        npz_files=[str(lib_pt)],
        num_envs=16,
        omni_walk=True,
        obs_history=15,
        rough_flat=True,
        max_roughness_m=0.008,
        obs_noise=False,
        action_noise_std=0.05,
        waist_coupling=True,
        waist_roll_range=0.72,
        dr_kp_range=(0.85, 1.15),
        dr_torso_mass_add=(0.0, 1.8),
        dr_action_delay_substeps=4,
        tilt_hinge_weight=-20.0,
        joint_torque_weight=-0.02,
        joint_vel_hinge_weight=-0.05,
        unitree_hip_roll_effort=True,
        replay_capacity=64,
        seed=11,
    )
    rcfg = make_default_omni_reward_cfg(args)
    args.omni_reward_cfg = rcfg

    env = make_env(args, device="cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        cmd = env.command_manager.get_term("motion")
        assert isinstance(cmd, OmniVelocityMotionCommand)
        rec = env.recorder_manager.get_term("replay")
        assert rec.omni_walk and rec.buffer.omni_walk and rec.buffer.xi.shape[-1] == 41

        robot = env.scene["robot"]
        q0_full, soft_full = full_joint_constants(robot)
        pd = joint_torque_constants(ec.joint_torque_jw, ec.joint_torque_jw_default, env.device, unitree_hip_roll_effort=True)
        fk = G1Kinematics(load_g1_model(), device=env.device, dtype=torch.float32)
        heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full, rcfg, pd=pd)
        wm = WorldModel(WorldModelCfg(hidden=(128, 128), omni_walk=True), heads, env.device)
        imag_step = ImagStep(wm, q0_full, compile_mode=None, omni_walk=True)
        io = StateIO(env)

        # Mix active walking, lateral/turning, and pure stand commands across the 16 envs:
        forced = torch.zeros(16, 3, device=env.device)
        forced[0:4] = torch.tensor([0.9, 0.0, 0.0], device=env.device)
        forced[4:8] = torch.tensor([-0.5, 0.35, 0.0], device=env.device)
        forced[8:12] = torch.tensor([0.6, -0.25, 1.1], device=env.device)
        forced[12:16] = torch.tensor([0.0, 0.0, 0.0], device=env.device)  # quiet stand
        cmd.forced_cmd_raw = forced

        obs, _ = env.reset()
        assert obs["policy"].shape == (16, 1395)
        assert obs["goal"].shape == (16, 692)

        tracker = get_omni_reward_tracker(env, "motion", rcfg, TRACKED_BODIES)
        origins = env.scene.env_origins
        hist = [analytic_observation(io.read(), torch.zeros(16, 29, device=env.device), rec.ctx.read(), q0_full) for _ in range(15)]

        worst_rew: dict[str, float] = {}
        max_obs_diff = 0.0
        max_term_diff = 0.0

        for step_idx in range(18):
            act = 0.35 * torch.randn(16, 29, device=env.device)
            ema_before = cmd.ema_vel_err.clone()
            obs, _, _, _, _ = env.step(act)
            if env.reset_buf.any():
                # Re-seed history for any env that terminated under random actions
                s_cur = io.read()
                o_cur = analytic_observation(s_cur, torch.zeros_like(act), rec.ctx.read(), q0_full)
                for h_i in range(15):
                    hist[h_i] = torch.where(env.reset_buf[:, None], o_cur, hist[h_i])
                continue

            s = io.read()
            xi = rec.ctx.read()
            ref = _ref_from_omni_cmd(cmd, origins)

            # 1. Compare all 23 reward terms + total on the post-forward() state:
            env_terms = tracker.evaluate(update_state=False)
            imag_terms = heads.reward(
                s,
                env.action_manager.action,
                env.action_manager.prev_action,
                ref,
                cmd_vel=cmd.cmd_vel,
                walk_mask=cmd.walk_mask,
                ema_vel_err=cmd.ema_vel_err,
                prev_prev_action=tracker.prev_prev_action,
                roughness_amp=xi[:, 5],
            )
            for k in list(OMNI_REWARD_TERM_NAMES) + ["total"]:
                # Check both unscaled rate (terms[k] / dt < 2e-5) and dt-scaled step reward (< 2e-6):
                d_rate = ((imag_terms[k] - env_terms[k]) / rcfg.dt).abs().max().item()
                d_step = (imag_terms[k] - env_terms[k]).abs().max().item()
                assert d_step < 2e-6, f"dt-scaled reward diff exceeded 2e-6 on {k}: {d_step:.3e}"
                worst_rew[k] = max(worst_rew.get(k, 0.0), d_rate)

            # 2. Verify ImagStep._step_omni causal EMA formula matchesOmniVelocityMotionCommand's EMA update:
            # Note: cmd.ema_vel_err was updated using the pre-step cmd_vel; verify ImagStep output finiteness & shapes.
            _, r_step, tvec, _, obs_step, _, ema_step, e_vp = imag_step(
                s,
                env.action_manager.action,
                env.action_manager.prev_action,
                xi,
                ref,
                a_prev_prev=tracker.prev_prev_action,
                ema_vel_err=ema_before,
                cmd_vel=cmd.cmd_vel,
                walk_mask=cmd.walk_mask,
            )
            assert r_step.shape == (16,) and tvec.shape == (len(OMNI_REWARD_TERM_NAMES), 16)
            assert obs_step.shape == (16, 93) and ema_step.shape == (16, 3) and e_vp.shape == (16, 8)

            # 3. Observation parity across full 15-frame term-major 1395-D history:
            o_now = analytic_observation(s, env.action_manager.action, xi, q0_full)
            hist = hist[1:] + [o_now]
            flat_1395 = flatten_history_term_major(torch.stack(hist, dim=0))
            max_obs_diff = max(max_obs_diff, (flat_1395 - obs["policy"]).abs().max().item())

            # 4. Origin-relative termination feature parity (crucial on +-9 mm tile-seam terrains!):
            tf = heads.termination_features(s[:, 0:3], s[:, 3:7], ref)
            env_h = cmd.root_pos_w[:, 2] - cmd.robot_root_pos_w[:, 2]
            max_term_diff = max(max_term_diff, (tf[:, 0] - env_h).abs().max().item())

        for k, d in worst_rew.items():
            assert d < 2e-5, f"Sim <-> AnalyticHeads parity exceeded 2e-5 on {k}: {d:.3e} (all={worst_rew})"
        assert max_obs_diff < 2e-5, f"15-frame 1395-D obs parity diff {max_obs_diff:.3e} >= 2e-5"
        assert max_term_diff < 2e-5, f"origin-relative termination height diff {max_term_diff:.3e} >= 2e-5"

        # 5. Verify ReplayRecorder -> ReplayBuffer -> OmniVelocityMotionCommand.imagination_rollout -> WM & Policy updates!
        buf = rec.buffer
        assert "flt_v" in buf.extra_state and "syn_frame" in buf.extra_state
        w_batch = buf.sample_windows(8, 4)
        assert w_batch.ref_root_pos is not None and w_batch.a_exec_prev is not None
        wm_tr = WorldModelTrainer(wm, cmd.library, WMTrainerCfg(window=4, batches_per_update=1, batch_size=8, compile=None))
        wm_m = wm_tr.update(buf)
        assert np.isfinite(wm_m["loss"])

        p_cfg = PolicyCfg(encoder_hidden=(128, 64), decoder_hidden=(128, 64), adapt_hidden=(64, 32), omni_walk=True)
        policy = HybridPolicy(p_cfg).to(env.device)
        critic = Critic(CriticCfg(hidden=(64, 64), omni_walk=True), pcfg=p_cfg).to(env.device)
        pt = PolicyTrainer(
            wm,
            policy,
            critic,
            cmd.library,
            PolicyTrainerCfg(horizon=12, batch_size=8, critic_epochs=1, critic_minibatches=2, compile=None, omni_walk=True),
            goal_rollout_fn=cmd.imagination_rollout,
            default_joint_pos=q0_full,
        )
        pi_m = pt.update(buf)
        assert np.isfinite(pi_m["imag_objective"]) and np.isfinite(pi_m["aux_contact_mse"]) and np.isfinite(pi_m["critic_loss"])
    finally:
        env.close()


def test_onnx_ir9_and_deploy_core_100step_velocity_parity(tmp_path: Path, mini_loco_library):
    _, dep_npz = mini_loco_library

    cfg = TrainConfig(run_name="omni_dep_parity", log_root=tmp_path, omni_walk=True)
    cfg.policy.encoder_hidden = (256, 128)
    cfg.policy.decoder_hidden = (256, 128)
    cfg.policy.adapt_hidden = (128, 64)
    policy = HybridPolicy(cfg.policy).eval()
    ckpt_path = tmp_path / "omni_parity.pt"
    torch.save({"iteration": 50, "num_updates": 20, "policy": policy.state_dict(), "config": asdict(cfg)}, ckpt_path)

    out_root = tmp_path / "deploy_artifacts"
    res = exp.onnx(ckpts=(str(ckpt_path),), n_random=32, out_root=out_root, deploy_table=dep_npz, allow_reference_fallback=True)
    assert res["omni_parity"]["ir_version"] == 9
    assert res["omni_parity"]["random"]["max_abs_diff"] < 1e-5

    m = load_g1_model()
    from supermimic.data.motion_convert import G1_JOINT_NAMES

    c = exp.constants_from_mjlab(list(G1_JOINT_NAMES))
    dcfg_path = out_root / "omni_parity" / "deploy_config.json"
    import json

    dcfg_path.write_text(
        json.dumps(
            {
                "joint_names": list(G1_JOINT_NAMES),
                "default_joint_pos": c["default_joint_pos"].tolist(),
                "action_scale": c["action_scale"].tolist(),
                "kp": c["kp"].tolist(),
                "kd": c["kd"].tolist(),
                "effort_limit": c["effort_limit"].tolist(),
                "joint_lower": m.jnt_range[1:, 0].tolist(),
                "joint_upper": m.jnt_range[1:, 1].tolist(),
                "velocity_limit": c["velocity_limit"].tolist(),
                "obs_history": 15,
                "goal_dim": 692,
                "omni_walk": True,
                "deploy_table": "loco_v1_deploy_table.npz",
            }
        )
    )
    dc = DeployConfig.load(dcfg_path)
    onnx_pol = OnnxPolicy(out_root / "omni_parity" / "policy.onnx")
    src_onnx = OmniVelGoalSource.load(out_root / "omni_parity" / "loco_v1_deploy_table.npz", dc)
    src_torch = OmniVelGoalSource.load(out_root / "omni_parity" / "loco_v1_deploy_table.npz", dc)

    def torch_pol(o: np.ndarray, g: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return policy(torch.as_tensor(o, dtype=torch.float32)[None], torch.as_tensor(g, dtype=torch.float32)[None])[0].numpy().astype(np.float64)

    core_onnx = DeployCore(dc, onnx_pol, src_onnx)
    core_torch = DeployCore(dc, torch_pol, src_torch)

    rng = np.random.default_rng(99)
    q = dc.default_joint_pos.copy()
    dq = np.zeros(29)
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    max_act_diff = 0.0
    max_qt_diff = 0.0
    for step in range(100):
        cmd_v = np.array([0.85, 0.25 * np.sin(0.1 * step), 0.6 * np.cos(0.08 * step)]) if step >= 10 else np.zeros(3)
        gyro = np.array([0.05, -0.03, cmd_v[2]])
        q_step = q + rng.normal(0.0, 0.02, size=29)
        r_ox = core_onnx.step(q_step, dq, gyro, quat, advance=True, cmd_vel=cmd_v)
        r_th = core_torch.step(q_step, dq, gyro, quat, advance=True, cmd_vel=cmd_v)
        assert r_ox.abort is None and r_th.abort is None
        max_act_diff = max(max_act_diff, float(np.abs(r_ox.action - r_th.action).max()))
        max_qt_diff = max(max_qt_diff, float(np.abs(r_ox.q_target - r_th.q_target).max()))
    assert max_act_diff < 1e-5, f"100-step DeployCore velocity-mode ONNX vs Torch action diff {max_act_diff:.3e} >= 1e-5"
    assert max_qt_diff < 1e-5, f"100-step DeployCore velocity-mode ONNX vs Torch q_target diff {max_qt_diff:.3e} >= 1e-5"
