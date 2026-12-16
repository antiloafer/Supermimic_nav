"""Export a trained SuperMimic WorldModel (+ optional FootstepWalkPolicy) to a pure-NumPy ``.npz`` bundle.

Usage:
  uv run python scripts/deploy/export_world_model.py \\
      --ckpt logs/footstep_walk_gen2_stable_2gpu/ckpt_0060000.pt \\
      --out deploy_artifacts/footstep_walk_gen2_stable_60k/world_model.npz
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from footstep_wm_np import (
    NumpyWorldModel,
    analytic_observation_np,
    flatten_history_term_major_np,
)

from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
from supermimic.deploy import export as deploy_export
from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
from supermimic.kinematics.g1_fk import G1Kinematics
from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.world_model.heads import (
    AnalyticHeads,
    analytic_observation,
    flatten_history_term_major,
)
from supermimic.world_model.state_spec import StateSpecCfg
from supermimic.world_model.world_model import WorldModel, WorldModelCfg


def _to_tuples(d: dict) -> dict:
    return {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}


def export_world_model_npz(
    ckpt_path: Path,
    out_path: Path,
    *,
    include_policy: bool = True,
    verify: bool = True,
) -> Path:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "wm" not in ckpt:
        raise KeyError(f"{ckpt_path} does not contain a 'wm' state_dict")
    cfg = ckpt.get("config") or {}
    wcfg_raw = dict(cfg.get("world_model") or {})
    scfg_raw = dict(wcfg_raw.pop("state_spec", {}) or {})
    scfg = StateSpecCfg(**_to_tuples(scfg_raw))
    valid_w = {f.name for f in dataclasses.fields(WorldModelCfg)}
    wcfg = WorldModelCfg(
        state_spec=scfg,
        **{k: v for k, v in _to_tuples(wcfg_raw).items() if k in valid_w and k != "state_spec"},
    )

    c = deploy_export.constants_from_mjlab(list(G1_JOINT_NAMES))
    q0 = np.asarray(c["default_joint_pos"], dtype=np.float64)
    env_cfg = cfg.get("env") or {}
    stand_z = float(env_cfg.get("stand_pelvis_z", 0.757))

    wm_sd = ckpt["wm"]
    payload: dict[str, np.ndarray] = {
        "dt": np.array([scfg.dt], dtype=np.float64),
        "in_scale": np.repeat(scfg.in_scale, (1, 6, 3, 3, 29, 29)).astype(np.float64),
        "out_scale": np.repeat(scfg.out_scale, (3, 3, 29, 3, 3, 29)).astype(np.float64),
        "err_scale": np.repeat(scfg.err_scale, (3, 3, 3, 3, 29, 29)).astype(np.float64),
        "xi_offset": np.asarray(scfg.xi_offset, dtype=np.float64),
        "xi_scale": np.asarray(scfg.xi_scale, dtype=np.float64),
        "explicit_integration": np.array([1 if scfg.explicit_integration else 0], dtype=np.int64),
        "soft_clamp_vel": np.array([1 if scfg.soft_clamp_vel else 0], dtype=np.int64),
        "max_lin_vel_knee": np.array([scfg.max_lin_vel_knee], dtype=np.float64),
        "max_lin_vel_margin": np.array([scfg.max_lin_vel_margin], dtype=np.float64),
        "max_ang_vel_knee": np.array([scfg.max_ang_vel_knee], dtype=np.float64),
        "max_ang_vel_margin": np.array([scfg.max_ang_vel_margin], dtype=np.float64),
        "max_joint_vel_knee": np.array([scfg.max_joint_vel_knee], dtype=np.float64),
        "max_joint_vel_margin": np.array([scfg.max_joint_vel_margin], dtype=np.float64),
        "locked_joints": np.asarray(scfg.locked_joints, dtype=np.int64),
        "omni_walk": np.array([1 if wcfg.omni_walk else 0], dtype=np.int64),
        "stand_pelvis_z": np.array([stand_z], dtype=np.float64),
        "default_joint_pos": q0,
        "term_scale": wm_sd["term_head.scale"].cpu().numpy().astype(np.float32),
    }

    dyn_idx = 0
    layer_i = 0
    while f"dynamics.mlp.net.{layer_i}.weight" in wm_sd:
        payload[f"dyn_w{dyn_idx}"] = wm_sd[f"dynamics.mlp.net.{layer_i}.weight"].cpu().numpy().astype(np.float32)
        payload[f"dyn_b{dyn_idx}"] = wm_sd[f"dynamics.mlp.net.{layer_i}.bias"].cpu().numpy().astype(np.float32)
        dyn_idx += 1
        layer_i += 2

    t_idx = 0
    layer_i = 0
    while f"term_head.mlp.net.{layer_i}.weight" in wm_sd:
        payload[f"term_w{t_idx}"] = wm_sd[f"term_head.mlp.net.{layer_i}.weight"].cpu().numpy().astype(np.float32)
        payload[f"term_b{t_idx}"] = wm_sd[f"term_head.mlp.net.{layer_i}.bias"].cpu().numpy().astype(np.float32)
        t_idx += 1
        layer_i += 2

    if include_policy and "policy" in ckpt:
        pol_sd = ckpt["policy"]
        if "history_adapter.mlp.net.0.weight" in pol_sd and "decoder.mlp.net.0.weight" in pol_sd:
            payload["pol_cmd_scale"] = pol_sd["cmd_scale"].cpu().numpy().astype(np.float32)
            payload["pol_obs_scale"] = pol_sd["decoder.scale"].cpu().numpy().astype(np.float32)
            a_idx = 0
            li = 0
            while f"history_adapter.mlp.net.{li}.weight" in pol_sd:
                payload[f"pol_adapt_w{a_idx}"] = (
                    pol_sd[f"history_adapter.mlp.net.{li}.weight"].cpu().numpy().astype(np.float32)
                )
                payload[f"pol_adapt_b{a_idx}"] = (
                    pol_sd[f"history_adapter.mlp.net.{li}.bias"].cpu().numpy().astype(np.float32)
                )
                a_idx += 1
                li += 2
            d_idx = 0
            li = 0
            while f"decoder.mlp.net.{li}.weight" in pol_sd:
                payload[f"pol_dec_w{d_idx}"] = pol_sd[f"decoder.mlp.net.{li}.weight"].cpu().numpy().astype(np.float32)
                payload[f"pol_dec_b{d_idx}"] = pol_sd[f"decoder.mlp.net.{li}.bias"].cpu().numpy().astype(np.float32)
                d_idx += 1
                li += 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)

    if verify:
        _verify_parity(ckpt, wcfg, q0, stand_z, out_path)

    return out_path


@torch.no_grad()
def _verify_parity(ckpt: dict, wcfg: WorldModelCfg, q0: np.ndarray, stand_z: float, npz_path: Path) -> None:
    mj_m = load_g1_model()
    fk = G1Kinematics(mj_m, device="cpu")
    rng_j = torch.as_tensor(mj_m.jnt_range[1:], dtype=torch.float32)
    mid, half = rng_j.mean(-1), 0.5 * (rng_j[:, 1] - rng_j[:, 0])
    soft = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
    heads = AnalyticHeads(fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft, torch.as_tensor(q0, dtype=torch.float32))
    wm_pt = WorldModel(wcfg, heads, "cpu").eval()
    wm_pt.load_state_dict(ckpt["wm"])
    wm_np = NumpyWorldModel.load(npz_path)

    rng = np.random.default_rng(42)
    s_np = np.zeros(71, dtype=np.float64)
    s_np[2] = stand_z
    s_np[3:7] = [0.99, 0.02, -0.03, 0.12]
    s_np[3:7] /= np.linalg.norm(s_np[3:7])
    s_np[7:36] = q0 + rng.uniform(-0.15, 0.15, size=29)
    s_np[36:42] = rng.uniform(-0.4, 0.4, size=6)
    s_np[42:71] = rng.uniform(-1.5, 1.5, size=29)

    a_np = rng.uniform(-1.0, 1.0, size=29)
    ap_np = rng.uniform(-1.0, 1.0, size=29)
    xi_np = np.zeros(wm_np.xi_offset.size, dtype=np.float64)
    xi_np[:8] = [0.75, 0.85, 0.02, 0.025, 0.02, 0.008, 1.02, 0.5]
    xi_np[-1] = 0.6

    s_pt = torch.as_tensor(s_np[None], dtype=torch.float32)
    a_pt = torch.as_tensor(a_np[None], dtype=torch.float32)
    ap_pt = torch.as_tensor(ap_np[None], dtype=torch.float32)
    xi_pt = torch.as_tensor(xi_np[None], dtype=torch.float32)

    s_nxt_pt = wm_pt.step(s_pt, a_pt, xi_pt, prev_action=ap_pt)[0].numpy()
    s_nxt_np = wm_np.step(s_np, a_np, xi_np, prev_action=ap_np)
    wm_diff = float(np.max(np.abs(s_nxt_pt - s_nxt_np)))

    feats_pt = heads.free_walk_termination_features(s_pt, stand_pelvis_z=stand_z)
    p_term_pt = float(torch.sigmoid(wm_pt.term_head(feats_pt)).item())
    p_term_np = wm_np.termination_prob(s_np, stand_pelvis_z=stand_z)
    term_diff = abs(p_term_pt - p_term_np)

    obs_pt = analytic_observation(s_pt, ap_pt, xi_pt, torch.as_tensor(q0, dtype=torch.float32))[0].numpy()
    obs_np = analytic_observation_np(s_np, ap_np, xi_np, q0)
    obs_diff = float(np.max(np.abs(obs_pt - obs_np)))

    pol_diff = 0.0
    if wm_np.policy is not None and "policy" in ckpt:
        pcfg_d = (ckpt.get("config") or {}).get("policy") or {}
        valid_p = {f.name for f in dataclasses.fields(PolicyCfg)}
        pcfg = PolicyCfg(**{k: v for k, v in _to_tuples(pcfg_d).items() if k in valid_p})
        pol_pt = Policy(pcfg).eval()
        pol_pt.load_state_dict(ckpt["policy"])
        hist_np = rng.normal(0.0, 0.3, size=(15, 93))
        goal_np = rng.normal(0.0, 0.3, size=(17,))
        flat_pt = flatten_history_term_major(torch.as_tensor(hist_np[:, None, :], dtype=torch.float32))
        flat_np = flatten_history_term_major_np(hist_np)
        act_pt = pol_pt(flat_pt, torch.as_tensor(goal_np[None], dtype=torch.float32))[0].numpy()
        act_np = wm_np.policy(flat_np, goal_np)
        pol_diff = float(np.max(np.abs(act_pt - act_np)))

    print(
        f"[export_world_model] parity diffs: wm_step={wm_diff:.2e}, term={term_diff:.2e}, "
        f"obs={obs_diff:.2e}, policy={pol_diff:.2e}"
    )
    if max(wm_diff, term_diff, obs_diff, pol_diff) > 1e-4:
        raise RuntimeError("NumPy WorldModel parity check failed!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Export WorldModel (+ FootstepWalkPolicy) to world_model.npz")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=REPO / "logs/footstep_walk_gen2_stable_2gpu/ckpt_0060000.pt",
        help="Training checkpoint .pt containing 'wm'",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO / "deploy_artifacts/footstep_walk_gen2_stable_60k/world_model.npz",
        help="Output .npz path",
    )
    ap.add_argument("--no-policy", action="store_true", help="Do not bundle FootstepWalkPolicy weights")
    ap.add_argument("--no-verify", action="store_true", help="Skip PyTorch vs NumPy parity verification")
    args = ap.parse_args()
    out = export_world_model_npz(
        args.ckpt,
        args.out,
        include_policy=not args.no_policy,
        verify=not args.no_verify,
    )
    print(f"[export_world_model] wrote {out} ({out.stat().st_size / (1024 * 1024):.2f} MiB)")


if __name__ == "__main__":
    main()
