"""Frozen WorldModel rollout backend, checkpoint validation/loaders, and live footstep env builder.

Hard isolation invariant:
  * **ZERO top-level ``mjlab`` or ``mujoco`` imports** (and zero top-level ``supermimic.envs`` or
    ``supermimic.imagination.rollout`` imports). Runtime simulator/WM helpers are lazily imported
    strictly inside execution/loader functions.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from supermimic.data.step_outcome_buffer import LABEL_SOURCE_REAL_SIM
from supermimic.planner.landability_np import LANDABILITY_SCHEMA_VERSION
from supermimic.world_model.landability import LandabilityHead, compute_file_sha256

PRIV_STATE_DIM: int = 71
PRIV_XI_DIM: int = 41
PRIV_ERR_DIM: int = 84
V3_CRITIC_IN_DIM: int = PRIV_STATE_DIM + 17 + PRIV_XI_DIM + PRIV_ERR_DIM  # 213

_DEFAULT_STAND_PELVIS_Z: float = 0.757
_DEFAULT_STEP_DT: float = 0.02
_DEFAULT_OBS_HISTORY: int = 15


def _to_tuples_recursive(obj: Any) -> Any:
    """Recursively convert nested JSON lists to tuples for frozen/typed dataclass configs."""
    if isinstance(obj, list):
        return tuple(_to_tuples_recursive(v) for v in obj)
    if isinstance(obj, dict):
        return {k: _to_tuples_recursive(v) for k, v in obj.items()}
    return obj


def _opt_tuple2(val: Any) -> tuple[float, float] | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    raise ValueError(f"Expected 2-element range or None, got {val!r}.")


# ---------------------------------------------------------------------------
# Freeze, Checksum Audit & Checkpoint Validation
# ---------------------------------------------------------------------------


def freeze_module(mod: nn.Module) -> nn.Module:
    """Switch ``mod`` to ``eval()`` and set ``requires_grad_(False)`` on all parameters."""
    mod.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


def assert_module_frozen(mod: nn.Module, *, name: str = "module") -> None:
    """Raise ``RuntimeError`` if ``mod`` (or any submodule) is in train mode or has grad params."""
    for sub_name, sub in mod.named_modules():
        if sub.training:
            label = f"{name}.{sub_name}" if sub_name else name
            raise RuntimeError(f"Expected frozen module {label!r} in eval() mode, found training=True.")
    for p_name, p in mod.named_parameters():
        if p.requires_grad:
            raise RuntimeError(
                f"Expected frozen parameter '{name}.{p_name}' with requires_grad=False, got True."
            )


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{arr.dtype}:{tuple(arr.shape)}:".encode("ascii"))
    if arr.numel() > 0:
        raw_bytes = arr.reshape(-1).view(torch.uint8).numpy().tobytes()
        h.update(raw_bytes)
    return h.hexdigest()


def snapshot_module_checksums(mod: nn.Module) -> dict[str, str]:
    """Capture SHA-256 checksums of **both** parameters and buffers (including normalizers)."""
    snap: dict[str, str] = {}
    for k, p in mod.named_parameters():
        snap[f"param:{k}"] = _tensor_sha256(p)
    for k, b in mod.named_buffers():
        snap[f"buffer:{k}"] = _tensor_sha256(b)
    return snap


def verify_module_unchanged(
    mod: nn.Module,
    snapshot: Mapping[str, str],
    *,
    name: str = "module",
    raise_on_diff: bool = True,
) -> list[str]:
    """Verify no parameter or buffer of ``mod`` drifted from ``snapshot``."""
    cur = snapshot_module_checksums(mod)
    diffs: list[str] = []
    for k in sorted(set(snapshot.keys()) | set(cur.keys())):
        if k not in cur:
            diffs.append(f"missing:{k}")
        elif k not in snapshot:
            diffs.append(f"extra:{k}")
        elif cur[k] != snapshot[k]:
            diffs.append(f"changed:{k}")
    if diffs and raise_on_diff:
        preview = ", ".join(diffs[:8])
        suffix = f" (+{len(diffs) - 8} more)" if len(diffs) > 8 else ""
        raise RuntimeError(f"Frozen module {name!r} mutated ({len(diffs)} diffs): {preview}{suffix}.")
    return diffs


def validate_v3_checkpoint(
    ckpt_or_path: str | os.PathLike[str] | Mapping[str, Any],
    *,
    strict_v3: bool = True,
) -> dict[str, Any]:
    """Validate that a checkpoint dict/file is a discrete 17-D ``footstep_walk_v3`` checkpoint."""
    ckpt_sha: str | None = None
    if isinstance(ckpt_or_path, (str, os.PathLike)):
        src = Path(ckpt_or_path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {src}")
        ckpt_sha = compute_file_sha256(src)
        ck = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
    elif isinstance(ckpt_or_path, Mapping):
        ck = ckpt_or_path
    else:
        raise TypeError(
            f"Expected checkpoint path or dict/Mapping, got {type(ckpt_or_path).__name__}."
        )

    if not isinstance(ck, Mapping) or "policy" not in ck:
        raise ValueError("Expected checkpoint mapping containing a 'policy' state_dict.")
    if not isinstance(ck["policy"], Mapping):
        raise TypeError(
            f"Expected checkpoint 'policy' to be a state_dict mapping, got {type(ck['policy']).__name__}."
        )

    pol_sd = ck["policy"]
    cfg = ck.get("config") if isinstance(ck.get("config"), Mapping) else {}
    pol_cfg = cfg.get("policy") if isinstance(cfg.get("policy"), Mapping) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    cri_cfg = cfg.get("critic") if isinstance(cfg.get("critic"), Mapping) else {}

    cmd_scale = pol_sd.get("cmd_scale")
    cmd_scale_is_17 = cmd_scale is not None and tuple(getattr(cmd_scale, "shape", ())) == (17,)
    is_fs_cfg = bool(
        cfg.get("footstep_walk", False)
        or pol_cfg.get("footstep_walk", False)
        or env_cfg.get("footstep_walk", False)
    )
    if not (is_fs_cfg or cmd_scale_is_17):
        gdim = pol_cfg.get("goal_dim", "unknown")
        raise ValueError(
            f"Checkpoint is not a discrete 17-D footstep_walk checkpoint (goal_dim={gdim!r})."
        )

    wm_sd = ck.get("wm") if isinstance(ck.get("wm"), Mapping) else {}
    cri_sd = ck.get("critic") if isinstance(ck.get("critic"), Mapping) else {}
    tgt_sd = ck.get("target_critic") if isinstance(ck.get("target_critic"), Mapping) else {}

    has_wm = bool(wm_sd)
    has_contact_head = any(str(k).startswith("contact_head.") for k in wm_sd)
    has_critic = bool(cri_sd)
    has_twin_critic = any(str(k).startswith("mlp2.") for k in cri_sd)
    has_critic_layernorm = any(
        str(k).startswith("mlp.net.1.") and getattr(v, "ndim", 0) == 1 for k, v in cri_sd.items()
    )
    has_target_critic = bool(tgt_sd)
    target_has_twin = any(str(k).startswith("mlp2.") for k in tgt_sd)

    cri_w0 = cri_sd.get("mlp.net.0.weight")
    critic_in_dim = (
        int(cri_w0.shape[1]) if (cri_w0 is not None and getattr(cri_w0, "ndim", 0) == 2) else None
    )
    tgt_w0 = tgt_sd.get("mlp.net.0.weight")
    target_critic_in_dim = (
        int(tgt_w0.shape[1]) if (tgt_w0 is not None and getattr(tgt_w0, "ndim", 0) == 2) else None
    )
    critic_err_dim = int(cri_cfg["err_dim"]) if "err_dim" in cri_cfg else None

    failures: list[str] = []
    if not has_wm:
        failures.append("missing 'wm' state_dict")
    if not has_contact_head:
        failures.append("missing 'wm.contact_head.*'")
    if not has_critic:
        failures.append("missing 'critic' state_dict")
    if not has_twin_critic:
        failures.append("missing twin critic 'critic.mlp2.*'")
    if critic_in_dim is not None and critic_in_dim != V3_CRITIC_IN_DIM:
        failures.append(f"critic input dim={critic_in_dim} != {V3_CRITIC_IN_DIM} (v2 is 141-D)")
    elif critic_in_dim is None:
        failures.append("missing 'critic.mlp.net.0.weight' (cannot verify 213-D critic input)")
    if not has_target_critic:
        failures.append("missing 'target_critic' state_dict")
    elif not target_has_twin:
        failures.append("missing twin 'target_critic.mlp2.*'")
    elif target_critic_in_dim is not None and target_critic_in_dim != V3_CRITIC_IN_DIM:
        failures.append(f"target_critic input dim={target_critic_in_dim} != {V3_CRITIC_IN_DIM}")

    is_full_v3 = len(failures) == 0
    if is_full_v3:
        generation = "footstep_walk_v3"
    elif critic_in_dim == 141 or critic_err_dim == 12 or (has_critic and not has_twin_critic and not has_contact_head):
        generation = "footstep_walk_v2"
    else:
        generation = "footstep_walk_incomplete_v3"

    if strict_v3 and not is_full_v3:
        raise ValueError(
            f"Strict footstep_walk_v3 validation failed (generation={generation!r}): "
            + "; ".join(failures)
        )

    iter_raw = ck.get("iteration")
    iteration = int(iter_raw) if isinstance(iter_raw, (int, float)) else None
    return {
        "is_v3": is_full_v3,
        "generation": generation,
        "has_wm": has_wm,
        "has_contact_head": has_contact_head,
        "has_critic": has_critic,
        "has_twin_critic": has_twin_critic,
        "has_critic_layernorm": has_critic_layernorm,
        "has_target_critic": has_target_critic,
        "target_has_twin": target_has_twin,
        "critic_in_dim": critic_in_dim,
        "target_critic_in_dim": target_critic_in_dim,
        "critic_err_dim": critic_err_dim,
        "has_footstep_curriculum": isinstance(ck.get("footstep_curriculum"), Mapping),
        "iteration": iteration,
        "policy_ckpt_sha": ckpt_sha,
        "failures": failures,
    }


def validate_landability_checkpoint(
    land_ckpt_or_model: str | os.PathLike[str] | Mapping[str, Any] | LandabilityHead,
    *,
    expected_policy_ckpt_sha: str | None = None,
    require_sha_match: bool = True,
) -> dict[str, Any]:
    """Enforce ``label_source == 'real_sim'`` and ``policy_ckpt_sha`` match."""
    land_sha: str | None = None
    if isinstance(land_ckpt_or_model, LandabilityHead):
        label_source = str(land_ckpt_or_model.label_source)
        policy_sha = str(land_ckpt_or_model.policy_ckpt_sha)
        schema_ver = int(land_ckpt_or_model.schema_version)
    else:
        if isinstance(land_ckpt_or_model, (str, os.PathLike)):
            src = Path(land_ckpt_or_model)
            if not src.is_file():
                raise FileNotFoundError(f"Landability checkpoint not found: {src}")
            land_sha = compute_file_sha256(src)
            payload = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
        elif isinstance(land_ckpt_or_model, Mapping):
            payload = land_ckpt_or_model
        else:
            raise TypeError(
                "Expected LandabilityHead, checkpoint path, or mapping; "
                f"got {type(land_ckpt_or_model).__name__}."
            )
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected checkpoint mapping, got {type(payload).__name__}.")
        if "schema_version" in payload:
            schema_ver = int(payload["schema_version"])
            if schema_ver != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported LandabilityHead schema_version={schema_ver}; "
                    f"expected {LANDABILITY_SCHEMA_VERSION}."
                )
        else:
            schema_ver = LANDABILITY_SCHEMA_VERSION

        if "label_source" not in payload:
            raise ValueError("Landability checkpoint missing required 'label_source' field.")
        label_source = str(payload["label_source"])
        meta = payload.get("metadata")
        if meta is not None:
            if not isinstance(meta, Mapping):
                raise TypeError(
                    f"Landability checkpoint 'metadata' must be a mapping, got {type(meta).__name__}."
                )
            if "label_source" in meta and str(meta["label_source"]) != LABEL_SOURCE_REAL_SIM:
                raise ValueError(
                    f"Landability checkpoint metadata has forbidden label_source="
                    f"{meta['label_source']!r}; requires {LABEL_SOURCE_REAL_SIM!r}."
                )
            if "schema_version" in meta and int(meta["schema_version"]) != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Landability checkpoint metadata schema_version={meta['schema_version']} "
                    f"!= {LANDABILITY_SCHEMA_VERSION}."
                )
        sha_top = payload.get("policy_ckpt_sha")
        sha_meta = meta.get("policy_ckpt_sha") if isinstance(meta, Mapping) else None
        if sha_top is not None and sha_meta is not None and str(sha_top) != str(sha_meta):
            raise ValueError(
                f"Landability checkpoint internal policy_ckpt_sha mismatch: "
                f"top={sha_top!r} vs metadata={sha_meta!r}."
            )
        policy_sha = str(sha_top if sha_top is not None else (sha_meta or ""))

    if label_source != LABEL_SOURCE_REAL_SIM:
        raise ValueError(
            f"Forbidden LandabilityHead label_source={label_source!r}; "
            f"requires pure {LABEL_SOURCE_REAL_SIM!r} labels."
        )

    sha_matched: bool | None = None
    if expected_policy_ckpt_sha is not None:
        exp = str(expected_policy_ckpt_sha)
        if require_sha_match:
            if not exp:
                raise ValueError("expected_policy_ckpt_sha is empty while require_sha_match=True.")
            if not policy_sha:
                raise ValueError(
                    "Landability checkpoint has empty policy_ckpt_sha while require_sha_match=True "
                    f"(expected {exp!r})."
                )
            if policy_sha != exp:
                raise ValueError(
                    f"Landability checkpoint policy_ckpt_sha mismatch: "
                    f"got {policy_sha!r}, expected {exp!r}."
                )
        sha_matched = bool(exp) and (policy_sha == exp)

    return {
        "schema_version": schema_ver,
        "label_source": label_source,
        "policy_ckpt_sha": policy_sha,
        "landability_ckpt_sha": land_sha,
        "sha_matched": sha_matched,
    }


def validate_policy_ckpt_readonly(
    ckpt_path: str | os.PathLike[str],
    *,
    strict_v3: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Load ``ckpt_path`` strictly read-only on CPU, compute SHA-256, and run v3 validation."""
    src = Path(ckpt_path)
    if not src.is_file():
        raise FileNotFoundError(f"Policy checkpoint not found: {src}")
    sha = compute_file_sha256(src)
    ck = torch.load(os.fspath(src), map_location="cpu", weights_only=False)
    v3_info = validate_v3_checkpoint(ck, strict_v3=bool(strict_v3))
    v3_info["policy_ckpt_sha"] = sha
    return ck, v3_info, sha


# ---------------------------------------------------------------------------
# Unified @torch.no_grad() Rollout Backend Abstraction
# ---------------------------------------------------------------------------


def _slice_plan_dict(plan: Mapping[str, torch.Tensor], idx: Any) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in plan.items() if isinstance(v, torch.Tensor)}


def _move_plan_dict(
    plan: Mapping[str, torch.Tensor], device: str | torch.device
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    return {
        k: (v.to(device=dev) if isinstance(v, torch.Tensor) else v) for k, v in plan.items()
    }


@dataclass
class RolloutStartBatch:
    """Start states & onboard/privileged inputs for closed-loop WM rollout evaluation."""

    obs_state: torch.Tensor
    path_waypoints: torch.Tensor
    obs_tubes: torch.Tensor
    state: torch.Tensor
    xi: torch.Tensor
    e_step_priv: torch.Tensor
    obs_hist: torch.Tensor
    prev_action: torch.Tensor
    plan: dict[str, torch.Tensor]
    prev_prev_action: torch.Tensor | None = None
    xi_hat: torch.Tensor | None = None
    q_legs: torch.Tensor | None = None
    dq_legs: torch.Tensor | None = None
    active_u1_t_dur: torch.Tensor | None = None
    active_stop_1: torch.Tensor | None = None
    replan_mask: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return int(self.obs_state.shape[0])

    @property
    def device(self) -> torch.device:
        return self.obs_state.device

    def to(self, device: str | torch.device) -> RolloutStartBatch:
        dev = torch.device(device)

        def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device=dev)

        return RolloutStartBatch(
            obs_state=self.obs_state.to(device=dev),
            path_waypoints=self.path_waypoints.to(device=dev),
            obs_tubes=self.obs_tubes.to(device=dev),
            state=self.state.to(device=dev),
            xi=self.xi.to(device=dev),
            e_step_priv=self.e_step_priv.to(device=dev),
            obs_hist=self.obs_hist.to(device=dev),
            prev_action=self.prev_action.to(device=dev),
            plan=_move_plan_dict(self.plan, dev),
            prev_prev_action=_mv(self.prev_prev_action),
            xi_hat=_mv(self.xi_hat),
            q_legs=_mv(self.q_legs),
            dq_legs=_mv(self.dq_legs),
            active_u1_t_dur=_mv(self.active_u1_t_dur),
            active_stop_1=_mv(self.active_stop_1),
            replan_mask=_mv(self.replan_mask),
        )

    def slice(self, idx: Any) -> RolloutStartBatch:
        def _sl(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t[idx]

        return RolloutStartBatch(
            obs_state=self.obs_state[idx],
            path_waypoints=self.path_waypoints[idx],
            obs_tubes=self.obs_tubes[idx],
            state=self.state[idx],
            xi=self.xi[idx],
            e_step_priv=self.e_step_priv[idx],
            obs_hist=self.obs_hist[idx],
            prev_action=self.prev_action[idx],
            plan=_slice_plan_dict(self.plan, idx),
            prev_prev_action=_sl(self.prev_prev_action),
            xi_hat=_sl(self.xi_hat),
            q_legs=_sl(self.q_legs),
            dq_legs=_sl(self.dq_legs),
            active_u1_t_dur=_sl(self.active_u1_t_dur),
            active_stop_1=_sl(self.active_stop_1),
            replan_mask=_sl(self.replan_mask),
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RolloutStartBatch:
        required = (
            "obs_state",
            "path_waypoints",
            "obs_tubes",
            "state",
            "xi",
            "e_step_priv",
            "obs_hist",
            "prev_action",
            "plan",
        )
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"RolloutStartBatch mapping missing required keys: {missing}.")
        return cls(
            obs_state=data["obs_state"],
            path_waypoints=data["path_waypoints"],
            obs_tubes=data["obs_tubes"],
            state=data["state"],
            xi=data["xi"],
            e_step_priv=data["e_step_priv"],
            obs_hist=data["obs_hist"],
            prev_action=data["prev_action"],
            plan=dict(data["plan"]),
            prev_prev_action=data.get("prev_prev_action"),
            xi_hat=data.get("xi_hat"),
            q_legs=data.get("q_legs"),
            dq_legs=data.get("dq_legs"),
            active_u1_t_dur=data.get("active_u1_t_dur", data.get("active_t1")),
            active_stop_1=data.get("active_stop_1", data.get("active_stop1")),
            replan_mask=data.get("replan_mask"),
        )


@dataclass
class Plan4Step:
    """External ``K``-step footstep queue candidate handed to a :class:`RolloutBackend`."""

    steps_4: torch.Tensor
    stop_4: torch.Tensor
    first_swing_is_left: torch.Tensor
    mode_idx: torch.Tensor | None = None
    relative: bool = True
    raw_steps_4: torch.Tensor | None = None

    def slice(self, idx: Any) -> Plan4Step:
        return Plan4Step(
            steps_4=self.steps_4[idx],
            stop_4=self.stop_4[idx],
            first_swing_is_left=self.first_swing_is_left[idx],
            mode_idx=None if self.mode_idx is None else self.mode_idx[idx],
            relative=self.relative,
            raw_steps_4=None if self.raw_steps_4 is None else self.raw_steps_4[idx],
        )

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> Plan4Step:
        for req in ("steps_4", "stop_4", "first_swing_is_left"):
            if req not in data:
                raise KeyError(f"Plan4Step mapping missing required key {req!r}.")
        return cls(
            steps_4=data["steps_4"],
            stop_4=data["stop_4"],
            first_swing_is_left=data["first_swing_is_left"],
            mode_idx=data.get("mode_idx"),
            relative=bool(data.get("relative", True)),
            raw_steps_4=data.get("raw_steps_4"),
        )


def _coerce_start_batch(start_batch: RolloutStartBatch | Mapping[str, Any]) -> RolloutStartBatch:
    if isinstance(start_batch, RolloutStartBatch):
        return start_batch
    if isinstance(start_batch, Mapping):
        return RolloutStartBatch.from_mapping(start_batch)
    raise TypeError(
        f"Expected RolloutStartBatch or dict/Mapping, got {type(start_batch).__name__}."
    )


def _coerce_plan_4step(plan_4step: Plan4Step | Mapping[str, Any]) -> Plan4Step:
    if isinstance(plan_4step, Plan4Step):
        return plan_4step
    if isinstance(plan_4step, Mapping):
        return Plan4Step.from_mapping(plan_4step)
    raise TypeError(f"Expected Plan4Step or dict/Mapping, got {type(plan_4step).__name__}.")


def _detach_rollout_dict(out: Mapping[str, Any]) -> dict[str, Any]:
    detached: dict[str, Any] = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            detached[k] = v.detach()
        elif isinstance(v, Mapping):
            detached[k] = {
                sk: (sv.detach() if isinstance(sv, torch.Tensor) else sv) for sk, sv in v.items()
            }
        else:
            detached[k] = v
    return detached


def _fill_default_rollout_schema(
    raw: Mapping[str, Any],
    sb: RolloutStartBatch,
    *,
    horizon: int,
    gamma: float,
) -> dict[str, Any]:
    """Normalize backend output dict so rollout backends expose uniform keys."""
    out = _detach_rollout_dict(raw)
    bsz = sb.batch_size
    dev = sb.state.device
    dtype = torch.float32
    zeros_b = torch.zeros((bsz,), device=dev, dtype=dtype)
    ones_b = torch.ones((bsz,), device=dev, dtype=dtype)
    zeros_b2 = torch.zeros((bsz, 2), device=dev, dtype=dtype)

    if "wm_return" not in out:
        if "sim_return" in out:
            out["wm_return"] = out["sim_return"]
        elif "return" in out:
            out["wm_return"] = out["return"]
        else:
            out["wm_return"] = zeros_b
    wm_ret = out["wm_return"].to(device=dev, dtype=dtype)
    out["wm_return"] = wm_ret

    surv_final = out.setdefault("survival_final", ones_b).to(device=dev, dtype=dtype)
    out["survival_final"] = surv_final
    out.setdefault("survival_mean", surv_final)
    v_h = out.setdefault("v_h", zeros_b).to(device=dev, dtype=dtype)
    out["v_h"] = v_h
    disc_v_h = out.get("discounted_v_h")
    if disc_v_h is None:
        disc_v_h = (float(gamma) ** int(horizon)) * surv_final * v_h
    out["discounted_v_h"] = disc_v_h.to(device=dev, dtype=dtype)
    out.setdefault("total_return", wm_ret + out["discounted_v_h"])
    out.setdefault("rew_mean", wm_ret / float(max(1, int(horizon))))
    out.setdefault("fall_prob", (1.0 - surv_final).clamp(0.0, 1.0))
    out.setdefault("e_land_xy", zeros_b)
    out.setdefault("e_land_yaw", zeros_b)
    out.setdefault("has_td", torch.zeros((bsz,), device=dev, dtype=torch.bool))
    out.setdefault("touchdown_count", zeros_b)
    out.setdefault("peak_tilt_rad", zeros_b)
    out.setdefault("max_slip", zeros_b)
    out.setdefault("max_torque_ratio", zeros_b)
    out.setdefault("e_dcm_mean", zeros_b)
    out.setdefault("e_dcm_td", zeros_b)
    out.setdefault("final_queue_len", torch.zeros((bsz,), device=dev, dtype=torch.int64))
    out.setdefault("final_state", sb.state.detach())
    out.setdefault("final_e_step_priv", sb.e_step_priv.detach())
    out.setdefault("start_e_step_priv", sb.e_step_priv.detach())
    out.setdefault("final_sole_l_xy", zeros_b2)
    out.setdefault("final_sole_r_xy", zeros_b2)
    out.setdefault("final_sole_l_yaw", zeros_b)
    out.setdefault("final_sole_r_yaw", zeros_b)
    out.setdefault("final_plan", _detach_rollout_dict(sb.plan))
    return out


class RolloutBackend(ABC):
    """Unified ``@torch.no_grad()`` candidate evaluation backend."""

    @abstractmethod
    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        """Evaluate ``plan_4step`` over ``horizon`` closed-loop control ticks without gradients."""

    def assert_frozen(self) -> None:
        """Verify all attached rollout models remain in ``eval()`` with ``requires_grad=False``."""


class WorldModelRolloutBackend(RolloutBackend):
    """Frozen closed-loop WorldModel + Policy + Twin ``target_critic`` evaluation backend.

    Lazily imports ``rollout_footstep_queue_closed_loop`` from ``supermimic.imagination.rollout``
    on first execution (or invokes an injected ``rollout_fn`` for zero-``mjlab`` unit testing).
    """

    def __init__(
        self,
        wm: nn.Module | None,
        policy: nn.Module | None,
        heads: Any,
        target_critic: nn.Module | None = None,
        *,
        gamma: float = 0.99,
        dt: float = 0.02,
        amp_disc: nn.Module | None = None,
        w_amp: float = 0.0,
        add_obs_noise: bool = False,
        default_ds_hold_s: float = 0.60,
        return_trajectories: bool = False,
        imag_step: Any = None,
        rollout_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.wm = wm
        self.policy = policy
        self.heads = heads
        self.target_critic = target_critic
        self.amp_disc = amp_disc
        self.gamma = float(gamma)
        self.dt = float(dt)
        self.w_amp = float(w_amp)
        self.add_obs_noise = bool(add_obs_noise)
        self.default_ds_hold_s = float(default_ds_hold_s)
        self.return_trajectories = bool(return_trajectories)
        self.imag_step = imag_step
        self.rollout_fn = rollout_fn

        self._frozen_modules: list[tuple[str, nn.Module]] = []
        for mod_name, mod in (
            ("wm", wm),
            ("policy", policy),
            ("heads", heads),
            ("target_critic", target_critic),
            ("amp_disc", amp_disc),
        ):
            if isinstance(mod, nn.Module):
                freeze_module(mod)
                self._frozen_modules.append((mod_name, mod))
        self.assert_frozen()

    def assert_frozen(self) -> None:
        for mod_name, mod in self._frozen_modules:
            assert_module_frozen(mod, name=f"WorldModelRolloutBackend.{mod_name}")

    def snapshot_checksums(self) -> dict[str, dict[str, str]]:
        return {mod_name: snapshot_module_checksums(mod) for mod_name, mod in self._frozen_modules}

    def verify_unchanged(
        self, snapshots: Mapping[str, Mapping[str, str]], *, raise_on_diff: bool = True
    ) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for mod_name, mod in self._frozen_modules:
            if mod_name in snapshots:
                out[mod_name] = verify_module_unchanged(
                    mod,
                    snapshots[mod_name],
                    name=f"WorldModelRolloutBackend.{mod_name}",
                    raise_on_diff=raise_on_diff,
                )
        return out

    @torch.no_grad()
    def evaluate(
        self,
        start_batch: RolloutStartBatch | Mapping[str, Any],
        plan_4step: Plan4Step | Mapping[str, Any],
        *,
        horizon: int = 36,
    ) -> dict[str, Any]:
        self.assert_frozen()
        h = int(horizon)
        if h < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        sb = _coerce_start_batch(start_batch)
        p4 = _coerce_plan_4step(plan_4step)

        fn = self.rollout_fn
        if fn is None:
            from supermimic.imagination.rollout import rollout_footstep_queue_closed_loop

            fn = rollout_footstep_queue_closed_loop

        raw_out = fn(
            self.wm,
            self.policy,
            self.heads,
            self.target_critic,
            sb.state.detach(),
            sb.obs_hist.detach(),
            sb.prev_action.detach(),
            sb.xi.detach(),
            _detach_rollout_dict(sb.plan),
            p4.steps_4.detach(),
            p4.stop_4.detach(),
            p4.first_swing_is_left.detach(),
            horizon=h,
            gamma=self.gamma,
            dt=self.dt,
            relative=bool(p4.relative),
            amp_disc=self.amp_disc,
            w_amp=self.w_amp,
            add_obs_noise=self.add_obs_noise,
            prev_prev_action=None if sb.prev_prev_action is None else sb.prev_prev_action.detach(),
            default_ds_hold_s=self.default_ds_hold_s,
            return_trajectories=self.return_trajectories,
            imag_step=self.imag_step,
        )
        return _fill_default_rollout_schema(raw_out, sb, horizon=h, gamma=self.gamma)


# ---------------------------------------------------------------------------
# Lazy Footstep-Walk Checkpoint / Env / Landability Loaders
# ---------------------------------------------------------------------------


def load_v3_models_from_checkpoint(
    ckpt_path: str | os.PathLike[str],
    *,
    device: str = "cpu",
    strict_v3: bool = True,
    load_wm: bool = True,
    load_heads: bool | None = None,
) -> dict[str, Any]:
    """Lazily reconstruct frozen v3 ``FootstepWalkPolicy``, ``WorldModel``, ``AnalyticHeads``,
    and EMA Twin ``target_critic`` strictly read-only from ``ckpt_path``.
    """
    from supermimic.policy.nets import Critic, CriticCfg, FootstepWalkPolicy, PolicyCfg

    ck, v3_info, sha = validate_policy_ckpt_readonly(ckpt_path, strict_v3=strict_v3)
    cfg = ck.get("config") if isinstance(ck.get("config"), Mapping) else {}
    env_cfg = cfg.get("env") if isinstance(cfg.get("env"), Mapping) else {}
    pol_cfg_raw = dict(cfg.get("policy", {})) if isinstance(cfg.get("policy"), Mapping) else {}

    obs_history = int(pol_cfg_raw.get("history", env_cfg.get("obs_history", _DEFAULT_OBS_HISTORY)))
    stand_pelvis_z = float(env_cfg.get("stand_pelvis_z", _DEFAULT_STAND_PELVIS_Z))
    lock_waist = bool(env_cfg.get("lock_waist", False))

    pol_cfg_raw["footstep_walk"] = True
    pol_cfg_raw["omni_walk"] = False
    pol_cfg_raw["free_walk"] = False
    pol_cfg_raw.setdefault("history", obs_history)
    pol_cfg_raw.setdefault("goal_dim", 17)
    pol_cfg_raw.setdefault("cmd_dim", 17)
    valid_pfields = {f.name for f in dataclasses.fields(PolicyCfg)}
    pcfg = PolicyCfg(
        **{k: _to_tuples_recursive(v) for k, v in pol_cfg_raw.items() if k in valid_pfields}
    )
    policy = FootstepWalkPolicy(pcfg).to(device)
    policy.load_state_dict(ck["policy"], strict=True)
    freeze_module(policy)

    target_critic: Any = None
    tc_sd = ck.get("target_critic")
    if not isinstance(tc_sd, Mapping) and not strict_v3:
        tc_sd = ck.get("critic")
    if isinstance(tc_sd, Mapping):
        cri_cfg_raw = dict(cfg.get("critic", {})) if isinstance(cfg.get("critic"), Mapping) else {}
        cri_cfg_raw.setdefault("footstep_walk", True)
        cri_cfg_raw.setdefault("omni_walk", False)
        cri_cfg_raw.setdefault("free_walk", False)
        if not any(str(k).startswith("mlp2.") for k in tc_sd):
            cri_cfg_raw["twin"] = False
        valid_cfields = {f.name for f in dataclasses.fields(CriticCfg)}
        ccfg = CriticCfg(
            **{k: _to_tuples_recursive(v) for k, v in cri_cfg_raw.items() if k in valid_cfields}
        )
        target_critic = Critic(ccfg, pcfg=pcfg).to(device)
        target_critic.load_state_dict(tc_sd, strict=True)
        freeze_module(target_critic)

    wm: Any = None
    heads: Any = None
    state_spec: Any = None
    imag_step: Any = None
    pt_cfg = cfg.get("policy_trainer") if isinstance(cfg.get("policy_trainer"), Mapping) else {}
    raw_irm = pt_cfg.get("imag_reward_min", -0.25)
    imag_reward_min = -0.25 if raw_irm is None else float(raw_irm)
    q0_full_np: np.ndarray | None = None
    dt = _DEFAULT_STEP_DT
    want_heads = bool(load_wm) if load_heads is None else bool(load_heads or load_wm)

    if load_wm:
        if "wm" not in ck or not isinstance(ck["wm"], Mapping):
            raise ValueError(f"Checkpoint {ckpt_path} missing 'wm' state_dict required for WM.")
        if "world_model" not in cfg or not isinstance(cfg["world_model"], Mapping):
            raise ValueError(
                f"Checkpoint {ckpt_path} missing 'config.world_model' required to build WorldModel."
            )

    if want_heads:
        from supermimic.data.motion_convert import G1_JOINT_NAMES, load_g1_model
        from supermimic.deploy.export import constants_from_mjlab
        from supermimic.envs.mdp.rewards import TrackingRewardCfg, joint_torque_constants
        from supermimic.envs.tracking_env_cfg import ANCHOR_BODY, ROOT_BODY, TRACKED_BODIES
        from supermimic.kinematics.g1_fk import G1Kinematics
        from supermimic.world_model.heads import AnalyticHeads
        from supermimic.world_model.state_spec import StateSpec, StateSpecCfg

        c = constants_from_mjlab(list(G1_JOINT_NAMES))
        q0_full = torch.as_tensor(c["default_joint_pos"], dtype=torch.float32, device=device)
        if lock_waist:
            from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

            q0_full[list(LOCKED_JOINT_IDS)] = 0.0
        q0_full_np = q0_full.detach().cpu().numpy().astype(np.float32, copy=True)

        g1_model = load_g1_model()
        jnt_rng = torch.as_tensor(g1_model.jnt_range[1:], dtype=torch.float32, device=device)
        mid, half = jnt_rng.mean(-1), 0.5 * (jnt_rng[:, 1] - jnt_rng[:, 0])
        soft_full = torch.stack([mid - 0.9 * half, mid + 0.9 * half], dim=-1)
        elbow_cap = env_cfg.get("elbow_soft_upper", 1.30)
        if elbow_cap is not None:
            ec = float(elbow_cap)
            soft_full[18, 1] = min(float(soft_full[18, 1].item()), ec)
            soft_full[25, 1] = min(float(soft_full[25, 1].item()), ec)

        raw_rc = ck.get("reward_cfg")
        valid_rfields = {f.name for f in dataclasses.fields(TrackingRewardCfg)}
        if isinstance(raw_rc, Mapping):
            rc_kw = {
                k: _to_tuples_recursive(v) for k, v in raw_rc.items() if k in valid_rfields
            }
            rc_kw.setdefault("footstep_walk", True)
            rc_kw.setdefault("stand_pelvis_z", stand_pelvis_z)
            reward_cfg = TrackingRewardCfg(**rc_kw)
        else:
            reward_cfg = TrackingRewardCfg(footstep_walk=True, stand_pelvis_z=stand_pelvis_z)

        pd = None
        if float(getattr(reward_cfg, "w_joint_torque", 0.0)) != 0.0:
            jt_params = frozenset(inspect.signature(joint_torque_constants).parameters)
            jt_kw = {"unitree_hip_roll_effort": True} if "unitree_hip_roll_effort" in jt_params else {}
            jw = _to_tuples_recursive(env_cfg.get("joint_torque_jw", ()))
            jw_def = float(env_cfg.get("joint_torque_jw_default", 0.1))
            pd = joint_torque_constants(jw, jw_def, device, **jt_kw)

        fk = G1Kinematics(g1_model, device=device)
        heads = AnalyticHeads(
            fk, TRACKED_BODIES, ANCHOR_BODY, ROOT_BODY, soft_full, q0_full, reward_cfg, pd=pd
        )

        wmc_raw = (
            dict(cfg["world_model"])
            if isinstance(cfg.get("world_model"), Mapping)
            else {}
        )
        ssc_raw = dict(wmc_raw.pop("state_spec", {}))
        valid_sfields = {f.name for f in dataclasses.fields(StateSpecCfg)}
        ss_kw = {k: _to_tuples_recursive(v) for k, v in ssc_raw.items() if k in valid_sfields}
        if not load_wm:
            ss_kw.setdefault("omni_walk", True)
        ss_cfg = StateSpecCfg(**ss_kw)
        dt = float(ss_cfg.dt)

        if load_wm:
            from supermimic.imagination.compiled import ImagStep
            from supermimic.world_model.world_model import WorldModel, WorldModelCfg

            valid_wfields = {f.name for f in dataclasses.fields(WorldModelCfg)}
            wm_cfg = WorldModelCfg(
                **{k: _to_tuples_recursive(v) for k, v in wmc_raw.items() if k in valid_wfields},
                state_spec=ss_cfg,
            )
            wm = WorldModel(wm_cfg, heads, device)
            wm.load_state_dict(ck["wm"], strict=True)
            freeze_module(wm)
            state_spec = wm.spec
            raw_td_thr = pt_cfg.get("footstep_td_miss_threshold")
            if raw_td_thr is None:
                raw_td_thr = pt_cfg.get("td_miss_threshold")
            raw_bc_h = pt_cfg.get("footstep_body_contact_min_height")
            if raw_bc_h is None:
                raw_bc_h = pt_cfg.get("body_contact_min_height")
            imag_step = ImagStep(
                wm,
                q0_full,
                compile_mode=None,
                footstep_walk=True,
                stand_pelvis_z=stand_pelvis_z,
                imag_reward_min=imag_reward_min,
                td_miss_threshold=0.30 if raw_td_thr is None else float(raw_td_thr),
                body_contact_min_height=0.12 if raw_bc_h is None else float(raw_bc_h),
            )
        else:
            state_spec = StateSpec(ss_cfg, device)

    cfg_copy = dict(cfg)
    del ck

    return {
        "wm": wm,
        "policy": policy,
        "heads": heads,
        "state_spec": state_spec,
        "imag_step": imag_step,
        "imag_reward_min": imag_reward_min,
        "target_critic": target_critic,
        "config": cfg_copy,
        "v3_info": v3_info,
        "policy_ckpt_sha": sha,
        "obs_history": obs_history,
        "stand_pelvis_z": stand_pelvis_z,
        "q0_full_np": q0_full_np,
        "dt": dt,
    }


def build_live_footstep_env(
    ck_cfg: Mapping[str, Any],
    *,
    num_envs: int,
    device: str,
    seed: int,
    ego_clutter: bool = False,
    domain_randomization: bool = False,
    obs_noise: bool = False,
    reset_noise: bool = False,
) -> Any:
    """Lazily build a live MuJoCo Warp ``footstep_walk`` ``ManagerBasedRlEnv``."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.utils.torch import configure_torch_backends

    from supermimic.envs import (
        SuperMimicEnvCfgArgs,
        apply_elbow_soft_upper_limit,
        make_default_footstep_walk_reward_cfg,
        make_env_cfg,
    )
    from supermimic.envs.tracking_env_cfg import keep_nominal_waist_roll_soft_limits

    ck_env = ck_cfg.get("env", {}) if isinstance(ck_cfg.get("env"), Mapping) else {}
    ck_pol = ck_cfg.get("policy", {}) if isinstance(ck_cfg.get("policy"), Mapping) else {}
    obs_hist = int(ck_pol.get("history", ck_env.get("obs_history", _DEFAULT_OBS_HISTORY)))
    lock_waist = bool(ck_env.get("lock_waist", False))
    locked_ids: tuple[int, ...] = ()
    if lock_waist:
        from supermimic.envs.lock_waist import LOCKED_JOINT_IDS

        locked_ids = tuple(LOCKED_JOINT_IDS)

    waist_kw: dict[str, Any] = {}
    if not lock_waist:
        wr = ck_env.get("waist_roll_range", 0.72)
        waist_kw = {
            "waist_coupling": bool(ck_env.get("waist_coupling", True)),
            "waist_coupling_k": float(ck_env.get("waist_coupling_k", 1.4)),
            "waist_coupling_c": float(ck_env.get("waist_coupling_c", 0.95)),
            "waist_roll_range": None if wr is None else float(wr),
            "waist_roll_model_soft_limits": bool(
                ck_env.get("waist_roll_model_soft_limits", False)
            ),
            "dr_waist_roll_damping": _opt_tuple2(ck_env.get("dr_waist_roll_damping", (0.0, 3.6))),
            "dr_waist_roll_friction": _opt_tuple2(
                ck_env.get("dr_waist_roll_friction", (0.0, 2.0))
            ),
        }

    dr_kw: dict[str, Any] = {}
    if domain_randomization:
        dr_kw = {
            "dr_kp_range": _opt_tuple2(ck_env.get("dr_kp_range", (0.85, 1.15))),
            "dr_torso_mass_add": _opt_tuple2(ck_env.get("dr_torso_mass_add", (0.0, 1.8))),
            "dr_action_delay_substeps": int(ck_env.get("dr_action_delay_substeps", 4)),
            "dr_knee_effort_scale": _opt_tuple2(ck_env.get("dr_knee_effort_scale", None)),
        }

    env_args = SuperMimicEnvCfgArgs(
        npz_files=[],
        num_envs=max(1, int(num_envs)),
        history_length=obs_hist,
        obs_history=obs_hist,
        episode_length_s=20.0,
        action_noise_std=0.0,
        obs_noise=bool(obs_noise),
        reset_noise=bool(reset_noise),
        domain_randomization=bool(domain_randomization),
        replay_capacity=4,
        record_transitions=False,
        seed=int(seed),
        lock_waist=lock_waist,
        lock_waist_refs=str(ck_env.get("lock_waist_refs", "feasible")),
        locked_action_weight=float(ck_env.get("locked_action_weight", -0.1)),
        rough_flat=bool(ck_env.get("rough_flat", True)),
        max_roughness_m=float(ck_env.get("max_roughness_m", 0.008)),
        stand_pelvis_z=float(ck_env.get("stand_pelvis_z", _DEFAULT_STAND_PELVIS_Z)),
        elbow_soft_upper=float(ck_env.get("elbow_soft_upper", 1.30)),
        tilt_hinge_weight=float(ck_env.get("tilt_hinge_weight", -20.0)),
        tilt_hinge_knee=float(ck_env.get("tilt_hinge_knee", 0.21)),
        joint_torque_weight=float(ck_env.get("joint_torque_weight", -0.02)),
        joint_vel_hinge_weight=float(ck_env.get("joint_vel_hinge_weight", -0.05)),
        joint_vel_hinge_thr=float(ck_env.get("joint_vel_hinge_thr", 12.0)),
        unitree_hip_roll_effort=True,
        footstep_walk=True,
        **dr_kw,
        **waist_kw,
    )
    env_args.footstep_walk_reward_cfg = make_default_footstep_walk_reward_cfg(env_args, locked_ids)
    env_cfg = make_env_cfg(env_args)
    if ego_clutter:
        from supermimic.envs.ego_clutter_generator import add_collision_slots

        previous_editor = env_cfg.scene.spec_fn

        def edit_spec(spec):
            if previous_editor is not None:
                previous_editor(spec)
            add_collision_slots(spec)

        env_cfg.scene.spec_fn = edit_spec
        env_cfg.events.pop("random_velocity_impulse", None)
    configure_torch_backends()
    env = ManagerBasedRlEnv(env_cfg, device=device)
    if env_args.waist_roll_range is not None and not env_args.waist_roll_model_soft_limits:
        keep_nominal_waist_roll_soft_limits(env)
    apply_elbow_soft_upper_limit(env, env_args.elbow_soft_upper)
    env.reset()
    return env


def load_validated_landability_head(
    landability_ckpt: str | None,
    *,
    no_landability: bool,
    expected_policy_ckpt_sha: str | None,
    require_sha_match: bool,
    device: str,
) -> tuple[Any | None, dict[str, Any] | None, str]:
    """Optionally validate and load a frozen pure ``real_sim`` ``LandabilityHead``."""
    if no_landability or landability_ckpt is None:
        return None, None, ""
    info = validate_landability_checkpoint(
        landability_ckpt,
        expected_policy_ckpt_sha=expected_policy_ckpt_sha if expected_policy_ckpt_sha else None,
        require_sha_match=bool(require_sha_match),
    )
    head = LandabilityHead.from_checkpoint(landability_ckpt, map_location=device)
    freeze_module(head)
    land_sha = str(info.get("landability_ckpt_sha") or "")
    return head, info, land_sha


__all__ = [
    "PRIV_ERR_DIM",
    "PRIV_STATE_DIM",
    "PRIV_XI_DIM",
    "V3_CRITIC_IN_DIM",
    "Plan4Step",
    "RolloutBackend",
    "RolloutStartBatch",
    "WorldModelRolloutBackend",
    "assert_module_frozen",
    "build_live_footstep_env",
    "compute_file_sha256",
    "freeze_module",
    "load_v3_models_from_checkpoint",
    "load_validated_landability_head",
    "snapshot_module_checksums",
    "validate_landability_checkpoint",
    "validate_policy_ckpt_readonly",
    "validate_v3_checkpoint",
    "verify_module_unchanged",
]
