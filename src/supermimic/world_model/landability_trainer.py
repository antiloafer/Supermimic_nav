"""Pure-PyTorch/NumPy offline trainer, calibration, and evaluation for ``LandabilityHead``.

Zero ``mjlab`` and zero ``mujoco`` imports (no ``sklearn`` dependency) so offline training,
calibration, dataset provenance validation, and unit tests run standalone without simulator setup.

Design guarantees (spec §5.2.5, §5.2.6, §5.4; Decisions C1–C4, D2, E1):
* **Strict real-sim provenance (C3)**: hard-rejects any buffer, dict, or ``.pt`` payload whose
  ``label_source != "real_sim"`` (zero world-model counterfactual augmentation).
* **Strict checkpoint anti-mixing (D2)**: merging multiple datasets hard-rejects any
  ``policy_ckpt_sha`` mismatch (including empty vs. non-empty or ``footstep_walk_v2`` vs.
  ``footstep_walk_v3``). No default or option silently mixes cross-checkpoint labels.
* **Leakage-free splitting & calibration**: step-start (``phi=0``) and mid-swing snapshots from the
  same physical step share ``step_group_id`` and always land in the same split; the input
  normalizer is fitted strictly on the unpushed training split; scalar temperature scaling is fitted
  post-hoc on the unpushed validation split.
* **Single-source ``xi_hat[0:6]`` augmentation**: calls ``model(x)`` in ``train()`` mode so
  :class:`LandabilityHead` applies ``xi_noise_std`` and ``xi_dropout_prob`` once without duplicate
  perturbation in the trainer.
* **Complete decoupling (C4)**: zero references to ``DynamicsMLP`` or ``FootContactHead``.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from supermimic.data.landability_collect_mix import (
    BUCKET_NAME_TO_ID,
    BUCKET_NAMES,
    BUCKET_UNKNOWN,
    SRC_NAMES,
    SRC_UNKNOWN,
)
from supermimic.data.step_outcome_buffer import (
    DEFAULT_STEP_OUTCOME_THRESHOLDS,
    LABEL_SOURCE_REAL_SIM,
    LANDABILITY_INPUT_DIM,
    LANDABILITY_MARGIN_DIM,
    StepOutcomeBuffer,
    StepOutcomeThresholds,
    compute_step_feasible,
)
from supermimic.planner.landability_np import (
    LANDABILITY_MARGIN_NAMES,
    LANDABILITY_SCHEMA_VERSION,
)
from supermimic.world_model.landability import (
    LandabilityCfg,
    LandabilityHead,
    LandabilityOutput,
)

CONTINUOUS_MARGIN_NAMES: tuple[str, ...] = LANDABILITY_MARGIN_NAMES[:6]
_NUM_CONTINUOUS_MARGINS: int = 6
_BUCKET_ORDER: tuple[str, ...] = (
    "unpushed",
    "pushed",
    "retargeted",
    "not_retargeted",
    "mid_swing",
    "step_start",
)

# Collection-mix v2 (M1.1) provenance slices: legacy / unlabeled rows carry code 255 ("unknown").
assert BUCKET_UNKNOWN == SRC_UNKNOWN == 255
SOURCE_CODE_UNKNOWN: int = BUCKET_UNKNOWN
DEFAULT_CALIB_BUCKETS: tuple[str, ...] = ("natural", "unknown")
DEFAULT_MIN_SLICE_SAMPLES: int = 50
ENV_BUCKET_SLICE_PREFIX: str = "bucket="
CMD_SOURCE_SLICE_PREFIX: str = "src_u1="
_SOURCE_FIELD_NAMES: tuple[str, ...] = ("cmd_source_u1", "cmd_source_u2", "env_bucket")
# Stats that are masked to NaN (rendered ``N/A``) on provenance slices with too few samples.
_SLICE_STAT_KEYS: tuple[str, ...] = (
    "auroc",
    "ece",
    "brier",
    "nll",
    "accuracy",
    "high_risk_fpr",
    "fall_auroc",
    "fall_brier",
    "margin_feasible_rate",
    "margin_feasible_accuracy",
    "margin_feasible_high_risk_fpr",
)


def _ordered_code_names(names: Mapping[int, str]) -> tuple[tuple[int, str], ...]:
    """Return ``(code, name)`` pairs sorted by code (``255``/unknown therefore last)."""
    return tuple((int(k), str(names[k])) for k in sorted(names))


def env_bucket_slice_name(code: int) -> str:
    """Bucket slice key used by :func:`evaluate_landability` (e.g. ``"bucket=natural"``)."""
    c = int(code)
    return f"{ENV_BUCKET_SLICE_PREFIX}{BUCKET_NAMES.get(c, f'code_{c}')}"


def cmd_source_slice_name(code: int) -> str:
    """Command-source slice key used by :func:`evaluate_landability` (e.g. ``"src_u1=uniform"``)."""
    c = int(code)
    return f"{CMD_SOURCE_SLICE_PREFIX}{SRC_NAMES.get(c, f'code_{c}')}"


def parse_calib_buckets(spec: str | int | Sequence[str | int] | None) -> tuple[str, ...]:
    """Normalize a calibration-bucket spec into canonical, de-duplicated bucket names.

    Accepts ``None`` (-> :data:`DEFAULT_CALIB_BUCKETS`), a comma-separated string
    (``"natural,unknown"``), a single name / integer code, or a sequence of names / codes.
    Valid names are the values of ``BUCKET_NAMES`` (``natural``, ``momentum``, ``uniform``,
    ``boundary``, ``unknown``); raises ``ValueError`` on unknown entries or an empty spec.
    """
    if spec is None:
        return DEFAULT_CALIB_BUCKETS
    if isinstance(spec, str):
        raw: list[str | int] = [p.strip() for p in spec.split(",") if p.strip()]
    elif isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        raw = [int(spec)]
    else:
        raw = list(spec)
    out: list[str] = []
    for item in raw:
        if isinstance(item, bool):
            raise TypeError(f"Invalid calibration bucket {item!r} (expected str or int, not bool)")
        if isinstance(item, (int, np.integer)):
            code = int(item)
            if code not in BUCKET_NAMES:
                raise ValueError(
                    f"Unknown calibration bucket code {code}; expected one of {sorted(BUCKET_NAMES)}"
                )
            name = str(BUCKET_NAMES[code])
        else:
            name = str(item).strip().lower()
            if name not in BUCKET_NAME_TO_ID:
                raise ValueError(
                    f"Unknown calibration bucket {item!r}; expected one of "
                    f"{[BUCKET_NAMES[k] for k in sorted(BUCKET_NAMES)]}"
                )
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError(f"calib_buckets must name at least one bucket, got {spec!r}")
    return tuple(out)


def calib_bucket_mask(
    env_bucket: torch.Tensor | np.ndarray | Sequence[int],
    calib_buckets: str | int | Sequence[str | int] | None,
) -> torch.Tensor:
    """Boolean ``(N,)`` CPU mask of rows whose ``env_bucket`` code lies in ``calib_buckets``."""
    names = parse_calib_buckets(calib_buckets)
    ids = torch.tensor([int(BUCKET_NAME_TO_ID[n]) for n in names], dtype=torch.int64)
    if torch.is_tensor(env_bucket):
        eb = env_bucket.detach().cpu().to(dtype=torch.int64).reshape(-1)
    else:
        eb = torch.as_tensor(np.asarray(env_bucket), dtype=torch.int64).reshape(-1)
    return torch.isin(eb, ids)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _validate_label_source(label_source: Any, *, context: str = "") -> str:
    if isinstance(label_source, str) and label_source == LABEL_SOURCE_REAL_SIM:
        return LABEL_SOURCE_REAL_SIM
    where = f" in {context}" if context else ""
    raise ValueError(
        f"Invalid label_source={label_source!r}{where}; Decision C3 strictly requires "
        f"{LABEL_SOURCE_REAL_SIM!r} (WM counterfactual labels are forbidden)."
    )


def _normalize_thresholds(
    thresholds: StepOutcomeThresholds | Mapping[str, Any] | None,
) -> StepOutcomeThresholds:
    if thresholds is None:
        return DEFAULT_STEP_OUTCOME_THRESHOLDS
    if isinstance(thresholds, StepOutcomeThresholds):
        return thresholds
    if isinstance(thresholds, Mapping):
        return StepOutcomeThresholds.from_dict(dict(thresholds))
    raise TypeError(
        f"thresholds must be StepOutcomeThresholds, dict/Mapping, or None, got {type(thresholds)}"
    )


def _to_1d_float64_np(values: torch.Tensor | np.ndarray | Sequence[float]) -> np.ndarray:
    if torch.is_tensor(values):
        arr = values.detach().cpu().to(dtype=torch.float64).numpy()
    else:
        arr = np.asarray(values, dtype=np.float64)
    return arr.reshape(-1)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Overflow-safe float64 logistic sigmoid."""
    pos = x >= 0.0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _bce_nll_from_logits_np(logits: np.ndarray, labels: np.ndarray, temp: float) -> float:
    """Overflow-safe mean binary cross-entropy NLL for ``logits / temp``."""
    scaled = logits / float(temp)
    return float(np.mean(np.logaddexp(0.0, scaled) - labels * scaled))


def _format_float(value: Any, fmt: str = ".4f", na: str = "N/A") -> str:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return na
    if not math.isfinite(f):
        return na
    return format(f, fmt)


def _extract_ordered_valid_indices(buf: StepOutcomeBuffer) -> torch.Tensor:
    """Return valid slot indices in ``[0, buf.capacity)`` ordered oldest -> newest."""
    return buf._ordered_valid_indices()


def _make_adamw(model: LandabilityHead, *, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Build AdamW decaying only ``ndim >= 2`` weight matrices (no decay on 1-D biases)."""
    wd = float(weight_decay)
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": wd})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=float(lr))


def _cosine_lr(epoch_idx: int, total_epochs: int, base_lr: float, min_lr_ratio: float) -> float:
    """Cosine learning-rate schedule from ``base_lr`` down to ``min_lr_ratio * base_lr``."""
    if total_epochs <= 1:
        return float(base_lr)
    progress = float(epoch_idx) / float(total_epochs - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    ratio = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine
    return float(base_lr) * ratio


# ---------------------------------------------------------------------------
# 1. Pure PyTorch / NumPy Metrics & Calibration Functions
# ---------------------------------------------------------------------------


def compute_auroc(
    probs: torch.Tensor | np.ndarray | Sequence[float],
    labels: torch.Tensor | np.ndarray | Sequence[float],
) -> float:
    """Exact rank / Mann-Whitney-U AUROC with average-rank tie handling.

    Returns ``float("nan")`` on empty inputs, non-finite probabilities, or single-class labels
    (all positive or all negative).
    """
    p = _to_1d_float64_np(probs)
    y_raw = _to_1d_float64_np(labels)
    if p.size != y_raw.size:
        raise ValueError(f"probs and labels length mismatch: {p.size} vs {y_raw.size}")
    if p.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(y_raw))):
        return float("nan")

    y = y_raw > 0.5
    n_pos = int(np.sum(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    n = p_sorted.size

    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = p_sorted[1:] != p_sorted[:-1]
    edges = np.flatnonzero(diff)
    starts = edges[:-1]
    ends = edges[1:]
    # 1-based average ranks over each tie group [start, end).
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))
    ranks_sorted = np.repeat(avg_ranks, ends - starts)

    rank_sum_pos = float(np.sum(ranks_sorted[y_sorted]))
    u_stat = rank_sum_pos - 0.5 * float(n_pos) * float(n_pos + 1)
    auroc = u_stat / (float(n_pos) * float(n_neg))
    return float(np.clip(auroc, 0.0, 1.0))


def compute_ece(
    probs: torch.Tensor | np.ndarray | Sequence[float],
    labels: torch.Tensor | np.ndarray | Sequence[float],
    *,
    num_bins: int = 15,
) -> float:
    """Equal-width ``[0, 1]`` binned Expected Calibration Error ``sum_b (n_b/N) |acc_b - conf_b|``.

    Returns ``float("nan")`` for empty or non-finite inputs.
    """
    nb = int(num_bins)
    if nb < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    p = _to_1d_float64_np(probs)
    y = _to_1d_float64_np(labels)
    if p.size != y.size:
        raise ValueError(f"probs and labels length mismatch: {p.size} vs {y.size}")
    if p.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(y))):
        return float("nan")

    p_clip = np.clip(p, 0.0, 1.0)
    bin_idx = np.clip(np.floor(p_clip * nb).astype(np.int64), 0, nb - 1)
    sum_conf = np.bincount(bin_idx, weights=p_clip, minlength=nb)
    sum_acc = np.bincount(bin_idx, weights=y, minlength=nb)
    return float(np.sum(np.abs(sum_acc - sum_conf)) / float(p_clip.size))


def compute_brier(
    probs: torch.Tensor | np.ndarray | Sequence[float],
    labels: torch.Tensor | np.ndarray | Sequence[float],
) -> float:
    """Mean squared error ``mean((probs - labels)^2)`` (returns ``nan`` on empty/non-finite)."""
    p = _to_1d_float64_np(probs)
    y = _to_1d_float64_np(labels)
    if p.size != y.size:
        raise ValueError(f"probs and labels length mismatch: {p.size} vs {y.size}")
    if p.size == 0 or not (np.all(np.isfinite(p)) and np.all(np.isfinite(y))):
        return float("nan")
    return float(np.mean((p - y) ** 2))


def compute_high_risk_fpr(
    probs: torch.Tensor | np.ndarray | Sequence[float],
    peak_tilt_rad: torch.Tensor | np.ndarray | Sequence[float],
    fell: torch.Tensor | np.ndarray | Sequence[float],
    *,
    high_risk_tilt_deg: float = 20.0,
    decision_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute false-positive rate on high-risk negative steps (``peak_tilt > thr`` or ``fell``).

    Returns ``{"fpr": ..., "num_high_risk": ..., "num_false_positive": ...}`` where ``fpr`` is
    ``float("nan")`` if ``num_high_risk == 0``.
    """
    tilt_deg = float(high_risk_tilt_deg)
    dec_thr = float(decision_threshold)
    if not math.isfinite(tilt_deg):
        raise ValueError(f"high_risk_tilt_deg must be finite, got {high_risk_tilt_deg}")
    if not math.isfinite(dec_thr):
        raise ValueError(f"decision_threshold must be finite, got {decision_threshold}")

    p = _to_1d_float64_np(probs)
    tilt = _to_1d_float64_np(peak_tilt_rad)
    fell_arr = _to_1d_float64_np(fell)
    if not (p.size == tilt.size == fell_arr.size):
        raise ValueError(
            f"probs, peak_tilt_rad, fell length mismatch: {p.size}, {tilt.size}, {fell_arr.size}"
        )

    tilt_thr_rad = math.radians(tilt_deg)
    high_risk = (tilt > tilt_thr_rad) | (fell_arr > 0.5)
    num_hr = int(np.sum(high_risk))
    if num_hr == 0:
        return {"fpr": float("nan"), "num_high_risk": 0.0, "num_false_positive": 0.0}

    false_pos = high_risk & (p >= dec_thr)
    num_fp = int(np.sum(false_pos))
    return {
        "fpr": float(num_fp) / float(num_hr),
        "num_high_risk": float(num_hr),
        "num_false_positive": float(num_fp),
    }


def fit_temperature(
    logits: torch.Tensor | np.ndarray | Sequence[float],
    labels: torch.Tensor | np.ndarray | Sequence[float],
    *,
    init_temp: float = 1.0,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    max_iter: int = 200,
    ece_num_bins: int = 15,
    env_bucket: torch.Tensor | np.ndarray | Sequence[int] | None = None,
    calib_buckets: str | int | Sequence[str | int] | None = None,
) -> dict[str, Any]:
    """Fit scalar post-hoc temperature ``T > 0`` minimizing ``BCEWithLogitsLoss(logits / T, y)``.

    Exploits strict convexity of ``L(alpha) = mean(softplus(alpha * z) - y * alpha * z)`` in
    inverse temperature ``alpha = 1 / T`` on ``[1 / max_temp, 1 / min_temp]`` using a deterministic
    float64 log-grid check plus safeguarded Newton-bisection. Safe on empty, single-class,
    all-zero, tiny, and perfectly separable validation sets; guarantees
    ``nll_after <= nll_before + 1e-7`` when ``1.0`` lies within ``[min_temp, max_temp]``.

    When ``env_bucket`` is supplied, only rows whose bucket belongs to ``calib_buckets`` (default
    ``("natural", "unknown")``) are used to fit the temperature. If no rows match, falls back to
    all rows with a warning and sets ``calib_fallback=True`` in the returned dict.
    """
    t_init = float(init_temp)
    t_min = float(min_temp)
    t_max = float(max_temp)
    n_iter = int(max_iter)
    if not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 < t_min <= t_max):
        raise ValueError(f"Expected 0 < min_temp <= max_temp (finite), got ({t_min}, {t_max})")
    if not (math.isfinite(t_init) and t_init > 0.0):
        raise ValueError(f"init_temp must be finite and > 0, got {init_temp}")
    if n_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    z = _to_1d_float64_np(logits)
    y = _to_1d_float64_np(labels)
    if z.size != y.size:
        raise ValueError(f"logits and labels length mismatch: {z.size} vs {y.size}")

    calib_meta: dict[str, Any] = {}
    if calib_buckets is not None and env_bucket is None:
        raise ValueError("env_bucket must be provided when calib_buckets is specified")
    if env_bucket is not None:
        eff_buckets = parse_calib_buckets(calib_buckets)
        mask_t = calib_bucket_mask(env_bucket, eff_buckets)
        mask_np = mask_t.numpy()
        if mask_np.size != z.size:
            raise ValueError(
                f"env_bucket and logits length mismatch: {mask_np.size} vs {z.size}"
            )
        calib_fallback = False
        if z.size > 0:
            if bool(np.any(mask_np)):
                z = z[mask_np]
                y = y[mask_np]
            else:
                calib_fallback = True
                warnings.warn(
                    f"No rows matched calib_buckets={eff_buckets!r} in fit_temperature; "
                    f"falling back to all {z.size} rows.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        calib_meta = {
            "calib_buckets": list(eff_buckets),
            "calib_count": int(z.size),
            "calib_fallback": calib_fallback,
        }

    base_temp = 1.0 if (t_min <= 1.0 <= t_max) else float(np.clip(t_init, t_min, t_max))

    if z.size == 0 or not (np.all(np.isfinite(z)) and np.all(np.isfinite(y))):
        return {
            "temperature": 1.0,
            "nll_before": float("nan"),
            "nll_after": float("nan"),
            "ece_before": float("nan"),
            "ece_after": float("nan"),
            **calib_meta,
        }

    nll_before = _bce_nll_from_logits_np(z, y, base_temp)
    ece_before = compute_ece(_sigmoid_np(z / base_temp), y, num_bins=ece_num_bins)

    # Single-class or degenerate constant-zero logits: keep uncalibrated temperature safely.
    y_pos = y > 0.5
    if bool(np.all(y_pos)) or bool(np.all(~y_pos)) or bool(np.all(z == 0.0)) or t_min == t_max:
        t_keep = 1.0 if (bool(np.all(y_pos)) or bool(np.all(~y_pos))) else base_temp
        nll_keep = _bce_nll_from_logits_np(z, y, t_keep)
        ece_keep = compute_ece(_sigmoid_np(z / t_keep), y, num_bins=ece_num_bins)
        return {
            "temperature": float(t_keep),
            "nll_before": float(nll_before),
            "nll_after": float(nll_keep),
            "ece_before": float(ece_before),
            "ece_after": float(ece_keep),
            **calib_meta,
        }

    alpha_lo = 1.0 / t_max
    alpha_hi = 1.0 / t_min

    def _grad_hess(alpha: float) -> tuple[float, float]:
        p = _sigmoid_np(alpha * z)
        g = float(np.mean((p - y) * z))
        h = float(np.mean(p * (1.0 - p) * (z * z)))
        return g, h

    g_lo, _ = _grad_hess(alpha_lo)
    g_hi, _ = _grad_hess(alpha_hi)

    if g_lo >= 0.0:
        best_alpha = alpha_lo
    elif g_hi <= 0.0:
        best_alpha = alpha_hi
    else:
        # Strict root in (alpha_lo, alpha_hi); warm-start via coarse log-spaced grid.
        log_grid = np.linspace(math.log(alpha_lo), math.log(alpha_hi), 65)
        cand_alphas = np.unique(
            np.concatenate(
                [
                    np.exp(log_grid),
                    np.array([np.clip(1.0 / t_init, alpha_lo, alpha_hi), 1.0 / base_temp]),
                ]
            )
        )
        grid_nlls = np.array(
            [_bce_nll_from_logits_np(z, y, 1.0 / float(a)) for a in cand_alphas], dtype=np.float64
        )
        best_idx = int(np.argmin(grid_nlls))
        lo = float(cand_alphas[max(0, best_idx - 1)])
        hi = float(cand_alphas[min(cand_alphas.size - 1, best_idx + 1)])
        # Ensure bracket still spans sign change (fall back to full interval if flat).
        if _grad_hess(lo)[0] > 0.0:
            lo = alpha_lo
        if _grad_hess(hi)[0] < 0.0:
            hi = alpha_hi

        alpha = float(cand_alphas[best_idx])
        if not (lo < alpha < hi):
            alpha = math.sqrt(lo * hi)

        for _ in range(n_iter):
            g, h = _grad_hess(alpha)
            if abs(g) <= 1.0e-12:
                break
            if g < 0.0:
                lo = alpha
            else:
                hi = alpha
            if hi - lo <= 1.0e-12 * max(1.0, lo):
                alpha = math.sqrt(lo * hi)
                break
            cand = alpha - g / h if h > 1.0e-18 else float("nan")
            if math.isfinite(cand) and (lo < cand < hi):
                alpha = cand
            else:
                alpha = math.sqrt(lo * hi)
        best_alpha = float(np.clip(alpha, alpha_lo, alpha_hi))

    best_temp = float(np.clip(1.0 / best_alpha, t_min, t_max))
    nll_after = _bce_nll_from_logits_np(z, y, best_temp)

    # Guarantee non-increasing NLL vs baseline (and keep base_temp on flat objective).
    if not math.isfinite(nll_after) or nll_after >= nll_before - 1.0e-15:
        best_temp = float(base_temp)
        nll_after = float(nll_before)

    ece_after = compute_ece(_sigmoid_np(z / best_temp), y, num_bins=ece_num_bins)
    return {
        "temperature": float(best_temp),
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        **calib_meta,
    }


def recompute_feasible_labels(
    margins_7: torch.Tensor | np.ndarray,
    *,
    fell: torch.Tensor | np.ndarray | None = None,
    thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS,
) -> torch.Tensor:
    """Recompute float32 ``feasible`` labels (``0.0``/``1.0``) reusing M0 ``compute_step_feasible``.

    Args:
        margins_7: ``(..., 7)`` tensor in canonical order
            ``[e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, fell_float]``
            (also accepts ``(..., 6)`` when ``fell`` is explicitly provided).
        fell: Optional ``(...,)`` boolean or float ``0/1`` fall indicator overriding column 6.
        thresholds: :class:`StepOutcomeThresholds` to evaluate.

    Returns:
        Contiguous ``float32`` tensor of shape ``margins_7.shape[:-1]`` with values ``0.0``/``1.0``.
    """
    thr = _normalize_thresholds(thresholds)
    m = (
        margins_7.to(dtype=torch.float32)
        if torch.is_tensor(margins_7)
        else torch.as_tensor(margins_7, dtype=torch.float32)
    )
    if m.ndim < 1 or m.shape[-1] not in (_NUM_CONTINUOUS_MARGINS, LANDABILITY_MARGIN_DIM):
        raise ValueError(
            f"margins_7 must have shape (..., 7) or (..., 6) with fell, got {tuple(m.shape)}"
        )
    if fell is None:
        if m.shape[-1] != LANDABILITY_MARGIN_DIM:
            raise ValueError("fell must be provided when margins trailing dim is 6")
        fell_b = m[..., 6] > 0.5
    else:
        f_t = fell.to(device=m.device) if torch.is_tensor(fell) else torch.as_tensor(fell, device=m.device)
        if tuple(f_t.shape) != tuple(m.shape[:-1]):
            raise ValueError(
                f"fell shape {tuple(f_t.shape)} must match margins leading shape {tuple(m.shape[:-1])}"
            )
        fell_b = f_t if f_t.dtype == torch.bool else (f_t > 0.5)

    feas_b = compute_step_feasible(
        fell=fell_b,
        peak_tilt=m[..., 2],
        e_land_xy=m[..., 0],
        e_land_yaw=m[..., 1],
        max_slip=m[..., 3],
        max_torque_ratio=m[..., 4],
        thresholds=thr,
    )
    return feas_b.to(dtype=torch.float32).contiguous()


def predicted_feasible_from_margins(
    margins_6: torch.Tensor | np.ndarray,
    p_fall: torch.Tensor | np.ndarray | None = None,
    *,
    thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS,
    fall_threshold: float = 0.5,
) -> torch.Tensor:
    """Derive online binary feasibility (``float32`` ``0.0``/``1.0``) from predicted continuous margins.

    Enables tightening/relaxing safety thresholds at inference time without retraining.
    """
    m = (
        margins_6.to(dtype=torch.float32)
        if torch.is_tensor(margins_6)
        else torch.as_tensor(margins_6, dtype=torch.float32)
    )
    if m.ndim < 1 or m.shape[-1] not in (_NUM_CONTINUOUS_MARGINS, LANDABILITY_MARGIN_DIM):
        raise ValueError(
            f"margins_6 must have trailing dim 6 (or 7 with p_fall), got {tuple(m.shape)}"
        )
    f_thr = float(fall_threshold)
    if p_fall is None:
        if m.shape[-1] == LANDABILITY_MARGIN_DIM:
            fell_pred = m[..., 6] >= f_thr
        else:
            fell_pred = torch.zeros(m.shape[:-1], dtype=torch.bool, device=m.device)
    else:
        pf = (
            p_fall.to(device=m.device, dtype=torch.float32)
            if torch.is_tensor(p_fall)
            else torch.as_tensor(p_fall, device=m.device, dtype=torch.float32)
        )
        if tuple(pf.shape) != tuple(m.shape[:-1]):
            raise ValueError(
                f"p_fall shape {tuple(pf.shape)} must match margins leading shape {tuple(m.shape[:-1])}"
            )
        fell_pred = pf >= f_thr
    return recompute_feasible_labels(m[..., :6], fell=fell_pred, thresholds=thresholds)


# ---------------------------------------------------------------------------
# 2. Dataset Loading, Provenance Validation & Deterministic Splitting
# ---------------------------------------------------------------------------


@dataclass
class LandabilityDataset:
    """Contiguous tensor dataset extracted from pure real-sim :class:`StepOutcomeBuffer` rows."""

    features: torch.Tensor  # (N, 71) float32
    margins: torch.Tensor  # (N, 7) float32 [e_land_xy, e_land_yaw, peak_tilt, max_slip, torque_ratio, e_dcm, fell]
    feasible: torch.Tensor  # (N,) float32 (0.0 / 1.0)
    fell: torch.Tensor  # (N,) bool
    pushed_in_step: torch.Tensor  # (N,) bool
    retargeted_in_step: torch.Tensor  # (N,) bool
    is_mid_swing: torch.Tensor  # (N,) bool
    step_group_id: torch.Tensor | None = None  # (N,) int64
    cmd_source_u1: torch.Tensor | None = None  # (N,) uint8 (255 = unknown/legacy)
    cmd_source_u2: torch.Tensor | None = None  # (N,) uint8 (255 = unknown/legacy)
    env_bucket: torch.Tensor | None = None  # (N,) uint8 (255 = unknown/legacy)
    label_source: str = LABEL_SOURCE_REAL_SIM
    policy_ckpt_sha: str = ""
    thresholds: StepOutcomeThresholds = DEFAULT_STEP_OUTCOME_THRESHOLDS
    source_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_label_source(self.label_source, context="LandabilityDataset")
        if self.policy_ckpt_sha is None:
            raise ValueError("policy_ckpt_sha must be a string, got None")
        self.policy_ckpt_sha = str(self.policy_ckpt_sha)
        self.thresholds = _normalize_thresholds(self.thresholds)
        self.source_paths = tuple(str(p) for p in self.source_paths)

        if self.features.ndim != 2 or self.features.shape[1] != LANDABILITY_INPUT_DIM:
            raise ValueError(
                f"features must have shape (N, {LANDABILITY_INPUT_DIM}), got {tuple(self.features.shape)}"
            )
        n = int(self.features.shape[0])
        if self.margins.ndim != 2 or self.margins.shape != (n, LANDABILITY_MARGIN_DIM):
            raise ValueError(
                f"margins must have shape ({n}, {LANDABILITY_MARGIN_DIM}), got {tuple(self.margins.shape)}"
            )
        for field_name in ("feasible", "fell", "pushed_in_step", "retargeted_in_step", "is_mid_swing"):
            t = getattr(self, field_name)
            if tuple(t.shape) != (n,):
                raise ValueError(f"{field_name} must have shape ({n},), got {tuple(t.shape)}")
        if self.step_group_id is not None and tuple(self.step_group_id.shape) != (n,):
            raise ValueError(
                f"step_group_id must have shape ({n},), got {tuple(self.step_group_id.shape)}"
            )
        for src_field in _SOURCE_FIELD_NAMES:
            st = getattr(self, src_field)
            if st is None:
                setattr(
                    self,
                    src_field,
                    torch.full(
                        (n,),
                        SOURCE_CODE_UNKNOWN,
                        dtype=torch.uint8,
                        device=self.features.device,
                    ),
                )
            else:
                if tuple(st.shape) != (n,):
                    raise ValueError(
                        f"{src_field} must have shape ({n},), got {tuple(st.shape)}"
                    )
                setattr(self, src_field, st.to(dtype=torch.uint8).contiguous())

        self.features = self.features.to(dtype=torch.float32).contiguous()
        self.margins = self.margins.to(dtype=torch.float32).contiguous()
        self.feasible = self.feasible.to(dtype=torch.float32).contiguous()
        self.fell = self.fell.to(dtype=torch.bool).contiguous()
        self.pushed_in_step = self.pushed_in_step.to(dtype=torch.bool).contiguous()
        self.retargeted_in_step = self.retargeted_in_step.to(dtype=torch.bool).contiguous()
        self.is_mid_swing = self.is_mid_swing.to(dtype=torch.bool).contiguous()
        if self.step_group_id is not None:
            self.step_group_id = self.step_group_id.to(dtype=torch.int64).contiguous()

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def subset(
        self, indices: torch.Tensor | np.ndarray | Sequence[int] | slice
    ) -> LandabilityDataset:
        """Return a new dataset sliced by integer indices, a boolean mask, or a slice."""
        dev = self.features.device
        idx: torch.Tensor | slice
        if isinstance(indices, slice):
            idx = indices
        elif torch.is_tensor(indices):
            if indices.dtype == torch.bool:
                if tuple(indices.shape) != (len(self),):
                    raise ValueError(
                        f"Boolean mask shape {tuple(indices.shape)} must match length {len(self)}"
                    )
                idx = indices.to(device=dev, dtype=torch.bool)
            else:
                if indices.ndim != 1:
                    raise ValueError(f"Index tensor must be 1-D, got shape {tuple(indices.shape)}")
                idx = indices.to(device=dev, dtype=torch.int64)
        else:
            arr = np.asarray(indices)
            if arr.size == 0:
                idx = torch.empty(0, dtype=torch.int64, device=dev)
            elif arr.dtype == np.bool_:
                if arr.shape != (len(self),):
                    raise ValueError(
                        f"Boolean mask shape {arr.shape} must match length {len(self)}"
                    )
                idx = torch.as_tensor(arr, device=dev, dtype=torch.bool)
            else:
                if arr.ndim != 1:
                    raise ValueError(f"Indices must be 1-D, got shape {arr.shape}")
                idx = torch.as_tensor(arr, device=dev, dtype=torch.int64)

        assert self.cmd_source_u1 is not None
        assert self.cmd_source_u2 is not None
        assert self.env_bucket is not None
        return LandabilityDataset(
            features=self.features[idx].contiguous(),
            margins=self.margins[idx].contiguous(),
            feasible=self.feasible[idx].contiguous(),
            fell=self.fell[idx].contiguous(),
            pushed_in_step=self.pushed_in_step[idx].contiguous(),
            retargeted_in_step=self.retargeted_in_step[idx].contiguous(),
            is_mid_swing=self.is_mid_swing[idx].contiguous(),
            step_group_id=None if self.step_group_id is None else self.step_group_id[idx].contiguous(),
            cmd_source_u1=self.cmd_source_u1[idx].contiguous(),
            cmd_source_u2=self.cmd_source_u2[idx].contiguous(),
            env_bucket=self.env_bucket[idx].contiguous(),
            label_source=self.label_source,
            policy_ckpt_sha=self.policy_ckpt_sha,
            thresholds=self.thresholds,
            source_paths=self.source_paths,
        )

    def with_thresholds(
        self, thresholds: StepOutcomeThresholds | Mapping[str, Any]
    ) -> LandabilityDataset:
        """Return a view with ``feasible`` recomputed under new :class:`StepOutcomeThresholds`."""
        thr = _normalize_thresholds(thresholds)
        new_feas = recompute_feasible_labels(self.margins, fell=self.fell, thresholds=thr)
        return LandabilityDataset(
            features=self.features,
            margins=self.margins,
            feasible=new_feas,
            fell=self.fell,
            pushed_in_step=self.pushed_in_step,
            retargeted_in_step=self.retargeted_in_step,
            is_mid_swing=self.is_mid_swing,
            step_group_id=self.step_group_id,
            cmd_source_u1=self.cmd_source_u1,
            cmd_source_u2=self.cmd_source_u2,
            env_bucket=self.env_bucket,
            label_source=self.label_source,
            policy_ckpt_sha=self.policy_ckpt_sha,
            thresholds=thr,
            source_paths=self.source_paths,
        )

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> LandabilityDataset:
        """Move all tensors to ``device``."""
        dev = torch.device(device)
        assert self.cmd_source_u1 is not None
        assert self.cmd_source_u2 is not None
        assert self.env_bucket is not None
        return LandabilityDataset(
            features=self.features.to(device=dev, non_blocking=non_blocking),
            margins=self.margins.to(device=dev, non_blocking=non_blocking),
            feasible=self.feasible.to(device=dev, non_blocking=non_blocking),
            fell=self.fell.to(device=dev, non_blocking=non_blocking),
            pushed_in_step=self.pushed_in_step.to(device=dev, non_blocking=non_blocking),
            retargeted_in_step=self.retargeted_in_step.to(device=dev, non_blocking=non_blocking),
            is_mid_swing=self.is_mid_swing.to(device=dev, non_blocking=non_blocking),
            step_group_id=(
                None
                if self.step_group_id is None
                else self.step_group_id.to(device=dev, non_blocking=non_blocking)
            ),
            cmd_source_u1=self.cmd_source_u1.to(device=dev, non_blocking=non_blocking),
            cmd_source_u2=self.cmd_source_u2.to(device=dev, non_blocking=non_blocking),
            env_bucket=self.env_bucket.to(device=dev, non_blocking=non_blocking),
            label_source=self.label_source,
            policy_ckpt_sha=self.policy_ckpt_sha,
            thresholds=self.thresholds,
            source_paths=self.source_paths,
        )


def _concat_datasets(datasets: Sequence[LandabilityDataset]) -> LandabilityDataset:
    """Concatenate validated datasets sharing ``label_source == 'real_sim'`` and SHA."""
    if not datasets:
        raise ValueError("datasets must be non-empty")
    first = datasets[0]
    _validate_label_source(first.label_source, context="dataset concat")
    dev = first.features.device
    ref_sha = first.policy_ckpt_sha
    for i, ds in enumerate(datasets[1:], start=1):
        _validate_label_source(ds.label_source, context=f"dataset[{i}]")
        if ds.policy_ckpt_sha != ref_sha:
            raise ValueError(
                f"Refusing to concatenate datasets with mismatched policy_ckpt_sha: "
                f"{ref_sha!r} vs {ds.policy_ckpt_sha!r}"
            )
    if len(datasets) == 1:
        return first

    all_have_gid = all(ds.step_group_id is not None for ds in datasets)
    gid_chunks: list[torch.Tensor] = []
    gid_offset = 0
    if all_have_gid:
        for ds in datasets:
            assert ds.step_group_id is not None
            g = ds.step_group_id.to(device=dev, dtype=torch.int64)
            if g.numel() > 0:
                g_min = int(g.min().item())
                g_shifted = g - g_min + gid_offset
                gid_chunks.append(g_shifted)
                gid_offset = int(g_shifted.max().item()) + 1
            else:
                gid_chunks.append(g)

    seen_paths: list[str] = []
    for ds in datasets:
        for p in ds.source_paths:
            if p not in seen_paths:
                seen_paths.append(p)

    return LandabilityDataset(
        features=torch.cat([ds.features.to(dev) for ds in datasets], dim=0),
        margins=torch.cat([ds.margins.to(dev) for ds in datasets], dim=0),
        feasible=torch.cat([ds.feasible.to(dev) for ds in datasets], dim=0),
        fell=torch.cat([ds.fell.to(dev) for ds in datasets], dim=0),
        pushed_in_step=torch.cat([ds.pushed_in_step.to(dev) for ds in datasets], dim=0),
        retargeted_in_step=torch.cat([ds.retargeted_in_step.to(dev) for ds in datasets], dim=0),
        is_mid_swing=torch.cat([ds.is_mid_swing.to(dev) for ds in datasets], dim=0),
        step_group_id=torch.cat(gid_chunks, dim=0) if all_have_gid else None,
        cmd_source_u1=torch.cat(
            [
                ds.cmd_source_u1.to(dev)
                if ds.cmd_source_u1 is not None
                else torch.full((len(ds),), SOURCE_CODE_UNKNOWN, dtype=torch.uint8, device=dev)
                for ds in datasets
            ],
            dim=0,
        ),
        cmd_source_u2=torch.cat(
            [
                ds.cmd_source_u2.to(dev)
                if ds.cmd_source_u2 is not None
                else torch.full((len(ds),), SOURCE_CODE_UNKNOWN, dtype=torch.uint8, device=dev)
                for ds in datasets
            ],
            dim=0,
        ),
        env_bucket=torch.cat(
            [
                ds.env_bucket.to(dev)
                if ds.env_bucket is not None
                else torch.full((len(ds),), SOURCE_CODE_UNKNOWN, dtype=torch.uint8, device=dev)
                for ds in datasets
            ],
            dim=0,
        ),
        label_source=LABEL_SOURCE_REAL_SIM,
        policy_ckpt_sha=ref_sha,
        thresholds=first.thresholds,
        source_paths=tuple(seen_paths),
    )


def _buffer_from_payload_obj(
    payload: Any,
    *,
    label: str,
    map_location: str | torch.device = "cpu",
) -> StepOutcomeBuffer:
    if isinstance(payload, StepOutcomeBuffer):
        _validate_label_source(payload.label_source, context=label)
        if not isinstance(payload.policy_ckpt_sha, str):
            raise TypeError(
                f"policy_ckpt_sha in {label} must be str, got {payload.policy_ckpt_sha!r}"
            )
        target_dev = torch.device(map_location)
        if payload.device == target_dev:
            return payload
        return StepOutcomeBuffer.from_state_dict(payload.state_dict(), device=target_dev)

    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Unsupported StepOutcomeBuffer payload type in {label}: {type(payload).__name__}"
        )

    # Check top-level provenance first so tampered dicts fail with an explicit C3 error.
    if "label_source" in payload:
        _validate_label_source(payload["label_source"], context=label)

    # Wrapper payload format: {"buffer": state_dict, "label_source": "real_sim", "policy_ckpt_sha": ...}
    if "buffer" in payload:
        if "schema_version" in payload:
            sv = payload["schema_version"]
            if isinstance(sv, bool) or not isinstance(sv, int) or sv != LANDABILITY_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported schema_version={sv!r} in {label}; expected {LANDABILITY_SCHEMA_VERSION}"
                )
        inner = payload["buffer"]
        if isinstance(inner, StepOutcomeBuffer):
            _validate_label_source(inner.label_source, context=f"{label}['buffer']")
            if "policy_ckpt_sha" in payload:
                w_raw = payload["policy_ckpt_sha"]
                if not isinstance(w_raw, str):
                    raise ValueError(f"Wrapper policy_ckpt_sha in {label} must be str, got {w_raw!r}")
                if w_raw != str(inner.policy_ckpt_sha):
                    raise ValueError(
                        f"Wrapper policy_ckpt_sha ({w_raw!r}) does not match inner buffer "
                        f"policy_ckpt_sha ({inner.policy_ckpt_sha!r}) in {label}."
                    )
            return _buffer_from_payload_obj(inner, label=f"{label}['buffer']", map_location=map_location)

        if not isinstance(inner, Mapping):
            raise ValueError(
                f"Wrapper payload {label}['buffer'] must be a state_dict mapping or StepOutcomeBuffer, "
                f"got {type(inner).__name__}"
            )
        _validate_label_source(inner.get("label_source"), context=f"{label}['buffer']")
        if "policy_ckpt_sha" in inner and inner["policy_ckpt_sha"] is None:
            raise ValueError(f"Inner buffer policy_ckpt_sha in {label} must be str, got None")
        inner_sha = str(inner.get("policy_ckpt_sha", ""))
        if "policy_ckpt_sha" in payload:
            w_raw = payload["policy_ckpt_sha"]
            if not isinstance(w_raw, str):
                raise ValueError(f"Wrapper policy_ckpt_sha in {label} must be str, got {w_raw!r}")
            if w_raw != inner_sha:
                raise ValueError(
                    f"Wrapper policy_ckpt_sha ({w_raw!r}) does not match inner buffer "
                    f"policy_ckpt_sha ({inner_sha!r}) in {label}."
                )
        inner_dict = dict(inner)
        if "thresholds" not in inner_dict and isinstance(payload.get("thresholds"), Mapping):
            inner_dict["thresholds"] = dict(payload["thresholds"])
        return StepOutcomeBuffer.from_state_dict(inner_dict, device=map_location)

    # Raw StepOutcomeBuffer.state_dict() format.
    if "tensors" in payload and "capacity" in payload:
        _validate_label_source(payload.get("label_source"), context=label)
        if "policy_ckpt_sha" in payload and payload["policy_ckpt_sha"] is None:
            raise ValueError(f"policy_ckpt_sha in {label} must be str, got None")
        return StepOutcomeBuffer.from_state_dict(dict(payload), device=map_location)

    raise ValueError(
        f"Unrecognized StepOutcomeBuffer payload in {label}: expected 'buffer' wrapper or "
        "raw state_dict with 'tensors' and 'capacity'."
    )


def load_step_outcome_payload(
    path: str | Path | Mapping[str, Any],
    *,
    map_location: str | torch.device = "cpu",
) -> StepOutcomeBuffer:
    """Load a ``.pt`` step-outcome file (or already-loaded payload dict) with strict provenance checks.

    Accepts either a raw :meth:`StepOutcomeBuffer.state_dict` or a wrapper dict
    ``{"buffer": state_dict, "label_source": "real_sim", "policy_ckpt_sha": ...}``.
    Hard-rejects ``label_source != "real_sim"`` and wrapper-vs-buffer ``policy_ckpt_sha`` mismatch.
    """
    if isinstance(path, Mapping):
        return _buffer_from_payload_obj(path, label="<dict>", map_location=map_location)
    if isinstance(path, StepOutcomeBuffer):
        return _buffer_from_payload_obj(path, label="<StepOutcomeBuffer>", map_location=map_location)
    p = Path(path)
    payload = torch.load(p, map_location=map_location, weights_only=False)
    return _buffer_from_payload_obj(payload, label=str(p), map_location=map_location)


def load_and_merge_step_outcome_buffers(
    sources: Sequence[str | Path | StepOutcomeBuffer | Mapping[str, Any]],
    *,
    require_nonempty_sha: bool = False,
    map_location: str | torch.device = "cpu",
) -> StepOutcomeBuffer:
    """Load and merge one or more pure real-sim :class:`StepOutcomeBuffer` sources without truncation.

    Hard-rejects:
    * empty ``sources`` (or passing a bare ``str``/``Path`` instead of a sequence),
    * any source with ``label_source != "real_sim"`` (Decision C3),
    * any ``policy_ckpt_sha`` mismatch across sources — including empty vs. non-empty and
      ``footstep_walk_v2`` vs. ``footstep_walk_v3`` (Decision D2), even if a source buffer is empty,
    * missing/empty ``policy_ckpt_sha`` when ``require_nonempty_sha=True``.

    Allocates an exact-size merged buffer (``capacity = max(1, total_valid_rows)``) so zero rows
    are dropped to ring-buffer wraparound.
    """
    if isinstance(sources, (str, bytes, os.PathLike)):
        raise TypeError(
            "sources must be a sequence of paths or StepOutcomeBuffer instances, not a single path"
        )
    src_list = list(sources)
    if not src_list:
        raise ValueError("sources must contain at least one dataset path or StepOutcomeBuffer")

    buffers: list[StepOutcomeBuffer] = []
    labels: list[str] = []
    for i, src in enumerate(src_list):
        if isinstance(src, StepOutcomeBuffer):
            lbl = f"source[{i}]<StepOutcomeBuffer>"
            _validate_label_source(src.label_source, context=lbl)
            buffers.append(src)
            labels.append(lbl)
        elif isinstance(src, Mapping):
            lbl = f"source[{i}]<dict>"
            buffers.append(load_step_outcome_payload(src, map_location=map_location))
            labels.append(lbl)
        elif isinstance(src, (str, os.PathLike)):
            lbl = str(src)
            buffers.append(load_step_outcome_payload(src, map_location=map_location))
            labels.append(lbl)
        else:
            raise TypeError(
                f"Unsupported source[{i}] type {type(src).__name__}; expected path, "
                "StepOutcomeBuffer, or payload dict."
            )

    shas: list[str] = []
    for lbl, buf in zip(labels, buffers):
        if not isinstance(buf.policy_ckpt_sha, str):
            raise TypeError(f"policy_ckpt_sha in {lbl} must be str, got {buf.policy_ckpt_sha!r}")
        if require_nonempty_sha and buf.policy_ckpt_sha.strip() == "":
            raise ValueError(
                f"Missing/empty policy_ckpt_sha in {lbl} (require_nonempty_sha=True)."
            )
        shas.append(buf.policy_ckpt_sha)

    ref_sha = shas[0]
    for lbl, cur_sha in zip(labels[1:], shas[1:]):
        if cur_sha != ref_sha:
            raise ValueError(
                "Refusing to merge StepOutcomeBuffers with mismatched policy_ckpt_sha: "
                f"{labels[0]} has {ref_sha!r}, {lbl} has {cur_sha!r}. "
                "Decision D2 strictly forbids mixing policy-conditioned labels across checkpoints "
                "(e.g. footstep_walk_v2 vs footstep_walk_v3)."
            )

    valid_indices = [_extract_ordered_valid_indices(b) for b in buffers]
    total_rows = sum(int(ix.shape[0]) for ix in valid_indices)
    ref_thresholds = buffers[0].thresholds
    same_thresholds = all(b.thresholds == ref_thresholds for b in buffers)

    merged = StepOutcomeBuffer(
        capacity=max(1, total_rows),
        device=map_location,
        policy_ckpt_sha=ref_sha,
        label_source=LABEL_SOURCE_REAL_SIM,
        thresholds=ref_thresholds,
    )
    orig_feasible_chunks: list[torch.Tensor] = []
    for buf, ix in zip(buffers, valid_indices):
        if same_thresholds and ix.numel() > 0:
            orig_feasible_chunks.append(
                buf.feasible[ix].to(device=merged.device, dtype=torch.bool).clone()
            )
        merged.merge(buf, allow_sha_mismatch=False)

    # Preserve exact source feasible flags when all buffers share identical thresholds (e.g.
    # explicit feasible labels written for unit tests), while still recomputing on mixed thresholds.
    if same_thresholds and orig_feasible_chunks:
        cat_feas = torch.cat(orig_feasible_chunks, dim=0)
        merged.feasible[: cat_feas.shape[0]].copy_(cat_feas)

    return merged


@torch.no_grad()
def dataset_from_step_outcome_buffer(
    buf: StepOutcomeBuffer,
    *,
    thresholds: StepOutcomeThresholds | None = None,
    include_mid_swing: bool = True,
    exclude_pushed: bool = False,
    source_paths: Sequence[str | Path] = (),
) -> LandabilityDataset:
    """Extract all valid chronological step snapshots from a :class:`StepOutcomeBuffer`.

    Each valid buffer entry produces one step-start snapshot (``is_mid_swing=False``) and, when
    ``include_mid_swing=True`` and ``buf.mid_valid`` is set, one mid-swing snapshot
    (``is_mid_swing=True``) sharing the exact same ``step_group_id`` so grouped train/val splits
    never leak across snapshots of the same physical step.
    """
    if not isinstance(buf, StepOutcomeBuffer):
        raise TypeError(f"Expected StepOutcomeBuffer, got {type(buf).__name__}")
    _validate_label_source(buf.label_source, context="StepOutcomeBuffer")

    dev = buf.device
    eff_thr = buf.thresholds if thresholds is None else _normalize_thresholds(thresholds)
    idx = _extract_ordered_valid_indices(buf)
    if exclude_pushed and idx.numel() > 0:
        idx = idx[~buf.pushed_in_step[idx]]

    m = int(idx.shape[0])
    if m == 0:
        return LandabilityDataset(
            features=torch.empty((0, LANDABILITY_INPUT_DIM), dtype=torch.float32, device=dev),
            margins=torch.empty((0, LANDABILITY_MARGIN_DIM), dtype=torch.float32, device=dev),
            feasible=torch.empty((0,), dtype=torch.float32, device=dev),
            fell=torch.empty((0,), dtype=torch.bool, device=dev),
            pushed_in_step=torch.empty((0,), dtype=torch.bool, device=dev),
            retargeted_in_step=torch.empty((0,), dtype=torch.bool, device=dev),
            is_mid_swing=torch.empty((0,), dtype=torch.bool, device=dev),
            step_group_id=torch.empty((0,), dtype=torch.int64, device=dev),
            cmd_source_u1=torch.empty((0,), dtype=torch.uint8, device=dev),
            cmd_source_u2=torch.empty((0,), dtype=torch.uint8, device=dev),
            env_bucket=torch.empty((0,), dtype=torch.uint8, device=dev),
            label_source=LABEL_SOURCE_REAL_SIM,
            policy_ckpt_sha=buf.policy_ckpt_sha,
            thresholds=eff_thr,
            source_paths=tuple(str(p) for p in source_paths),
        )

    start_features = torch.cat(
        [
            buf.start_obs_state_core[idx],
            buf.start_q_legs[idx],
            buf.start_dq_legs[idx],
            buf.start_xi_contact[idx],
            buf.start_query[idx],
        ],
        dim=-1,
    ).to(dtype=torch.float32)

    fell_step = buf.fell[idx].to(dtype=torch.bool)
    margins_step = torch.stack(
        [
            buf.e_land_xy[idx].to(dtype=torch.float32),
            buf.e_land_yaw[idx].to(dtype=torch.float32),
            buf.peak_tilt[idx].to(dtype=torch.float32),
            buf.max_slip[idx].to(dtype=torch.float32),
            buf.max_torque_ratio[idx].to(dtype=torch.float32),
            buf.e_dcm[idx].to(dtype=torch.float32),
            fell_step.to(dtype=torch.float32),
        ],
        dim=-1,
    )
    if thresholds is not None:
        feasible_step = recompute_feasible_labels(margins_step, fell=fell_step, thresholds=eff_thr)
    else:
        feasible_step = buf.feasible[idx].to(dtype=torch.float32)

    pushed_step = buf.pushed_in_step[idx].to(dtype=torch.bool)
    retargeted_step = buf.retargeted_in_step[idx].to(dtype=torch.bool)
    group_step = torch.arange(m, dtype=torch.int64, device=dev)
    start_is_mid = torch.zeros((m,), dtype=torch.bool, device=dev)

    def _buf_u8_field(attr: str) -> torch.Tensor:
        raw = getattr(buf, attr, None)
        if raw is None:
            return torch.full((m,), SOURCE_CODE_UNKNOWN, dtype=torch.uint8, device=dev)
        return raw[idx].to(device=dev, dtype=torch.uint8)

    src_u1_step = _buf_u8_field("cmd_source_u1")
    src_u2_step = _buf_u8_field("cmd_source_u2")
    bucket_step = _buf_u8_field("env_bucket")

    if include_mid_swing:
        mid_local = buf.mid_valid[idx].to(dtype=torch.bool).nonzero(as_tuple=False).squeeze(-1)
        if mid_local.numel() > 0:
            mid_idx = idx[mid_local]
            mid_features = torch.cat(
                [
                    buf.mid_obs_state_core[mid_idx],
                    buf.mid_q_legs[mid_idx],
                    buf.mid_dq_legs[mid_idx],
                    buf.mid_xi_contact[mid_idx],
                    buf.mid_query[mid_idx],
                ],
                dim=-1,
            ).to(dtype=torch.float32)
            features = torch.cat([start_features, mid_features], dim=0)
            margins = torch.cat([margins_step, margins_step[mid_local]], dim=0)
            feasible = torch.cat([feasible_step, feasible_step[mid_local]], dim=0)
            fell = torch.cat([fell_step, fell_step[mid_local]], dim=0)
            pushed = torch.cat([pushed_step, pushed_step[mid_local]], dim=0)
            retargeted = torch.cat([retargeted_step, retargeted_step[mid_local]], dim=0)
            is_mid = torch.cat(
                [start_is_mid, torch.ones((mid_local.shape[0],), dtype=torch.bool, device=dev)],
                dim=0,
            )
            group_id = torch.cat([group_step, group_step[mid_local]], dim=0)
            src_u1 = torch.cat([src_u1_step, src_u1_step[mid_local]], dim=0)
            src_u2 = torch.cat([src_u2_step, src_u2_step[mid_local]], dim=0)
            env_bucket = torch.cat([bucket_step, bucket_step[mid_local]], dim=0)
            return LandabilityDataset(
                features=features,
                margins=margins,
                feasible=feasible,
                fell=fell,
                pushed_in_step=pushed,
                retargeted_in_step=retargeted,
                is_mid_swing=is_mid,
                step_group_id=group_id,
                cmd_source_u1=src_u1,
                cmd_source_u2=src_u2,
                env_bucket=env_bucket,
                label_source=LABEL_SOURCE_REAL_SIM,
                policy_ckpt_sha=buf.policy_ckpt_sha,
                thresholds=eff_thr,
                source_paths=tuple(str(p) for p in source_paths),
            )

    return LandabilityDataset(
        features=start_features,
        margins=margins_step,
        feasible=feasible_step,
        fell=fell_step,
        pushed_in_step=pushed_step,
        retargeted_in_step=retargeted_step,
        is_mid_swing=start_is_mid,
        step_group_id=group_step,
        cmd_source_u1=src_u1_step,
        cmd_source_u2=src_u2_step,
        env_bucket=bucket_step,
        label_source=LABEL_SOURCE_REAL_SIM,
        policy_ckpt_sha=buf.policy_ckpt_sha,
        thresholds=eff_thr,
        source_paths=tuple(str(p) for p in source_paths),
    )


def _select_val_groups(
    group_ids: torch.Tensor,
    val_fraction: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Deterministically select held-out group indices from a 1-D stratum tensor."""
    g = int(group_ids.shape[0])
    if g == 0 or val_fraction == 0.0:
        return torch.empty(0, dtype=torch.int64)
    if val_fraction == 1.0:
        return group_ids
    if g == 1:
        return torch.empty(0, dtype=torch.int64)
    n_val = min(g - 1, max(1, round(g * val_fraction)))
    perm = torch.randperm(g, generator=generator)
    return group_ids[perm[:n_val]]


def split_train_val_dataset(
    ds: LandabilityDataset,
    *,
    val_fraction: float = 0.15,
    seed: int = 42,
    exclude_pushed_train: bool = True,
) -> dict[str, LandabilityDataset]:
    """Deterministically split a :class:`LandabilityDataset` without physical-step leakage.

    Groups rows by ``step_group_id`` when available (so step-start ``phi=0`` and its mid-swing
    snapshot stay in the same fold), stratifies by ``(unpushed vs. pushed-only, env_bucket)``
    (treating ``env_bucket == 255`` as its own stratum), and filters ``pushed_in_step == True``
    out of ``train`` when ``exclude_pushed_train=True``.

    Every non-empty ``(push_stratum, env_bucket)`` stratum with ``>= 2`` groups is guaranteed at
    least one group in validation (when ``0 < val_fraction < 1``). A singleton stratum with
    ``g == 1`` group stays in train so the training fold is never emptied by that stratum. On
    legacy all-``255`` datasets, stratification reduces identically to the single ``unpushed`` and
    ``pushed_only`` strata and consumes the exact same RNG sequence as before.

    Returns:
        ``{"train": train_ds, "val": val_unpushed_ds, "val_all": val_all_ds, "pushed": all_pushed_ds}``.
    """
    _validate_label_source(ds.label_source, context="split_train_val_dataset")
    vf = float(val_fraction)
    if not (math.isfinite(vf) and 0.0 <= vf <= 1.0):
        raise ValueError(f"val_fraction must be in [0.0, 1.0], got {val_fraction}")

    n = len(ds)
    if n == 0:
        empty = ds.subset(torch.empty(0, dtype=torch.int64))
        return {"train": empty, "val": empty, "val_all": empty, "pushed": empty}

    pushed_cpu = ds.pushed_in_step.detach().cpu().to(dtype=torch.bool)
    all_pushed_ds = ds.subset(pushed_cpu)

    if ds.step_group_id is not None:
        gids = ds.step_group_id.detach().cpu().to(dtype=torch.int64)
        unique_gids, inverse = torch.unique(gids, sorted=True, return_inverse=True)
        num_groups = int(unique_gids.shape[0])
    else:
        inverse = torch.arange(n, dtype=torch.int64)
        num_groups = n

    # Stratify groups into (unpushed vs. pure-pushed) x env_bucket (255 as its own stratum).
    has_unpushed = torch.zeros(num_groups, dtype=torch.bool)
    unpushed_rows = (~pushed_cpu).nonzero(as_tuple=False).squeeze(-1)
    if unpushed_rows.numel() > 0:
        has_unpushed[inverse[unpushed_rows]] = True

    unpushed_groups = has_unpushed.nonzero(as_tuple=False).squeeze(-1)
    pushed_only_groups = (~has_unpushed).nonzero(as_tuple=False).squeeze(-1)

    bucket_cpu = (
        ds.env_bucket.detach().cpu().to(dtype=torch.uint8)
        if ds.env_bucket is not None
        else torch.full((n,), SOURCE_CODE_UNKNOWN, dtype=torch.uint8)
    )
    group_bucket = torch.full((num_groups,), SOURCE_CODE_UNKNOWN, dtype=torch.uint8)
    # Reverse scatter so the earliest row of each group deterministically sets group_bucket
    # (step-start and mid-swing snapshots of a step always share the same env_bucket).
    rev_idx = torch.arange(n - 1, -1, -1, dtype=torch.int64)
    group_bucket[inverse[rev_idx]] = bucket_cpu[rev_idx]

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    is_val_group = torch.zeros(num_groups, dtype=torch.bool)

    for super_groups in (unpushed_groups, pushed_only_groups):
        if super_groups.numel() == 0:
            continue
        sg_buckets = group_bucket[super_groups]
        uniq_b = torch.unique(sg_buckets, sorted=True)
        if uniq_b.numel() == 1:
            # Fast & bit-exact legacy path (single env_bucket such as all-255).
            val_g = _select_val_groups(super_groups, vf, gen)
            if val_g.numel() > 0:
                is_val_group[val_g] = True
        else:
            for bcode in uniq_b.tolist():
                stratum = super_groups[sg_buckets == int(bcode)]
                val_g = _select_val_groups(stratum, vf, gen)
                if val_g.numel() > 0:
                    is_val_group[val_g] = True

    val_mask = is_val_group[inverse]
    train_mask = ~val_mask
    if exclude_pushed_train:
        train_mask = train_mask & (~pushed_cpu)
    val_unpushed_mask = val_mask & (~pushed_cpu)

    return {
        "train": ds.subset(train_mask),
        "val": ds.subset(val_unpushed_mask),
        "val_all": ds.subset(val_mask),
        "pushed": all_pushed_ds,
    }


# ---------------------------------------------------------------------------
# 3. Loss, Evaluation, Gate Report & Trainer
# ---------------------------------------------------------------------------


def compute_landability_loss(
    out: LandabilityOutput,
    targets_feasible: torch.Tensor,
    targets_margins: torch.Tensor,
    cfg: LandabilityCfg,
    *,
    pos_weight: torch.Tensor | float | None = None,
) -> dict[str, torch.Tensor]:
    """Multi-task loss using UNCALIBRATED ``feasible_logit``, 6-D margin Huber, and ``p_fall`` BCE.

    Temperature scaling is fitted strictly post-hoc on the unpushed validation set.
    """
    dev = out.feasible_logit.device
    dtype = out.feasible_logit.dtype

    y_feas = targets_feasible.to(device=dev, dtype=dtype).reshape_as(out.feasible_logit)
    y_marg = targets_margins.to(device=dev, dtype=dtype)
    if y_marg.ndim < 1 or y_marg.shape[-1] != LANDABILITY_MARGIN_DIM:
        raise ValueError(
            f"targets_margins must have trailing dim {LANDABILITY_MARGIN_DIM}, got {tuple(y_marg.shape)}"
        )
    if tuple(y_marg.shape[:-1]) != tuple(out.margins_6.shape[:-1]):
        raise ValueError(
            f"targets_margins leading shape {tuple(y_marg.shape[:-1])} must match "
            f"out.margins_6 leading shape {tuple(out.margins_6.shape[:-1])}"
        )
    if len(cfg.margin_weights) != _NUM_CONTINUOUS_MARGINS:
        raise ValueError(
            f"cfg.margin_weights must have length {_NUM_CONTINUOUS_MARGINS}, got {len(cfg.margin_weights)}"
        )
    mw_vals = [float(w) for w in cfg.margin_weights]
    if any((not math.isfinite(w)) or (w < 0.0) for w in mw_vals):
        raise ValueError(f"cfg.margin_weights must be finite and >= 0, got {cfg.margin_weights}")
    mw_sum = sum(mw_vals)

    pw_t = None if pos_weight is None else torch.as_tensor(pos_weight, device=dev, dtype=dtype)
    feasible_bce = F.binary_cross_entropy_with_logits(out.feasible_logit, y_feas, pos_weight=pw_t)

    elem_huber = F.smooth_l1_loss(
        out.margins_6,
        y_marg[..., :_NUM_CONTINUOUS_MARGINS],
        beta=float(cfg.margin_huber_beta),
        reduction="none",
    )
    if mw_sum > 0.0:
        mw_t = torch.tensor(mw_vals, device=dev, dtype=dtype)
        margin_huber = (elem_huber * mw_t).sum(dim=-1).mean() / mw_sum
    else:
        margin_huber = elem_huber.new_zeros(())

    y_fall = y_marg[..., 6].reshape_as(out.p_fall_logit)
    fall_bce = F.binary_cross_entropy_with_logits(out.p_fall_logit, y_fall)

    total = (
        float(cfg.w_feasible_bce) * feasible_bce
        + float(cfg.w_margin_huber) * margin_huber
        + float(cfg.w_fall_bce) * fall_bce
    )
    return {
        "total": total,
        "feasible_bce": feasible_bce,
        "margin_huber": margin_huber,
        "fall_bce": fall_bce,
    }


def _compute_metrics_slice(
    feasible_logits: np.ndarray,
    feasible_probs: np.ndarray,
    margins_6_pred: np.ndarray,
    p_fall_pred: np.ndarray,
    targets_feasible: np.ndarray,
    targets_margins: np.ndarray,
    fell_bool: np.ndarray,
    margin_feas_pred: np.ndarray,
    *,
    temperature: float,
    ece_num_bins: int,
    high_risk_tilt_deg: float,
    decision_threshold: float,
) -> dict[str, Any]:
    count = int(feasible_probs.shape[0])
    if count == 0:
        nan_map = {name: float("nan") for name in CONTINUOUS_MARGIN_NAMES}
        return {
            "count": 0,
            "pos_rate": float("nan"),
            "feasible_rate": float("nan"),
            "auroc": float("nan"),
            "ece": float("nan"),
            "brier": float("nan"),
            "nll": float("nan"),
            "accuracy": float("nan"),
            "high_risk_fpr": float("nan"),
            "num_high_risk": 0,
            "num_high_risk_fp": 0,
            "fall_auroc": float("nan"),
            "fall_brier": float("nan"),
            "margin_feasible_rate": float("nan"),
            "margin_feasible_accuracy": float("nan"),
            "margin_feasible_high_risk_fpr": float("nan"),
            "margin_mae": dict(nan_map),
            "margin_rmse": dict(nan_map),
            "temperature": float(temperature),
        }

    hr = compute_high_risk_fpr(
        feasible_probs,
        targets_margins[:, 2],
        fell_bool,
        high_risk_tilt_deg=high_risk_tilt_deg,
        decision_threshold=decision_threshold,
    )
    hr_margin = compute_high_risk_fpr(
        margin_feas_pred,
        targets_margins[:, 2],
        fell_bool,
        high_risk_tilt_deg=high_risk_tilt_deg,
        decision_threshold=0.5,
    )
    diff = margins_6_pred - targets_margins[:, :_NUM_CONTINUOUS_MARGINS]
    margin_mae = {
        name: float(np.mean(np.abs(diff[:, i]))) for i, name in enumerate(CONTINUOUS_MARGIN_NAMES)
    }
    margin_rmse = {
        name: float(np.sqrt(np.mean(diff[:, i] ** 2)))
        for i, name in enumerate(CONTINUOUS_MARGIN_NAMES)
    }
    y_bin = targets_feasible > 0.5
    pred_bin = feasible_probs >= float(decision_threshold)
    m_pred_bin = margin_feas_pred > 0.5
    pos_rate = float(np.mean(targets_feasible))

    return {
        "count": count,
        "pos_rate": pos_rate,
        "feasible_rate": pos_rate,
        "auroc": compute_auroc(feasible_probs, targets_feasible),
        "ece": compute_ece(feasible_probs, targets_feasible, num_bins=ece_num_bins),
        "brier": compute_brier(feasible_probs, targets_feasible),
        "nll": _bce_nll_from_logits_np(feasible_logits, targets_feasible, temperature),
        "accuracy": float(np.mean(pred_bin == y_bin)),
        "high_risk_fpr": float(hr["fpr"]),
        "num_high_risk": round(hr["num_high_risk"]),
        "num_high_risk_fp": round(hr["num_false_positive"]),
        "fall_auroc": compute_auroc(p_fall_pred, fell_bool),
        "fall_brier": compute_brier(p_fall_pred, fell_bool),
        "margin_feasible_rate": float(np.mean(margin_feas_pred)),
        "margin_feasible_accuracy": float(np.mean(m_pred_bin == y_bin)),
        "margin_feasible_high_risk_fpr": float(hr_margin["fpr"]),
        "margin_mae": margin_mae,
        "margin_rmse": margin_rmse,
        "temperature": float(temperature),
    }


def _mask_small_slice_stats(
    slice_metrics: dict[str, Any],
    *,
    min_samples: int,
) -> dict[str, Any]:
    """Mask statistical metrics to ``nan`` (``N/A``) when a provenance slice has ``< min_samples``."""
    count = int(slice_metrics.get("count", 0))
    if count <= 0 or count >= int(min_samples):
        return slice_metrics
    masked = dict(slice_metrics)
    for key in _SLICE_STAT_KEYS:
        if key in masked:
            masked[key] = float("nan")
    nan_map = {name: float("nan") for name in CONTINUOUS_MARGIN_NAMES}
    masked["margin_mae"] = dict(nan_map)
    masked["margin_rmse"] = dict(nan_map)
    return masked


def evaluate_landability(
    model: LandabilityHead,
    ds: LandabilityDataset,
    *,
    thresholds: StepOutcomeThresholds | None = None,
    ece_num_bins: int = 15,
    high_risk_tilt_deg: float = 20.0,
    decision_threshold: float = 0.5,
    batch_size: int = 2048,
    include_buckets: bool = True,
    min_slice_samples: int = DEFAULT_MIN_SLICE_SAMPLES,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a calibrated :class:`LandabilityHead` on a :class:`LandabilityDataset`.

    Runs strictly in ``model.eval()`` + ``torch.no_grad()`` (restoring the previous training mode
    and device if temporarily moved). When ``thresholds`` is supplied, binary ``feasible`` labels
    and ``predicted_feasible_from_margins`` are recomputed on the fly without retraining.

    When ``include_buckets=True``, ``result["buckets"]`` includes the six core slices
    (``unpushed``, ``pushed``, ``retargeted``, ``not_retargeted``, ``mid_swing``, ``step_start``)
    plus collection-mix provenance slices ``bucket=<name>`` and ``src_u1=<name>``. Provenance
    slices with ``< min_slice_samples`` rows (default 50) report ``float("nan")`` (rendered
    ``N/A``) for statistical metrics while preserving ``count``, ``pos_rate``/``feasible_rate``,
    and high-risk counts.
    """
    bsz = int(batch_size)
    if bsz < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    min_n = int(min_slice_samples)
    if min_n < 0:
        raise ValueError(f"min_slice_samples must be >= 0, got {min_slice_samples}")
    _validate_label_source(ds.label_source, context="evaluate_landability")

    eval_ds = ds.with_thresholds(thresholds) if thresholds is not None else ds
    temp = float(model.temperature.detach().cpu().item())

    n = len(eval_ds)
    if n == 0:
        empty = _compute_metrics_slice(
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((0, _NUM_CONTINUOUS_MARGINS), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty((0, LANDABILITY_MARGIN_DIM), dtype=np.float64),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=np.float64),
            temperature=temp,
            ece_num_bins=ece_num_bins,
            high_risk_tilt_deg=high_risk_tilt_deg,
            decision_threshold=decision_threshold,
        )
        empty["thresholds"] = eval_ds.thresholds.to_dict()
        if include_buckets:
            base_empty = {k: v for k, v in empty.items() if k not in ("thresholds", "buckets")}

            def _copy_empty() -> dict[str, Any]:
                out = dict(base_empty)
                out["margin_mae"] = dict(base_empty["margin_mae"])
                out["margin_rmse"] = dict(base_empty["margin_rmse"])
                return out

            buckets_empty: dict[str, dict[str, Any]] = {
                bname: _copy_empty() for bname in _BUCKET_ORDER
            }
            for code, _ in _ordered_code_names(BUCKET_NAMES):
                buckets_empty[env_bucket_slice_name(code)] = _copy_empty()
            for code, _ in _ordered_code_names(SRC_NAMES):
                buckets_empty[cmd_source_slice_name(code)] = _copy_empty()
            empty["buckets"] = buckets_empty
        return empty

    model_dev = next(model.parameters()).device
    run_dev = model_dev if device is None else torch.device(device)
    moved = run_dev != model_dev
    was_training = model.training

    logits_chunks: list[np.ndarray] = []
    probs_chunks: list[np.ndarray] = []
    m6_chunks: list[np.ndarray] = []
    pfall_chunks: list[np.ndarray] = []
    mfeas_chunks: list[np.ndarray] = []

    try:
        if moved:
            model.to(run_dev)
        model.eval()
        with torch.no_grad():
            for start in range(0, n, bsz):
                xb = eval_ds.features[start : start + bsz].to(device=run_dev, dtype=torch.float32)
                out = model(xb, apply_xi_aug=False)
                logits_chunks.append(out.feasible_logit.detach().cpu().to(torch.float64).numpy())
                probs_chunks.append(out.feasible_prob.detach().cpu().to(torch.float64).numpy())
                m6_chunks.append(out.margins_6.detach().cpu().to(torch.float64).numpy())
                pfall_chunks.append(out.p_fall.detach().cpu().to(torch.float64).numpy())
                mfeas = predicted_feasible_from_margins(
                    out.margins_6, out.p_fall, thresholds=eval_ds.thresholds
                )
                mfeas_chunks.append(mfeas.detach().cpu().to(torch.float64).numpy())
    finally:
        if moved:
            model.to(model_dev)
        model.train(was_training)

    f_logits = np.concatenate(logits_chunks, axis=0)
    f_probs = np.concatenate(probs_chunks, axis=0)
    m6_pred = np.concatenate(m6_chunks, axis=0)
    p_fall_pred = np.concatenate(pfall_chunks, axis=0)
    m_feas_pred = np.concatenate(mfeas_chunks, axis=0)

    y_feas = eval_ds.feasible.detach().cpu().to(torch.float64).numpy()
    y_marg = eval_ds.margins.detach().cpu().to(torch.float64).numpy()
    fell_np = eval_ds.fell.detach().cpu().numpy().astype(bool, copy=False)

    result = _compute_metrics_slice(
        f_logits,
        f_probs,
        m6_pred,
        p_fall_pred,
        y_feas,
        y_marg,
        fell_np,
        m_feas_pred,
        temperature=temp,
        ece_num_bins=ece_num_bins,
        high_risk_tilt_deg=high_risk_tilt_deg,
        decision_threshold=decision_threshold,
    )
    result["thresholds"] = eval_ds.thresholds.to_dict()

    if include_buckets:
        pushed_np = eval_ds.pushed_in_step.detach().cpu().numpy().astype(bool, copy=False)
        retargeted_np = eval_ds.retargeted_in_step.detach().cpu().numpy().astype(bool, copy=False)
        mid_np = eval_ds.is_mid_swing.detach().cpu().numpy().astype(bool, copy=False)
        bucket_masks = {
            "unpushed": ~pushed_np,
            "pushed": pushed_np,
            "retargeted": retargeted_np,
            "not_retargeted": ~retargeted_np,
            "mid_swing": mid_np,
            "step_start": ~mid_np,
        }

        def _eval_mask(bmask: np.ndarray) -> dict[str, Any]:
            return _compute_metrics_slice(
                f_logits[bmask],
                f_probs[bmask],
                m6_pred[bmask],
                p_fall_pred[bmask],
                y_feas[bmask],
                y_marg[bmask],
                fell_np[bmask],
                m_feas_pred[bmask],
                temperature=temp,
                ece_num_bins=ece_num_bins,
                high_risk_tilt_deg=high_risk_tilt_deg,
                decision_threshold=decision_threshold,
            )

        buckets_out: dict[str, dict[str, Any]] = {
            bname: _eval_mask(bmask) for bname, bmask in bucket_masks.items()
        }

        env_bucket_np = (
            eval_ds.env_bucket.detach().cpu().numpy().astype(np.uint8, copy=False)
            if eval_ds.env_bucket is not None
            else np.full((n,), SOURCE_CODE_UNKNOWN, dtype=np.uint8)
        )
        src_u1_np = (
            eval_ds.cmd_source_u1.detach().cpu().numpy().astype(np.uint8, copy=False)
            if eval_ds.cmd_source_u1 is not None
            else np.full((n,), SOURCE_CODE_UNKNOWN, dtype=np.uint8)
        )

        # Canonical bucket=* slices (all known buckets plus any extra codes present).
        known_bucket_codes = [c for c, _ in _ordered_code_names(BUCKET_NAMES)]
        extra_bucket_codes = [
            int(c) for c in np.unique(env_bucket_np).tolist() if int(c) not in BUCKET_NAMES
        ]
        for code in known_bucket_codes + extra_bucket_codes:
            s_metrics = _eval_mask(env_bucket_np == code)
            buckets_out[env_bucket_slice_name(code)] = _mask_small_slice_stats(
                s_metrics, min_samples=min_n
            )

        # Canonical src_u1=* slices (all known command sources plus any extra codes present).
        known_src_codes = [c for c, _ in _ordered_code_names(SRC_NAMES)]
        extra_src_codes = [
            int(c) for c in np.unique(src_u1_np).tolist() if int(c) not in SRC_NAMES
        ]
        for code in known_src_codes + extra_src_codes:
            s_metrics = _eval_mask(src_u1_np == code)
            buckets_out[cmd_source_slice_name(code)] = _mask_small_slice_stats(
                s_metrics, min_samples=min_n
            )

        result["buckets"] = buckets_out

    return result


def format_gate_report(
    metrics: dict[str, Any],
    cfg: LandabilityCfg,
    *,
    pushed_metrics: dict[str, Any] | None = None,
    bucket_metrics: dict[str, Any] | None = None,
    calib_buckets: Sequence[str] | None = None,
) -> tuple[str, dict[str, bool]]:
    """Format a Markdown exit-gate & calibration table and compute boolean gate flags.

    Gates evaluated against ``metrics`` (Decision E1):
    * ``auroc >= cfg.gate_auroc_min``
    * ``ece <= cfg.gate_ece_max``
    * ``high_risk_fpr <= cfg.gate_high_risk_fpr_max`` (strictly requires finite FPR / ``num_high_risk > 0``)

    Args:
        metrics: Primary metrics dict used for the E1 gate (e.g. calibration-subset val metrics).
        cfg: :class:`LandabilityCfg` supplying gate thresholds and bin/tilt settings.
        pushed_metrics: Optional independent pushed-subset evaluation metrics.
        bucket_metrics: Optional evaluation dict whose ``"buckets"`` mapping supplies the per-slice
            tables below (defaults to ``metrics`` when omitted, preserving legacy call sites).
        calib_buckets: Optional calibration-bucket scope names to display in the report header.
    """
    auroc_val = float(metrics.get("auroc", float("nan")))
    ece_val = float(metrics.get("ece", float("nan")))
    fpr_val = float(metrics.get("high_risk_fpr", float("nan")))
    num_hr = int(metrics.get("num_high_risk", 0))
    num_fp = int(metrics.get("num_high_risk_fp", 0))

    auroc_pass = math.isfinite(auroc_val) and (auroc_val >= float(cfg.gate_auroc_min))
    ece_pass = math.isfinite(ece_val) and (ece_val <= float(cfg.gate_ece_max))
    fpr_pass = (num_hr > 0) and math.isfinite(fpr_val) and (fpr_val <= float(cfg.gate_high_risk_fpr_max))
    all_pass = bool(auroc_pass and ece_pass and fpr_pass)

    gates = {
        "auroc": bool(auroc_pass),
        "ece": bool(ece_pass),
        "high_risk_fpr": bool(fpr_pass),
        "all_pass": all_pass,
    }

    def _status(passed: bool, value: float, *, count_zero: bool = False) -> str:
        if count_zero or not math.isfinite(value):
            return "FAIL (N/A)"
        return "PASS" if passed else "FAIL"

    tilt_deg = float(cfg.high_risk_tilt_deg)
    lines: list[str] = [
        "### LandabilityHead Offline Gate Report (E1)",
    ]
    if calib_buckets is not None:
        scope_str = ", ".join(str(b) for b in calib_buckets)
        lines.append(f"> Gate / calibration subset (`calib_buckets`): `{scope_str}`")
    lines.extend(
        [
            "",
            "| Metric | Value | Gate Target | Status |",
            "|---|---:|---:|:---:|",
            (
                f"| AUROC | {_format_float(auroc_val)} | >= {cfg.gate_auroc_min:.4f} | "
                f"{_status(auroc_pass, auroc_val)} |"
            ),
            (
                f"| ECE ({cfg.ece_num_bins} bins) | {_format_float(ece_val)} | <= {cfg.gate_ece_max:.4f} | "
                f"{_status(ece_pass, ece_val)} |"
            ),
            (
                f"| High-Risk FPR (tilt>{tilt_deg:.1f} deg or fell) | "
                f"{_format_float(fpr_val)} ({num_fp}/{num_hr}) | <= {cfg.gate_high_risk_fpr_max:.4f} | "
                f"{_status(fpr_pass, fpr_val, count_zero=(num_hr == 0))} |"
            ),
            f"| Brier | {_format_float(metrics.get('brier'))} | — | info |",
            f"| Calibrated NLL | {_format_float(metrics.get('nll'))} | — | info |",
            f"| Accuracy (@{cfg.decision_threshold:.2f}) | {_format_float(metrics.get('accuracy'))} | — | info |",
            f"| Margin-Feasible Acc | {_format_float(metrics.get('margin_feasible_accuracy'))} | — | info |",
            f"| Fall AUROC | {_format_float(metrics.get('fall_auroc'))} | — | info |",
            f"| Fall Brier | {_format_float(metrics.get('fall_brier'))} | — | info |",
            f"| Temperature | {_format_float(metrics.get('temperature'))} | — | info |",
            (
                f"| Samples / Pos Rate | {int(metrics.get('count', 0))} / "
                f"{_format_float(metrics.get('pos_rate'))} | — | info |"
            ),
            f"| **Overall Gate** | — | all 3 gates | **{'PASS' if all_pass else 'FAIL'}** |",
        ]
    )

    mae_map = metrics.get("margin_mae")
    rmse_map = metrics.get("margin_rmse")
    if isinstance(mae_map, Mapping) and isinstance(rmse_map, Mapping):
        lines.extend(
            [
                "",
                "| Continuous Margin | MAE | RMSE |",
                "|---|---:|---:|",
            ]
        )
        for name in CONTINUOUS_MARGIN_NAMES:
            lines.append(
                f"| `{name}` | {_format_float(mae_map.get(name))} | {_format_float(rmse_map.get(name))} |"
            )

    bucket_source = bucket_metrics if bucket_metrics is not None else metrics
    source_buckets = bucket_source.get("buckets") if isinstance(bucket_source, Mapping) else None

    eff_pushed = pushed_metrics
    if eff_pushed is None and isinstance(source_buckets, Mapping):
        b_push = source_buckets.get("pushed")
        if isinstance(b_push, Mapping) and int(b_push.get("count", 0)) > 0:
            eff_pushed = dict(b_push)

    if eff_pushed is not None and int(eff_pushed.get("count", 0)) > 0:
        p_hr = int(eff_pushed.get("num_high_risk", 0))
        p_fp = int(eff_pushed.get("num_high_risk_fp", 0))
        lines.extend(
            [
                "",
                "#### Independent Pushed Subset Calibration",
                "",
                "| Count | Pos Rate | AUROC | ECE | Brier | High-Risk FPR | Fall AUROC |",
                "|---:|---:|---:|---:|---:|---:|---:|",
                (
                    f"| {int(eff_pushed.get('count', 0))} | "
                    f"{_format_float(eff_pushed.get('pos_rate'))} | "
                    f"{_format_float(eff_pushed.get('auroc'))} | "
                    f"{_format_float(eff_pushed.get('ece'))} | "
                    f"{_format_float(eff_pushed.get('brier'))} | "
                    f"{_format_float(eff_pushed.get('high_risk_fpr'))} ({p_fp}/{p_hr}) | "
                    f"{_format_float(eff_pushed.get('fall_auroc'))} |"
                ),
            ]
        )

    if isinstance(source_buckets, Mapping) and source_buckets:
        core_names = [b for b in _BUCKET_ORDER if b in source_buckets] + [
            b
            for b in source_buckets
            if b not in _BUCKET_ORDER
            and not b.startswith(ENV_BUCKET_SLICE_PREFIX)
            and not b.startswith(CMD_SOURCE_SLICE_PREFIX)
        ]
        core_rows: list[str] = []
        for bname in core_names:
            bm = source_buckets[bname]
            if not isinstance(bm, Mapping) or int(bm.get("count", 0)) <= 0:
                continue
            b_hr = int(bm.get("num_high_risk", 0))
            b_fp = int(bm.get("num_high_risk_fp", 0))
            core_rows.append(
                f"| `{bname}` | {int(bm.get('count', 0))} | "
                f"{_format_float(bm.get('pos_rate'))} | "
                f"{_format_float(bm.get('auroc'))} | "
                f"{_format_float(bm.get('ece'))} | "
                f"{_format_float(bm.get('brier'))} | "
                f"{_format_float(bm.get('high_risk_fpr'))} ({b_fp}/{b_hr}) |"
            )
        if core_rows:
            lines.extend(
                [
                    "",
                    "#### Bucket Summary",
                    "",
                    "| Bucket | Count | Pos Rate | AUROC | ECE | Brier | High-Risk FPR |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    *core_rows,
                ]
            )

        canonical_env = [env_bucket_slice_name(c) for c, _ in _ordered_code_names(BUCKET_NAMES)]
        extra_env = sorted(
            b
            for b in source_buckets
            if b.startswith(ENV_BUCKET_SLICE_PREFIX) and b not in canonical_env
        )
        canonical_src = [cmd_source_slice_name(c) for c, _ in _ordered_code_names(SRC_NAMES)]
        extra_src = sorted(
            b
            for b in source_buckets
            if b.startswith(CMD_SOURCE_SLICE_PREFIX) and b not in canonical_src
        )
        prov_names = [
            b for b in (canonical_env + extra_env + canonical_src + extra_src) if b in source_buckets
        ]
        prov_rows: list[str] = []
        for bname in prov_names:
            bm = source_buckets[bname]
            if not isinstance(bm, Mapping) or int(bm.get("count", 0)) <= 0:
                continue
            b_hr = int(bm.get("num_high_risk", 0))
            b_fp = int(bm.get("num_high_risk_fp", 0))
            prov_rows.append(
                f"| `{bname}` | {int(bm.get('count', 0))} | "
                f"{_format_float(bm.get('feasible_rate', bm.get('pos_rate')))} | "
                f"{_format_float(bm.get('auroc'))} | "
                f"{_format_float(bm.get('ece'))} | "
                f"{_format_float(bm.get('brier'))} | "
                f"{_format_float(bm.get('high_risk_fpr'))} ({b_fp}/{b_hr}) |"
            )
        if prov_rows:
            lines.extend(
                [
                    "",
                    "#### Per-Bucket & Command Source Breakdown",
                    "",
                    "| Slice | Count | Feasible Rate | AUROC | ECE | Brier | High-Risk FPR |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                    *prov_rows,
                ]
            )

    return "\n".join(lines), gates


class LandabilityTrainer:
    """Offline trainer for the standalone, onboard-observable :class:`LandabilityHead`."""

    def __init__(
        self,
        model: LandabilityHead,
        cfg: LandabilityCfg | None = None,
        *,
        device: str | torch.device | None = None,
        calib_buckets: str | int | Sequence[str | int] | None = DEFAULT_CALIB_BUCKETS,
    ) -> None:
        _validate_label_source(model.label_source, context="LandabilityHead")
        self.model: LandabilityHead = model
        if cfg is not None:
            self.cfg: LandabilityCfg = cfg
        elif isinstance(getattr(model, "cfg", None), LandabilityCfg):
            self.cfg = model.cfg
        else:
            self.cfg = LandabilityCfg()
        self.calib_buckets: tuple[str, ...] = parse_calib_buckets(calib_buckets)
        if device is None:
            self.device: torch.device = next(model.parameters()).device
        else:
            self.device = torch.device(device)
            self.model.to(self.device)
        self.optimizer: torch.optim.AdamW = _make_adamw(
            self.model, lr=float(self.cfg.lr), weight_decay=float(self.cfg.weight_decay)
        )

    def _resolve_source(
        self,
        source: (
            StepOutcomeBuffer
            | LandabilityDataset
            | str
            | Path
            | Mapping[str, Any]
            | Sequence[str | Path | StepOutcomeBuffer | Mapping[str, Any]]
        ),
        *,
        thresholds: StepOutcomeThresholds | None,
    ) -> LandabilityDataset:
        if isinstance(source, LandabilityDataset):
            _validate_label_source(source.label_source, context="LandabilityTrainer.fit")
            return source.with_thresholds(thresholds) if thresholds is not None else source
        if isinstance(source, StepOutcomeBuffer):
            _validate_label_source(source.label_source, context="LandabilityTrainer.fit")
            return dataset_from_step_outcome_buffer(
                source,
                thresholds=thresholds,
                include_mid_swing=bool(self.cfg.include_mid_swing),
                exclude_pushed=False,
            )
        if isinstance(source, (str, os.PathLike)):
            buf = load_step_outcome_payload(source, map_location="cpu")
            return dataset_from_step_outcome_buffer(
                buf,
                thresholds=thresholds,
                include_mid_swing=bool(self.cfg.include_mid_swing),
                exclude_pushed=False,
                source_paths=(str(source),),
            )
        if isinstance(source, Mapping):
            buf = load_step_outcome_payload(source, map_location="cpu")
            return dataset_from_step_outcome_buffer(
                buf,
                thresholds=thresholds,
                include_mid_swing=bool(self.cfg.include_mid_swing),
                exclude_pushed=False,
            )
        if isinstance(source, Sequence):
            src_list = list(source)
            src_paths = tuple(str(s) for s in src_list if isinstance(s, (str, os.PathLike)))
            buf = load_and_merge_step_outcome_buffers(src_list, map_location="cpu")
            return dataset_from_step_outcome_buffer(
                buf,
                thresholds=thresholds,
                include_mid_swing=bool(self.cfg.include_mid_swing),
                exclude_pushed=False,
                source_paths=src_paths,
            )
        raise TypeError(f"Unsupported training source type: {type(source).__name__}")

    @torch.no_grad()
    def _eval_loss(self, ds_dev: LandabilityDataset, batch_size: int) -> dict[str, float]:
        n = len(ds_dev)
        if n == 0:
            return {
                "total": float("nan"),
                "feasible_bce": float("nan"),
                "margin_huber": float("nan"),
                "fall_bce": float("nan"),
            }
        self.model.eval()
        sums = {"total": 0.0, "feasible_bce": 0.0, "margin_huber": 0.0, "fall_bce": 0.0}
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = ds_dev.features[start:end]
            yb_f = ds_dev.feasible[start:end]
            yb_m = ds_dev.margins[start:end]
            out = self.model(xb, apply_xi_aug=False)
            ld = compute_landability_loss(out, yb_f, yb_m, self.cfg, pos_weight=None)
            w = float(end - start)
            for k in sums:
                sums[k] += float(ld[k].item()) * w
        inv_n = 1.0 / float(n)
        return {k: v * inv_n for k, v in sums.items()}

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    def fit(
        self,
        source: (
            StepOutcomeBuffer
            | LandabilityDataset
            | str
            | Path
            | Mapping[str, Any]
            | Sequence[str | Path | StepOutcomeBuffer | Mapping[str, Any]]
        ),
        *,
        val_dataset: LandabilityDataset | None = None,
        thresholds: StepOutcomeThresholds | None = None,
        fit_normalizer: bool = True,
        verbose: bool = False,
        calib_buckets: str | int | Sequence[str | int] | None = None,
    ) -> dict[str, Any]:
        """Train, select best validation checkpoint, calibrate temperature, and evaluate gates."""
        _validate_label_source(self.model.label_source, context="LandabilityHead")
        cfg = self.cfg
        eff_calib_buckets = parse_calib_buckets(
            self.calib_buckets if calib_buckets is None else calib_buckets
        )
        full_ds = self._resolve_source(source, thresholds=thresholds)
        if len(full_ds) == 0:
            raise ValueError("Cannot train LandabilityHead on an empty dataset.")

        if val_dataset is not None:
            _validate_label_source(val_dataset.label_source, context="val_dataset")
            if val_dataset.policy_ckpt_sha != full_ds.policy_ckpt_sha:
                raise ValueError(
                    "Refusing to train with mismatched policy_ckpt_sha between train source "
                    f"({full_ds.policy_ckpt_sha!r}) and val_dataset ({val_dataset.policy_ckpt_sha!r})."
                )
            val_all_ds = (
                val_dataset.with_thresholds(thresholds) if thresholds is not None else val_dataset
            )
            pushed_src_mask = full_ds.pushed_in_step
            train_ds = full_ds.subset(~pushed_src_mask) if cfg.exclude_pushed else full_ds
            val_ds = val_all_ds.subset(~val_all_ds.pushed_in_step)
            pushed_val_part = val_all_ds.subset(val_all_ds.pushed_in_step)
            if cfg.exclude_pushed:
                pushed_src_part = full_ds.subset(pushed_src_mask)
                pushed_ds = _concat_datasets([pushed_src_part, pushed_val_part])
            else:
                pushed_ds = pushed_val_part
            total_count = len(full_ds) + len(val_all_ds)
        else:
            split_map = split_train_val_dataset(
                full_ds,
                val_fraction=float(cfg.val_fraction),
                seed=int(cfg.seed),
                exclude_pushed_train=bool(cfg.exclude_pushed),
            )
            train_ds = split_map["train"]
            val_ds = split_map["val"]
            val_all_ds = split_map["val_all"]
            pushed_ds = split_map["pushed"]
            total_count = len(full_ds)

        if len(train_ds) == 0:
            raise ValueError(
                "Training split is empty after splitting/filtering "
                f"(total={total_count}, exclude_pushed={cfg.exclude_pushed}, "
                f"val_fraction={cfg.val_fraction})."
            )

        # Enforce checkpoint provenance consistency on model metadata.
        existing_sha = str(self.model.policy_ckpt_sha)
        if existing_sha != "" and existing_sha != full_ds.policy_ckpt_sha:
            raise ValueError(
                f"Refusing to train LandabilityHead tagged with policy_ckpt_sha={existing_sha!r} "
                f"on dataset with policy_ckpt_sha={full_ds.policy_ckpt_sha!r}."
            )
        self.model.set_provenance(
            policy_ckpt_sha=full_ds.policy_ckpt_sha,
            thresholds=full_ds.thresholds,
            label_source=full_ds.label_source,
        )

        train_dev = train_ds.to(self.device)
        val_dev = val_ds.to(self.device)

        # Fit normalizer strictly on the training split (zero validation/pushed leakage).
        if fit_normalizer:
            self.model.fit_normalizer(train_dev.features)

        if cfg.calibrate_temperature:
            self.model.set_temperature(1.0)

        # Optional balanced pos_weight (guards degenerate single-class with 1.0).
        n_train = len(train_dev)
        if cfg.auto_pos_weight:
            n_pos = float((train_dev.feasible > 0.5).sum().item())
            n_neg = float(n_train) - n_pos
            if n_pos > 0.0 and n_neg > 0.0:
                max_pw = max(1.0, float(cfg.pos_weight_max))
                pos_weight_val = float(min(max(n_neg / n_pos, 1.0 / max_pw), max_pw))
            else:
                pos_weight_val = 1.0
            pos_weight_t: torch.Tensor | None = torch.tensor(
                pos_weight_val, device=self.device, dtype=torch.float32
            )
        else:
            pos_weight_val = 1.0
            pos_weight_t = None

        epochs = int(cfg.epochs)
        batch_size = max(1, int(cfg.batch_size))
        eval_batch_size = max(batch_size, 2048)
        grad_clip = float(cfg.grad_clip)
        gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))

        history: list[dict[str, float]] = []
        best_val_loss = float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, epochs + 1):
            lr_now = _cosine_lr(epoch - 1, epochs, float(cfg.lr), float(cfg.min_lr_ratio))
            self._set_lr(lr_now)

            # model.train() activates LandabilityHead's built-in xi_noise_std & xi_dropout_prob
            # once per forward pass; DO NOT add duplicate xi noise here.
            self.model.train()
            perm = torch.randperm(n_train, generator=gen)
            tr_sums = {"total": 0.0, "feasible_bce": 0.0, "margin_huber": 0.0, "fall_bce": 0.0}

            for start in range(0, n_train, batch_size):
                mb_idx = perm[start : start + batch_size].to(device=self.device)
                xb = train_dev.features[mb_idx]
                yb_f = train_dev.feasible[mb_idx]
                yb_m = train_dev.margins[mb_idx]

                out = self.model(xb)
                ld = compute_landability_loss(out, yb_f, yb_m, cfg, pos_weight=pos_weight_t)

                self.optimizer.zero_grad(set_to_none=True)
                ld["total"].backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()

                w = float(mb_idx.shape[0])
                for k in tr_sums:
                    tr_sums[k] += float(ld[k].detach().item()) * w

            inv_n = 1.0 / float(n_train)
            tr_avg = {k: v * inv_n for k, v in tr_sums.items()}
            val_avg = self._eval_loss(val_dev, eval_batch_size)

            if len(val_dev) > 0:
                v_tot = val_avg["total"]
                if math.isfinite(v_tot) and v_tot < best_val_loss:
                    best_val_loss = v_tot
                    best_epoch = epoch
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
            else:
                best_epoch = epoch

            row = {
                "epoch": float(epoch),
                "lr": float(lr_now),
                "train_total": tr_avg["total"],
                "train_feasible_bce": tr_avg["feasible_bce"],
                "train_margin_huber": tr_avg["margin_huber"],
                "train_fall_bce": tr_avg["fall_bce"],
                "val_total": val_avg["total"],
                "val_feasible_bce": val_avg["feasible_bce"],
                "val_margin_huber": val_avg["margin_huber"],
                "val_fall_bce": val_avg["fall_bce"],
            }
            history.append(row)
            if verbose:
                print(
                    f"[landability] epoch {epoch:03d}/{epochs:03d} lr={lr_now:.2e} "
                    f"train={tr_avg['total']:.4f} (bce={tr_avg['feasible_bce']:.4f}, "
                    f"marg={tr_avg['margin_huber']:.4f}, fall={tr_avg['fall_bce']:.4f}) "
                    f"val={_format_float(val_avg['total'])}"
                )

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        self.model.eval()

        # Select calibration subset of unpushed validation rows (default: natural + unknown).
        calib_fallback = False
        if len(val_dev) > 0:
            assert val_dev.env_bucket is not None
            calib_mask = calib_bucket_mask(val_dev.env_bucket, eff_calib_buckets)
            if bool(calib_mask.any().item()):
                val_calib_dev = val_dev if bool(calib_mask.all().item()) else val_dev.subset(calib_mask)
            else:
                calib_fallback = True
                val_calib_dev = val_dev
                warnings.warn(
                    f"No unpushed validation rows matched calib_buckets={eff_calib_buckets!r}; "
                    f"falling back to full unpushed val set ({len(val_dev)} rows) for temperature "
                    "calibration and E1 gate.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            val_calib_dev = val_dev

        # Post-hoc temperature scaling on the calibration subset of unpushed validation rows.
        if cfg.calibrate_temperature and len(val_calib_dev) > 0:
            logit_chunks: list[torch.Tensor] = []
            with torch.no_grad():
                for start in range(0, len(val_calib_dev), eval_batch_size):
                    xb = val_calib_dev.features[start : start + eval_batch_size]
                    logit_chunks.append(self.model(xb, apply_xi_aug=False).feasible_logit.cpu())
            val_logits = torch.cat(logit_chunks, dim=0)
            calibration = fit_temperature(
                val_logits,
                val_calib_dev.feasible.cpu(),
                ece_num_bins=int(cfg.ece_num_bins),
            )
            self.model.set_temperature(calibration["temperature"])
        else:
            cur_t = float(self.model.temperature.detach().cpu().item())
            if len(val_calib_dev) > 0:
                logit_chunks = []
                with torch.no_grad():
                    for start in range(0, len(val_calib_dev), eval_batch_size):
                        xb = val_calib_dev.features[start : start + eval_batch_size]
                        logit_chunks.append(self.model(xb, apply_xi_aug=False).feasible_logit.cpu())
                val_logits_np = torch.cat(logit_chunks, dim=0).to(torch.float64).numpy()
                val_y_np = val_calib_dev.feasible.detach().cpu().to(torch.float64).numpy()
                nll_cur = _bce_nll_from_logits_np(val_logits_np, val_y_np, cur_t)
                ece_cur = compute_ece(
                    _sigmoid_np(val_logits_np / cur_t), val_y_np, num_bins=int(cfg.ece_num_bins)
                )
            else:
                nll_cur = float("nan")
                ece_cur = float("nan")
            calibration = {
                "temperature": cur_t,
                "nll_before": nll_cur,
                "nll_after": nll_cur,
                "ece_before": ece_cur,
                "ece_after": ece_cur,
            }
        calibration["calib_buckets"] = list(eff_calib_buckets)
        calibration["calib_count"] = len(val_calib_dev)
        calibration["calib_fallback"] = bool(calib_fallback)

        eval_kw: dict[str, Any] = {
            "ece_num_bins": int(cfg.ece_num_bins),
            "high_risk_tilt_deg": float(cfg.high_risk_tilt_deg),
            "decision_threshold": float(cfg.decision_threshold),
            "batch_size": eval_batch_size,
            "include_buckets": True,
            "device": self.device,
        }
        train_metrics = evaluate_landability(self.model, train_dev, **eval_kw)
        val_metrics = evaluate_landability(self.model, val_dev, **eval_kw)
        val_calib_metrics = (
            val_metrics
            if val_calib_dev is val_dev
            else evaluate_landability(self.model, val_calib_dev, **eval_kw)
        )
        val_all_metrics = evaluate_landability(self.model, val_all_ds, **eval_kw)
        pushed_metrics = (
            evaluate_landability(self.model, pushed_ds, **eval_kw) if len(pushed_ds) > 0 else None
        )

        gate_source = val_calib_metrics if len(val_calib_dev) > 0 else train_metrics
        gate_buckets = val_metrics if len(val_dev) > 0 else train_metrics
        gate_report, gates = format_gate_report(
            gate_source,
            cfg,
            pushed_metrics=pushed_metrics,
            bucket_metrics=gate_buckets,
            calib_buckets=eff_calib_buckets,
        )

        return {
            "history": history,
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss) if math.isfinite(best_val_loss) else float("nan"),
            "pos_weight": float(pos_weight_val),
            "label_source": full_ds.label_source,
            "policy_ckpt_sha": full_ds.policy_ckpt_sha,
            "thresholds": full_ds.thresholds.to_dict(),
            "calib_buckets": list(eff_calib_buckets),
            "calibration": calibration,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "val_calib_metrics": val_calib_metrics,
            "val_all_metrics": val_all_metrics,
            "pushed_metrics": pushed_metrics,
            "gates": gates,
            "gate_report": gate_report,
            "splits": {
                "total": total_count,
                "train": len(train_ds),
                "val": len(val_ds),
                "val_calib": len(val_calib_dev),
                "val_all": len(val_all_ds),
                "pushed": len(pushed_ds),
            },
        }


__all__ = [
    "CMD_SOURCE_SLICE_PREFIX",
    "CONTINUOUS_MARGIN_NAMES",
    "DEFAULT_CALIB_BUCKETS",
    "DEFAULT_MIN_SLICE_SAMPLES",
    "ENV_BUCKET_SLICE_PREFIX",
    "SOURCE_CODE_UNKNOWN",
    "LandabilityDataset",
    "LandabilityTrainer",
    "calib_bucket_mask",
    "cmd_source_slice_name",
    "compute_auroc",
    "compute_brier",
    "compute_ece",
    "compute_high_risk_fpr",
    "compute_landability_loss",
    "dataset_from_step_outcome_buffer",
    "env_bucket_slice_name",
    "evaluate_landability",
    "fit_temperature",
    "format_gate_report",
    "load_and_merge_step_outcome_buffers",
    "load_step_outcome_payload",
    "parse_calib_buckets",
    "predicted_feasible_from_margins",
    "recompute_feasible_labels",
    "split_train_val_dataset",
]
