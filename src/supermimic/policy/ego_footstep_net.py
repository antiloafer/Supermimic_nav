"""Recurrent six-step Teacher, with standalone ONNX and NumPy export."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.planner.ego_grid import EGO_GRID_CHANNELS
from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_INPUT_NAMES,
    EGO_OUTPUT_NAMES,
    EGO_PATH_HEATMAP_SIGMA_M,
    EGO_PATH_NUM_WAYPOINTS,
    EGO_PATH_WAYPOINT_DIM,
    EGO_RAW_DIM,
    EGO_WEIGHT_SCHEMA,
    NumpyEgoFootstepSampler,
    ego_input_shapes,
    grid_cell_centers,
    grid_coordinates,
)


class PathHeatmapSplat(nn.Module):
    """Parameter-free 11-segment Gaussian path heatmap renderer (``(B, 12, 5) -> (B, 1, 64, 64)``)."""

    def __init__(self, sigma_m: float = EGO_PATH_HEATMAP_SIGMA_M) -> None:
        super().__init__()
        sigma = float(sigma_m)
        if sigma <= 0.0 or not np.isfinite(sigma):
            raise ValueError(f"sigma_m must be finite and > 0, got {sigma_m}")
        self.inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
        self.register_buffer("cell_xy", torch.from_numpy(grid_cell_centers()), persistent=False)

    def forward(self, local_ref_path: torch.Tensor) -> torch.Tensor:
        # Never pre-clip out-of-grid waypoints so segment slopes inside the grid remain exact.
        pts = local_ref_path[..., :2]
        a = pts[:, :-1, :]
        v = pts[:, 1:, :] - a
        l2 = (v * v).sum(dim=-1) + 1e-8

        diff = self.cell_xy.unsqueeze(3) - a[:, None, None, :, :]
        dot = (diff * v[:, None, None, :, :]).sum(dim=-1)
        alpha = torch.clamp(dot / l2[:, None, None, :], 0.0, 1.0)
        err = diff - alpha.unsqueeze(-1) * v[:, None, None, :, :]
        d2_min = (err * err).sum(dim=-1).min(dim=-1).values
        return torch.exp(-d2_min * self.inv_two_sigma2).unsqueeze(1)


class EgoFootstepSamplerNet(nn.Module):
    def __init__(self, obs_dim: int = 40) -> None:
        super().__init__()
        self.input_shapes = ego_input_shapes(obs_dim)
        self.obs_dim = obs_dim
        self.path_splat = PathHeatmapSplat()
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1)
            for a, b in zip((EGO_GRID_CHANNELS + 1, 16, 32, 48), (16, 32, 48, 64), strict=True)
        )
        self.register_buffer(
            "grid_coordinates", torch.from_numpy(grid_coordinates()), persistent=False
        )
        self.bottleneck = nn.Conv2d(66, 24, 1)
        self.grid_proj = nn.Linear(384, 128)
        self.path_fc = nn.Linear(EGO_PATH_NUM_WAYPOINTS * EGO_PATH_WAYPOINT_DIM, 64)
        self.state_fc1 = nn.Linear(obs_dim + 31, 64)
        self.state_fc2 = nn.Linear(64, 64)
        self.gru = nn.GRUCell(256, EGO_HIDDEN_DIM)
        self.head_fc = nn.Linear(EGO_HIDDEN_DIM, 128)
        self.head_out = nn.Linear(128, EGO_RAW_DIM)
        self.blind_occ = nn.Linear(EGO_HIDDEN_DIM, 2 * 16 * 16)

    def encode_features(
        self,
        local_grid: torch.Tensor,
        obs_state: torch.Tensor,
        local_ref_path: torch.Tensor,
        step_delta: torch.Tensor,
        prev_plan_shifted: torch.Tensor,
    ) -> torch.Tensor:
        heat = self.path_splat(local_ref_path)
        grid = torch.cat((local_grid, heat), dim=1)
        for conv in self.convs:
            grid = F.silu(conv(grid))
        grid = torch.cat((grid, self.grid_coordinates.expand(grid.shape[0], -1, -1, -1)), dim=1)
        grid_features = self.grid_proj(F.silu(self.bottleneck(grid)).flatten(1))
        path_features = F.silu(self.path_fc(local_ref_path.flatten(1)))
        state = torch.cat((obs_state, step_delta, prev_plan_shifted), dim=-1)
        state = F.silu(self.state_fc2(F.silu(self.state_fc1(state))))
        return torch.cat((grid_features, path_features, state), dim=-1)

    def forward(
        self,
        local_grid: torch.Tensor,
        obs_state: torch.Tensor,
        local_ref_path: torch.Tensor,
        step_delta: torch.Tensor,
        prev_plan_shifted: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encode_features(
            local_grid, obs_state, local_ref_path, step_delta, prev_plan_shifted
        )
        h_next = self.gru(features, h_prev)
        return self.head_out(F.silu(self.head_fc(h_next))), h_next

    def blind_occupancy_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.blind_occ(hidden).unflatten(-1, (2, 16, 16))

    def to_numpy(self) -> NumpyEgoFootstepSampler:
        return NumpyEgoFootstepSampler(
            self.obs_dim,
            {
                key: weight.detach().cpu().numpy()
                for key, weight in self.state_dict().items()
                if not key.startswith("blind_occ.")
            },
        )

    def load_state_dict_warmstart(
        self, state_dict: Mapping[str, torch.Tensor], *, strict: bool = True
    ) -> None:
        """Load weights with optional 5->7 zero-initialized ``convs.0.weight`` expansion.

        Maps legacy 5-channel ``[occ_low, occ_body, esdf_norm, vis_conf, path_heat]`` onto the
        7-channel ``[occ_low, occ_body, esdf_norm, vis_conf, vx_norm, vy_norm, path_heat]`` layout
        (velocity channels ``[4:6]`` zero-initialized), preserving exact outputs at zero velocity.
        """
        expanded = dict(state_dict)
        w0 = expanded.get("convs.0.weight")
        target_in = self.convs[0].weight.shape[1]
        if w0 is not None and w0.ndim == 4 and w0.shape[1] == 5 and target_in == 7:
            w_new = w0.new_zeros((w0.shape[0], target_in, w0.shape[2], w0.shape[3]))
            w_new[:, :4] = w0[:, :4]
            w_new[:, 6] = w0[:, 4]
            expanded["convs.0.weight"] = w_new
        self.load_state_dict(expanded, strict=strict)


def warmstart_ego_teacher_from_npz(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> EgoFootstepSamplerNet:
    """Load a schema-2 or schema-3 ``.npz`` Teacher into the 6-channel PyTorch model."""
    with np.load(path, allow_pickle=False) as data:
        obs_dim = int(data["obs_dim"])
        weights = {
            key: torch.from_numpy(np.array(data[key], dtype=np.float32, copy=True))
            for key in data.files
            if key not in ("version", "obs_dim")
        }
    model = EgoFootstepSamplerNet(obs_dim).to(device)
    model.load_state_dict_warmstart(weights, strict=False)
    return model


def export_ego_teacher(
    model: EgoFootstepSamplerNet, output_dir: str | Path, *, verify: bool = True
) -> dict[str, float | int]:
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = deepcopy(model).cpu().eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    npz = model.to_numpy().save_npz(output_dir / "teacher.npz")
    onnx_path = output_dir / "teacher.onnx"
    names = (*EGO_INPUT_NAMES, *EGO_OUTPUT_NAMES)
    example = tuple(torch.zeros((2, *shape)) for shape in model.input_shapes)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            example,
            str(onnx_path),
            dynamo=False,
            opset_version=17,
            input_names=list(EGO_INPUT_NAMES),
            output_names=list(EGO_OUTPUT_NAMES),
            dynamic_axes={name: {0: "batch"} for name in names},
        )
    graph = onnx.load(onnx_path)
    graph.ir_version = min(graph.ir_version, 9)
    onnx.helper.set_model_props(
        graph,
        {
            "obs_dim": str(model.obs_dim),
            "horizon": "6",
            "contract": "local_ref_path_12x5",
            "schema": str(EGO_WEIGHT_SCHEMA),
        },
    )
    onnx.checker.check_model(graph)
    onnx.save(graph, onnx_path)
    errors = {"numpy_max_abs_error": 0.0, "onnx_max_abs_error": 0.0}
    if verify:
        sampler = NumpyEgoFootstepSampler.load_npz(npz)
        evaluator = ReferenceEvaluator(graph)
        rng = np.random.default_rng(42)
        for batch in (1, 3):
            h_np = h_onnx = h_ref = np.zeros((batch, EGO_HIDDEN_DIM), dtype=np.float32)
            for _ in range(3):
                ref_path = np.zeros(
                    (batch, EGO_PATH_NUM_WAYPOINTS, EGO_PATH_WAYPOINT_DIM), dtype=np.float32
                )
                ref_path[..., :2] = rng.normal(
                    0.0, 1.2, (batch, EGO_PATH_NUM_WAYPOINTS, 2)
                ).astype(np.float32)
                psi = rng.uniform(-np.pi, np.pi, (batch, EGO_PATH_NUM_WAYPOINTS)).astype(np.float32)
                ref_path[..., 2] = np.cos(psi)
                ref_path[..., 3] = np.sin(psi)
                term_idx = rng.integers(4, EGO_PATH_NUM_WAYPOINTS + 1, size=batch)
                for b in range(batch):
                    if term_idx[b] < EGO_PATH_NUM_WAYPOINTS:
                        ref_path[b, term_idx[b] :, 4] = 1.0
                inputs = (
                    rng.normal(0.0, 0.5, (batch, *model.input_shapes[0])).astype(np.float32),
                    rng.normal(0.0, 0.5, (batch, *model.input_shapes[1])).astype(np.float32),
                    ref_path,
                    rng.normal(0.0, 0.5, (batch, *model.input_shapes[3])).astype(np.float32),
                    rng.normal(0.0, 0.5, (batch, *model.input_shapes[4])).astype(np.float32),
                )
                with torch.inference_mode():
                    ref, h_ref = (
                        v.numpy() for v in model(*(torch.from_numpy(v) for v in (*inputs, h_ref)))
                    )
                got_np, h_np = sampler.forward_raw(*inputs, h_np)
                got_onnx, h_onnx = evaluator.run(
                    None, dict(zip(EGO_INPUT_NAMES, (*inputs, h_onnx), strict=True))
                )
                for key, got, hidden in (
                    ("numpy_max_abs_error", got_np, h_np),
                    ("onnx_max_abs_error", got_onnx, h_onnx),
                ):
                    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)
                    np.testing.assert_allclose(hidden, h_ref, atol=1e-5, rtol=0)
                    errors[key] = max(
                        errors[key],
                        float(np.max(np.abs(got - ref))),
                        float(np.max(np.abs(hidden - h_ref))),
                    )
    return {"ir_version": graph.ir_version, **errors}
