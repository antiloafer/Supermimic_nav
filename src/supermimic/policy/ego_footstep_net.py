"""Recurrent six-step Teacher, with standalone ONNX and NumPy export."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from supermimic.planner.ego_sampler_np import (
    EGO_HIDDEN_DIM,
    EGO_INPUT_NAMES,
    EGO_OUTPUT_NAMES,
    EGO_RAW_DIM,
    NumpyEgoFootstepSampler,
    ego_input_shapes,
    grid_coordinates,
)


class EgoFootstepSamplerNet(nn.Module):
    def __init__(self, obs_dim: int = 40) -> None:
        super().__init__()
        self.input_shapes = ego_input_shapes(obs_dim)
        self.obs_dim = obs_dim
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1)
            for a, b in zip((4, 16, 32, 48), (16, 32, 48, 64), strict=True)
        )
        self.register_buffer(
            "grid_coordinates", torch.from_numpy(grid_coordinates()), persistent=False
        )
        self.bottleneck = nn.Conv2d(66, 24, 1)
        self.grid_proj = nn.Linear(384, 128)
        self.state_fc1 = nn.Linear(obs_dim + 41, 64)
        self.state_fc2 = nn.Linear(64, 64)
        self.gru = nn.GRUCell(192, EGO_HIDDEN_DIM)
        self.head_fc = nn.Linear(EGO_HIDDEN_DIM, 128)
        self.head_out = nn.Linear(128, EGO_RAW_DIM)
        self.blind_occ = nn.Linear(EGO_HIDDEN_DIM, 2 * 16 * 16)

    def forward(
        self,
        local_grid: torch.Tensor,
        obs_state: torch.Tensor,
        ego_intent: torch.Tensor,
        step_delta: torch.Tensor,
        prev_plan_shifted: torch.Tensor,
        h_prev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid = local_grid
        for conv in self.convs:
            grid = F.silu(conv(grid))
        grid = torch.cat((grid, self.grid_coordinates.expand(grid.shape[0], -1, -1, -1)), dim=1)
        grid_features = self.grid_proj(F.silu(self.bottleneck(grid)).flatten(1))
        state = torch.cat((obs_state, ego_intent, step_delta, prev_plan_shifted), dim=-1)
        state = F.silu(self.state_fc2(F.silu(self.state_fc1(state))))
        h_next = self.gru(torch.cat((grid_features, state), dim=-1), h_prev)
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
    onnx.helper.set_model_props(graph, {"obs_dim": str(model.obs_dim), "horizon": "6"})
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
                inputs = tuple(
                    rng.normal(0.0, 0.5, (batch, *s)).astype(np.float32)
                    for s in model.input_shapes[:-1]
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
