"""Static ESDF constraints in the pinned touchdown frame."""

import math
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import G1_FOOT_COLLISION_RADIUS, G1_UPPER_BODY_RADIUS


@dataclass(frozen=True)
class DualESDF:
    foot_m: np.ndarray
    body_m: np.ndarray
    origin: tuple[float, float] = (-1.0, -2.24)
    resolution: float = 0.07
    margin: float = 0.01

    def sample(
        self, xy: np.ndarray, stance_xy: np.ndarray, stance_yaw: float, *, body: bool
    ) -> tuple[float, np.ndarray]:
        """Bilinear distance and its world-frame gradient."""
        c, s = math.cos(stance_yaw), math.sin(stance_yaw)
        rotation = np.array(((c, -s), (s, c)))
        ij = ((xy - stance_xy) @ rotation - self.origin) / self.resolution - 0.5
        field = self.body_m if body else self.foot_m
        if np.any(ij < -0.5) or np.any(ij >= np.asarray(field.shape) - 0.5):
            return 1.0, np.zeros(2)
        ij = np.clip(ij, 0, np.asarray(field.shape) - 1)
        i, j = np.minimum(ij.astype(int), np.asarray(field.shape) - 2)
        u, v = ij - (i, j)
        a, b, c, d = field[i, j], field[i + 1, j], field[i, j + 1], field[i + 1, j + 1]
        du, dv = (1 - v) * (b - a) + v * (d - c), (1 - u) * (c - a) + u * (d - b)
        distance = (1 - u) * ((1 - v) * a + v * c) + u * ((1 - v) * b + v * d)
        return float(distance), rotation @ np.array((du, dv)) / self.resolution

    def clearance(self, points: np.ndarray, stance_xy: np.ndarray, stance_yaw: float) -> float:
        minimum = 1.0
        prev = stance_xy
        for xy in points:
            for body, query in ((False, xy), (True, 0.5 * (prev + xy))):
                distance, _ = self.sample(query, stance_xy, stance_yaw, body=body)
                minimum = min(minimum, distance - self.radius(body))
            prev = xy
        return minimum

    def radius(self, body: bool) -> float:
        return (G1_UPPER_BODY_RADIUS if body else G1_FOOT_COLLISION_RADIUS) + self.margin
