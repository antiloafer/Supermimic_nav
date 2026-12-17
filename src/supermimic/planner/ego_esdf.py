"""Static ESDF constraints in the pinned touchdown frame."""

import math
from dataclasses import dataclass

import numpy as np

from supermimic.planner.types import G1_FOOT_COLLISION_RADIUS, G1_UPPER_BODY_RADIUS


def _sample(field, x, y):
    """Bilinear distance and grid derivatives at fractional cell coordinates."""
    nx, ny = field.shape
    if x < -0.5 or x >= nx - 0.5 or y < -0.5 or y >= ny - 0.5:
        return 1.0, 0.0, 0.0
    x, y = max(0.0, min(nx - 1, x)), max(0.0, min(ny - 1, y))
    i, j = min(int(x), nx - 2), min(int(y), ny - 2)
    u, v = x - i, y - j
    a, b, c, d = field[i, j], field[i + 1, j], field[i, j + 1], field[i + 1, j + 1]
    dx, dy = b - a, c - a
    cross = d - c - dx
    return a + u * dx + v * (dy + u * cross), dx + v * cross, dy + u * cross


@dataclass(frozen=True)
class DualESDF:
    foot_m: np.ndarray
    body_m: np.ndarray
    origin: tuple[float, float] = (-1.0, -2.24)
    resolution: float = 0.07
    margin: float = 0.05

    def sample(
        self, xy: np.ndarray, stance_xy: np.ndarray, stance_yaw: float, *, body: bool
    ) -> tuple[float, np.ndarray]:
        """Bilinear distance and its world-frame gradient."""
        d, gx, gy = self.sample_xy(*xy[:2], stance_xy, stance_yaw, body)
        return d, np.array((gx, gy))

    def sample_xy(self, x, y, stance_xy, yaw, body):
        """Scalar version of the query, including the world gradient in metres."""
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = float(x) - float(stance_xy[0]), float(y) - float(stance_xy[1])
        u = (c * x + s * y - self.origin[0]) / self.resolution - 0.5
        v = (c * y - s * x - self.origin[1]) / self.resolution - 0.5
        d, gx, gy = _sample(memoryview(self.body_m if body else self.foot_m), u, v)
        return d, (c * gx - s * gy) / self.resolution, (s * gx + c * gy) / self.resolution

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
