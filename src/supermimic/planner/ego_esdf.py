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

    def __post_init__(self) -> None:
        fm = np.ascontiguousarray(self.foot_m)
        bm = np.ascontiguousarray(self.body_m)
        nx, ny = fm.shape
        object.__setattr__(self, "_foot_mv", memoryview(fm))
        object.__setattr__(self, "_body_mv", memoryview(bm))
        object.__setattr__(self, "_nx1", nx - 1.0)
        object.__setattr__(self, "_ny1", ny - 1.0)
        object.__setattr__(self, "_nx2", nx - 2)
        object.__setattr__(self, "_ny2", ny - 2)
        object.__setattr__(self, "_nx_hi", nx - 0.5)
        object.__setattr__(self, "_ny_hi", ny - 0.5)
        object.__setattr__(self, "_inv_res", 1.0 / self.resolution)
        object.__setattr__(self, "_ox", float(self.origin[0]))
        object.__setattr__(self, "_oy", float(self.origin[1]))
        object.__setattr__(self, "_yaw_cache", [None, 1.0, 0.0])

    def sample(
        self, xy: np.ndarray, stance_xy: np.ndarray, stance_yaw: float, *, body: bool
    ) -> tuple[float, np.ndarray]:
        """Bilinear distance and its world-frame gradient."""
        d, gx, gy = self.sample_xy(*xy[:2], stance_xy, stance_yaw, body)
        return d, np.array((gx, gy))

    def sample_xy(self, x, y, stance_xy, yaw, body):
        """Scalar version of the query, including the world gradient in metres."""
        yc = self._yaw_cache
        if yc[0] != yaw:
            c, s = math.cos(yaw), math.sin(yaw)
            yc[0], yc[1], yc[2] = yaw, c, s
        else:
            c, s = yc[1], yc[2]
        dx0 = float(x) - float(stance_xy[0])
        dy0 = float(y) - float(stance_xy[1])
        inv_res = self._inv_res
        u = (c * dx0 + s * dy0 - self._ox) * inv_res - 0.5
        v = (c * dy0 - s * dx0 - self._oy) * inv_res - 0.5
        if u < -0.5 or u >= self._nx_hi or v < -0.5 or v >= self._ny_hi:
            return 1.0, 0.0, 0.0
        if u < 0.0:
            u = 0.0
        elif u > self._nx1:
            u = self._nx1
        if v < 0.0:
            v = 0.0
        elif v > self._ny1:
            v = self._ny1
        i = min(int(u), self._nx2)
        j = min(int(v), self._ny2)
        fu = u - i
        fv = v - j
        fld = self._body_mv if body else self._foot_mv
        a = fld[i, j]
        b = fld[i + 1, j]
        cc = fld[i, j + 1]
        d = fld[i + 1, j + 1]
        gx0 = b - a
        gy0 = cc - a
        cross = d - cc - gx0
        gx = gx0 + fv * cross
        gy = gy0 + fu * cross
        return (
            a + fu * gx0 + fv * (gy0 + fu * cross),
            (c * gx - s * gy) * inv_res,
            (s * gx + c * gy) * inv_res,
        )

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
