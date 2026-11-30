"""Synthetic 2D LiDAR (vectorized ray casting in NumPy).

The network of Hybrid-RL was trained with a Stage laser: 512 beams, FOV of 180°, and range of 6 m. Here the scan is
computed from the geometry of IR-Sim, without requiring each YAML of the benchmark to declare a
``lidar2d`` sensor.
"""

from __future__ import annotations

import numpy as np


def polygon_to_segments(vertices_xy: np.ndarray, *, closed: bool = True) -> np.ndarray:
    """Converts vertices (N, 2) into segments (M, 2, 2)."""
    vertices_xy = np.asarray(vertices_xy, dtype=np.float64)
    if len(vertices_xy) < 2:
        return np.empty((0, 2, 2), dtype=np.float64)
    ends = np.roll(vertices_xy, -1, axis=0)
    segments = np.stack([vertices_xy, ends], axis=1)
    return segments if closed else segments[:-1]


class Lidar2D:
    """Order of the beams equal to the one of Stage/ROS: from ``-fov/2`` to ``+fov/2`` (CCW)."""

    def __init__(self, num_beams: int = 512, fov: float = np.pi, max_range: float = 6.0) -> None:
        if num_beams < 2 or fov <= 0 or max_range <= 0:
            raise ValueError("num_beams >= 2, fov > 0, and max_range > 0 are required.")
        self.num_beams = int(num_beams)
        self.max_range = float(max_range)
        self.relative_angles = np.linspace(-fov / 2.0, fov / 2.0, self.num_beams)

    def scan(
        self,
        origin: np.ndarray,
        heading: float,
        circles: np.ndarray,
        segments: np.ndarray,
    ) -> np.ndarray:
        """Distances (num_beams,) in meters, saturated at ``max_range``.

        circles:  (C, 3) = [cx, cy, r]
        segments: (S, 2, 2) = [[x1, y1], [x2, y2]]
        """
        origin = np.asarray(origin, dtype=np.float64).reshape(2)
        angles = heading + self.relative_angles
        direction = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)
        best = np.full(self.num_beams, self.max_range, dtype=np.float64)

        if len(circles):
            f = origin[None, :] - circles[:, :2]  # (C, 2)
            b = direction @ f.T  # (R, C)
            c = np.sum(f * f, axis=1) - circles[:, 2] ** 2  # (C,)
            disc = b * b - c[None, :]
            hit = disc >= 0.0
            root = np.sqrt(np.where(hit, disc, 0.0))
            t_near, t_far = -b - root, -b + root
            # origin inside the circle (t_near < 0 <= t_far) -> distance 0
            t = np.where(t_near >= 0.0, t_near, np.where(t_far >= 0.0, 0.0, np.inf))
            t = np.where(hit, t, np.inf)
            best = np.minimum(best, t.min(axis=1))

        if len(segments):
            p = segments[:, 0, :]  # (S, 2)
            e = segments[:, 1, :] - p  # (S, 2)
            w = p - origin[None, :]  # (S, 2)
            dx, dy = direction[:, 0:1], direction[:, 1:2]  # (R, 1)
            denom = dx * e[None, :, 1] - dy * e[None, :, 0]  # cross(d, e)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[None, :, 0] * e[None, :, 1] - w[None, :, 1] * e[None, :, 0]) / denom
                u = (w[None, :, 0] * dy - w[None, :, 1] * dx) / denom
            valid = (np.abs(denom) > 1e-12) & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
            t = np.where(valid, t, np.inf)
            best = np.minimum(best, t.min(axis=1))

        return best