"""2D LiDAR cast over the true geometry of IR-Sim, without requiring a sensor in the YAML.

Used by the methods that sense the world with a LiDAR that is not the one of the YAML: Hybrid-RL
(512 beams, 180 degrees, 6 m, the Stage laser its network was trained with) and Heter-CA. If the
YAML configures a ``lidar2d`` with noise, the same standard deviation is added to each beam, with the
generator of IR-Sim.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from irsim.util.random import rng

from src.scene import heading, is_circle, is_moving, line_points, position, radius, vertices

Geometry = tuple[np.ndarray, np.ndarray]  # circles (C, 3) [cx, cy, r] and segments (S, 2, 2)


def _geometry(objects: Iterable[Any]) -> Geometry:
    """The exact circle of the ``circle`` shape, and the edges of the others."""
    circles, segments = [np.empty((0, 3))], [np.empty((0, 2, 2))]
    for obj in objects:
        if is_circle(obj):
            circles.append(np.array([[*position(obj), radius(obj)]]))
        elif obj.shape == "linestring":
            points = line_points(obj)
            segments.append(np.stack([points[:-1], points[1:]], axis=1))
        else:
            corners = vertices(obj)
            segments.append(np.stack([corners, np.roll(corners, -1, axis=0)], axis=1))
    return np.concatenate(circles), np.concatenate(segments)


def _merge(*parts: Geometry) -> Geometry:
    circles, segments = zip(*parts)
    return np.concatenate(circles), np.concatenate(segments)


class WorldLidar:
    """One LiDAR at the center of each robot. The static obstacles are read once per episode.

    Order of the beams of Stage and ROS: from ``-fov/2`` to ``+fov/2`` (counter-clockwise).
    """

    def __init__(self, num_beams: int, fov: float, max_range: float) -> None:
        if num_beams < 2 or fov <= 0 or max_range <= 0:
            raise ValueError("num_beams >= 2, fov > 0, and max_range > 0 are required.")
        self.num_beams = int(num_beams)
        self.max_range = float(max_range)
        self.relative_angles = np.linspace(-fov / 2.0, fov / 2.0, self.num_beams)
        self._static: Geometry | None = None

    def reset(self) -> None:
        """New episode: the static obstacles are read again."""
        self._static = None

    def scan_team(self, sim: Any) -> np.ndarray:
        """Ranges (N, num_beams), in meters."""
        if self._static is None:
            self._static = _geometry(o for o in sim.obstacle_list if not is_moving(o))
        moving = _geometry(o for o in sim.obstacle_list if is_moving(o))
        bodies = [_geometry([robot]) for robot in sim.robot_list]
        scans = []
        for i, robot in enumerate(sim.robot_list):  # sees the obstacles and the other robots
            world = _merge(self._static, moving, *bodies[:i], *bodies[i + 1 :])
            ranges = self.scan(position(robot), heading(robot), *world)
            sensor = robot.lidar  # the one of the YAML
            if sensor is not None and sensor.noise:
                ranges = ranges + rng.normal(0.0, sensor.std, ranges.shape)
            scans.append(np.clip(ranges, 0.0, self.max_range))
        return np.stack(scans)

    def scan(
        self, origin: np.ndarray, heading: float, circles: np.ndarray, segments: np.ndarray
    ) -> np.ndarray:
        """Exact distances (num_beams,) in meters, saturated at ``max_range``."""
        angles = heading + self.relative_angles
        direction = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # (R, 2)
        best = np.full(self.num_beams, self.max_range)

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
