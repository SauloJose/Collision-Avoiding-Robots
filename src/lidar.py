"""2D LiDAR cast over the true geometry of IR-Sim, without requiring a sensor in the YAML.

Used by the methods that sense the world: Hybrid-RL (through its observation adapter) and Heter-CA.
If the YAML configures a ``lidar2d`` with noise, the same standard deviation is added to each
beam, with the generator of IR-Sim.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from irsim.util.random import rng

from src.nn.hybridrl.utils.lidar import Lidar2D, polygon_to_segments
from src.scene import is_circle, is_moving, vertices

Geometry = tuple[np.ndarray, np.ndarray]  # circles (C, 3) and segments (S, 2, 2)

_EMPTY_CIRCLES = np.empty((0, 3), dtype=np.float64)
_EMPTY_SEGMENTS = np.empty((0, 2, 2), dtype=np.float64)


def _geometry(obj: Any) -> Geometry:
    """Analytic circle for ``circle``; edges of the vertices for the rest."""
    if is_circle(obj):
        state = np.asarray(obj.state, dtype=np.float64).reshape(-1)
        size = float(np.asarray(obj.radius).reshape(-1)[0])
        return np.array([[state[0], state[1], size]]), _EMPTY_SEGMENTS
    if obj.shape == "linestring":
        points = np.asarray(obj.vertices, dtype=np.float64)
        points = points.T if points.shape[0] == 2 else points
        return _EMPTY_CIRCLES, polygon_to_segments(points, closed=False)
    return _EMPTY_CIRCLES, polygon_to_segments(vertices(obj))


def collect_geometry(objects: list[Any]) -> Geometry:
    pairs = [_geometry(obj) for obj in objects]
    return (
        np.concatenate([_EMPTY_CIRCLES, *(c for c, _ in pairs)]),
        np.concatenate([_EMPTY_SEGMENTS, *(s for _, s in pairs)]),
    )


def merge(*geometries: Geometry) -> Geometry:
    return tuple(np.concatenate(parts) for parts in zip(*geometries))


def noisy_scan(lidar: Lidar2D, sim: Any, index: int, around: Geometry) -> np.ndarray:
    """Ranges of robot ``index``: the obstacles in ``around`` and the other robots."""
    robot = sim.robot_list[index]
    state = np.asarray(robot.state, dtype=np.float64).reshape(-1)
    others = collect_geometry([r for r in sim.robot_list if r is not robot])
    ranges = lidar.scan(state[:2], float(state[2]), *merge(around, others))
    sensor = getattr(robot, "lidar", None)
    if sensor is not None and sensor.noise:
        ranges = ranges + rng.normal(0.0, sensor.std, ranges.shape)
    return np.clip(ranges, 0.0, lidar.max_range)


class WorldLidar(Lidar2D):
    """The LiDAR of the whole team. The static obstacles are read once per episode."""

    _static: Geometry | None = None

    def reset(self) -> None:
        self._static = None

    def scan_team(self, sim: Any) -> np.ndarray:
        """Ranges (N, num_beams), in meters."""
        if self._static is None:
            self._static = collect_geometry([o for o in sim.obstacle_list if not is_moving(o)])
        moving = collect_geometry([o for o in sim.obstacle_list if is_moving(o)])
        around = merge(self._static, moving)
        return np.stack([noisy_scan(self, sim, i, around) for i in range(len(sim.robot_list))])
