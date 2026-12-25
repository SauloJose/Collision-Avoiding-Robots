"""Hybrid-RL observation, from the state of IR-Sim.

Inputs of the CNNPolicy (per robot), as in the ``circle_world.py`` the weights come with:
  * scan  (3, 512): last 3 laser readings, one per step, as ``range/6 - 0.5``
  * goal  (2,)    : goal in the robot frame, in meters (not normalized), from the position the robot
                    has of itself (with the localization error of ``perception``, if any)
  * speed (2,)    : current [v, w] (odometry)
and, for the choice of the sub-policy, not for the network:
  * radius        : radius of the robot, in meters

The laser of the training (Stage: 512 beams, 180 degrees, 6 m, at the center of the robot) is the
one of ``src/lidar.py``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from src.gymnasium_env import Observation
from src.lidar import WorldLidar


class HybridRLObservationAdapter:
    """Implements the ``ObservationAdapter`` protocol of ``src.gymnasium_env``."""

    observation_space: spaces.Space

    def __init__(
        self,
        *,
        num_beams: int = 512,
        history: int = 3,
        fov: float = np.pi,
        max_range: float = 6.0,
        perception: Any = None,
    ) -> None:
        self.history = int(history)
        self.perception = perception  # set by the benchmark in each scenario
        self.lidar = WorldLidar(num_beams, fov, max_range)
        self._ranges: np.ndarray | None = None  # of this step, while nobody has used them
        self._stack: np.ndarray | None = None

    def reset(self, sim: Any) -> None:
        """New episode: clears the history, and the map is read again."""
        self.lidar.reset()
        self._ranges = self._stack = None
        count, inf = len(sim.robot_list), np.inf
        scan_shape = (count, self.history, self.lidar.num_beams)
        self.observation_space = spaces.Dict(
            {
                "scan": spaces.Box(-0.5, 0.5, scan_shape, np.float32),
                "goal": spaces.Box(-inf, inf, (count, 2), np.float32),
                "speed": spaces.Box(-inf, inf, (count, 2), np.float32),
                "radius": spaces.Box(0.0, inf, (count,), np.float32),
            }
        )

    def sense(self, sim: Any) -> None:
        """Reads the LiDAR of this step. ``observe`` does it when nobody did.

        Apart from it, the benchmark keeps the simulation of the sensor out of the decision time.
        """
        self._ranges = self.lidar.scan_team(sim)

    def observe(self, sim: Any, observation: Observation) -> Observation:
        robots = np.asarray(observation["robots"], dtype=np.float64)  # x,y,th,gx,gy,vx,vy,r
        if self._ranges is None:
            self.sense(sim)
        ranges, self._ranges = self._ranges, None
        frame = (ranges / self.lidar.max_range - 0.5).astype(np.float32)[:, None]
        # The last three readings, from the oldest to the newest; at the beginning, the first one is
        # repeated (the ``deque`` of ``circle_test.py``).
        if self._stack is None:
            self._stack = np.repeat(frame, self.history, axis=1)
        else:
            self._stack = np.concatenate([self._stack[:, 1:], frame], axis=1)

        own = robots[:, :2] if self.perception is None else self.perception.localize(robots[:, :2])
        dx, dy = robots[:, 3] - own[:, 0], robots[:, 4] - own[:, 1]
        cos_t, sin_t = np.cos(robots[:, 2]), np.sin(robots[:, 2])
        goal = np.stack([dx * cos_t + dy * sin_t, -dx * sin_t + dy * cos_t], axis=1)
        speed = np.stack([np.ravel(robot.velocity)[:2] for robot in sim.robot_list])
        return {
            "scan": self._stack,
            "goal": goal.astype(np.float32),
            "speed": speed.astype(np.float32),
            "radius": robots[:, 7].astype(np.float32),
        }
