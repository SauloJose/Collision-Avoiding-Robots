"""Hybrid-RL observation from the state of IR-Sim, through the ObservationAdapter of IRSimGymEnv.

Inputs of the CNNPolicy (per robot), as in the ``circle_world.py`` the weights come with:
  * scan  (3, 512): last 3 laser readings, one per step, as ``range/6 - 0.5``
  * goal  (2,)    : goal in the robot frame, in meters (not normalized), from the position the robot
                    has of itself (with the localization error of ``perception``, if any)
  * speed (2,)    : current [v, w] (odometry)
and, for the choice of the sub-policy, not for the network:
  * radius        : radius of the robot, in meters

The laser of the training (Stage: 512 beams, 180 degrees, 6 m, at the center of the robot) is cast
here over the true geometry of the obstacles and of the other robots. If the YAML configures a
``lidar2d`` with noise, the same standard deviation is added to each beam, with the generator of
IR-Sim.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from src.lidar import collect_geometry, merge, noisy_scan
from src.nn.hybridrl.utils.lidar import Lidar2D
from src.scene import is_moving

Observation = dict[str, np.ndarray]


class HybridRLObservationAdapter:
    """Implements the ``ObservationAdapter`` protocol of ``src.gymnasium_env``."""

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
        self.lidar = Lidar2D(num_beams=num_beams, fov=fov, max_range=max_range)
        self._stack: np.ndarray | None = None
        self._static = collect_geometry([])
        self._moving: list[Any] = []
        self._set_space(1)

    def _set_space(self, robot_count: int) -> None:
        inf = np.inf
        self.observation_space = spaces.Dict(
            {
                "scan": spaces.Box(
                    -0.5, 0.5, (robot_count, self.history, self.lidar.num_beams), np.float32
                ),
                "goal": spaces.Box(-inf, inf, (robot_count, 2), np.float32),
                "speed": spaces.Box(-inf, inf, (robot_count, 2), np.float32),
                "radius": spaces.Box(0.0, inf, (robot_count,), np.float32),
            }
        )

    # --------------------------------------------------- IRSimGymEnv protocol
    def reset(self, sim: Any) -> None:
        """Called every time the simulator is (re)created: clears the history and reads the map again."""
        self._stack = None
        self._set_space(len(sim.robot_list))
        self._static = collect_geometry([o for o in sim.obstacle_list if not is_moving(o)])
        self._moving = [o for o in sim.obstacle_list if is_moving(o)]

    def _ranges(self, sim: Any, index: int, around: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        return noisy_scan(self.lidar, sim, index, around)

    def observe(self, sim: Any, observation: Observation) -> Observation:
        robots = np.asarray(observation["robots"], dtype=np.float64)  # x,y,th,gx,gy,vx,vy,r
        around = merge(self._static, collect_geometry(self._moving))
        frame = np.stack([self._ranges(sim, i, around) for i in range(len(robots))])
        frame = (frame / self.lidar.max_range - 0.5).astype(np.float32)

        # The last three readings, from the oldest to the newest; at the beginning, the first one is
        # repeated (the ``deque`` of ``circle_test.py``).
        if self._stack is None or len(self._stack) != len(frame):
            self._stack = np.repeat(frame[:, None], self.history, axis=1)
        else:
            self._stack = np.concatenate([self._stack[:, 1:], frame[:, None]], axis=1)

        own = robots[:, :2] if self.perception is None else self.perception.localize(robots[:, :2])
        dx, dy = robots[:, 3] - own[:, 0], robots[:, 4] - own[:, 1]
        cos_t, sin_t = np.cos(robots[:, 2]), np.sin(robots[:, 2])
        goal = np.stack([dx * cos_t + dy * sin_t, -dx * sin_t + dy * cos_t], axis=1)
        speed = np.stack(
            [np.asarray(r.velocity, dtype=np.float32).reshape(-1)[:2] for r in sim.robot_list]
        )
        return {
            "scan": self._stack.copy(),
            "goal": goal.astype(np.float32),
            "speed": speed,
            "radius": robots[:, 7].astype(np.float32),
        }
