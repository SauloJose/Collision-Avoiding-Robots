"""Gymnasium interface for IR-Sim YAML environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import irsim
import numpy as np
from gymnasium import spaces


class IRSimGymEnv(gym.Env):
    """Expose an IR-Sim world through Gymnasium's reset/step API.

    Actions are native IR-Sim velocity commands with shape ``(robots, 2)``.
    For differential-drive robots the columns are linear and angular speed;
    for holonomic robots they are x and y velocity.
    """

    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        environment_path: str | Path,
        *,
        render_mode: str | None = None,
        render_interval: float = 0.05,
        max_episode_steps: int = 2000,
        arrival_threshold: float = 0.2,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if arrival_threshold <= 0:
            raise ValueError("arrival_threshold must be positive")

        self.environment_path = Path(environment_path).resolve()
        if not self.environment_path.is_file():
            raise FileNotFoundError(f"IR-Sim environment not found: {self.environment_path}")
        self.render_mode = render_mode
        self.render_interval = render_interval
        self.max_episode_steps = max_episode_steps
        self.arrival_threshold = arrival_threshold
        self.sim = self._make_sim(seed)
        self._episode_steps = 0
        self._has_reset = False
        self._robot_count = len(self.sim.robot_list)
        self._obstacle_count = len(self.sim.obstacle_list)
        if self._robot_count == 0:
            self.close()
            raise ValueError("The IR-Sim environment must contain at least one robot.")

        low = np.empty((self._robot_count, 2), dtype=np.float32)
        high = np.empty_like(low)
        for robot_id in range(self._robot_count):
            robot_info = self.sim.get_robot_info(robot_id)
            low[robot_id] = np.asarray(robot_info.vel_min, dtype=np.float32).reshape(-1)[:2]
            high[robot_id] = np.asarray(robot_info.vel_max, dtype=np.float32).reshape(-1)[:2]

        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        observation_limit = np.finfo(np.float32).max
        self.observation_space = spaces.Dict(
            {
                "robots": spaces.Box(
                    low=-observation_limit,
                    high=observation_limit,
                    shape=(self._robot_count, 8),
                    dtype=np.float32,
                ),
                "obstacles": spaces.Box(
                    low=-observation_limit,
                    high=observation_limit,
                    shape=(self._obstacle_count, 5),
                    dtype=np.float32,
                ),
            }
        )
        self._previous_goal_distance = self._goal_distance()

    def _make_sim(self, seed: int | None = None):
        options: dict[str, Any] = {"disable_all_plot": self.render_mode is None}
        if seed is not None:
            options["seed"] = seed
        return irsim.make(str(self.environment_path), **options)

    def _restart_sim(self, seed: int | None) -> None:
        if seed is None:
            seed = int(self.np_random.integers(0, np.iinfo(np.uint32).max))
        self.sim.end(ending_time=0)
        self.sim = self._make_sim(seed)

        if (
            len(self.sim.robot_list) != self._robot_count
            or len(self.sim.obstacle_list) != self._obstacle_count
        ):
            raise RuntimeError(
                "The IR-Sim environment changed its robot or obstacle count on reset."
            )

    def _observation(self) -> dict[str, np.ndarray]:
        robots = np.zeros((self._robot_count, 8), dtype=np.float32)
        for robot_id, robot in enumerate(self.sim.robot_list):
            state = np.asarray(robot.state, dtype=np.float64).reshape(-1)
            velocity_value = getattr(robot, "velocity", None)
            velocity = (
                np.zeros(2, dtype=np.float64)
                if velocity_value is None
                else np.asarray(velocity_value, dtype=np.float64).reshape(-1)
            )
            goal_value = getattr(robot, "goal", None)
            goal = (
                state[:2]
                if goal_value is None
                else np.asarray(goal_value, dtype=np.float64).reshape(-1)[:2]
            )
            robots[robot_id] = (
                state[0],
                state[1],
                state[2] if state.size > 2 else 0.0,
                goal[0],
                goal[1],
                velocity[0] if velocity.size > 0 else 0.0,
                velocity[1] if velocity.size > 1 else 0.0,
                float(robot.radius),
            )

        obstacles = np.zeros((self._obstacle_count, 5), dtype=np.float32)
        for obstacle_id, info in enumerate(self.sim.get_obstacle_info_list()):
            center = np.asarray(info.center, dtype=np.float64).reshape(-1)[:2]
            vertices = getattr(info, "vertex", None)
            obstacle = self.sim.obstacle_list[obstacle_id]
            if getattr(obstacle, "shape", None) == "polygon" and vertices is not None:
                vertices = np.asarray(vertices, dtype=np.float64)
                if vertices.ndim == 2 and vertices.shape[0] == 2 and vertices.shape[1] >= 3:
                    center = vertices.mean(axis=1)
            velocity = np.asarray(info.velocity, dtype=np.float64).reshape(-1)
            obstacles[obstacle_id] = (
                center[0],
                center[1],
                velocity[0] if velocity.size > 0 else 0.0,
                velocity[1] if velocity.size > 1 else 0.0,
                float(info.radius),
            )

        return {"robots": robots, "obstacles": obstacles}

    def _goal_distances(self) -> np.ndarray:
        return np.asarray(
            [
                np.linalg.norm(
                    np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2]
                    - (
                        np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2]
                        if getattr(robot, "goal", None) is None
                        else np.asarray(robot.goal, dtype=np.float64).reshape(-1)[:2]
                    )
                )
                for robot in self.sim.robot_list
            ],
            dtype=np.float64,
        )

    def _goal_distance(self) -> float:
        return float(np.mean(self._goal_distances()))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if options:
            raise ValueError(f"Unsupported reset options: {sorted(options)}")
        if self._has_reset or seed is not None:
            self._restart_sim(seed)
        self._has_reset = True
        self._episode_steps = 0
        self._previous_goal_distance = self._goal_distance()
        return self._observation(), {"seed": seed}

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        values = np.asarray(action, dtype=np.float32)
        if values.shape == (2,) and self._robot_count == 1:
            values = values.reshape(1, 2)
        if values.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Actions must contain only finite values.")
        if not self.action_space.contains(values):
            raise ValueError("Action values are outside the environment's velocity limits.")

        commands = [row.reshape(2, 1) for row in values]
        self.sim.step(action=commands)
        self._episode_steps += 1
        if self.render_mode == "human":
            self.render()

        distances = self._goal_distances()
        success = bool(np.all(distances <= self.arrival_threshold))
        collision = any(
            bool(getattr(robot, "collision_flag", False))
            for robot in self.sim.robot_list
        )
        simulation_done = bool(self.sim.done())
        terminated = success or collision or simulation_done
        truncated = self._episode_steps >= self.max_episode_steps and not terminated
        reward = self._previous_goal_distance - float(np.mean(distances))
        if success:
            reward += 10.0
        elif collision:
            reward -= 10.0
        self._previous_goal_distance = float(np.mean(distances))
        observation = self._observation()
        info = {
            "is_success": success,
            "collision": collision,
            "goal_distances": distances.astype(np.float32),
            "step": self._episode_steps,
        }
        return observation, float(reward), terminated, truncated, info

    def render(self) -> None:
        if self.render_mode == "human":
            self.sim.render(self.render_interval)

    def close(self) -> None:
        sim = getattr(self, "sim", None)
        if sim is not None:
            sim.end(ending_time=0)
            self.sim = None
