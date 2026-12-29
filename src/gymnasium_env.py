"""Gymnasium interface for IR-Sim YAML environments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol

import gymnasium as gym
import irsim
import numpy as np
from gymnasium import spaces

from src.onboard_converter import install_onboard_converters
from src.scene import advance_goals, goal, goals_left, heading, position, radius, velocity, vertices

_JITTER_SALT = 0x57A7_0E57  # keeps this draw apart from the perception noise and from IR-Sim

# Seconds that the window stays open when a world ends: to start the next episode, and to show the
# last frame at the end. Never 0, which matplotlib takes as "until somebody closes the window".
_RESTART_PAUSE, _CLOSING_PAUSE = 0.001, 1.0

Observation = dict[str, np.ndarray]
RewardFunction = Callable[
    [Observation, np.ndarray, Observation, bool, bool, dict[str, Any]],
    float,
]


class ObservationAdapter(Protocol):
    """Convert canonical IR-Sim state into a policy-specific observation."""

    observation_space: spaces.Space  # set by the first ``reset``, which knows the size of the team

    def reset(self, sim: Any) -> None: ...

    def observe(self, sim: Any, observation: Observation) -> Observation: ...


def default_reward_function(
    previous_observation: Observation,
    action: np.ndarray,
    observation: Observation,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> float:
    """Reward progress toward goals, with terminal success/collision bonuses."""
    del action, terminated, truncated
    previous_robots = previous_observation["robots"]
    current_robots = observation["robots"]
    previous_distances = np.linalg.norm(
        previous_robots[:, :2] - previous_robots[:, 3:5],
        axis=1,
    )
    current_distances = np.linalg.norm(
        current_robots[:, :2] - current_robots[:, 3:5],
        axis=1,
    )
    reward = float(np.mean(previous_distances) - np.mean(current_distances))
    if info["is_success"]:
        reward += 10.0
    elif info["collision"]:
        reward -= 10.0
    return reward


def _set_step_time(sim: Any, step_time: float) -> None:
    """Replaces the step_time of the YAML in a simulation that has just been created.

    IR-Sim 2.11 reads it only from the YAML. The world keeps it, with the number of steps
    between two samples, and the objects read it from world_param at every step.
    """
    world = sim._world
    if world.sample_time == world.step_time:  # the YAML has no sample_time of its own
        world.sample_time = step_time
    world.step_time = step_time
    world.sample_steps = max(1, int(round(world.sample_time / step_time, 9)))
    sim.world_param.step_time = step_time


def _set_lidar_std(sim: Any, std: float) -> None:
    """Replaces the range noise (std, m) of the LiDARs that have noise in the YAML.

    IR-Sim 2.11 adds only this noise: the angle_std of the YAML is stored but never used.
    """
    for robot in sim.robot_list:
        for sensor in getattr(robot, "sensors", None) or ():
            if getattr(sensor, "sensor_type", None) == "lidar2d" and sensor.noise:
                sensor.std = std


def _set_speed_limits(sim: Any, v_max: float | None, w_max: float | None) -> None:
    """Replaces the speed limits of the robots in the YAML; the obstacles keep theirs.

    ``v_max`` (m/s) is the forward speed of a diff robot and both axes of an omni one; ``w_max``
    (rad/s) only exists in the diff ones. A robot that cannot reverse still cannot.
    """
    for robot in sim.robot_list:
        low = np.array(robot.vel_min, dtype=np.float64).reshape(-1)
        high = np.array(robot.vel_max, dtype=np.float64).reshape(-1)
        diff = str(robot.kinematics).lower() == "diff"
        for axis, limit in enumerate((v_max, w_max if diff else v_max)):
            if limit is not None:
                high[axis] = limit
                low[axis] = -limit if low[axis] < 0.0 else low[axis]
        robot.vel_min = robot.info.vel_min = low.reshape(-1, 1)
        robot.vel_max = robot.info.vel_max = high.reshape(-1, 1)


def _draw_lidars(sim: Any, show: bool) -> None:
    """Shows or hides the LiDARs in the window. Their readings do not change."""
    for robot in sim.robot_list:
        robot.plot_kwargs["show_sensor"] = show
        for sensor in robot.sensors:
            if not show:
                sensor.plot_clear()
            elif not sensor.plot_patch_list:  # added after the first drawing (HPSTN)
                sensor.plot(robot.ax, robot.state, **robot.plot_kwargs)


def label_robots(sim: Any) -> None:
    """Writes r0, r1, ... on the robots and g0, g1, ... on their goals."""
    for robot_id, robot in enumerate(sim.robot_list):
        robot.set_text(f"r{robot_id}")
        if robot.goal is not None:
            robot.set_goal_text(f"g{robot_id}")


def _center(obstacle: Any) -> np.ndarray:
    """A polygon may have its vertices away from its ``state``: its center is the one of them."""
    return vertices(obstacle).mean(axis=0) if obstacle.shape == "polygon" else position(obstacle)


class IRSimGymEnv(gym.Env):
    """Expose an IR-Sim world through Gymnasium's reset/step API.

    Actions are native IR-Sim velocity commands with shape ``(robots, 2)``.
    For differential-drive robots the columns are linear and angular speed;
    for holonomic robots they are forward and lateral body-frame velocity.
    Observation velocities are always expressed in world coordinates.

    ``command_kinematics`` ("omni" or "diff") lets a single method drive a team
    that mixes both: every robot takes commands in that kinematics, and the robots
    of the other type get an onboard converter (``src/onboard_converter.py``).

    ``start_jitter`` (m) moves the start of each robot by a random vector of at most that
    length, drawn from the episode seed. The same seed gives the same starts to every
    method; the goals never change.

    ``step_time`` (s) replaces the ``step_time`` of the YAML; ``None`` keeps the YAML's.
    ``lidar_std`` (m) replaces the range noise of the LiDARs that have noise in the YAML;
    ``None`` keeps the YAML's. ``robot_v_max`` (m/s) and ``robot_w_max`` (rad/s) replace the speed
    limits of every robot; ``None`` keeps the YAML's. ``show_lidar`` draws the LiDARs in the window or hides them;
    ``None`` keeps what the YAML draws.

    A robot may have a sequence of goals (waypoints; ``docs/waypoints.md``). After each step,
    a robot within ``arrival_threshold`` of an intermediate goal goes on to the next one, and
    the episode succeeds only when every robot is within it of its last goal. Without
    waypoints, nothing changes.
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
        reward_function: RewardFunction = default_reward_function,
        observation_adapter: ObservationAdapter | None = None,
        stop_on_collision: bool = False,
        command_kinematics: str | None = None,
        start_jitter: float = 0.0,
        step_time: float | None = None,
        lidar_std: float | None = None,
        robot_v_max: float | None = None,
        robot_w_max: float | None = None,
        show_lidar: bool | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "human"):
            raise ValueError(f"Unsupported render_mode: {render_mode!r}")
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")
        if arrival_threshold <= 0:
            raise ValueError("arrival_threshold must be positive")
        if not callable(reward_function):
            raise TypeError("reward_function must be callable.")
        if command_kinematics not in (None, "omni", "diff"):
            raise ValueError(f"Unsupported command_kinematics: {command_kinematics!r}")
        if not np.isfinite(start_jitter) or start_jitter < 0:
            raise ValueError("start_jitter must be finite and nonnegative")
        if step_time is not None and not (np.isfinite(step_time) and step_time > 0):
            raise ValueError("step_time must be finite and positive")
        if lidar_std is not None and not (np.isfinite(lidar_std) and lidar_std >= 0):
            raise ValueError("lidar_std must be finite and nonnegative")
        for name, limit in (("robot_v_max", robot_v_max), ("robot_w_max", robot_w_max)):
            if limit is not None and not (np.isfinite(limit) and limit > 0):
                raise ValueError(f"{name} must be finite and positive")

        self.environment_path = Path(environment_path).resolve()
        if not self.environment_path.is_file():
            raise FileNotFoundError(f"IR-Sim environment not found: {self.environment_path}")
        self.render_mode = render_mode
        self.render_interval = render_interval
        self.max_episode_steps = max_episode_steps
        self.arrival_threshold = arrival_threshold
        self.reward_function = reward_function
        self.observation_adapter = observation_adapter
        self.command_kinematics = command_kinematics
        self.start_jitter = float(start_jitter)
        self.step_time = None if step_time is None else float(step_time)
        self.lidar_std = None if lidar_std is None else float(lidar_std)
        self.robot_v_max, self.robot_w_max = robot_v_max, robot_w_max
        self.show_lidar = show_lidar
        self.stop_on_collision = stop_on_collision
        self.sim = self._make_sim(seed)
        self._episode_steps = 0
        self._has_reset = False
        self._robot_count = len(self.sim.robot_list)
        self._obstacle_count = len(self.sim.obstacle_list)
        if self._robot_count == 0:
            self.close()
            raise ValueError("The IR-Sim environment must contain at least one robot.")
        if self.observation_adapter is not None:
            self.observation_adapter.reset(self.sim)

        low = np.empty((self._robot_count, 2), dtype=np.float32)
        high = np.empty_like(low)
        for robot_id in range(self._robot_count):
            robot_info = self.sim.get_robot_info(robot_id)
            low[robot_id] = np.asarray(robot_info.vel_min, dtype=np.float32).reshape(-1)[:2]
            high[robot_id] = np.asarray(robot_info.vel_max, dtype=np.float32).reshape(-1)[:2]

        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        observation_limit = np.finfo(np.float32).max
        self._base_observation_space = spaces.Dict(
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
        self.observation_space = (
            self._base_observation_space
            if observation_adapter is None
            else observation_adapter.observation_space
        )
        self._previous_observation = self._observation()

    def _adapt_observation(self, observation: Observation) -> Observation:
        if self.observation_adapter is None:
            return observation
        return self.observation_adapter.observe(self.sim, observation)

    def _make_sim(self, seed: int | None = None):
        options: dict[str, Any] = {"disable_all_plot": self.render_mode is None}
        if seed is not None:
            options["seed"] = seed
        sim = irsim.make(str(self.environment_path), **options)
        if self.step_time is not None:
            _set_step_time(sim, self.step_time)
        if self.lidar_std is not None:
            _set_lidar_std(sim, self.lidar_std)
        _set_speed_limits(sim, self.robot_v_max, self.robot_w_max)  # before the converters read them
        if self.command_kinematics is not None:
            install_onboard_converters(sim, self.command_kinematics)
        if self.start_jitter > 0.0 and seed is not None:
            self._jitter_starts(sim, seed)
        scenario_dir = self.environment_path.parent
        if (
            scenario_dir.name.startswith("cenario")
            and scenario_dir.parent.name == "benchmark"
        ):
            label_robots(sim)
        return sim

    def _jitter_starts(self, sim: Any, seed: int) -> None:
        """Displaces the start of each robot without creating contact with another robot or obstacle."""
        rng = np.random.default_rng([_JITTER_SALT, int(seed)])
        for robot in sim.robot_list:
            start = np.array(robot.state, dtype=np.float64)
            others = [o for o in sim.objects if o is not robot and not o.unobstructed]
            for _ in range(100):
                length = self.start_jitter * np.sqrt(rng.random())
                angle = 2.0 * np.pi * rng.random()
                moved = start.copy()
                moved[:2, 0] += length * np.array([np.cos(angle), np.sin(angle)])
                robot.set_state(moved, init=True)
                if all(robot.geometry.distance(o.geometry) > 0.0 for o in others):
                    break
            else:  # there is no room: the robot starts from the original point
                robot.set_state(start, init=True)
        sim.build_tree()
        for robot in sim.robot_list:
            robot.sensor_step()

    def _restart_sim(self, seed: int | None) -> None:
        if seed is None:
            seed = int(self.np_random.integers(0, np.iinfo(np.uint32).max))
        self.sim.end(ending_time=_RESTART_PAUSE)
        self.sim = self._make_sim(seed)

        if (
            len(self.sim.robot_list) != self._robot_count
            or len(self.sim.obstacle_list) != self._obstacle_count
        ):
            raise RuntimeError(
                "The IR-Sim environment changed its robot or obstacle count on reset."
            )

    def _observation(self) -> Observation:
        """State of the world: robots [x, y, theta, goal, velocity, radius], obstacles
        [center, velocity, radius]."""
        robots = [
            (*position(r), heading(r), *goal(r), *velocity(r), radius(r))
            for r in self.sim.robot_list
        ]
        obstacles = [(*_center(o), *velocity(o), radius(o)) for o in self.sim.obstacle_list]
        return {
            "robots": np.array(robots, dtype=np.float32),
            "obstacles": np.array(obstacles, dtype=np.float32).reshape(-1, 5),
        }

    def _goal_distances(self) -> np.ndarray:
        return np.array([np.linalg.norm(position(r) - goal(r)) for r in self.sim.robot_list])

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
        base_observation = self._observation()
        if self.observation_adapter is not None:
            self.observation_adapter.reset(self.sim)
        observation = self._adapt_observation(base_observation)
        self._previous_observation = base_observation
        return observation, {"seed": seed}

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
        # Waypoints: the next goal at the arrival distance of the benchmark. IR-Sim alone would
        # move on only within its goal_threshold (0.1 m), closer than where several methods stop.
        for robot in self.sim.robot_list:
            advance_goals(robot, self.arrival_threshold)
        self._episode_steps += 1
        if self.render_mode == "human":
            self.render()

        distances = self._goal_distances()  # to the current goal, the last one at the end
        success = bool(np.all(distances <= self.arrival_threshold)) and all(
            goals_left(robot) <= 1 for robot in self.sim.robot_list
        )
        robot_collisions = [bool(robot.collision_flag) for robot in self.sim.robot_list]
        collision = any(robot_collisions)
        terminated = success or bool(self.sim.done()) or (self.stop_on_collision and collision)
        truncated = self._episode_steps >= self.max_episode_steps and not terminated

        base_observation = self._observation()
        observation = self._adapt_observation(base_observation)
        info = {
            "is_success": success,
            "collision": collision,
            "robot_collisions": robot_collisions,
            "goal_distances": distances.astype(np.float32),
            "step": self._episode_steps,
        }
        reward = float(
            self.reward_function(
                self._previous_observation, values, base_observation, terminated, truncated, info
            )
        )
        if not np.isfinite(reward):
            raise ValueError("The reward function must return a finite scalar.")
        self._previous_observation = base_observation
        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        if self.render_mode == "human":
            if self.show_lidar is not None:
                _draw_lidars(self.sim, self.show_lidar)
            self.sim.render(self.render_interval)

    def close(self) -> None:
        sim = getattr(self, "sim", None)
        if sim is not None:
            sim.end(ending_time=_CLOSING_PAUSE)
            self.sim = None
