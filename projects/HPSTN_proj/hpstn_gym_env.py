"""Gymnasium adapter for the pretrained HPSTN observation and action contract."""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from irsim.world.sensors.lidar2d import Lidar2D

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parents[1]
for directory in (PROJECT_DIR, ROOT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from env.utils.lo import LO
from env.utils.rvo import RVO
from projects.HPSTN_proj.hpstn_reward import hpstn_reward_function
from src.gymnasium_env import IRSimGymEnv, RewardFunction

HISTORY_LENGTH = 3
LIDAR_RANGE = 5.0
LIDAR_ANGLE_RANGE = math.pi
LIDAR_RANGE_COUNT = 180
OBSERVATION_RADIUS = 5.0
MAX_OBSTACLES = 5
MAX_NEIGHBORS = 5
GOAL_TOLERANCE = 0.1
MAX_RESET_ATTEMPTS = 100
OBSERVATION_LIMIT = np.finfo(np.float32).max


class _LidarObservation:
    def __init__(self, sensor: Any) -> None:
        self.install_pos = np.asarray(sensor.offset, dtype=np.float64).reshape(-1)
        self.range_max = float(sensor.range_max)
        self.angles = np.asarray(sensor.angle_list, dtype=np.float64)
        self.start_point = np.asarray(sensor.lidar_origin, dtype=np.float64)[:2, 0]
        self.ranges = np.asarray(sensor.range_data, dtype=np.float64)


class _RobotObservation:
    def __init__(
        self,
        robot_id: int,
        state: np.ndarray,
        goal: np.ndarray,
        velocity: np.ndarray,
        radius: float,
        max_speed: float,
        lidar: _LidarObservation,
    ) -> None:
        self.id = robot_id
        self.state = state
        self.goal = goal
        self.vel_abs = np.append(velocity, 0.0)
        self.radius = radius
        self.Radius = radius
        self.max_speed = max_speed
        self.shape = "circle"
        self.lidar = lidar

    def cal_des_vel_abs(self) -> np.ndarray:
        delta = self.goal[:2] - self.state[:2]
        distance = float(np.linalg.norm(delta))
        if distance <= GOAL_TOLERANCE:
            return np.zeros(2, dtype=np.float64)
        return delta / distance * self.max_speed

    def self_state(self) -> np.ndarray:
        return np.concatenate(
            (
                self.state[:2],
                self.vel_abs[:2],
                [self.Radius],
                self.cal_des_vel_abs(),
                self.goal[:2],
            )
        )

    def obs_state(self) -> np.ndarray:
        return np.concatenate((self.state[:2], self.vel_abs[:2], [self.radius]))


class HPSTNGymEnv(gym.Env[dict[str, np.ndarray], np.ndarray]):
    """Expose IR-Sim as one Gymnasium agent controlling a team of robots.

    Observations contain three frames of HPSTN ego, lidar-obstacle, and
    reciprocal-velocity-obstacle features. Actions are normalized Cartesian
    velocities in the goal-aligned frame, with one two-component action per
    robot. The adapter converts these to native differential-drive commands.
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
        observation_radius: float = OBSERVATION_RADIUS,
        max_obstacles: int = MAX_OBSTACLES,
        max_neighbors: int = MAX_NEIGHBORS,
        action_scale: np.ndarray | None = None,
        lidar_display: bool = False,
        seed: int | None = None,
        reward_function: RewardFunction = hpstn_reward_function,
    ) -> None:
        super().__init__()
        if observation_radius <= 0:
            raise ValueError("observation_radius must be positive")
        if max_obstacles < 0 or max_neighbors < 0:
            raise ValueError("max_obstacles and max_neighbors cannot be negative")

        self.base_env = IRSimGymEnv(
            environment_path,
            render_mode=render_mode,
            render_interval=render_interval,
            max_episode_steps=max_episode_steps,
            arrival_threshold=arrival_threshold,
            seed=seed,
            reward_function=reward_function,
        )
        self.render_mode = render_mode
        self.observation_radius = observation_radius
        self.max_obstacles = max_obstacles
        self.max_neighbors = max_neighbors
        self.lidar_display = lidar_display
        self._robot_count = len(self.base_env.sim.robot_list)
        self._observation_builder = _HPSTNObservationBuilder(
            observation_radius,
            max_obstacles,
            max_neighbors,
        )
        self._history: deque[dict[str, np.ndarray]] = deque(
            maxlen=HISTORY_LENGTH
        )
        self._previous_positions: np.ndarray | None = None
        self._action_scale = np.empty((self._robot_count, 2), dtype=np.float32)

        for robot_id, robot in enumerate(self.base_env.sim.robot_list):
            if getattr(robot, "shape", None) != "circle":
                self.close()
                raise ValueError("The pretrained HPSTN adapter requires circular robots.")
            if getattr(robot, "kinematics", None) != "diff":
                self.close()
                raise ValueError(
                    "The pretrained HPSTN adapter currently requires "
                    "differential-drive robots."
                )
            vel_max = np.asarray(robot.vel_max, dtype=np.float32).reshape(-1)
            if vel_max.size < 2 or np.any(vel_max[:2] <= 0):
                self.close()
                raise ValueError(
                    "HPSTN requires positive linear and angular velocity limits."
                )
            self._action_scale[robot_id] = vel_max[:2]

        if action_scale is not None:
            scale = np.asarray(action_scale, dtype=np.float32)
            if (
                scale.shape not in ((2,), (self._robot_count, 2))
                or not np.isfinite(scale).all()
                or np.any(scale <= 0)
            ):
                self.close()
                raise ValueError(
                    "action_scale must contain two positive finite values, "
                    "or one pair per robot."
                )
            self._action_scale[:] = scale

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self._robot_count, 2),
            dtype=np.float32,
        )
        self.observation_space = spaces.Dict(
            {
                "ego": spaces.Box(
                    low=-OBSERVATION_LIMIT,
                    high=OBSERVATION_LIMIT,
                    shape=(self._robot_count, HISTORY_LENGTH, 6),
                    dtype=np.float32,
                ),
                "obstacles": spaces.Box(
                    low=-OBSERVATION_LIMIT,
                    high=OBSERVATION_LIMIT,
                    shape=(
                        self._robot_count,
                        HISTORY_LENGTH,
                        max_obstacles,
                        7,
                    ),
                    dtype=np.float32,
                ),
                "neighbors": spaces.Box(
                    low=-OBSERVATION_LIMIT,
                    high=OBSERVATION_LIMIT,
                    shape=(
                        self._robot_count,
                        HISTORY_LENGTH,
                        max_neighbors,
                        7,
                    ),
                    dtype=np.float32,
                ),
            }
        )
        self._ensure_native_lidars()
        self._configure_lidar_display()

    @property
    def sim(self) -> Any:
        """Expose the underlying IR-Sim instance for visualization/debugging."""
        return self.base_env.sim

    def _ensure_native_lidars(self) -> None:
        for robot in self.sim.robot_list:
            lidar = getattr(robot, "lidar", None)
            if lidar is None:
                lidar = Lidar2D(
                    state=robot.state,
                    obj_id=int(robot._id),
                    range_min=0.0,
                    range_max=LIDAR_RANGE,
                    angle_range=LIDAR_ANGLE_RANGE,
                    number=LIDAR_RANGE_COUNT,
                    offset=[0.0, 0.0, 0.0],
                )
                lidar.parent = robot
                robot.sensors.append(lidar)
                robot.lidar = lidar
            if (
                lidar.sensor_type != "lidar2d"
                or len(lidar.angle_list) != LIDAR_RANGE_COUNT
                or not math.isclose(lidar.range_max, LIDAR_RANGE)
                or not math.isclose(lidar.angle_range, LIDAR_ANGLE_RANGE)
            ):
                raise ValueError(
                    "HPSTN requires an IR-Sim 2D lidar with 180 beams, "
                    "5 m range, and a 180-degree field of view."
                )
            robot.sensor_step()

    def _configure_lidar_display(self) -> None:
        for robot in self.sim.robot_list:
            robot.plot_kwargs["show_sensor"] = self.lidar_display
            for sensor in robot.sensors:
                if not self.lidar_display:
                    sensor.plot_clear()
                elif robot.ax is not None and not sensor.plot_patch_list:
                    sensor.plot(robot.ax, robot.state, **robot.plot_kwargs)

    @staticmethod
    def _positions(sim: Any) -> np.ndarray:
        return np.asarray(
            [
                np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2]
                for robot in sim.robot_list
            ],
            dtype=np.float64,
        )

    def _has_initial_collisions(self) -> bool:
        return any(
            robot.check_collision(obstacle)
            for robot in self.sim.robot_list
            for obstacle in robot.possible_collision_objects
        )

    def _make_frame(self) -> dict[str, np.ndarray]:
        positions = self._positions(self.sim)
        if self._previous_positions is None:
            velocities = np.zeros_like(positions)
        else:
            velocities = (positions - self._previous_positions) / float(
                self.sim.step_time
            )
        self._previous_positions = positions
        frames = self._observation_builder.observations(self.sim, velocities)

        ego = np.stack([frame[0] for frame in frames]).astype(np.float32)
        obstacles = np.zeros(
            (self._robot_count, self.max_obstacles, 7),
            dtype=np.float32,
        )
        neighbors = np.zeros(
            (self._robot_count, self.max_neighbors, 7),
            dtype=np.float32,
        )
        for robot_id, frame in enumerate(frames):
            self._copy_features(obstacles[robot_id], frame[1])
            self._copy_features(neighbors[robot_id], frame[2])
        return {"ego": ego, "obstacles": obstacles, "neighbors": neighbors}

    @staticmethod
    def _copy_features(destination: np.ndarray, features: np.ndarray) -> None:
        count = min(len(features), len(destination))
        if count:
            destination[:count] = features[:count]

    def _observation(self) -> dict[str, np.ndarray]:
        return {
            name: np.stack([frame[name] for frame in self._history], axis=1)
            for name in ("ego", "obstacles", "neighbors")
        }

    def _native_actions(self, actions: np.ndarray) -> np.ndarray:
        commands = np.zeros((self._robot_count, 2), dtype=np.float32)
        for robot_id, (robot, action) in enumerate(
            zip(self.sim.robot_list, actions)
        ):
            state = np.asarray(robot.state, dtype=np.float64).reshape(-1)
            goal = np.asarray(robot.goal, dtype=np.float64).reshape(-1)
            goal_rotation = math.atan2(goal[1] - state[1], goal[0] - state[0])
            local_velocity = action * self._action_scale[robot_id]
            world_velocity = np.asarray(
                [
                    local_velocity[0] * math.cos(goal_rotation)
                    - local_velocity[1] * math.sin(goal_rotation),
                    local_velocity[0] * math.sin(goal_rotation)
                    + local_velocity[1] * math.cos(goal_rotation),
                ]
            )
            speed = float(np.linalg.norm(world_velocity))
            if speed < 1e-6:
                continue
            desired_heading = math.atan2(world_velocity[1], world_velocity[0])
            heading_error = math.atan2(
                math.sin(desired_heading - state[2]),
                math.cos(desired_heading - state[2]),
            )
            limits_min = np.asarray(robot.vel_min, dtype=np.float64).reshape(-1)
            limits_max = np.asarray(robot.vel_max, dtype=np.float64).reshape(-1)
            commands[robot_id] = (
                np.clip(
                    speed * math.cos(heading_error),
                    limits_min[0],
                    limits_max[0],
                ),
                np.clip(
                    heading_error / float(self.sim.step_time),
                    limits_min[1],
                    limits_max[1],
                ),
            )
        return commands

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        for attempt in range(MAX_RESET_ATTEMPTS):
            attempt_seed = None if seed is None else seed + attempt
            _, info = self.base_env.reset(seed=attempt_seed, options=options)
            if not self._has_initial_collisions():
                break
        else:
            raise RuntimeError(
                "Could not sample a collision-free HPSTN initial state after "
                f"{MAX_RESET_ATTEMPTS} attempts."
            )
        if seed is not None:
            info["seed"] = seed
        if len(self.sim.robot_list) != self._robot_count:
            raise RuntimeError("The IR-Sim robot count changed during reset.")
        self._ensure_native_lidars()
        self._history.clear()
        self._previous_positions = None
        frame = self._make_frame()
        for _ in range(HISTORY_LENGTH):
            self._history.append(
                {name: values.copy() for name, values in frame.items()}
            )
        return self._observation(), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        actions = np.asarray(action, dtype=np.float32)
        if actions.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, "
                f"got {actions.shape}."
            )
        if not np.isfinite(actions).all():
            raise ValueError("Actions must contain only finite values.")
        if not self.action_space.contains(actions):
            raise ValueError("Normalized actions must be in the range [-1, 1].")

        native_actions = self._native_actions(actions)
        _, reward, terminated, truncated, info = self.base_env.step(native_actions)
        self._history.append(self._make_frame())
        return self._observation(), reward, terminated, truncated, info

    def render(self) -> None:
        self.base_env.render()

    def close(self) -> None:
        base_env = getattr(self, "base_env", None)
        if base_env is not None:
            base_env.close()


class _HPSTNObservationBuilder:
    def __init__(
        self,
        observation_radius: float,
        max_obstacles: int,
        max_neighbors: int,
    ) -> None:
        self.lo = LO(
            "local_goal",
            observation_radius=observation_radius,
            max_obstacles=max_obstacles,
        )
        self.rvo = RVO(
            "local_goal",
            observation_radius=observation_radius,
            max_neighbors=max_neighbors,
        )

    def observations(
        self,
        sim: Any,
        world_velocities: np.ndarray,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        robots = sim.robot_list
        states = [
            np.asarray(robot.state, dtype=np.float64).reshape(-1)[:3].copy()
            for robot in robots
        ]
        goals = [
            np.asarray(robot.goal, dtype=np.float64).reshape(-1)[:3].copy()
            for robot in robots
        ]
        radii = [float(robot.radius) for robot in robots]
        max_speeds = [
            float(np.asarray(robot.vel_max).reshape(-1)[0]) for robot in robots
        ]
        observations: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for robot_id, robot in enumerate(robots):
            self_proxy = _RobotObservation(
                robot_id,
                states[robot_id],
                goals[robot_id],
                world_velocities[robot_id],
                radii[robot_id],
                max_speeds[robot_id],
                _LidarObservation(robot.lidar),
            )
            neighbor_proxies = [
                _RobotObservation(
                    neighbor_id,
                    states[neighbor_id],
                    goals[neighbor_id],
                    world_velocities[neighbor_id],
                    radii[neighbor_id],
                    max_speeds[neighbor_id],
                    _LidarObservation(neighbor.lidar),
                )
                for neighbor_id, neighbor in enumerate(robots)
            ]
            obstacle_features, _, _, _ = self.lo.config_lo_info(self_proxy)
            neighbor_features, _, _, _ = self.rvo.config_vo_info(
                self_proxy,
                neighbor_proxies,
            )
            observations.append(
                (
                    self._ego_state(self_proxy),
                    self._feature_array(obstacle_features),
                    self._feature_array(neighbor_features),
                )
            )
        return observations

    @staticmethod
    def _feature_array(features: list[list[float]]) -> np.ndarray:
        if not features:
            return np.zeros((0, 7), dtype=np.float32)
        return np.asarray(features, dtype=np.float32).reshape(-1, 8)[:, :7]

    @staticmethod
    def _ego_state(robot: _RobotObservation) -> np.ndarray:
        state = robot.self_state()
        goal_rotation = math.atan2(
            state[8] - state[1],
            state[7] - state[0],
        )
        cosine = math.cos(goal_rotation)
        sine = math.sin(goal_rotation)
        vx = state[2] * cosine + state[3] * sine
        vy = -state[2] * sine + state[3] * cosine
        yaw = math.atan2(
            math.sin(robot.state[2] - goal_rotation),
            math.cos(robot.state[2] - goal_rotation),
        )
        desired_speed = float(np.linalg.norm(state[5:7]))
        goal_distance = float(np.linalg.norm(state[:2] - state[7:9]))
        return np.asarray(
            [vx, vy, state[4], yaw, desired_speed, goal_distance],
            dtype=np.float32,
        )
