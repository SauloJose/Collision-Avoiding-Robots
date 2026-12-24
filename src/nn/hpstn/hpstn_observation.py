"""Observation adapter for the pretrained HPSTN policy contract."""

from __future__ import annotations

import math
from collections import deque
from copy import copy
from typing import Any

import numpy as np
from gymnasium import spaces
from irsim.world.sensors.lidar2d import Lidar2D

from src.nn.hpstn.utils.lo import LO
from src.nn.hpstn.utils.rvo import RVO
from src.gymnasium_env import Observation
from src.scene import is_circle, vertices

HISTORY_LENGTH = 3
LIDAR_RANGE = 5.0
LIDAR_ANGLE_RANGE = math.pi
LIDAR_RANGE_COUNT = 180
OBSERVATION_RADIUS = 3.0
MAX_OBSTACLES = 12
MAX_NEIGHBORS = 8
GOAL_TOLERANCE = 0.1
OBSERVATION_LIMIT = np.finfo(np.float32).max


class HPSTNObservationAdapter:
    """Build the HPSTN feature history from a shared IR-Sim Gym environment."""

    def __init__(
        self,
        *,
        observation_radius: float = OBSERVATION_RADIUS,
        max_obstacles: int = MAX_OBSTACLES,
        max_neighbors: int = MAX_NEIGHBORS,
        lidar_display: bool = False,
        perception: Any = None,
    ) -> None:
        if observation_radius <= 0:
            raise ValueError("observation_radius must be positive")
        if max_obstacles < 0 or max_neighbors < 0:
            raise ValueError("max_obstacles and max_neighbors cannot be negative")
        self.observation_radius = observation_radius
        self.max_obstacles = max_obstacles
        self.max_neighbors = max_neighbors
        self.lidar_display = lidar_display
        self.perception = perception
        self._observation_builder = _HPSTNObservationBuilder(
            observation_radius,
            max_obstacles,
            max_neighbors,
        )
        self._history: deque[dict[str, np.ndarray]] = deque(maxlen=HISTORY_LENGTH)
        self._previous_positions: np.ndarray | None = None
        self._robot_count = 0
        # Per-robot values of the latest frame, exposed to the reward hook
        # through the (mutable) base observation dictionary in observe().
        self._last_clearances = np.zeros(0, dtype=np.float32)
        self._last_collided = np.zeros(0, dtype=np.float32)
        self.observation_space: spaces.Space

    def reset(self, sim: Any) -> None:
        self._robot_count = len(sim.robot_list)
        for robot in sim.robot_list:
            if getattr(robot, "kinematics", None) != "diff":
                raise ValueError(
                    "The pretrained HPSTN adapter currently requires "
                    "differential-drive robots."
                )
            vel_max = np.asarray(robot.vel_max, dtype=np.float32).reshape(-1)
            if vel_max.size < 2 or np.any(vel_max[:2] <= 0):
                raise ValueError(
                    "HPSTN requires positive linear and angular velocity limits."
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
                        self.max_obstacles,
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
                        self.max_neighbors,
                        7,
                    ),
                    dtype=np.float32,
                ),
            }
        )
        self._ensure_native_lidars(sim)
        self._configure_lidar_display(sim)
        self._history.clear()
        self._previous_positions = None
        initial_frame = self._make_frame(sim)
        for _ in range(HISTORY_LENGTH):
            self._history.append(
                {name: values.copy() for name, values in initial_frame.items()}
            )

    def observe(self, sim: Any, observation: Observation) -> Observation:
        self._history.append(self._make_frame(sim))
        # The environment hands this same dict (copied) to the reward hook, so
        # the lidar/RVO based clearance of the original HPSTN reward and the
        # collision flags travel with it. Extra keys are ignored elsewhere.
        observation["hpstn_clearance"] = self._last_clearances.copy()
        observation["hpstn_collided"] = self._last_collided.copy()
        return {
            name: np.stack([frame[name] for frame in self._history], axis=1)
            for name in ("ego", "obstacles", "neighbors")
        }

    @staticmethod
    def to_native_actions(
        sim: Any,
        actions: np.ndarray,
        action_scale: np.ndarray,
    ) -> np.ndarray:
        values = np.asarray(actions, dtype=np.float32)
        scale = np.asarray(action_scale, dtype=np.float32)
        robot_count = len(sim.robot_list)
        if values.shape != (robot_count, 2):
            raise ValueError(
                f"Expected HPSTN action shape {(robot_count, 2)}, got {values.shape}."
            )
        if not np.isfinite(values).all() or np.any(np.abs(values) > 1.0):
            raise ValueError("HPSTN normalized actions must be finite and in [-1, 1].")
        if scale.shape not in ((2,), (robot_count, 2)):
            raise ValueError("HPSTN action scale must have shape (2,) or (robots, 2).")
        if not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("HPSTN action scale must contain positive finite values.")
        scale = np.broadcast_to(scale, (robot_count, 2))
        commands = np.zeros((robot_count, 2), dtype=np.float32)
        for robot_id, (robot, action) in enumerate(zip(sim.robot_list, values)):
            state = np.asarray(robot.state, dtype=np.float64).reshape(-1)
            goal = np.asarray(robot.goal, dtype=np.float64).reshape(-1)
            # Original Robot.move_forward(stop=True): arrived or collided
            # robots receive a zero command and stay where they are.
            if bool(getattr(robot, "collision_flag", False)) or (
                math.hypot(goal[0] - state[0], goal[1] - state[1]) < GOAL_TOLERANCE
            ):
                continue
            goal_rotation = math.atan2(goal[1] - state[1], goal[0] - state[0])
            local_velocity = action * scale[robot_id]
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
                np.clip(speed * math.cos(heading_error), limits_min[0], limits_max[0]),
                np.clip(
                    heading_error / float(sim.step_time),
                    limits_min[1],
                    limits_max[1],
                ),
            )
        return commands

    def _ensure_native_lidars(self, sim: Any) -> None:
        for robot in sim.robot_list:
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

    def _configure_lidar_display(self, sim: Any) -> None:
        for robot in sim.robot_list:
            robot.plot_kwargs["show_sensor"] = self.lidar_display
            for sensor in robot.sensors:
                if not self.lidar_display:
                    sensor.plot_clear()
                elif robot.ax is not None and not sensor.plot_patch_list:
                    sensor.plot(robot.ax, robot.state, **robot.plot_kwargs)

    def _make_frame(self, sim: Any) -> dict[str, np.ndarray]:
        positions = np.asarray(
            [
                np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2]
                for robot in sim.robot_list
            ],
            dtype=np.float64,
        )
        if self._previous_positions is None:
            velocities = np.zeros_like(positions)
        else:
            velocities = (positions - self._previous_positions) / float(sim.step_time)
        self._previous_positions = positions

        perceived_positions = None
        perceived_velocities = None
        if self._robot_count > 0 and self.perception is not None and self.perception.enabled:
            perceived_positions, perceived_velocities = (
                self.perception.observe_per_observer(
                    positions, velocities, self._robot_count
                )
            )

        frames = self._observation_builder.observations(
            sim,
            velocities,
            perceived_positions=perceived_positions,
            perceived_velocities=perceived_velocities,
        )
        self._last_clearances = np.asarray(
            self._observation_builder.last_clearances, dtype=np.float32
        )
        self._last_collided = np.asarray(
            [bool(getattr(robot, "collision_flag", False)) for robot in sim.robot_list],
            dtype=np.float32,
        )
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


class _LidarObservation:
    def __init__(self, sensor: Any) -> None:
        self.install_pos = np.asarray(sensor.offset, dtype=np.float64).reshape(-1)
        self.range_max = float(sensor.range_max)
        self.angles = np.asarray(sensor.angle_list, dtype=np.float64)
        self.start_point = np.asarray(sensor.lidar_origin, dtype=np.float64)[:2, 0]
        # The original sensor clips the noisy ranges to its limits.
        self.ranges = np.clip(
            np.asarray(sensor.range_data, dtype=np.float64), 0.0, self.range_max
        )


class _RobotObservation:
    """Robot as the original ``LO`` and ``RVO`` classes see it.

    ``outline`` (V, 2) holds the corners of a rectangular robot, which the original
    environment observes as a polygon; a circular robot has no outline.
    """

    def __init__(
        self,
        robot_id: int,
        state: np.ndarray,
        goal: np.ndarray,
        velocity: np.ndarray,
        radius: float,
        max_speed: float,
        lidar: _LidarObservation,
        outline: np.ndarray | None = None,
    ) -> None:
        self.id = robot_id
        self.state = state
        self.goal = goal
        self.vel_abs = np.append(velocity, 0.0)
        self.radius = radius
        self.Radius = radius
        self.max_speed = max_speed
        self.shape = "circle" if outline is None else "polygon"
        if outline is not None:
            self.vertex_list = self.Vertex_list = list(outline)
        self.lidar = lidar

    def displaced_to(self, position: np.ndarray) -> _RobotObservation:
        """The robot where it believes it is (localization error).

        Its body and the origin of its LiDAR go along, so what the LiDAR sees keeps its place in
        relation to the robot; only the goal and the neighbors change.
        """
        shift = np.asarray(position, dtype=np.float64) - self.state[:2]
        moved = copy(self)
        moved.state = self.state.copy()
        moved.state[:2] += shift
        moved.lidar = copy(self.lidar)
        moved.lidar.start_point = self.lidar.start_point + shift
        if self.shape == "polygon":
            moved.vertex_list = moved.Vertex_list = [v + shift for v in self.vertex_list]
        return moved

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
        self.last_clearances = np.zeros(0, dtype=np.float64)

    def observations(
        self,
        sim: Any,
        world_velocities: np.ndarray,
        perceived_positions: np.ndarray | None = None,
        perceived_velocities: np.ndarray | None = None,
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
        lidars = [_LidarObservation(robot.lidar) for robot in robots]
        outlines = [None if is_circle(robot) else vertices(robot) for robot in robots]
        observations: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        # Without noise the self proxies are also the ones of the neighbors, so build them once.
        self_proxies = [
            _RobotObservation(
                robot_id,
                states[robot_id],
                goals[robot_id],
                world_velocities[robot_id],
                radii[robot_id],
                max_speeds[robot_id],
                lidars[robot_id],
                outlines[robot_id],
            )
            for robot_id in range(len(robots))
        ]
        clearances = np.full(len(robots), np.inf, dtype=np.float64)
        use_noisy_neighbors = (
            perceived_positions is not None and perceived_velocities is not None
        )

        for robot_id in range(len(robots)):
            self_proxy = self_proxies[robot_id]
            if use_noisy_neighbors:
                self_proxy = self_proxy.displaced_to(perceived_positions[robot_id, robot_id])
            obstacle_features, lo_dist, _, _ = self.lo.config_lo_info(self_proxy)

            if use_noisy_neighbors:
                neighbor_proxies = []
                for other_id in range(len(robots)):
                    if other_id == robot_id:
                        neighbor_proxies.append(self_proxy)
                        continue
                    noisy_state = states[other_id].copy()
                    noisy_state[:2] = perceived_positions[robot_id, other_id]
                    outline = outlines[other_id]
                    if outline is not None:  # the perceived robot is displaced as a whole
                        outline = outline + noisy_state[:2] - states[other_id][:2]
                    neighbor_proxies.append(
                        _RobotObservation(
                            other_id,
                            noisy_state,
                            goals[other_id],
                            perceived_velocities[robot_id, other_id],
                            radii[other_id],
                            max_speeds[other_id],
                            lidars[other_id],
                            outline,
                        )
                    )
            else:
                neighbor_proxies = self_proxies

            neighbor_features, vo_dist, _, _ = self.rvo.config_vo_info(
                self_proxy,
                neighbor_proxies,
            )
            # Original env: min_dist = min(lo_dist, vo_dist) feeds the reward.
            clearances[robot_id] = min(lo_dist, vo_dist)
            observations.append(
                (
                    self._ego_state(self_proxy),
                    self._feature_array(obstacle_features),
                    self._feature_array(neighbor_features),
                )
            )
        self.last_clearances = clearances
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