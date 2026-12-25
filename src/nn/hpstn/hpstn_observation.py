"""Observation of HPSTN: the features the network was trained with, from the state of IR-Sim.

Each robot has three blocks, with the last three steps of each one: itself (``ego``), the obstacles
its LiDAR sees (``obstacles``), and the other robots (``neighbors``). The last two are the velocity
obstacles of the authors' ``LO`` and ``RVO`` (``utils/``), in the frame of the robot whose x axis
points to its goal. The actions of the network are in that same frame: ``to_native_actions`` turns
them into commands.
"""

from __future__ import annotations

from collections import deque
from copy import copy
import math
from typing import Any

import numpy as np
from gymnasium import spaces
from irsim.world.sensors.lidar2d import Lidar2D

from src.gymnasium_env import Observation
from src.nn.hpstn.utils.lo import LO
from src.nn.hpstn.utils.rvo import RVO
from src.scene import goal, is_circle, position, radius, speed_limit, vertices

HISTORY_LENGTH = 3
# LiDAR of the training
LIDAR_RANGE = 5.0  # m
LIDAR_ANGLE_RANGE = math.pi
LIDAR_RANGE_COUNT = 180
GOAL_TOLERANCE = 0.1  # m, Robot.goal_tolerance of the original environment


class HPSTNObservationAdapter:
    """Implements the ``ObservationAdapter`` protocol of ``src.gymnasium_env``."""

    observation_space: spaces.Space

    def __init__(
        self,
        *,
        observation_radius: float,
        max_obstacles: int,
        max_neighbors: int,
        perception: Any = None,
    ) -> None:
        if observation_radius <= 0:
            raise ValueError("observation_radius must be positive")
        if max_obstacles < 0 or max_neighbors < 0:
            raise ValueError("max_obstacles and max_neighbors cannot be negative")
        self.max_obstacles = max_obstacles
        self.max_neighbors = max_neighbors
        self.perception = perception  # set by the benchmark in each scenario
        self._lo = LO("local_goal", observation_radius, max_obstacles)
        self._rvo = RVO("local_goal", observation_radius, max_neighbors)
        self._history: deque[dict[str, np.ndarray]] = deque(maxlen=HISTORY_LENGTH)
        self._previous_positions: np.ndarray | None = None
        # Of the last frame: where each robot believes it is, and what the reward uses.
        self._own_positions = np.empty((0, 2))
        self._clearances = np.empty(0)
        self._collided = np.empty(0, dtype=bool)

    # --------------------------------------------------- IRSimGymEnv protocol
    def reset(self, sim: Any) -> None:
        for robot in sim.robot_list:
            if robot.kinematics != "diff":
                raise ValueError("HPSTN requires differential-drive robots.")
            if np.any(np.asarray(robot.vel_max).reshape(-1)[:2] <= 0):
                raise ValueError("HPSTN requires positive linear and angular velocity limits.")
            self._prepare_lidar(robot)
        self._history.clear()
        self._previous_positions = None

        limit = np.finfo(np.float32).max
        shapes = {
            "ego": (6,),
            "obstacles": (self.max_obstacles, 7),
            "neighbors": (self.max_neighbors, 7),
        }
        self.observation_space = spaces.Dict(
            {
                name: spaces.Box(
                    -limit, limit, (len(sim.robot_list), HISTORY_LENGTH, *shape), np.float32
                )
                for name, shape in shapes.items()
            }
        )

    def observe(self, sim: Any, observation: Observation) -> Observation:
        frame = self._make_frame(sim)
        # At the beginning of an episode the first frame is repeated.
        self._history.extend([frame] * (1 if self._history else HISTORY_LENGTH))
        # The environment gives this same dictionary to the reward function: what the original
        # reward needs goes along (hpstn_reward.py).
        observation["hpstn_clearance"] = self._clearances
        observation["hpstn_collided"] = self._collided
        return {name: np.stack([past[name] for past in self._history], axis=1) for name in frame}

    # --------------------------------------------------- actions
    def to_native_actions(
        self, sim: Any, actions: np.ndarray, action_scale: np.ndarray
    ) -> np.ndarray:
        """Actions (N, 2) in [-1, 1], in the frame of the last observation -> [v, w].

        ``action_scale``: speeds (m/s) of an action of 1, for the team (2,) or for each robot (N, 2).
        """
        robots = sim.robot_list
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (len(robots), 2):
            raise ValueError(f"Expected HPSTN actions {(len(robots), 2)}, got {actions.shape}.")
        if not np.all(np.abs(actions) <= 1.0):  # also refuses nan
            raise ValueError("HPSTN normalized actions must be finite and in [-1, 1].")
        local_velocities = actions * np.asarray(action_scale, dtype=np.float32)
        commands = np.zeros((len(robots), 2), dtype=np.float32)
        for index, (robot, local) in enumerate(zip(robots, local_velocities)):
            # The direction of the goal must be the one of the observation, taken from where the
            # robot believes it is.
            to_goal = goal(robot) - self._own_positions[index]
            # Original Robot.move_forward(stop=True): who arrived or collided stays where it is.
            if robot.collision_flag or math.hypot(*to_goal) < GOAL_TOLERANCE:
                continue
            rotation = math.atan2(to_goal[1], to_goal[0])
            cosine, sine = math.cos(rotation), math.sin(rotation)
            velocity = np.asarray(
                [local[0] * cosine - local[1] * sine, local[0] * sine + local[1] * cosine]
            )
            speed = float(np.linalg.norm(velocity))
            if speed < 1e-6:
                continue
            heading = math.atan2(velocity[1], velocity[0]) - float(np.ravel(robot.state)[2])
            error = math.atan2(math.sin(heading), math.cos(heading))
            command = (speed * math.cos(error), error / float(sim.step_time))
            commands[index] = np.clip(
                command, np.ravel(robot.vel_min)[:2], np.ravel(robot.vel_max)[:2]
            )
        return commands

    # --------------------------------------------------- internals
    @staticmethod
    def _prepare_lidar(robot: Any) -> None:
        """The LiDAR of the training: the one of the YAML, or a new one if it has none."""
        if robot.lidar is None:
            robot.lidar = Lidar2D(
                state=robot.state,
                obj_id=int(robot._id),
                range_min=0.0,
                range_max=LIDAR_RANGE,
                angle_range=LIDAR_ANGLE_RANGE,
                number=LIDAR_RANGE_COUNT,
                offset=[0.0, 0.0, 0.0],
            )
            robot.lidar.parent = robot
            robot.sensors.append(robot.lidar)
        lidar = robot.lidar
        if (
            lidar.sensor_type != "lidar2d"
            or len(lidar.angle_list) != LIDAR_RANGE_COUNT
            or not math.isclose(lidar.range_max, LIDAR_RANGE)
            or not math.isclose(lidar.angle_range, LIDAR_ANGLE_RANGE)
        ):
            raise ValueError(
                "HPSTN requires an IR-Sim 2D lidar with 180 beams, 5 m range, and a 180-degree "
                "field of view."
            )
        robot.sensor_step()

    def _make_frame(self, sim: Any) -> dict[str, np.ndarray]:
        """Features of the current step. Reads the noise of the benchmark: once per step."""
        count = len(sim.robot_list)
        positions = np.array([position(robot) for robot in sim.robot_list])
        previous = positions if self._previous_positions is None else self._previous_positions
        velocities = (positions - previous) / float(sim.step_time)
        self._previous_positions = positions
        team = [_Robot(i, robot, velocities[i]) for i, robot in enumerate(sim.robot_list)]

        noisy = self.perception is not None and self.perception.enabled
        if noisy:
            seen_positions, seen_velocities = self.perception.observe_per_observer(
                positions, velocities, count
            )
        frame = {
            "ego": np.zeros((count, 6), dtype=np.float32),
            "obstacles": np.zeros((count, self.max_obstacles, 7), dtype=np.float32),
            "neighbors": np.zeros((count, self.max_neighbors, 7), dtype=np.float32),
        }
        clearances = np.empty(count)
        for i in range(count):
            seen = team  # the team as robot i sees it, itself included
            if noisy:
                seen = [
                    robot.seen_at(*view)
                    for robot, *view in zip(team, seen_positions[i], seen_velocities[i])
                ]
            obstacles, obstacle_distance, _, _ = self._lo.config_lo_info(seen[i])
            neighbors, neighbor_distance, _, _ = self._rvo.config_vo_info(seen[i], seen)
            frame["ego"][i] = seen[i].ego_state()
            for name, features in (("obstacles", obstacles), ("neighbors", neighbors)):
                if features:
                    frame[name][i, : len(features)] = np.asarray(features)[:, :7]
            clearances[i] = min(obstacle_distance, neighbor_distance)
        self._own_positions = seen_positions[np.arange(count), np.arange(count)] if noisy else positions
        self._clearances = clearances
        self._collided = np.array([bool(robot.collision_flag) for robot in sim.robot_list])
        return frame


class _Lidar:
    """Reading of a LiDAR with the names that the authors' ``LO`` uses."""

    def __init__(self, sensor: Any) -> None:
        self.install_pos = np.asarray(sensor.offset, dtype=np.float64).reshape(-1)
        self.range_max = float(sensor.range_max)
        self.angles = np.asarray(sensor.angle_list, dtype=np.float64)
        self.start_point = np.asarray(sensor.lidar_origin, dtype=np.float64)[:2, 0]
        # The original sensor clips the noisy ranges to its limits.
        self.ranges = np.clip(
            np.asarray(sensor.range_data, dtype=np.float64), 0.0, self.range_max
        )


class _Robot:
    """Robot with the names that the authors' ``LO`` and ``RVO`` use.

    A rectangular robot is a polygon, as in the original environment.
    """

    def __init__(self, index: int, robot: Any, velocity: np.ndarray) -> None:
        self.id = index
        self.state = np.array(robot.state, dtype=np.float64).reshape(-1)[:3]
        self.goal = goal(robot)
        self.velocity = velocity
        self.radius = radius(robot)
        self.max_speed = speed_limit(robot)
        self.shape = "circle" if is_circle(robot) else "polygon"
        if self.shape == "polygon":
            self.vertex_list = self.Vertex_list = np.ascontiguousarray(vertices(robot))
        self.lidar = _Lidar(robot.lidar)

    def seen_at(self, place: np.ndarray, velocity: np.ndarray) -> _Robot:
        """The robot where someone believes it is, with the velocity estimated for it.

        Its body and the origin of its LiDAR go along. So, for the robot itself (localization
        error), what the LiDAR sees keeps its place in relation to the robot; only the goal and
        the neighbors change.
        """
        shift = place - self.state[:2]
        seen = copy(self)
        seen.state = np.append(place, self.state[2])
        seen.velocity = velocity
        seen.lidar = copy(self.lidar)
        seen.lidar.start_point = self.lidar.start_point + shift
        if self.shape == "polygon":
            seen.vertex_list = seen.Vertex_list = self.vertex_list + shift
        return seen

    def _desired_velocity(self) -> np.ndarray:
        to_goal = self.goal - self.state[:2]
        distance = float(np.linalg.norm(to_goal))
        return np.zeros(2) if distance <= GOAL_TOLERANCE else to_goal / distance * self.max_speed

    def self_state(self) -> np.ndarray:
        """[px, py, vx, vy, radius, desired vx, desired vy, gx, gy]"""
        return np.concatenate(
            (self.state[:2], self.velocity, [self.radius], self._desired_velocity(), self.goal)
        )

    def obs_state(self) -> np.ndarray:
        """[px, py, vx, vy, radius]"""
        return np.concatenate((self.state[:2], self.velocity, [self.radius]))

    def ego_state(self) -> np.ndarray:
        """[vx, vy, radius, yaw, desired speed, distance to the goal], x axis to the goal."""
        to_goal = self.goal - self.state[:2]
        rotation = math.atan2(to_goal[1], to_goal[0])
        cosine, sine = math.cos(rotation), math.sin(rotation)
        (vx, vy), yaw = self.velocity, self.state[2] - rotation
        return np.array(
            [
                vx * cosine + vy * sine,
                -vx * sine + vy * cosine,
                self.radius,
                math.atan2(math.sin(yaw), math.cos(yaw)),
                np.linalg.norm(self._desired_velocity()),
                np.linalg.norm(to_goal),
            ]
        )
