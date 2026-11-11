"""Dynamic Window Approach controller integrated with IR-Sim."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Path:
    x: np.ndarray
    y: np.ndarray
    th: np.ndarray
    u_v: float
    u_th: float


def _vector(value, size: int) -> np.ndarray:
    if value is None:
        return np.zeros(size, dtype=np.float64)
    return np.asarray(value, dtype=np.float64).reshape(-1)[:size]


def angle_range_corrector(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class DWA:
    """Sample feasible differential-drive actions and rank their trajectories."""

    def __init__(
        self,
        sampling_interval: float = 0.1,
        *,
        prediction_time: float = 3.0,
        velocity_resolution: float = 0.02,
        angular_velocity_resolution: float = 0.02,
        max_acceleration: float = 1.0,
        max_angular_acceleration: float = math.radians(100.0),
        max_velocity: float = 0.5,
        min_velocity: float = 0.0,
        max_angular_velocity: float = math.pi,
        min_angular_velocity: float = -math.pi,
        robot_radius: float = 0.3,
        safety_margin: float = 0.1,
        arrival_threshold: float = 0.5,
        obstacle_range: float = 5.0,
        weight_angle: float = 0.04,
        weight_velocity: float = 0.2,
        weight_obstacle: float = 0.1,
    ):
        if sampling_interval <= 0 or prediction_time <= 0:
            raise ValueError("sampling_interval and prediction_time must be positive")
        if velocity_resolution <= 0 or angular_velocity_resolution <= 0:
            raise ValueError("velocity resolutions must be positive")

        self.sampling_interval = sampling_interval
        self.pre_step = max(1, math.ceil(prediction_time / sampling_interval))
        self.delta_velo = velocity_resolution
        self.delta_ang_velo = angular_velocity_resolution
        self.max_acceleration = max_acceleration
        self.max_angular_acceleration = max_angular_acceleration
        self.lim_max_velo = max_velocity
        self.lim_min_velo = min_velocity
        self.lim_max_ang_velo = max_angular_velocity
        self.lim_min_ang_velo = min_angular_velocity
        self.robot_radius = robot_radius
        self.safety_margin = safety_margin
        self.arrival_threshold = arrival_threshold
        self.area_dis_to_obs = obstacle_range
        self.weight_angle = weight_angle
        self.weight_velo = weight_velocity
        self.weight_obs = weight_obstacle

    @staticmethod
    def _sample_range(low: float, high: float, resolution: float) -> np.ndarray:
        if high <= low:
            return np.array([low], dtype=np.float64)
        return np.clip(
            np.arange(low, high + resolution * 0.5, resolution),
            low,
            high,
        )

    def _velocity_window(
        self, velocity: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        v, omega = velocity
        max_delta_v = self.sampling_interval * self.max_acceleration
        max_delta_omega = self.sampling_interval * self.max_angular_acceleration
        linear = self._sample_range(
            max(self.lim_min_velo, v - max_delta_v),
            min(self.lim_max_velo, v + max_delta_v),
            self.delta_velo,
        )
        angular = self._sample_range(
            max(self.lim_min_ang_velo, omega - max_delta_omega),
            min(self.lim_max_ang_velo, omega + max_delta_omega),
            self.delta_ang_velo,
        )
        return np.meshgrid(linear, angular)

    def _predict_paths(
        self, state: np.ndarray, linear: np.ndarray, angular: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        times = np.arange(1, self.pre_step + 1) * self.sampling_interval
        headings = state[2] + angular[:, None] * times
        x = state[0] + np.cumsum(linear[:, None] * np.cos(headings), axis=1) * self.sampling_interval
        y = state[1] + np.cumsum(linear[:, None] * np.sin(headings), axis=1) * self.sampling_interval
        return x, y, headings

    @staticmethod
    def _obstacle_arrays(obstacles) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        centers, radii, velocities = [], [], []
        for obstacle in obstacles:
            if isinstance(obstacle, dict):
                centers.append(_vector(obstacle.get("center", obstacle.get("pos")), 2))
                radii.append(float(obstacle.get("radius", 0.0)))
                velocities.append(_vector(obstacle.get("velocity", obstacle.get("v")), 2))
            else:
                centers.append(_vector(getattr(obstacle, "center", None), 2))
                radii.append(float(getattr(obstacle, "radius", 0.0)))
                velocities.append(_vector(getattr(obstacle, "velocity", None), 2))

        if not centers:
            return (
                np.empty((0, 2), dtype=np.float64),
                np.empty(0, dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
            )
        return np.asarray(centers), np.asarray(radii), np.asarray(velocities)

    def _best_path(
        self,
        state,
        velocity,
        goal,
        obstacle_centers: np.ndarray,
        obstacle_radii: np.ndarray,
        obstacle_velocities: np.ndarray,
        obstacle_polygons: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> Path | None:
        state = _vector(state, 3)
        linear, angular = self._velocity_window(_vector(velocity, 2))
        linear, angular = linear.ravel(), angular.ravel()
        path_x, path_y, headings = self._predict_paths(state, linear, angular)

        goal = _vector(goal, 2)
        goal_angles = np.arctan2(
            goal[1] - path_y[:, -1],
            goal[0] - path_x[:, -1],
        )
        heading_errors = np.abs(
            (goal_angles - headings[:, -1] + math.pi) % (2.0 * math.pi) - math.pi
        )
        scores = (
            self.weight_angle * (1.0 - heading_errors / math.pi)
            + self.weight_velo * linear / max(self.lim_max_velo, 1e-9)
        )

        nearby = np.linalg.norm(obstacle_centers - state[:2], axis=1) <= (
            self.area_dis_to_obs + obstacle_radii
        )
        obstacle_centers = obstacle_centers[nearby]
        obstacle_radii = obstacle_radii[nearby]
        obstacle_velocities = obstacle_velocities[nearby]

        candidate_clearance = np.full(len(linear), np.inf, dtype=np.float64)
        if len(obstacle_centers):
            times = np.arange(1, self.pre_step + 1) * self.sampling_interval
            moving_centers = (
                obstacle_centers[None, :, :]
                + times[:, None, None] * obstacle_velocities[None, :, :]
            )
            dx = path_x[:, :, None] - moving_centers[None, :, :, 0]
            dy = path_y[:, :, None] - moving_centers[None, :, :, 1]
            clearance = np.hypot(dx, dy) - (
                self.robot_radius + obstacle_radii[None, :] + self.safety_margin
            )
            candidate_clearance = np.minimum(
                candidate_clearance,
                np.min(clearance, axis=(1, 2)),
            )
            scores[np.any(clearance <= 0.0, axis=(1, 2))] = -np.inf

        for vertices, velocity_xy in obstacle_polygons or []:
            polygon_center = np.mean(vertices, axis=0)
            polygon_radius = float(np.max(np.linalg.norm(vertices - polygon_center, axis=1)))
            if np.linalg.norm(polygon_center - state[:2]) > (
                self.area_dis_to_obs + polygon_radius
            ):
                continue

            relative_paths = np.stack((path_x, path_y), axis=-1) - (
                np.arange(1, self.pre_step + 1)[None, :, None]
                * self.sampling_interval
                * velocity_xy[None, None, :]
            )
            polygon_clearance, inside_polygon = self._polygon_clearance(
                relative_paths,
                vertices,
            )
            polygon_clearance = np.where(
                inside_polygon,
                -polygon_clearance,
                polygon_clearance,
            ) - (self.robot_radius + self.safety_margin)
            candidate_clearance = np.minimum(
                candidate_clearance,
                np.min(polygon_clearance, axis=1),
            )
            scores[np.any(polygon_clearance <= 0.0, axis=1)] = -np.inf

        obstacle_score = np.minimum(
            1.0,
            np.maximum(0.0, candidate_clearance)
            / max(self.area_dis_to_obs, 1e-9),
        )
        scores += self.weight_obs * obstacle_score

        best_index = int(np.argmax(scores))
        if not np.isfinite(scores[best_index]):
            return None
        return Path(
            path_x[best_index],
            path_y[best_index],
            headings[best_index],
            float(linear[best_index]),
            float(angular[best_index]),
        )

    @staticmethod
    def _polygon_clearance(
        points: np.ndarray,
        vertices: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return point-to-polygon edge distances and point-in-polygon flags."""
        starts = vertices
        ends = np.roll(vertices, -1, axis=0)
        edges = ends - starts
        relative = points[:, :, None, :] - starts[None, None, :, :]
        edge_lengths_squared = np.sum(edges * edges, axis=1)
        projections = np.sum(
            relative * edges[None, None, :, :],
            axis=-1,
        ) / np.maximum(edge_lengths_squared[None, None, :], 1e-12)
        closest = starts[None, None, :, :] + (
            np.clip(projections, 0.0, 1.0)[..., None] * edges[None, None, :, :]
        )
        distances = np.linalg.norm(points[:, :, None, :] - closest, axis=-1)
        clearance = np.min(distances, axis=-1)

        x = points[..., 0, None]
        y = points[..., 1, None]
        x_start, y_start = starts[:, 0], starts[:, 1]
        x_end, y_end = ends[:, 0], ends[:, 1]
        crosses_edge = (y_start > y) != (y_end > y)
        intersections = x_start + (y - y_start) * (
            (x_end - x_start) / np.where(
                np.abs(y_end - y_start) > 1e-12,
                y_end - y_start,
                1e-12,
            )
        )
        inside = np.logical_xor.reduce(
            crosses_edge & (x < intersections),
            axis=-1,
        )
        return clearance, inside

    def calc_input(self, g_x, g_y, state, obstacles, velocity=None) -> Path | None:
        centers, radii, velocities = self._obstacle_arrays(obstacles)
        return self._best_path(
            state,
            velocity,
            [g_x, g_y],
            centers,
            radii,
            velocities,
        )

    @staticmethod
    def _obstacle_velocity(obstacle) -> np.ndarray:
        velocity_xy = getattr(obstacle, "velocity_xy", None)
        if velocity_xy is not None:
            return _vector(velocity_xy, 2)
        velocity = _vector(getattr(obstacle, "velocity", None), 2)
        if getattr(obstacle, "kinematics", None) == "diff":
            theta = _vector(getattr(obstacle, "state", None), 3)[2]
            return velocity[0] * np.array([math.cos(theta), math.sin(theta)])
        return velocity

    def _read_obstacles(
        self,
        env,
        robot_id: int,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[np.ndarray, np.ndarray]],
    ]:
        infos = env.get_obstacle_info_list()
        objects = getattr(env, "obstacle_list", [])
        obstacles = []
        polygons = []
        for index, info in enumerate(infos):
            obj = objects[index] if index < len(objects) else None
            if obj is not None and getattr(obj, "shape", None) == "polygon":
                raw_vertices = getattr(info, "vertex", None)
                if raw_vertices is not None:
                    vertices = np.asarray(raw_vertices, dtype=np.float64)
                    if vertices.ndim == 2 and vertices.shape[0] == 2:
                        vertices = vertices.T
                    if vertices.ndim == 2 and vertices.shape[0] >= 3:
                        velocity = self._obstacle_velocity(obj)
                        polygons.append((vertices, velocity))
                        continue
            obstacles.append(
                {
                    "center": info.center,
                    "radius": info.radius,
                    "velocity": self._obstacle_velocity(obj) if obj is not None else None,
                }
            )
        for other_id, robot in enumerate(env.robot_list):
            if other_id == robot_id:
                continue
            obstacles.append(
                {
                    "center": _vector(robot.state, 2),
                    "radius": float(robot.radius),
                    "velocity": self._obstacle_velocity(robot),
                }
            )
        centers, radii, velocities = self._obstacle_arrays(obstacles)
        return centers, radii, velocities, polygons

    def step(
        self,
        env,
        robot_id: int = 0,
    ) -> tuple[np.ndarray, bool, Path | None]:
        """Read the robot and obstacles from IR-Sim and return action and prediction."""
        if not 0 <= robot_id < len(env.robot_list):
            raise IndexError(f"robot_id {robot_id} is outside the simulator robot list.")
        robot = env.robot_list[robot_id]
        if robot.kinematics != "diff":
            raise ValueError("DWA requires a differential-drive (diff) robot.")

        state = _vector(robot.state, 3)
        info = env.get_robot_info(robot_id)
        goal = _vector(info.goal, 2)
        max_velocity = _vector(info.vel_max, 2)
        min_velocity = _vector(info.vel_min, 2)
        self.lim_max_velo, self.lim_max_ang_velo = map(float, max_velocity)
        self.lim_min_velo, self.lim_min_ang_velo = map(float, min_velocity)
        self.robot_radius = float(robot.radius)

        if np.linalg.norm(state[:2] - goal) <= self.arrival_threshold:
            return np.zeros((2, 1), dtype=np.float64), True, None

        centers, radii, velocities, polygons = self._read_obstacles(env, robot_id)
        path = self._best_path(
            state,
            robot.velocity,
            goal,
            centers,
            radii,
            velocities,
            polygons,
        )
        if path is None:
            return np.zeros((2, 1), dtype=np.float64), False, None
        action = np.array([[path.u_v], [path.u_th]], dtype=np.float64)
        return action, False, path
