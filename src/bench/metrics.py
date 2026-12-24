"""Per-episode and aggregate metrics for multi-robot navigation benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from src.scene import final_goal, goals_left


def _vector(value: Any, size: int) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)[:size]


# Numeric tolerance of the kinematic violation: a command 1e-12 above vel_max because of
# floating-point rounding is not a real violation.
KINEMATIC_TOLERANCE = 1e-6


def command_outside_limits(robot: Any, command: np.ndarray) -> bool:
    """u_i[n] outside U_i (box [vel_min, vel_max] of the robot), with a numeric tolerance.

    The command must be the one the method asked for, BEFORE any saturation, including the one of
    the simulator. In a robot with an onboard converter (mixed scenario 1), the command and U_i
    are the ones of the method's kinematics: the VC measures the method, and what the converter
    has to reduce to fit the real kinematics is counted apart (``adapter_saturation_rate``).
    """
    low = _vector(robot.vel_min, 2)
    high = _vector(robot.vel_max, 2)
    return bool(
        np.any(command < low - KINEMATIC_TOLERANCE)
        or np.any(command > high + KINEMATIC_TOLERANCE)
    )


def _shape_geometry(obj: Any) -> tuple[str, Any, float]:
    state = _vector(obj.state, 3)
    radius = float(getattr(obj, "radius", 0.0))
    if getattr(obj, "shape", None) == "circle":
        return "circle", Point(state[:2]), radius

    vertices = getattr(obj, "vertices", None)
    if vertices is not None:
        coordinates = np.asarray(vertices, dtype=np.float64)
        if coordinates.ndim == 2 and coordinates.shape[0] == 2:
            coordinates = coordinates.T
        if coordinates.ndim == 2 and coordinates.shape[1] >= 2:
            polygon = Polygon(coordinates[:, :2])
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            if not polygon.is_empty:
                return "polygon", polygon, 0.0
    return "circle", Point(state[:2]), radius


def _clearance(first: tuple[str, Any, float], second: tuple[str, Any, float]) -> float:
    first_type, first_geometry, first_radius = first
    second_type, second_geometry, second_radius = second
    if first_type == second_type == "circle":
        return max(
            0.0,
            float(first_geometry.distance(second_geometry)) - first_radius - second_radius,
        )
    if first_type == "circle":
        return max(
            0.0,
            float(second_geometry.distance(first_geometry)) - first_radius,
        )
    if second_type == "circle":
        return max(
            0.0,
            float(first_geometry.distance(second_geometry)) - second_radius,
        )
    return float(first_geometry.distance(second_geometry))


@dataclass
class RobotMetrics:
    collisions_robot: int = 0
    collisions_static: int = 0
    collisions_dynamic: int = 0
    freeze_time: float = 0.0
    min_clearance: float = float("inf")
    arrival_time: float | None = None
    distance_travelled: float = 0.0
    kinematic_violations: int = 0
    decision_count: int = 0
    _freeze_run: float = 0.0
    _previous_command: np.ndarray | None = field(default=None, repr=False)


@dataclass
class EpisodeMetrics:
    scenario: str
    seed: int
    steps: int
    duration: float
    horizon: float
    success: bool
    robots: list[RobotMetrics]
    decision_times_ms: list[float]
    freeze_incident: bool
    successful_robots: int | None = None

    def __post_init__(self) -> None:
        if self.successful_robots is None:
            self.successful_robots = sum(
                1
                for metric in self.robots
                if metric.arrival_time is not None
                and metric.arrival_time <= self.horizon
                and (
                    metric.collisions_robot
                    + metric.collisions_static
                    + metric.collisions_dynamic
                )
                == 0
            )

    def to_dict(self) -> dict[str, Any]:
        robot_data = []
        for robot_id, metric in enumerate(self.robots):
            active_time = metric.arrival_time if metric.arrival_time is not None else self.duration
            mean_speed = (metric.distance_travelled / active_time) if active_time > 0.0 else 0.0
            collisions_total = (
                metric.collisions_robot
                + metric.collisions_static
                + metric.collisions_dynamic
            )
            robot_success = bool(
                metric.arrival_time is not None
                and metric.arrival_time <= self.horizon
                and collisions_total == 0
            )

            robot_data.append(
                {
                    "robot_id": robot_id,
                    "success": robot_success,
                    "collisions_robot": metric.collisions_robot,
                    "collisions_static": metric.collisions_static,
                    "collisions_dynamic": metric.collisions_dynamic,
                    "collisions_total": collisions_total,
                    "freeze_time": metric.freeze_time,
                    "min_clearance": (
                        None if not np.isfinite(metric.min_clearance) else metric.min_clearance
                    ),
                    "arrival_time": metric.arrival_time,
                    "distance_travelled": metric.distance_travelled,
                    "mean_speed": mean_speed,
                    "kinematic_violations": metric.kinematic_violations,
                    "decision_count": metric.decision_count,
                }
            )

        successful_count = int(self.successful_robots or 0)
        individual_success_rate = (
            float(successful_count / len(robot_data)) if robot_data else 0.0
        )

        # Collisions of the EPISODE = unique contact events.
        # A robot-robot contact increments the counter of BOTH robots involved,
        # so the sum per robot counts each event twice -> divide by 2.
        # Contacts with obstacles only increment the robot involved (no duplication).
        episode_collisions_robot = (
            sum(item["collisions_robot"] for item in robot_data) // 2
        )
        episode_collisions_static = sum(item["collisions_static"] for item in robot_data)
        episode_collisions_dynamic = sum(item["collisions_dynamic"] for item in robot_data)
        episode_collisions_total = (
            episode_collisions_robot
            + episode_collisions_static
            + episode_collisions_dynamic
        )

        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "steps": self.steps,
            "duration": self.duration,
            "success": self.success,
            "successful_robots": successful_count,
            "individual_success_rate": individual_success_rate,
            "freeze_incident": self.freeze_incident,
            "collisions_total": episode_collisions_total,
            "collisions_robot": episode_collisions_robot,
            "collisions_static": episode_collisions_static,
            "collisions_dynamic": episode_collisions_dynamic,
            "kinematic_violations": sum(
                item["kinematic_violations"] for item in robot_data
            ),
            "decision_count": sum(item["decision_count"] for item in robot_data),
            "min_clearance": min(
                (
                    item["min_clearance"]
                    for item in robot_data
                    if item["min_clearance"] is not None
                ),
                default=None,
            ),
            "mean_freeze_time_per_robot": float(
                np.mean([item["freeze_time"] for item in robot_data])
            ),
            "mean_arrival_time": float(
                np.mean(
                    [
                        self.horizon
                        if item["arrival_time"] is None
                        else item["arrival_time"]
                        for item in robot_data
                    ]
                )
            ),
            "time_to_completion": max(
                (
                    self.horizon
                    if item["arrival_time"] is None
                    else item["arrival_time"]
                    for item in robot_data
                ),
                default=0.0,
            ),
            "mean_distance_travelled": float(
                np.mean([item["distance_travelled"] for item in robot_data])
            ),
            "mean_speed": float(
                np.mean([item["mean_speed"] for item in robot_data])
            ),
            "decision_times_ms": {
                "median": _percentile(self.decision_times_ms, 50),
                "p95": _percentile(self.decision_times_ms, 95),
            },
            "robots": robot_data,
        }


class MetricCollector:
    def __init__(
        self,
        sim: Any,
        *,
        dt: float,
        max_steps: int,
        goal_tolerance: float,
        velocity_epsilon: float,
        deadlock_time: float,
        contact_tolerance: float = 1e-8,
        acceleration_limits: tuple[float, float] | None = None,
    ) -> None:
        self.sim = sim
        self.dt = dt
        self.max_steps = max_steps
        self.goal_tolerance = goal_tolerance
        self.velocity_epsilon = velocity_epsilon
        self.deadlock_time = deadlock_time
        self.contact_tolerance = contact_tolerance
        self.acceleration_limits = acceleration_limits
        self.robots = [RobotMetrics() for _ in sim.robot_list]
        for metric, robot in zip(self.robots, sim.robot_list):
            velocity = getattr(robot, "velocity", None)
            if velocity is not None:
                initial_command = np.asarray(velocity, dtype=np.float64).reshape(-1)
                if initial_command.size >= 2:
                    metric._previous_command = initial_command[:2].copy()
        # The final goals: with waypoints, the last one of each robot (docs/waypoints.md).
        self.goals = [final_goal(robot) for robot in sim.robot_list]
        self._previous_positions = [
            _vector(robot.state, 2).copy() for robot in sim.robot_list
        ]
        self._contacts: set[tuple[str, int, str, int]] = set()
        self._steps = 0
        self._freeze_incident = False
        self.decision_times_ms: list[float] = []
        self._sample_clearances_and_contacts()
        self._update_arrivals(0.0)

    def _sample_clearances_and_contacts(self) -> None:
        robot_shapes = [_shape_geometry(robot) for robot in self.sim.robot_list]
        obstacle_shapes = [_shape_geometry(obstacle) for obstacle in self.sim.obstacle_list]
        current_contacts: set[tuple[str, int, str, int]] = set()

        pairs = []
        for first_id in range(len(robot_shapes)):
            for second_id in range(first_id + 1, len(robot_shapes)):
                pairs.append(
                    (
                        ("robot", first_id),
                        ("robot", second_id),
                        robot_shapes[first_id],
                        robot_shapes[second_id],
                    )
                )
            for obstacle_id, obstacle_shape in enumerate(obstacle_shapes):
                pairs.append(
                    (
                        ("robot", first_id),
                        ("obstacle", obstacle_id),
                        robot_shapes[first_id],
                        obstacle_shape,
                    )
                )

        for (first_type, first_id), (second_type, second_id), first, second in pairs:
            separation = _clearance(first, second)
            if first_type == "robot":
                self.robots[first_id].min_clearance = min(
                    self.robots[first_id].min_clearance, separation
                )
            if second_type == "robot":
                self.robots[second_id].min_clearance = min(
                    self.robots[second_id].min_clearance, separation
                )
            if separation <= self.contact_tolerance:
                contact = (first_type, first_id, second_type, second_id)
                current_contacts.add(contact)
                if contact not in self._contacts:
                    self._record_contact(first_id, second_type, second_id)

        self._contacts = current_contacts

    def _record_contact(
        self, first_robot_id: int, second_type: str, second_id: int
    ) -> None:
        if second_type == "robot":
            self.robots[first_robot_id].collisions_robot += 1
            self.robots[second_id].collisions_robot += 1
            return
        obstacle = self.sim.obstacle_list[second_id]
        collision_type = (
            "collisions_static"
            if getattr(obstacle, "kinematics", None) == "static"
            else "collisions_dynamic"
        )
        setattr(
            self.robots[first_robot_id],
            collision_type,
            getattr(self.robots[first_robot_id], collision_type) + 1,
        )

    def record_commands(self, commands: np.ndarray) -> None:
        values = np.asarray(commands, dtype=np.float64)
        if values.shape != (len(self.robots), 2):
            raise ValueError(
                f"Controller returned command shape {values.shape}; expected "
                f"{(len(self.robots), 2)}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Controller commands must contain only finite values.")

        for robot, metric, command in zip(self.sim.robot_list, self.robots, values):
            if metric.arrival_time is None:
                # VC = (sum_i sum_n 1[u_i[n] not in U_i]) / (sum_i K_i): raw command, before
                # any saturation; K_i only counts the decisions until the robot arrives.
                violation = command_outside_limits(robot, command)
                limits = self._robot_acceleration_limits(robot)
                if metric._previous_command is not None and limits is not None:
                    violation |= bool(
                        np.any(np.abs(command - metric._previous_command) > limits * self.dt)
                    )
                metric.kinematic_violations += int(violation)
                metric.decision_count += 1
            metric._previous_command = command.copy()
        self._steps += 1

    def _robot_acceleration_limits(self, robot: Any) -> np.ndarray | None:
        if self.acceleration_limits is not None:
            limits = np.asarray(self.acceleration_limits, dtype=np.float64)
            if limits.shape != (2,) or not np.isfinite(limits).all() or np.any(limits <= 0):
                raise ValueError("acceleration_limits must contain two positive finite values.")
            return limits
        for attribute in ("acc_max", "acceleration_max", "max_acceleration"):
            value = getattr(robot, attribute, None)
            if value is not None:
                limits = np.asarray(value, dtype=np.float64).reshape(-1)
                if limits.size == 1:
                    limits = np.repeat(limits, 2)
                elif limits.size >= 2:
                    limits = limits[:2]
                else:
                    raise ValueError(f"{attribute} must contain acceleration limits.")
                if not np.isfinite(limits).all() or np.any(limits <= 0):
                    raise ValueError(f"{attribute} must contain positive finite limits.")
                return limits
        return None

    def record_step(self, elapsed_time: float) -> None:
        for robot_id, (robot, metric) in enumerate(zip(self.sim.robot_list, self.robots)):
            position = _vector(robot.state, 2)
            if metric.arrival_time is None:
                displacement = float(
                    np.linalg.norm(position - self._previous_positions[robot_id])
                )
                metric.distance_travelled += displacement
                speed = displacement / self.dt
                if speed < self.velocity_epsilon and not self._at_final_goal(robot_id):
                    metric.freeze_time += self.dt
                    metric._freeze_run += self.dt
                    if metric._freeze_run > self.deadlock_time:
                        self._freeze_incident = True
                else:
                    metric._freeze_run = 0.0
            self._previous_positions[robot_id] = position.copy()

        self._update_arrivals(elapsed_time)
        self._sample_clearances_and_contacts()

    def _at_final_goal(self, robot_id: int) -> bool:
        """Within the tolerance of the final goal, with no waypoint left to reach."""
        robot = self.sim.robot_list[robot_id]
        distance = float(np.linalg.norm(_vector(robot.state, 2) - self.goals[robot_id]))
        return goals_left(robot) <= 1 and distance <= self.goal_tolerance

    def _update_arrivals(self, elapsed_time: float) -> None:
        for robot_id, metric in enumerate(self.robots):
            if metric.arrival_time is None and self._at_final_goal(robot_id):
                metric.arrival_time = elapsed_time

    def finish(self, scenario: str, seed: int) -> EpisodeMetrics:
        duration = self._steps * self.dt
        horizon = self.max_steps * self.dt
        successful_robots = sum(
            1
            for metric in self.robots
            if metric.arrival_time is not None
            and metric.arrival_time <= horizon
            and (
                metric.collisions_robot
                + metric.collisions_static
                + metric.collisions_dynamic
            )
            == 0
        )
        success = len(self.robots) > 0 and successful_robots == len(self.robots)
        return EpisodeMetrics(
            scenario=scenario,
            seed=seed,
            steps=self._steps,
            duration=duration,
            horizon=horizon,
            success=success,
            successful_robots=successful_robots,
            robots=self.robots,
            decision_times_ms=self.decision_times_ms,
            freeze_incident=self._freeze_incident,
        )


def _mean_std(values: Any) -> dict[str, float | None]:
    """Mean and sample standard deviation (ddof=1), in the SAME unit as the values.

    Ignores None/NaN/inf. Without valid values -> None (and not 0.0, which would be mistaken for
    a real result). With a single value, std = 0.0.
    """
    items = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not items:
        return {"mean": None, "std": None}
    std = float(np.std(items, ddof=1)) if len(items) > 1 else 0.0
    return {"mean": float(np.mean(items)), "std": std}


def summarize_episodes(episodes: list[EpisodeMetrics]) -> dict[str, Any]:
    """Aggregates the episodes of ONE scenario.

    Conventions:
      * Continuous metrics/counts (collisions, times, distance, speed, clearance, freeze):
        {"mean", "std"} computed BETWEEN EPISODES.
      * Rates (success, freeze, kinematic violation): fraction 0-1, without std (they are
        proportions; the std adds no useful information).
      * Collisions are "per episode" (unique contact events).
    """
    if not episodes:
        raise ValueError("At least one episode is required to calculate statistics.")
    episode_data = [episode.to_dict() for episode in episodes]
    robot_count = len(episodes[0].robots)
    if any(len(episode.robots) != robot_count for episode in episodes):
        raise ValueError("Episodes in one scenario must have the same robot count.")

    decision_count = sum(item["decision_count"] for item in episode_data)
    violation_count = sum(item["kinematic_violations"] for item in episode_data)
    decision_times = [
        value
        for episode in episodes
        for value in episode.decision_times_ms
    ]

    robot_means = []
    for robot_id in range(robot_count):
        data = [episode["robots"][robot_id] for episode in episode_data]
        arrival_times = [
            episode.horizon if metric["arrival_time"] is None else metric["arrival_time"]
            for episode, metric in zip(episodes, data)
        ]
        robot_means.append(
            {
                "robot_id": robot_id,
                "success_rate": _mean(float(metric["success"]) for metric in data),
                "collisions_robot": _mean(metric["collisions_robot"] for metric in data),
                "collisions_static": _mean(metric["collisions_static"] for metric in data),
                "collisions_dynamic": _mean(metric["collisions_dynamic"] for metric in data),
                "collisions_total": _mean(metric["collisions_total"] for metric in data),
                "freeze_time": _mean(metric["freeze_time"] for metric in data),
                "min_clearance": _mean(
                    metric["min_clearance"]
                    for metric in data
                    if metric["min_clearance"] is not None
                ),
                "arrival_time": _mean(arrival_times),
                "distance_travelled": _mean(
                    metric["distance_travelled"] for metric in data
                ),
                "kinematic_violations": _mean(
                    metric["kinematic_violations"] for metric in data
                ),
            }
        )

    col_tot_stats = _mean_std(ep["collisions_total"] for ep in episode_data)
    arr_stats = _mean_std(ep["mean_arrival_time"] for ep in episode_data)
    ttc_stats = _mean_std(ep["time_to_completion"] for ep in episode_data)
    dst_stats = _mean_std(ep["mean_distance_travelled"] for ep in episode_data)
    spd_stats = _mean_std(ep["mean_speed"] for ep in episode_data)
    clr_stats = _mean_std(ep["min_clearance"] for ep in episode_data)
    frz_stats = _mean_std(ep["mean_freeze_time_per_robot"] for ep in episode_data)

    # Rates (fraction 0-1). As every episode has the same number of robots, the mean
    # of the individual rates per episode == successful robots / total robots.
    individual_success_rate = _mean(ep["individual_success_rate"] for ep in episode_data)
    mean_successful_robots = _mean(ep["successful_robots"] for ep in episode_data)

    return {
        "scenario": episodes[0].scenario,
        "episodes": len(episodes),
        "robot_count": robot_count,

        # Rates (fraction 0-1, without standard deviation)
        "success_rate": _mean(float(episode.success) for episode in episodes),
        "individual_success_rate": individual_success_rate,
        "freeze_incident_rate": _mean(
            float(episode["freeze_incident"]) for episode in episode_data
        ),
        "kinematic_violation_rate": (
            violation_count / decision_count if decision_count else 0.0
        ),

        # Metrics with mean and standard deviation between episodes
        "collisions_total": col_tot_stats,  # collisions PER EPISODE (unique events)
        "arrival_time": arr_stats,
        "time_to_completion": ttc_stats,
        "distance_per_robot": dst_stats,
        "speed": spd_stats,
        "min_clearance_system": clr_stats,
        "freeze_time_per_robot": frz_stats,

        # Means per episode of the breakdown of the collisions (unique events)
        "mean_collisions_total": col_tot_stats["mean"],
        "mean_collisions_robot": _mean(ep["collisions_robot"] for ep in episode_data),
        "mean_collisions_static": _mean(ep["collisions_static"] for ep in episode_data),
        "mean_collisions_dynamic": _mean(ep["collisions_dynamic"] for ep in episode_data),

        # Legacy / auxiliary scalar keys
        "mean_individual_success_rate": individual_success_rate,
        "mean_successful_robots": mean_successful_robots,
        "mean_freeze_time_per_robot": frz_stats["mean"],
        "mean_min_clearance_system": clr_stats["mean"],
        "mean_arrival_time": arr_stats["mean"],
        "mean_time_to_completion": ttc_stats["mean"],
        "mean_distance_per_robot": dst_stats["mean"],
        "mean_speed": spd_stats["mean"],
        "mean_min_clearance_per_robot": _mean(
            metric["min_clearance"] for metric in robot_means
        ),

        # Decision time (aggregated over all the steps of all the episodes)
        "decision_time_ms": {
            "median": _percentile(decision_times, 50),
            "p95": _percentile(decision_times, 95),
        },
        "robots": robot_means,
        "episode_results": episode_data,
    }


def _mean(values: Any) -> float | None:
    items = [value for value in values if value is not None]
    return float(np.mean(items)) if items else None


def _percentile(values: list[float], percentile: float) -> float | None:
    return float(np.percentile(values, percentile)) if values else None