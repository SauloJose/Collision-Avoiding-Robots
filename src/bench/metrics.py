"""Per-episode and aggregate metrics for multi-robot navigation benchmarks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely

from src.scene import final_goal, goals_left, is_circle, is_moving, position, radius

# Numeric tolerance of the kinematic violation: a command 1e-12 above vel_max because of
# floating-point rounding is not a real violation.
KINEMATIC_TOLERANCE = 1e-6


def _outline(body: Any) -> tuple[Any, float]:
    """Exact shape of a body: a circle is its center and its radius; the others, their geometry.

    The geometry that IR-Sim gives a circle is a polygon of 64 sides, slightly smaller than it.
    """
    if is_circle(body):
        return shapely.Point(position(body)), radius(body)
    return body.geometry, 0.0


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
    _freeze_run: float = field(default=0.0, repr=False)

    @property
    def collisions_total(self) -> int:
        return self.collisions_robot + self.collisions_static + self.collisions_dynamic

    def succeeded(self, horizon: float) -> bool:
        """The robot arrived within the horizon, without any collision."""
        arrived = self.arrival_time is not None and self.arrival_time <= horizon
        return arrived and self.collisions_total == 0


@dataclass
class EpisodeMetrics:
    scenario: str
    seed: int
    steps: int
    duration: float
    horizon: float
    robots: list[RobotMetrics]
    decision_times_ms: list[float]
    freeze_incident: bool

    def to_dict(self) -> dict[str, Any]:
        robots = [self._robot_data(i, metric) for i, metric in enumerate(self.robots)]
        successful = sum(robot["success"] for robot in robots)
        clearances = [r["min_clearance"] for r in robots if r["min_clearance"] is not None]
        # A robot that did not arrive counts as the whole horizon.
        arrivals = [
            self.horizon if robot["arrival_time"] is None else robot["arrival_time"]
            for robot in robots
        ]

        def total(key: str) -> int:
            return sum(robot[key] for robot in robots)

        def mean(key: str) -> float:
            return float(np.mean([robot[key] for robot in robots]))

        # Collisions of the EPISODE = unique contact events. A contact between two robots counts
        # in both of them, so the sum over the robots has it twice.
        collisions = {
            "robot": total("collisions_robot") // 2,
            "static": total("collisions_static"),
            "dynamic": total("collisions_dynamic"),
        }
        return {
            "scenario": self.scenario,
            "seed": self.seed,
            "steps": self.steps,
            "duration": self.duration,
            "success": successful == len(robots),
            "successful_robots": successful,
            "individual_success_rate": successful / len(robots),
            "freeze_incident": self.freeze_incident,
            "collisions_total": sum(collisions.values()),
            **{f"collisions_{kind}": count for kind, count in collisions.items()},
            "kinematic_violations": total("kinematic_violations"),
            "decision_count": total("decision_count"),
            "min_clearance": min(clearances, default=None),
            "mean_freeze_time_per_robot": mean("freeze_time"),
            "mean_arrival_time": float(np.mean(arrivals)),
            "time_to_completion": max(arrivals),
            "mean_distance_travelled": mean("distance_travelled"),
            "mean_speed": mean("mean_speed"),
            "decision_times_ms": _median_and_p95(self.decision_times_ms),
            "robots": robots,
        }

    def _robot_data(self, robot_id: int, metric: RobotMetrics) -> dict[str, Any]:
        active_time = self.duration if metric.arrival_time is None else metric.arrival_time
        return {
            "robot_id": robot_id,
            "success": metric.succeeded(self.horizon),
            "collisions_robot": metric.collisions_robot,
            "collisions_static": metric.collisions_static,
            "collisions_dynamic": metric.collisions_dynamic,
            "collisions_total": metric.collisions_total,
            "freeze_time": metric.freeze_time,
            # None: a robot alone in the world.
            "min_clearance": metric.min_clearance if np.isfinite(metric.min_clearance) else None,
            "arrival_time": metric.arrival_time,
            "distance_travelled": metric.distance_travelled,
            "mean_speed": metric.distance_travelled / active_time if active_time > 0.0 else 0.0,
            "kinematic_violations": metric.kinematic_violations,
            "decision_count": metric.decision_count,
        }


class MetricCollector:
    """Measures one episode: ``record_commands`` before each step and ``record_step`` after it."""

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
        robots = sim.robot_list
        self.robots = [RobotMetrics() for _ in robots]
        self.decision_times_ms: list[float] = []
        # The final goals: with waypoints, the last one of each robot (docs/waypoints.md).
        self.goals = [final_goal(robot) for robot in robots]
        self._previous_positions = [position(robot) for robot in robots]
        self._previous_commands = _rows(robot.velocity for robot in robots)
        self._low = _rows(robot.vel_min for robot in robots)
        self._high = _rows(robot.vel_max for robot in robots)
        self._steps = 0
        self._freeze_incident = False

        # The robots come first. Every pair with a robot appears once: (robot, robot or obstacle).
        self._bodies = [*robots, *sim.obstacle_list]
        self._moving = [i for i, b in enumerate(self._bodies) if i < len(robots) or is_moving(b)]
        self._first, self._second = np.triu_indices(len(robots), 1, len(self._bodies))
        self._geometry = np.empty(len(self._bodies), dtype=object)
        self._radii = np.empty(len(self._bodies))
        for i, body in enumerate(self._bodies):
            self._geometry[i], self._radii[i] = _outline(body)
        self._touching = np.zeros(len(self._first), dtype=bool)
        self._sample_clearances()
        self._update_arrivals(0.0)

    # ---------- distances and contacts ----------
    def _sample_clearances(self) -> None:
        """Distance of every pair: the smallest one of each robot, and the contacts that begin."""
        first, second = self._first, self._second
        separation = shapely.distance(self._geometry[first], self._geometry[second])
        separation = np.maximum(separation - self._radii[first] - self._radii[second], 0.0)
        nearest = np.full(len(self._bodies), np.inf)
        np.minimum.at(nearest, first, separation)
        np.minimum.at(nearest, second, separation)
        for metric, distance in zip(self.robots, nearest):
            metric.min_clearance = min(metric.min_clearance, float(distance))

        # A contact counts once, when it begins: bodies that stay together do not collide again.
        touching = separation <= self.contact_tolerance
        for pair in np.flatnonzero(touching & ~self._touching):
            self._record_contact(int(first[pair]), int(second[pair]))
        self._touching = touching

    def _record_contact(self, robot: int, other: int) -> None:
        if other < len(self.robots):
            self.robots[robot].collisions_robot += 1
            self.robots[other].collisions_robot += 1
        elif is_moving(self._bodies[other]):
            self.robots[robot].collisions_dynamic += 1
        else:
            self.robots[robot].collisions_static += 1

    # ---------- commands ----------
    def record_commands(self, commands: np.ndarray) -> None:
        """Kinematic violations: VC = (sum_i sum_n 1[u_i[n] not in U_i]) / (sum_i K_i).

        ``commands`` are the ones the method asked for, BEFORE any saturation, including the one of
        the simulator; U_i is the box [vel_min, vel_max] of the robot and, if they were given, the
        acceleration limits; K_i counts the decisions of the robot until it arrives. In a robot
        with an onboard converter, the command and U_i are the ones of the kinematics of the method:
        the VC measures the method, and what the converter has to reduce to fit the real robot is
        counted apart (``adapter_saturation_rate``).
        """
        values = np.asarray(commands, dtype=np.float64)
        if values.shape != self._low.shape:
            raise ValueError(
                f"Controller returned command shape {values.shape}; expected {self._low.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Controller commands must contain only finite values.")

        outside = values < self._low - KINEMATIC_TOLERANCE
        outside |= values > self._high + KINEMATIC_TOLERANCE
        if self.acceleration_limits is not None:
            limits = np.asarray(self.acceleration_limits, dtype=np.float64)
            outside |= np.abs(values - self._previous_commands) > limits * self.dt
        for metric, violation in zip(self.robots, outside.any(axis=1)):
            if metric.arrival_time is None:
                metric.kinematic_violations += int(violation)
                metric.decision_count += 1
        self._previous_commands = values.copy()
        self._steps += 1

    # ---------- motion ----------
    def record_step(self, elapsed_time: float) -> None:
        for robot_id, (robot, metric) in enumerate(zip(self.sim.robot_list, self.robots)):
            now = position(robot)
            if metric.arrival_time is None:
                displacement = float(np.linalg.norm(now - self._previous_positions[robot_id]))
                metric.distance_travelled += displacement
                stopped = displacement / self.dt < self.velocity_epsilon
                if stopped and not self._at_final_goal(robot_id):
                    metric.freeze_time += self.dt
                    metric._freeze_run += self.dt
                    if metric._freeze_run > self.deadlock_time:
                        self._freeze_incident = True
                else:
                    metric._freeze_run = 0.0
            self._previous_positions[robot_id] = now

        self._update_arrivals(elapsed_time)
        for i in self._moving:
            self._geometry[i], _ = _outline(self._bodies[i])
        self._sample_clearances()

    def _at_final_goal(self, robot_id: int) -> bool:
        """Within the tolerance of the final goal, with no waypoint left to reach."""
        robot = self.sim.robot_list[robot_id]
        distance = float(np.linalg.norm(position(robot) - self.goals[robot_id]))
        return goals_left(robot) <= 1 and distance <= self.goal_tolerance

    def _update_arrivals(self, elapsed_time: float) -> None:
        for robot_id, metric in enumerate(self.robots):
            if metric.arrival_time is None and self._at_final_goal(robot_id):
                metric.arrival_time = elapsed_time

    def finish(self, scenario: str, seed: int) -> EpisodeMetrics:
        return EpisodeMetrics(
            scenario=scenario,
            seed=seed,
            steps=self._steps,
            duration=self._steps * self.dt,
            horizon=self.max_steps * self.dt,
            robots=self.robots,
            decision_times_ms=self.decision_times_ms,
            freeze_incident=self._freeze_incident,
        )


def _rows(values: Iterable[Any]) -> np.ndarray:
    """The two components of each robot, in the rows of an array (N, 2)."""
    return np.array([np.asarray(value, dtype=np.float64).reshape(-1)[:2] for value in values])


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
    data = [episode.to_dict() for episode in episodes]
    decisions = sum(episode["decision_count"] for episode in data)
    violations = sum(episode["kinematic_violations"] for episode in data)

    def mean(key: str) -> float | None:
        return _mean(episode[key] for episode in data)

    def mean_std(key: str) -> dict[str, float | None]:
        return _mean_std(episode[key] for episode in data)

    return {
        "scenario": episodes[0].scenario,
        "episodes": len(episodes),
        "robot_count": len(episodes[0].robots),
        # Rates (fraction 0-1, without standard deviation)
        "success_rate": mean("success"),
        "individual_success_rate": mean("individual_success_rate"),
        "freeze_incident_rate": mean("freeze_incident"),
        "kinematic_violation_rate": violations / decisions if decisions else 0.0,
        # Mean and standard deviation between episodes
        "collisions_total": mean_std("collisions_total"),
        "arrival_time": mean_std("mean_arrival_time"),
        "time_to_completion": mean_std("time_to_completion"),
        "distance_per_robot": mean_std("mean_distance_travelled"),
        "speed": mean_std("mean_speed"),
        "min_clearance_system": mean_std("min_clearance"),
        "freeze_time_per_robot": mean_std("mean_freeze_time_per_robot"),
        # Means per episode
        "mean_successful_robots": mean("successful_robots"),
        "mean_collisions_robot": mean("collisions_robot"),
        "mean_collisions_static": mean("collisions_static"),
        "mean_collisions_dynamic": mean("collisions_dynamic"),
        # All the steps of all the episodes
        "decision_time_ms": _median_and_p95(
            [value for episode in episodes for value in episode.decision_times_ms]
        ),
        "robots": _robot_means(episodes, data),
        "episode_results": data,
    }


def _robot_means(
    episodes: list[EpisodeMetrics], data: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Means of each robot between the episodes. Without an arrival, the horizon."""
    means = []
    for robot_id in range(len(episodes[0].robots)):
        robot = [episode["robots"][robot_id] for episode in data]
        arrivals = [
            episode.horizon if metric["arrival_time"] is None else metric["arrival_time"]
            for episode, metric in zip(episodes, robot)
        ]
        keys = (
            "collisions_robot", "collisions_static", "collisions_dynamic", "collisions_total",
            "freeze_time", "min_clearance", "distance_travelled", "kinematic_violations",
        )  # fmt: skip
        means.append(
            {
                "robot_id": robot_id,
                "success_rate": _mean(metric["success"] for metric in robot),
                **{key: _mean(metric[key] for metric in robot) for key in keys},
                "arrival_time": _mean(arrivals),
            }
        )
    return means


def count_violations(data: dict[str, Any], robots: Iterable[int]) -> tuple[int, int]:
    """(kinematic violations, decisions) of some robots in all the episodes of a scenario."""
    seen = [episode["robots"][i] for i in robots for episode in data["episode_results"]]
    return (
        sum(robot["kinematic_violations"] for robot in seen),
        sum(robot["decision_count"] for robot in seen),
    )


def _mean(values: Iterable[float | None]) -> float | None:
    """Mean of the values that exist; None without any."""
    items = [value for value in values if value is not None]
    return float(np.mean(items)) if items else None


def _mean_std(values: Iterable[float | None]) -> dict[str, float | None]:
    """Mean and sample standard deviation (ddof=1), in the SAME unit as the values.

    Without valid values -> None (and not 0.0, which would be mistaken for a real result). With a
    single value, std = 0.0.
    """
    items = [value for value in values if value is not None]
    if not items:
        return {"mean": None, "std": None}
    std = float(np.std(items, ddof=1)) if len(items) > 1 else 0.0
    return {"mean": float(np.mean(items)), "std": std}


def _median_and_p95(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "p95": None}
    median, p95 = np.percentile(values, (50, 95))
    return {"median": float(median), "p95": float(p95)}
