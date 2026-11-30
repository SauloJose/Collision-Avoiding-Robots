"""Heter-CA: collision avoidance for heterogeneous mobile robots (Chen et al., IEEE TMC 2024).

"Towards Efficient Distributed Collision Avoidance for Heterogeneous Mobile Robots",
https://doi.org/10.1109/TMC.2023.3279906. The authors published no code, so this file is written
from the article. The names of the functions give the algorithm or the equation they implement.

At each step a robot (Algorithm 1):
  1. near the goal (``d_max``), goes straight to it and ignores everything else (final mode);
  2. predicts which robots in its field of view cross its path, from the position, the heading,
     and the speed they communicate (Algorithm 2);
  3. groups the LiDAR readings in its field of view into obstacles (Algorithm 3);
  4. without any of them, goes to the goal (navigation mode); otherwise picks the nearest one and
     turns so that it stays at its side, slowing down as it gets closer (Algorithm 4).

Angles follow the usual convention (positive = counter-clockwise). The article takes them positive
clockwise in Equations 14 and 15, so ``theta_obs + delta`` there is ``theta_obs - delta`` here: in
both cases the robot turns right and the other one stays at its left.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.lidar import WorldLidar
from src.scene import NO_OBSTACLES, Obstacles

# Values of the article (sections III-C, VI-A, and VII-A).
FOV_ANGLE = np.deg2rad(220.0)  # 2 theta_fov
FOV_DEPTH = 1.2  # d_fov, m
LIDAR_RANGE = 3.5  # m
LIDAR_STEP = np.deg2rad(1.0)  # l_lid
N_SEP = 4  # beams without a reading that separate two obstacles
DELTA = np.pi / 2.0  # safe steering angle
POSITION_ERROR = 0.0004  # upper bound of eps_p, m
RANGE_ERROR = -0.01  # lower bound of eps_l, m

STOPPED = 1e-3  # m/s; below this a robot has no trajectory


def wrap(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def convergence_distance(v_max: float, w_max: float) -> float:
    """Smallest d_max with which the robot turns tightly enough to reach the goal (Equation 38).

    In the critical case (goal at 90 degrees) w = min(pi / 2, w_max), and the radius of the turn
    v_max d / d_max / w must be below the distance d to the goal.
    """
    return v_max / min(np.pi / 2.0, w_max)


def preferred_control(
    distance: float, angle: float, v_max: float, d_max: float, eps_g: float
) -> np.ndarray:
    """Preferred [v, w] (Equation 1), without the limit of w."""
    gain = 1.0 if distance > d_max else max(0.0, (distance - eps_g) / d_max)
    return np.array([gain * v_max, angle])


def crossing_interval(distance: float, half: float, speed: float) -> tuple[float, float] | None:
    """Future time interval in which a robot occupies the crossing (Equation 5), or None.

    ``distance`` is signed (negative: the crossing is behind). A still robot is there forever or
    never, the limit of the equation when the speed goes to zero.
    """
    if speed < STOPPED:
        return (0.0, np.inf) if abs(distance) <= half else None
    leaves = (distance + half) / speed
    return None if leaves < 0.0 else (max(0.0, (distance - half) / speed), leaves)


def will_collide(
    relative: np.ndarray, theta_a: float, theta_b: float, speed_a: float, speed_b: float,
    radius_a: float, radius_b: float, position_error: float, parallel_tolerance: float,
) -> bool:  # fmt: skip
    """Conditions of inter-robot collision (Equations 6 and 8); ``relative`` is p_b - p_a."""
    ahead_a = np.array([np.cos(theta_a), np.sin(theta_a)])
    ahead_b = np.array([np.cos(theta_b), np.sin(theta_b)])
    sine = float(ahead_a[0] * ahead_b[1] - ahead_a[1] * ahead_b[0])  # sin(theta_b - theta_a)
    radii = radius_a + radius_b
    if abs(sine) < np.sin(parallel_tolerance):
        lateral = abs(float(ahead_a[0] * relative[1] - ahead_a[1] * relative[0]))
        return lateral <= radii + 2.0 * np.sqrt(2.0) * position_error
    half = radii / abs(sine)
    to_crossing_a = float(relative[0] * ahead_b[1] - relative[1] * ahead_b[0]) / sine
    to_crossing_b = float(relative[0] * ahead_a[1] - relative[1] * ahead_a[0]) / sine
    a = crossing_interval(to_crossing_a, half, speed_a)
    b = crossing_interval(to_crossing_b, half, speed_b)
    return a is not None and b is not None and max(a[0], b[0]) <= min(a[1], b[1])


def static_obstacles(
    ranges: np.ndarray, angles: np.ndarray, depth: float, n_sep: int, step: float, range_error: float
) -> list[tuple[float, float, float]]:
    """Obstacles in the scan (Algorithm 3): (distance, angle, radius), Equations 9 to 12."""
    groups: list[list[int]] = []
    current: list[int] = []
    gap = 0
    for k, value in enumerate(ranges):
        if value < depth:
            gap = 0
            current.append(k)
            continue
        gap += 1
        if gap >= n_sep and current:
            groups.append(current)
            current = []
    if current:  # an obstacle cut by the edge of the field of view has no beams after it
        groups.append(current)
    obstacles = []
    for group in groups:
        distance = max(float(np.mean(ranges[group])) + range_error, 1e-6)
        angle = float(np.mean(angles[group]))
        radius = distance * abs(float(np.tan(len(group) * step / 2.0)))
        obstacles.append((distance, angle, radius))
    return obstacles


class PyHeterCA:
    """Outputs [v, w]. ``v_max`` and ``w_max`` may be one value or one per robot."""

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float | np.ndarray = 1.5,
        w_max: float | np.ndarray = 1.5,
        goal_tolerance: float = 0.2,
        fov_depth: float = FOV_DEPTH,
        fov_angle: float = FOV_ANGLE,
        delta: float = DELTA,
        n_sep: int = N_SEP,
        position_error: float = POSITION_ERROR,
        range_error: float = RANGE_ERROR,
        d_max: float | None = None,
        responsibility: float = 0.5,
        angle_threshold: float = np.deg2rad(10.0),
        parallel_tolerance: float = np.deg2rad(1.0),
        rightmost: bool = False,
        ignore_robots: bool = False,
    ) -> None:
        self.dt = float(dt)
        self.v_max = np.asarray(v_max, dtype=np.float64).reshape(-1)
        self.w_max = np.asarray(w_max, dtype=np.float64).reshape(-1)
        # The controller stops at eps_g (Equation 1) and only approaches it asymptotically, so it
        # has to be inside the tolerance with which the arrival is measured.
        self.eps_g = float(goal_tolerance) / 2.0
        self.fov_depth = float(fov_depth)
        self.half_fov = float(fov_angle) / 2.0
        self.delta = float(delta)
        self.n_sep = int(n_sep)
        self.position_error = float(position_error)
        self.range_error = float(range_error)
        self.d_max = None if d_max is None else float(d_max)
        self.responsibility = float(responsibility)  # lambda
        self.angle_threshold = float(angle_threshold)  # theta_thr
        self.parallel_tolerance = float(parallel_tolerance)
        # Text of section IV-C (right-most obstacle), in place of Algorithm 4 (nearest one).
        self.rightmost = bool(rightmost)
        # Discards the readings of the robots that communicate, in place of Algorithm 3 as it is.
        self.ignore_robots = bool(ignore_robots)
        if not 0.0 < self.responsibility <= 1.0:
            raise ValueError("responsibility must be in (0, 1].")
        beams = int(round(2.0 * self.half_fov / LIDAR_STEP)) + 1
        self.lidar = WorldLidar(beams, 2.0 * self.half_fov, LIDAR_RANGE)
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        del seed  # there is nothing random
        self.lidar.reset()
        self.scans: np.ndarray | None = None

    def sense(self, sim: Any) -> None:
        """Reads the LiDAR of every robot. The adapter calls it once per step."""
        self.scans = self.lidar.scan_team(sim)

    def _limits(self, index: int) -> tuple[float, float]:
        return (
            float(self.v_max[index % len(self.v_max)]),
            float(self.w_max[index % len(self.w_max)]),
        )

    def robots_ahead(
        self, index: int, positions, thetas, commands, radii
    ) -> list[tuple[float, float, float]]:
        """Robots predicted to collide (Algorithm 2): (distance, angle, radius)."""
        found = []
        for j in range(len(positions)):
            relative = positions[j] - positions[index]
            distance = float(np.linalg.norm(relative))
            if j == index or distance > self.fov_depth:
                continue
            angle = wrap(np.arctan2(relative[1], relative[0]) - thetas[index])
            if abs(angle) <= self.half_fov and will_collide(
                relative, thetas[index], thetas[j], commands[index, 0], commands[j, 0],
                radii[index], radii[j], self.position_error, self.parallel_tolerance,
            ):  # fmt: skip
                found.append((max(distance, 1e-6), angle, float(radii[j])))
        return found

    def _without_robots(self, index: int, ranges, positions, thetas, radii) -> np.ndarray:
        angles = thetas[index] + self.lidar.relative_angles
        ends = positions[index] + ranges[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        others = np.arange(len(positions)) != index
        gaps = np.linalg.norm(ends[:, None] - positions[others][None], axis=-1) - radii[others][None]
        return np.where((gaps <= abs(self.range_error)).any(axis=1), LIDAR_RANGE, ranges)

    def obstacles_ahead(
        self, index: int, positions, thetas, radii
    ) -> list[tuple[float, float, float]]:
        """Obstacles seen by the LiDAR (Algorithm 3)."""
        if self.scans is None:
            return []
        ranges = self.scans[index]
        if self.ignore_robots:
            ranges = self._without_robots(index, ranges, positions, thetas, radii)
        return static_obstacles(
            ranges, self.lidar.relative_angles, self.fov_depth, self.n_sep, LIDAR_STEP,
            self.range_error,
        )  # fmt: skip

    def avoidance_control(self, robots, obstacles, v_pref: float, radius: float) -> np.ndarray:
        """Algorithm 4 and Equations 13 to 15, without the limit of w."""
        robot = obstacle = None
        if robots:
            robot = min(robots, key=lambda found: found[1 if self.rightmost else 0])
        if obstacles:
            obstacle = min(obstacles)
        is_static = robot is None or (
            obstacle is not None
            and abs(obstacle[1] - robot[1]) > self.angle_threshold
            and obstacle[0] <= robot[0]
        )
        distance, angle, size = obstacle if is_static else robot
        gain = (size + radius + np.sqrt(2.0) * self.position_error) / distance
        v = (1.0 - min(gain, 1.0)) * v_pref
        if not is_static:
            return np.array([v, gain / self.responsibility * (angle - self.delta)])
        # The side that needs the smaller turn; straight ahead, the right one (Definition IV.1).
        turn = angle - self.delta if angle >= 0.0 else angle + self.delta
        return np.array([v, gain * turn])

    def compute_control(
        self, index: int, positions, thetas, velocities, commands, goals, radii,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:  # fmt: skip
        """[v, w] command of robot ``index``. The map is not used: obstacles come from the LiDAR."""
        del velocities, obstacles
        v_max, w_max = self._limits(index)
        d_max = convergence_distance(v_max, w_max) if self.d_max is None else self.d_max
        to_goal = goals[index] - positions[index]
        distance = float(np.linalg.norm(to_goal))
        if distance <= self.eps_g:
            return np.zeros(2)
        angle = wrap(np.arctan2(to_goal[1], to_goal[0]) - thetas[index])
        control = preferred_control(distance, angle, v_max, d_max, self.eps_g)
        if distance > d_max:
            robots = self.robots_ahead(index, positions, thetas, commands, radii)
            seen = self.obstacles_ahead(index, positions, thetas, radii)
            if robots or seen:
                control = self.avoidance_control(robots, seen, control[0], float(radii[index]))
        return np.array([control[0], np.clip(control[1], -w_max, w_max)])
