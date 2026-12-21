"""DWA (Dynamic Window Approach), Fox, Burgard, and Thrun, 1997.

At each step the robot chooses [v, w] in three reductions of the velocity space (section 4.1):

  V_s: circular trajectories with v and w inside the limits of the robot;
  V_a: admissible velocities, from which it can stop before the nearest obstacle on the curvature
       itself: v <= sqrt(2 dist v_b) and |w| <= sqrt(2 dist w_b) (Eq. 14);
  V_d: the dynamic window, reachable in one step with the accelerations of the robot (Eq. 15);

and maximizes in that intersection (section 4.2), with the three terms normalized to [0, 1],

  G(v, w) = sigma(alpha heading + beta dist + gamma velocity).

* heading = 180 degrees minus the angle to the goal, at the pose where the robot stops if it
  brakes as hard as possible after the next interval (so it slows down near the goal);
* dist = length of the arc to the nearest obstacle on the curvature (Fig. 19);
* sigma smooths the sum on the grid; non-admissible velocities are worth zero, which keeps the
  robot away from the obstacles.

It also follows section 5.3: with no admissible translation the robot turns away from the obstacle
(rotate away), and the lateral margin grows with v (speed dependent side clearance).

The method was made for one robot among obstacles seen by range sensors. There is no motion
prediction: the other robots enter as obstacles standing still at their current position.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.rvo import polygon_segments, segment_distance, time_to_disc, time_to_segment
from src.scene import NO_OBSTACLES, Obstacles

# Values of the authors: weights of section 5.4 and accelerations of the examples (50 cm/s^2 and
# 60 degrees/s^2).
ALPHA, BETA, GAMMA = 0.8, 0.1, 0.1
ACCELERATION = 0.5  # m/s^2
ANGULAR_ACCELERATION = np.deg2rad(60.0)  # rad/s^2
# The paper does not give the value of dist without an obstacle on the curvature nor the
# coefficient of the lateral margin. With these, and with the limits of the authors' robot, the
# implementation reproduces the experiments of Figs. 21 and 22 (0.80 and 0.59 m/s on average,
# against 0.72 and 0.65 m/s in the paper).
OBSTACLE_RANGE = 3.0  # m
SIDE_CLEARANCE = 0.2  # s: margin = SIDE_CLEARANCE * v
TWO_PI = 2.0 * np.pi


@njit(cache=True)
def _arc_to_disc(radius, cx, cy, reach):
    """Angle traveled until the circle of radius ``reach`` at (cx, cy); curve to the left."""
    d = np.sqrt(cx * cx + (cy - radius) ** 2)
    if d < 1e-12 or abs(radius - d) > reach or radius + d < reach:
        return np.inf
    half = np.arccos(min(max((radius * radius + d * d - reach * reach) / (2.0 * radius * d), -1.0), 1.0))
    center = np.arctan2(cy - radius, cx) + np.pi / 2.0
    return (center - half) % TWO_PI


@njit(cache=True)
def _arc_to_line(radius, ax, ay, bx, by):
    """Angle traveled until crossing the segment a-b; curve to the left."""
    ex, ey = bx - ax, by - ay
    fx, fy = ax, ay - radius
    a = ex * ex + ey * ey
    b = 2.0 * (ex * fx + ey * fy)
    c = fx * fx + fy * fy - radius * radius
    discriminant = b * b - 4.0 * a * c
    if a < 1e-18 or discriminant < 0.0:
        return np.inf
    best = np.inf
    for sign in (-1.0, 1.0):
        s = (-b + sign * np.sqrt(discriminant)) / (2.0 * a)
        if 0.0 <= s <= 1.0:
            x, y = ax + s * ex, ay + s * ey
            best = min(best, (np.arctan2(y - radius, x) + np.pi / 2.0) % TWO_PI)
    return best


@njit(cache=True)
def curvature_distance(v, w, discs, segments, radius, large):
    """dist(v, w): free arc, in the robot frame (forward = x), limited to ``large``."""
    if abs(v) < 1e-9:
        return large  # turning in place does not bring a round robot closer to anything
    straight = abs(w) < 1e-6
    rho = abs(v / w) if not straight else 0.0
    side = 1.0 if w >= 0.0 else -1.0
    best = large
    for k in range(discs.shape[0]):
        x, y, reach = discs[k, 0], side * discs[k, 1], discs[k, 2] + radius
        if x * x + y * y <= reach * reach:
            # Already inside the margin: only blocks the curves that advance against the obstacle.
            if x > 0.0:
                return 0.0
            continue
        if straight:
            best = min(best, time_to_disc(x, y, 1.0, 0.0, reach, False))
        else:
            best = min(best, rho * _arc_to_disc(rho, x, y, reach))
    for k in range(segments.shape[0]):
        ax, ay, bx, by = segments[k, 0], side * segments[k, 1], segments[k, 2], side * segments[k, 3]
        if segment_distance(ax, ay, bx, by) <= radius:
            ex, ey = bx - ax, by - ay
            t = min(max(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0), 1.0)
            if ax + t * ex > 0.0:
                return 0.0
            continue
        if straight:
            best = min(best, time_to_segment(ax, ay, bx, by, 1.0, 0.0, radius, False))
        else:
            length = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
            nx, ny = -(by - ay) / length * radius, (bx - ax) / length * radius
            angle = min(
                _arc_to_disc(rho, ax, ay, radius),
                _arc_to_disc(rho, bx, by, radius),
                _arc_to_line(rho, ax + nx, ay + ny, bx + nx, by + ny),
                _arc_to_line(rho, ax - nx, ay - ny, bx - nx, by - ny),
            )
            best = min(best, rho * angle)
    return best


@njit(cache=True)
def evaluate(
    linear, angular, goal, dt, brake_v, brake_w, v_max,
    discs, segments, radius, side_clearance, large, weights,
):  # fmt: skip
    """(G without smoothing, dist) of each [v, w] of the grid; G = 0 if not admissible."""
    n_v, n_w = linear.shape[0], angular.shape[0]
    score = np.zeros((n_v, n_w))
    admissible = np.zeros((n_v, n_w), dtype=np.bool_)
    for i in range(n_v):
        for j in range(n_w):
            v, w = linear[i], angular[j]
            dist = curvature_distance(v, w, discs, segments, radius + side_clearance * abs(v), large)
            # Eq. 14, discounting what the robot still travels in the next interval.
            left = dist - abs(v) * dt if abs(v) > 1e-9 else dist
            if left < 0.0 or abs(v) > np.sqrt(2.0 * left * brake_v) or abs(w) > np.sqrt(2.0 * left * brake_w):
                continue
            admissible[i, j] = True
            # Pose at the end of the next interval, followed by maximum braking until it stops.
            x = y = theta = 0.0
            steps = 10
            for phase in range(2):
                stop = max(abs(v) / brake_v, abs(w) / brake_w)
                h = (dt if phase == 0 else stop) / steps
                for s in range(steps):
                    time = 0.0 if phase == 0 else (s + 0.5) * h
                    speed = max(abs(v) - brake_v * time, 0.0)
                    turn = max(abs(w) - brake_w * time, 0.0)
                    if w < 0.0:
                        turn = -turn
                    middle = theta + 0.5 * turn * h
                    x += speed * np.cos(middle) * h
                    y += speed * np.sin(middle) * h
                    theta += turn * h
            error = np.arctan2(goal[1] - y, goal[0] - x) - theta
            error = abs((error + np.pi) % TWO_PI - np.pi)
            score[i, j] = (
                weights[0] * (1.0 - error / np.pi) + weights[1] * dist / large + weights[2] * v / v_max
            )
    return score, admissible


def _smooth(score: np.ndarray) -> np.ndarray:
    """sigma: 3 x 3 mean on the velocity grid (repeated borders)."""
    padded = np.pad(score, 1, mode="edge")
    return sum(
        padded[1 + di : padded.shape[0] - 1 + di, 1 + dj : padded.shape[1] - 1 + dj]
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
    ) / 9.0  # fmt: skip


class PyDWA:
    """Each robot decides on its own. The outputs are [v, w]."""

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        w_max: float = 1.5,
        v_min: float = 0.0,
        acceleration: float = ACCELERATION,
        angular_acceleration: float = ANGULAR_ACCELERATION,
        alpha: float = ALPHA,
        beta: float = BETA,
        gamma: float = GAMMA,
        side_clearance: float = SIDE_CLEARANCE,
        obstacle_range: float = OBSTACLE_RANGE,
        n_linear: int = 16,
        n_angular: int = 31,
        goal_tolerance: float = 0.2,
    ) -> None:
        if v_min < 0.0:
            # The free arc, the test of being inside the margin, and the braking pose all assume
            # that the robot moves forward.
            raise ValueError(f"DWA plans forward motion only; v_min = {v_min} < 0.")
        self.dt = float(dt)
        self.v_max, self.w_max = float(v_max), float(w_max)
        self.v_min = float(v_min)
        # Infinite acceleration amounts to reaching any velocity in one step.
        self.acceleration = min(float(acceleration), self.v_max / self.dt)
        self.angular_acceleration = min(float(angular_acceleration), 2.0 * self.w_max / self.dt)
        self.weights = np.array([alpha, beta, gamma], dtype=np.float64)
        self.side_clearance = float(side_clearance)
        self.obstacle_range = float(obstacle_range)  # sensor range and value of a free dist
        self.n_linear, self.n_angular = int(n_linear), int(n_angular)
        self.goal_tolerance = float(goal_tolerance)
        self._polygons: list[np.ndarray] | None = None
        self._segments = np.empty((0, 4))
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        del seed  # deterministic
        self._turning: dict[int, float] = {}  # rotate away direction of each robot

    def window(self, command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Dynamic window V_d, already limited by V_s."""
        dv, dw = self.acceleration * self.dt, self.angular_acceleration * self.dt
        v, w = np.clip(command, [self.v_min, -self.w_max], [self.v_max, self.w_max])
        return (
            np.linspace(max(self.v_min, v - dv), min(self.v_max, v + dv), self.n_linear),
            np.linspace(max(-self.w_max, w - dw), min(self.w_max, w + dw), self.n_angular),
        )

    def surroundings(
        self, index: int, positions: np.ndarray, theta: float, radii: np.ndarray, obstacles: Obstacles
    ) -> tuple[np.ndarray, np.ndarray]:
        """(discs, segments) within the sensor range, in the robot frame."""
        if self._polygons is not obstacles.polygons:
            self._polygons = obstacles.polygons
            self._segments = polygon_segments(obstacles.polygons)
        c, s = np.cos(theta), np.sin(theta)
        to_robot = np.array([[c, -s], [s, c]])
        here = positions[index]
        others = np.arange(len(positions)) != index
        centers = np.concatenate([positions[others], obstacles.circle_pos, obstacles.moving_pos])
        sizes = np.concatenate([radii[others], obstacles.circle_radii, obstacles.moving_radii])
        centers = (centers - here) @ to_robot
        near = np.linalg.norm(centers, axis=1) - sizes <= self.obstacle_range
        discs = np.concatenate([centers[near], sizes[near, None]], axis=1)
        segments = np.concatenate(
            [
                (self._segments[:, :2] - here) @ to_robot,
                (self._segments[:, 2:] - here) @ to_robot,
            ],
            axis=1,
        )
        near = [segment_distance(*segment) <= self.obstacle_range for segment in segments]
        return discs, segments[np.array(near, dtype=np.bool_)]

    def compute_control(
        self,
        index: int,
        positions: np.ndarray,
        thetas: np.ndarray,
        velocities: np.ndarray,
        commands: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """[v, w] command of robot ``index``; ``commands`` are the current [v, w]."""
        del velocities  # no motion prediction
        to_goal = goals[index] - positions[index]
        linear, angular = self.window(commands[index])
        if float(np.linalg.norm(to_goal)) <= self.goal_tolerance:
            return np.zeros(2)
        theta = float(thetas[index])
        discs, segments = self.surroundings(index, positions, theta, radii, obstacles)
        c, s = np.cos(theta), np.sin(theta)
        goal = np.array([c * to_goal[0] + s * to_goal[1], -s * to_goal[0] + c * to_goal[1]])
        score, admissible = evaluate(
            linear, angular, goal, self.dt, self.acceleration, self.angular_acceleration,
            self.v_max, discs, segments, float(radii[index]), self.side_clearance,
            self.obstacle_range, self.weights,
        )  # fmt: skip

        if not (admissible & (np.abs(linear) > 1e-9)[:, None]).any():
            return self._rotate_away(index, linear, angular, discs, segments)
        self._turning.pop(index, None)
        smoothed = np.where(admissible, _smooth(score), -np.inf)
        i, j = np.unravel_index(int(np.argmax(smoothed)), smoothed.shape)
        return np.array([linear[i], angular[j]])

    def _rotate_away(
        self,
        index: int,
        linear: np.ndarray,
        angular: np.ndarray,
        discs: np.ndarray,
        segments: np.ndarray,
    ) -> np.ndarray:
        """Brakes and turns to the side opposite to the nearest obstacle, until it can move."""
        if index not in self._turning:
            nearest, bearing = np.inf, 0.0
            for x, y, size in discs:
                if np.hypot(x, y) - size < nearest:
                    nearest, bearing = np.hypot(x, y) - size, np.arctan2(y, x)
            for ax, ay, bx, by in segments:
                distance = segment_distance(ax, ay, bx, by)
                if distance < nearest:
                    ex, ey = bx - ax, by - ay
                    t = np.clip(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0, 1.0)
                    nearest, bearing = distance, np.arctan2(ay + t * ey, ax + t * ex)
            self._turning[index] = -1.0 if bearing > 0.0 else 1.0
        speed = linear[np.argmin(np.abs(linear))]
        return np.array([speed, angular[-1] if self._turning[index] > 0.0 else angular[0]])
