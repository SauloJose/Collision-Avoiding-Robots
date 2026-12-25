"""Reading of the IR-Sim world, shared by all geometric planners.

Splits the obstacles into the three types that the methods treat differently:

* static circles: center and radius;
* static polygons (rectangles, polygons, and lines): vertices in counter-clockwise order;
* moving obstacles: center, world velocity, and radius (bounding circle).

In IR-Sim a circle also exposes ``vertices`` (64 points), so the type comes from ``shape`` and
never from the existence of vertices.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class Obstacles(NamedTuple):
    circle_pos: np.ndarray  # (C, 2)
    circle_radii: np.ndarray  # (C,)
    polygons: list[np.ndarray]  # each (V, 2), counter-clockwise; 2 vertices = segment
    moving_pos: np.ndarray  # (M, 2)
    moving_vel: np.ndarray  # (M, 2)
    moving_radii: np.ndarray  # (M,)


def _flat(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def position(obj: Any) -> np.ndarray:
    return _flat(obj.state)[:2].copy()


def heading(obj: Any) -> float:
    state = _flat(obj.state)
    return float(state[2]) if state.size > 2 else 0.0


def goal(robot: Any) -> np.ndarray:
    """Goal of the robot; without one, its own position (it stays still).

    With a sequence of goals (waypoints), the current one: the methods follow the sequence.
    """
    return position(robot) if robot.goal is None else _flat(robot.goal)[:2].copy()


# Sequences of goals (docs/waypoints.md). IR-Sim 2.11 keeps the goals of a robot in a deque,
# the current one first, with no public accessor (``robot._goal``), and removes them only from
# the front, so the last element is always the final goal. Every access to it is here.


def _goal_queue(robot: Any) -> Any:
    return getattr(robot, "_goal", None)


def final_goal(robot: Any) -> np.ndarray:
    """Last goal of the robot (its only goal without waypoints); without one, its position."""
    queue = _goal_queue(robot)
    return _flat(queue[-1])[:2].copy() if queue else goal(robot)


def goals_left(robot: Any) -> int:
    """Goals still to reach, the current one included: 1 at the last goal, 0 without a goal."""
    queue = _goal_queue(robot)
    if queue is None:
        return 0 if getattr(robot, "goal", None) is None else 1
    return len(queue)


def goal_sequence(robot: Any) -> np.ndarray:
    """Goals still to reach (G, 2), the current one first; without waypoints, one row."""
    queue = _goal_queue(robot)
    return np.stack([_flat(point)[:2] for point in queue]) if queue else goal(robot)[None]


def advance_goals(robot: Any, tolerance: float) -> int:
    """Removes the intermediate goals that the robot has reached (within ``tolerance``, in m).

    The last goal is never removed. Returns how many were removed: always 0 without waypoints.
    """
    queue = _goal_queue(robot)
    removed = 0
    while queue is not None and len(queue) > 1:
        if float(np.linalg.norm(position(robot) - _flat(queue[0])[:2])) > tolerance:
            break
        queue.popleft()
        removed += 1
    return removed


def velocity(obj: Any) -> np.ndarray:
    """Translational velocity in the world frame."""
    value = getattr(obj, "velocity_xy", None)
    return np.zeros(2) if value is None else _flat(value)[:2].copy()


def radius(obj: Any) -> float:
    """Radius of the circle, or of the bounding circle of a rectangle/polygon."""
    return float(_flat(obj.radius)[0])


def line_points(obj: Any) -> np.ndarray:
    """Points (P, 2) of a line, or vertices of a polygon, in the order of IR-Sim."""
    points = np.asarray(obj.vertices, dtype=np.float64)
    return points.T.copy() if points.shape[0] == 2 else points.copy()


def vertices(obj: Any) -> np.ndarray:
    """Vertices (V, 2) in counter-clockwise order, without repeating the first one at the end."""
    points = line_points(obj)
    if len(points) > 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    x, y = points[:, 0], points[:, 1]
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return points[::-1].copy() if area < 0.0 else points


def is_circle(obj: Any) -> bool:
    return getattr(obj, "shape", "circle") == "circle"


def is_moving(obstacle: Any) -> bool:
    kinematics = getattr(obstacle, "kinematics", None)
    return kinematics not in (None, "static") or bool(np.linalg.norm(velocity(obstacle)) > 1e-6)


def speed_limit(robot: Any) -> float:
    """Maximum linear speed (diff: component v; omni: radius of the velocity disc)."""
    vel_max = np.abs(_flat(robot.vel_max))
    if str(getattr(robot, "kinematics", "")).lower() == "diff":
        return float(vel_max[0])
    return float(np.min(vel_max[:2]))


def world_to_command(robot: Any, world_velocity: np.ndarray) -> np.ndarray:
    """World velocity -> [forward, lateral] command of the omnidirectional robot."""
    vx, vy = float(world_velocity[0]), float(world_velocity[1])
    theta = heading(robot)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([cosine * vx + sine * vy, -sine * vx + cosine * vy])


def read_obstacles(sim: Any) -> Obstacles:
    circle_pos, circle_radii, polygons = [], [], []
    moving_pos, moving_vel, moving_radii = [], [], []
    for obstacle in sim.obstacle_list:
        if is_moving(obstacle):
            moving_pos.append(position(obstacle))
            moving_vel.append(velocity(obstacle))
            moving_radii.append(radius(obstacle))
        elif is_circle(obstacle):
            circle_pos.append(position(obstacle))
            circle_radii.append(radius(obstacle))
        elif obstacle.shape == "linestring":
            points = line_points(obstacle)
            polygons += [points[i : i + 2] for i in range(len(points) - 1)]
        else:
            polygons.append(vertices(obstacle))
    return Obstacles(
        np.array(circle_pos, dtype=np.float64).reshape(-1, 2),
        np.array(circle_radii, dtype=np.float64),
        polygons,
        np.array(moving_pos, dtype=np.float64).reshape(-1, 2),
        np.array(moving_vel, dtype=np.float64).reshape(-1, 2),
        np.array(moving_radii, dtype=np.float64),
    )


NO_OBSTACLES = Obstacles(
    np.empty((0, 2)), np.empty(0), [], np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
)


def update_moving(sim: Any, obstacles: Obstacles) -> Obstacles:
    """Same static obstacles, with the moving ones read again from the simulator."""
    moving = [o for o in sim.obstacle_list if is_moving(o)]
    if not moving and not len(obstacles.moving_pos):
        return obstacles
    return obstacles._replace(
        moving_pos=np.array([position(o) for o in moving], dtype=np.float64).reshape(-1, 2),
        moving_vel=np.array([velocity(o) for o in moving], dtype=np.float64).reshape(-1, 2),
        moving_radii=np.array([radius(o) for o in moving], dtype=np.float64),
    )


def preferred_velocity(position: np.ndarray, goal: np.ndarray, speed: float) -> np.ndarray:
    """Straight to the goal, with ``speed`` limited to the distance left to travel in 1 s.

    This is the rule of the RVO2 examples (Circle.cc, Blocks.cc) and of AVOCADO
    (simple_example.py).
    """
    to_goal = np.asarray(goal, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    return to_goal / max(1.0, float(np.linalg.norm(to_goal)) / speed)


def angular_bias(base_bias: float, n_robots: int) -> float:
    """Bias (rad) of the preferred direction: base_bias / sqrt(N / 10), between 0.03 and base_bias.

    Every robot deviates to the same side, which turns the exchange of positions in a circle
    into a roundabout; the more robots, the less each one deviates.
    """
    if base_bias <= 0.0:
        return 0.0
    return float(np.clip(base_bias / np.sqrt(max(n_robots, 1) / 10.0), 0.03, base_bias))


def rotated(vector: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(
        [cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]]
    )
