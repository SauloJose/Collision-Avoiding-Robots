"""RVO (Reciprocal Velocity Obstacles), van den Berg, Lin, and Manocha, ICRA 2008.

Each robot chooses, on its own and at the same time as the others, the velocity v' of lowest

    penalty(v') = w / tc(v') + ||v_pref - v'||

among N velocities sampled in the disc of radius v_max (paper, section V-C). The time to
collision tc comes from the ray with relative velocity

    2 v' - v_A - v_B   for another robot (the RVO: half of the effort each)
    v' - v_O           for obstacles, still or moving (the original VO)

What the paper leaves open follows the code of the authors, the RVO Library 1.1.1
(https://gamma.cs.unc.edu/RVO2/downloads/): v_pref is the first sample, the others are drawn in
the disc, segments become two discs and two offset lines, and a robot already in contact tries to
leave it as fast as possible (``Agent::computeNewVelocity``). ``tests/test_methods.py`` compares
this file with a direct transcription of that code.

One deliberate difference: the library only penalizes a static obstacle when it is too late to
brake, because there a roadmap goes around the obstacles. Here there is no roadmap, so the paper
holds: the obstacles enter tc as any other object.

RVO Library: Copyright 2008 University of North Carolina at Chapel Hill, Apache License 2.0.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scene import NO_OBSTACLES, Obstacles

# Values of the official example (example.cpp); N = 250 is also the one of the paper (section VI).
N_SAMPLES = 250
NEIGHBOR_DIST = 15.0  # m
MAX_NEIGHBORS = 10
SAFETY_FACTOR = 7.5  # w


@njit(cache=True)
def time_to_disc(dx, dy, vx, vy, radius, collision):
    """Time of the ray to (or, if ``collision``, out of) a disc at (dx, dy)."""
    speed_sq = vx * vx + vy * vy
    det = vx * dy - vy * dx
    discriminant = radius * radius * speed_sq - det * det
    if discriminant <= 0.0:
        return -np.inf if collision else np.inf
    dot = vx * dx + vy * dy
    if collision:
        time = (dot + np.sqrt(discriminant)) / speed_sq
        return time if time >= 0.0 else -np.inf
    time = (dot - np.sqrt(discriminant)) / speed_sq
    return time if time >= 0.0 else np.inf


@njit(cache=True)
def time_to_line(vx, vy, ax, ay, bx, by, collision):
    """Time of the ray that leaves the origin until the segment a-b."""
    ex, ey = bx - ax, by - ay
    determinant = vx * ey - vy * ex
    if determinant != 0.0:
        t = (ax * ey - ay * ex) / determinant
        s = (ax * vy - ay * vx) / determinant
        if t >= 0.0 and 0.0 <= s <= 1.0:
            return t
    return -np.inf if collision else np.inf


@njit(cache=True)
def time_to_segment(ax, ay, bx, by, vx, vy, radius, collision):
    """Time to a segment thickened by ``radius``: two ends and two offset lines."""
    ex, ey = bx - ax, by - ay
    length = np.sqrt(ex * ex + ey * ey)
    nx, ny = -ey / length * radius, ex / length * radius
    times = (
        time_to_disc(ax, ay, vx, vy, radius, collision),
        time_to_disc(bx, by, vx, vy, radius, collision),
        time_to_line(vx, vy, ax + nx, ay + ny, bx + nx, by + ny, collision),
        time_to_line(vx, vy, ax - nx, ay - ny, bx - nx, by - ny, collision),
    )
    return max(times) if collision else min(times)


@njit(cache=True)
def segment_distance(ax, ay, bx, by):
    """Distance from the origin to the segment a-b."""
    ex, ey = bx - ax, by - ay
    t = min(max(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0), 1.0)
    return np.sqrt((ax + t * ex) ** 2 + (ay + t * ey) ** 2)


@njit(cache=True)
def select_velocity(
    candidates, v_pref, vel, v_max, dt, weight,
    disc_rel, disc_vel, disc_radii, disc_reciprocal, segments, radius,
    neighbor_dist, max_neighbors, result,
):  # fmt: skip
    """Candidate of lowest penalty. ``disc_rel`` and ``segments`` are relative to the robot."""
    n_discs, n_segments = disc_rel.shape[0], segments.shape[0]
    total = n_discs + n_segments

    # Neighbors from the nearest to the farthest; in collision, only the colliding ones (library).
    distance = np.empty(total)
    touching = np.zeros(total, dtype=np.bool_)
    for k in range(total):
        if k < n_discs:
            distance[k] = np.sqrt(disc_rel[k, 0] ** 2 + disc_rel[k, 1] ** 2)
            touching[k] = distance[k] < disc_radii[k]
        else:
            s = segments[k - n_discs]
            distance[k] = segment_distance(s[0], s[1], s[2], s[3])
            touching[k] = distance[k] < radius
    collision = False
    for k in range(total):
        collision = collision or touching[k]
    order = np.argsort(distance)

    best = np.inf
    result[0], result[1] = 0.0, 0.0
    for c in range(candidates.shape[0]):
        cx, cy = candidates[c, 0], candidates[c, 1]
        deviation = 0.0
        if not collision:
            deviation = np.sqrt((cx - v_pref[0]) ** 2 + (cy - v_pref[1]) ** 2)
        shortest = np.inf
        used = 0
        for position in range(total):
            k = order[position]
            if collision and not touching[k]:
                continue
            if distance[k] >= neighbor_dist or used >= max_neighbors:
                break
            used += 1
            if k < n_discs:
                if disc_reciprocal[k]:
                    vx, vy = 2.0 * cx - vel[0] - disc_vel[k, 0], 2.0 * cy - vel[1] - disc_vel[k, 1]
                else:
                    vx, vy = cx - disc_vel[k, 0], cy - disc_vel[k, 1]
                time = time_to_disc(
                    disc_rel[k, 0], disc_rel[k, 1], vx, vy, disc_radii[k], collision
                )
            else:
                s = segments[k - n_discs]
                time = time_to_segment(s[0], s[1], s[2], s[3], cx, cy, radius, collision)
            if collision:
                time = -np.ceil(time / dt) - (cx * cx + cy * cy) / (v_max * v_max)
            if time < shortest:
                shortest = time
                bound = weight / shortest if shortest != 0.0 else np.inf
                if bound + deviation >= best:
                    break
        penalty = (weight / shortest if shortest != 0.0 else np.inf) + deviation
        if penalty < best:
            best = penalty
            result[0], result[1] = cx, cy
    return best


def polygon_segments(polygons: list[np.ndarray]) -> np.ndarray:
    """Edges (S, 4) of all the polygons."""
    edges = [np.concatenate([p, np.roll(p, -1, axis=0)], axis=1) for p in polygons]
    edges = [e if len(e) > 2 else e[:1] for e in edges]
    return np.concatenate(edges) if edges else np.empty((0, 4))


class PyRVO:
    """RVO planner. ``safety_factor`` is the weight w of the penalty."""

    reciprocal = True

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        n_samples: int = N_SAMPLES,
        safety_factor: float = SAFETY_FACTOR,
        d_max: float = NEIGHBOR_DIST,
        max_neighbors: int = MAX_NEIGHBORS,
        goal_tolerance: float = 0.1,
    ) -> None:
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.n_samples = int(n_samples)
        self.safety_factor = float(safety_factor)
        self.d_max = float(d_max)
        self.max_neighbors = int(max_neighbors)
        self.goal_tolerance = float(goal_tolerance)
        self._polygons: list[np.ndarray] | None = None
        self._segments = np.empty((0, 4))
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(int(seed or 0))

    def preferred_velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """v_max in the direction of the goal; null near it (section V-C)."""
        to_goal = goal - position
        distance = float(np.linalg.norm(to_goal))
        if distance <= self.goal_tolerance:
            return np.zeros(2)
        return to_goal / distance * min(self.v_max, distance / self.dt)

    def candidates(self, v_pref: np.ndarray) -> np.ndarray:
        """v_pref and N - 1 velocities drawn uniformly in the disc of radius v_max."""
        speeds = self.v_max * np.sqrt(self._rng.random(self.n_samples - 1))
        angles = 2.0 * np.pi * self._rng.random(self.n_samples - 1)
        disc = np.stack([speeds * np.cos(angles), speeds * np.sin(angles)], axis=1)
        return np.concatenate([v_pref[None], disc])

    def neighborhood(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles,
    ) -> tuple[np.ndarray, ...]:
        """(relative discs, velocities, summed radii, reciprocal, segments, radius)."""
        if self._polygons is not obstacles.polygons:
            self._polygons = obstacles.polygons
            self._segments = polygon_segments(obstacles.polygons)
        others = np.arange(len(positions)) != index
        here = positions[index]
        radius = float(radii[index])
        circles = len(obstacles.circle_pos)
        centers = np.concatenate([positions[others], obstacles.circle_pos, obstacles.moving_pos])
        return (
            centers - here,
            np.concatenate([velocities[others], np.zeros((circles, 2)), obstacles.moving_vel]),
            radius
            + np.concatenate([radii[others], obstacles.circle_radii, obstacles.moving_radii]),
            np.arange(len(centers)) < int(others.sum()) if self.reciprocal
            else np.zeros(len(centers), dtype=np.bool_),
            self._segments - np.tile(here, 2),
            radius,
        )  # fmt: skip

    def compute_velocity(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """New velocity (in the world) of robot ``index``."""
        v_pref = self.preferred_velocity(positions[index], goals[index])
        discs = self.neighborhood(index, positions, velocities, radii, obstacles)
        result = np.empty(2)
        select_velocity(
            self.candidates(v_pref), v_pref, velocities[index], self.v_max, self.dt,
            self.safety_factor, *discs, self.d_max, self.max_neighbors, result,
        )  # fmt: skip
        return result

    def compute_velocities(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """New velocities (N, 2) of all the robots, decided at the same time."""
        return np.stack(
            [
                self.compute_velocity(i, positions, velocities, goals, radii, obstacles)
                for i in range(len(positions))
            ]
        )
