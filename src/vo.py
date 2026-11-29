"""VO (Velocity Obstacles), Fiorini and Shiller, IJRR 1998.

The velocity obstacle of B is the set of the robot velocities that, if kept, lead to a collision
with B, which keeps its current velocity. At each step:

  1. RV: reachable velocities (disc of radius v_max; with ``a_max``, also the ones the
     acceleration allows in one step);
  2. RAV = RV minus the velocity obstacles. Only imminent collisions count, the ones that happen
     before the time horizon T_h;
  3. a heuristic chooses the velocity in RAV:
       "MV": the fastest one at no more than ``mv_angle`` from the direction of the goal (default);
       "TG": the fastest one on the very line to the goal.

TG is conservative: facing a still obstacle on the line, the robot slows down until it stops and
does not go around it, which is why MV is the default. RAV is scanned with a polar grid aligned
with the goal. Without a free velocity inside the angle, any direction is valid; with an empty
RAV, a case the paper does not define, the velocity with the latest collision is chosen.

All the other robots are treated as moving obstacles: that is the difference to RVO.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.rvo import PyRVO, time_to_disc, time_to_segment
from src.scene import NO_OBSTACLES, Obstacles

TIME_HORIZON = 5.0  # s
MV_ANGLE = np.pi / 2.0  # rad
N_SPEEDS, N_ANGLES = 15, 181  # grid: 0.1 m/s by 2 degrees (for v_max = 1.5 m/s)


@njit(cache=True)
def _collision_time(vx, vy, disc_rel, disc_vel, disc_radii, segments, radius, horizon):
    """Instant of the first collision before ``horizon`` (inf if there is none)."""
    first = np.inf
    for k in range(disc_rel.shape[0]):
        rel_x, rel_y = disc_rel[k, 0], disc_rel[k, 1]
        rvx, rvy = vx - disc_vel[k, 0], vy - disc_vel[k, 1]
        if rel_x * rel_x + rel_y * rel_y < disc_radii[k] ** 2:  # in contact: do not advance
            time = 0.0 if rvx * rel_x + rvy * rel_y > 0.0 else np.inf
        else:
            time = time_to_disc(rel_x, rel_y, rvx, rvy, disc_radii[k], False)
        first = min(first, time)
    for k in range(segments.shape[0]):
        ax, ay, bx, by = segments[k]
        ex, ey = bx - ax, by - ay
        t = min(max(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0), 1.0)
        qx, qy = ax + t * ex, ay + t * ey
        if qx * qx + qy * qy < radius * radius:
            time = 0.0 if vx * qx + vy * qy > 0.0 else np.inf
        else:
            time = time_to_segment(ax, ay, bx, by, vx, vy, radius, False)
        first = min(first, time)
    return first if first < horizon else np.inf


@njit(cache=True)
def select_avoidance_velocity(
    goal_angle, speeds, offsets, vel, reach,
    disc_rel, disc_vel, disc_radii, segments, radius, horizon, result,
):  # fmt: skip
    """Scans the velocities (from the fastest) and the angles (from the closest to the goal)."""
    latest = -1.0
    for speed in speeds:
        for offset in offsets:
            vx, vy = speed * np.cos(goal_angle + offset), speed * np.sin(goal_angle + offset)
            if (vx - vel[0]) ** 2 + (vy - vel[1]) ** 2 > reach * reach:
                continue
            time = _collision_time(
                vx, vy, disc_rel, disc_vel, disc_radii, segments, radius, horizon
            )
            if time == np.inf:
                result[0], result[1] = vx, vy
                return True
            if time > latest:  # the least imminent one, in case RAV is empty
                latest = time
                result[2], result[3] = vx, vy
            if speed == 0.0:
                break
    return False


class PyVO(PyRVO):
    """VO planner; the interface is the same as RVO's."""

    reciprocal = False

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        t_h: float = TIME_HORIZON,
        heuristic: str = "MV",
        mv_angle: float = MV_ANGLE,
        a_max: float | None = None,
        n_speeds: int = N_SPEEDS,
        n_angles: int = N_ANGLES,
        d_max: float = np.inf,
    ) -> None:
        super().__init__(dt=dt, v_max=v_max, d_max=d_max)
        if heuristic not in ("MV", "TG"):
            raise ValueError("heuristic must be 'MV' or 'TG'.")
        self.t_h = float(t_h)
        self.heuristic = heuristic
        self.mv_angle = float(mv_angle)
        self.reach = np.inf if a_max is None else float(a_max) * self.dt
        self.n_speeds = int(n_speeds)
        offsets = np.linspace(-np.pi, np.pi, int(n_angles))
        self._offsets = offsets[np.argsort(np.abs(offsets), kind="stable")]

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
        to_goal = goals[index] - positions[index]
        distance = float(np.linalg.norm(to_goal))
        rel, vel, sizes, _, segments, radius = self.neighborhood(
            index, positions, velocities, radii, obstacles
        )
        near = np.linalg.norm(rel, axis=1) <= self.d_max
        # To the goal: the maximum speed, limited to the distance left to travel in 1 s.
        speeds = np.linspace(min(self.v_max, distance), 0.0, self.n_speeds + 1)
        angle = float(np.arctan2(to_goal[1], to_goal[0]))
        inside = np.abs(self._offsets) <= self.mv_angle + 1e-9
        stages = (
            (self._offsets[:1], self._offsets)
            if self.heuristic == "TG"
            else (self._offsets[inside], self._offsets)
        )
        result = np.zeros(4)
        for offsets in stages:  # 1st: what the heuristic allows; 2nd: any direction
            if select_avoidance_velocity(
                angle, speeds, offsets, velocities[index], self.reach,
                rel[near], vel[near], sizes[near], segments, radius, self.t_h, result,
            ):  # fmt: skip
                return result[:2].copy()
        return result[2:].copy()
