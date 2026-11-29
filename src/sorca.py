"""S-ORCA (ORCA-DD): ORCA for differential-drive robots, Snape et al., IROS 2010.

The center of a differential robot cannot move sideways, but a point ahead of the axle moves in
any direction. ORCA is applied to that point, the "effective center" p = q + D (cos, sin), with
the "effective radius" R = r + D, which contains the whole robot. The chosen velocity becomes
wheel speeds through Equation (3), u = M(theta)^-1 v.

With D = r (R = 2r) and L = 2r, the velocities the wheels can reach form a square, and its
incircle (radius v_max / sqrt(2)) is reachable in any orientation (section III-B): that is the
speed limit of the linear program, so the wheels never saturate.

The paper assumes wheels free in [-v_max, v_max], that is, a robot that reverses and turns fast.
"""

from __future__ import annotations

import numpy as np

from src.orca import PyORCA, solve
from src.scene import NO_OBSTACLES, Obstacles


class PySORCA(PyORCA):
    """``v_max`` is the maximum speed of each wheel; the outputs are [v, w]."""

    def __init__(self, *args, D_scale: float = 1.0, wheel_base: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.D_scale = float(D_scale)  # D = D_scale * r (paper: 1)
        self.wheel_base = wheel_base  # L; None = 2r (paper)

    def effective(
        self, positions: np.ndarray, thetas: np.ndarray, commands: np.ndarray, radii: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Effective centers, their velocities, effective radii, and D, from [v, w]."""
        distance = self.D_scale * radii
        forward = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
        left = np.stack([-np.sin(thetas), np.cos(thetas)], axis=1)
        centers = positions + distance[:, None] * forward
        velocities = commands[:, :1] * forward + (distance * commands[:, 1])[:, None] * left
        return centers, velocities, radii + distance, distance

    @staticmethod
    def wheel_speeds(velocity: np.ndarray, theta: float, D: float, L: float) -> np.ndarray:
        """Equations (2) and (3): u = (v_l, v_r) = M(theta)^-1 v."""
        c, s = np.cos(theta), np.sin(theta)
        m = np.array([[c / 2 + D * s / L, c / 2 - D * s / L], [s / 2 - D * c / L, s / 2 + D * c / L]])
        return np.linalg.solve(m, velocity)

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
        """[v, w] command of robot ``index``; ``commands`` are the current [v, w] of all."""
        centers, velocities, effective_radii, distance = self.effective(
            positions, thetas, commands, radii
        )
        D = float(distance[index])
        L = 2.0 * float(radii[index]) if self.wheel_base is None else float(self.wheel_base)
        max_speed = self.v_max / np.sqrt(2.0)
        lines, num_hard = self.constraints(
            index, centers, velocities, effective_radii, obstacles, max_speed
        )
        # Goal of the effective center: where it will be when the robot center is at the goal.
        heading = np.array([np.cos(thetas[index]), np.sin(thetas[index])])
        v_pref = self.preferred_velocity(
            centers[index], goals[index] + D * heading, len(positions)
        )
        velocity = np.empty(2)
        solve(lines, num_hard, max_speed, v_pref, velocity)

        left_wheel, right_wheel = self.wheel_speeds(velocity, float(thetas[index]), D, L)
        return np.array([0.5 * (left_wheel + right_wheel), (right_wheel - left_wheel) / L])
