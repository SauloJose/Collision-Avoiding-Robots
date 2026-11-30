"""DD-AVOCADO: AVOCADO for differential-drive robots (Martinez-Baselga et al., Robotics 2026).

"Adaptive Optimal Collision Avoidance of Dynamic Agents for Differential-Drive Robots",
https://doi.org/10.3390/robotics15040072. The authors published no code for it, so it is built
here from the article, over two things that do exist:

* the C++ library of AVOCADO, of the same authors, unmodified (``src/avocado.py``). It updates the
  opinions (Equation 5) and returns the half-planes of each robot (Equations 15 to 17), which is
  possible because it exposes them (``getAgentORCALine``);
* the controller of NH-ORCA (Equations 9 and 10), which the article adopts (``src/nhorca.py``).

Algorithm 1 of the article, per robot and per step:
  1. P_AHV, the rectangle of holonomic velocities that the robot follows with an error of at most
     ``error_max``, is computed once (``admissible_rectangle``) and rotated to the heading;
  2. the library updates the cooperation of each neighbor and builds the half-planes, with the
     radii of all the agents enlarged by ``error_max`` (r_r + r_i + 2 error_max, Equation 15);
  3. the velocity closest to the preferred one, inside the half-planes and P_AHV, is found by the
     same linear programs as in the library (``src/orca.py``), with P_AHV as a hard constraint;
  4. that velocity becomes [v, w] (Equation 10).

The defaults of the class are the values of AVOCADO's authors; the benchmark replaces some of them
by the calibrated ones of AVOCADO (``conf/methods/ddavocado.yaml``). ``error_max`` and ``T_maneuver``
are the ones of the hardware experiments of the article.
"""

from __future__ import annotations

import numpy as np

from src.avocado import PyAVOCADO
from src.nhorca import optimal_control, region_lines
from src.orca import solve
from src.scene import NO_OBSTACLES, Obstacles

# Section 5.4 of the article (Turtlebot 2). It does not give the value used in the simulations.
ERROR_MAX = 0.1  # m
MANEUVER_TIME = 0.35  # s
# The authors use a grid of 80 x 80. With the limits of the benchmark each cell of it would be half
# of the rectangle, so the grid here is finer.
GRID_SIZE = 401


def tracking_errors(
    vx: np.ndarray, vy: np.ndarray, T: float, v_max: float, w_max: float,
    wheel_base: float = 0.0, reverse: bool = False,
) -> np.ndarray:  # fmt: skip
    """Error of following each holonomic velocity (robot frame) with the controller (Eq. 11)."""
    speed = np.hypot(vx, vy)
    theta = np.abs(np.arctan2(vy, vx))
    if reverse:
        theta = np.minimum(theta, np.pi - theta)
    half = np.maximum(theta, 1e-6) / 2.0
    v_limit = v_max - theta * wheel_base / (2.0 * T)  # v_max,w
    best_v = speed * half / np.tan(np.minimum(half, np.pi / 2 - 1e-9))  # v* (Eq. 9)
    # (2(1 - cos) - sin^2) / (2(1 - cos)) = sin(theta / 2)^2, and the region A2 in the same form.
    region_a1 = (np.sin(half) * T * speed) ** 2
    chord = np.sin(half) / half
    region_a2 = T**2 * (
        speed**2 - 2.0 * speed * chord * np.cos(half) * v_limit + (chord * v_limit) ** 2
    )
    region_b = (speed * theta / w_max) ** 2
    squared = np.where(
        theta / T > w_max, region_b, np.where(best_v <= v_limit, region_a1, region_a2)
    )
    return np.sqrt(np.maximum(squared, 0.0))


def admissible_rectangle(
    error_max: float, T: float, v_max: float, w_max: float,
    wheel_base: float = 0.0, reverse: bool = False, grid: int = GRID_SIZE,
) -> tuple[float, float, float]:  # fmt: skip
    """P_AHV: the largest rectangle inside S_AHV that contains the origin, as (back, front, side).

    In the robot frame it is [-back, front] x [-side, side]. The article draws an inscribed
    rectangle (Fig. 2) and does not say how it is chosen; the one of largest area is our choice.
    """

    def allowed(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return tracking_errors(x, y, T, v_max, w_max, wheel_base, reverse) <= error_max

    low, high = 0.0, v_max + error_max / T  # the straight line allows v_max + error_max / T
    for _ in range(60):  # fastest purely lateral velocity: bound of the side
        middle = 0.5 * (low + high)
        low, high = (middle, high) if allowed(np.zeros(1), np.array([middle]))[0] else (low, middle)
    xs = np.linspace(0.0, v_max + error_max / T, grid)
    ys = np.linspace(0.0, low, grid)
    X, Y = np.meshgrid(xs, ys, indexing="ij")

    def reach(sign: float) -> np.ndarray:
        """How far the rectangle can go in x for each value of the side."""
        inside = allowed(sign * X, Y)
        inside = np.logical_and.accumulate(np.logical_and.accumulate(inside, axis=1), axis=0)
        return np.where(inside[0], xs[np.maximum(inside.sum(axis=0) - 1, 0)], 0.0)

    front = reach(1.0)
    back = front if reverse else reach(-1.0)
    k = int(np.argmax((front + back) * ys))
    return float(back[k]), float(front[k]), float(ys[k])


class PyDDAVOCADO(PyAVOCADO):
    """Outputs [v, w]. The keyword arguments that are not listed are the ones of ``PyAVOCADO``."""

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        w_max: float = 1.5,
        v_min: float = 0.0,
        error_max: float = ERROR_MAX,
        T_maneuver: float = MANEUVER_TIME,
        wheel_base: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(dt, v_max, **kwargs)
        self.w_max = float(w_max)
        self.reverse = v_min < 0.0
        self.error_max = float(error_max)
        self.T_maneuver = float(T_maneuver)
        if self.error_max <= 0.0 or self.T_maneuver < self.dt:
            raise ValueError("error_max must be positive and T_maneuver at least one step.")
        # l_w of the wheels: couples the limits of v and w. 0 = independent limits (IR-Sim).
        self.wheel_base = float(wheel_base)
        back, front, side = admissible_rectangle(
            self.error_max, self.T_maneuver, self.v_max, self.w_max, self.wheel_base, self.reverse
        )
        self.rectangle = np.array([[-back, -side], [front, -side], [front, side], [-back, side]])
        self._region = region_lines(self.rectangle)

    def _enlarged(self, radii, obstacles: Obstacles) -> tuple[np.ndarray, Obstacles]:
        """Discs of Equation 15: every agent is assumed to have the same ``error_max``."""
        moving = obstacles.moving_radii + self.error_max
        return np.asarray(radii) + self.error_max, obstacles._replace(moving_radii=moving)

    def _constraints(self, sim, robot: int) -> tuple[np.ndarray, int]:
        """Half-planes the library built for ``robot``: (lines, how many are static obstacles).

        The library puts the obstacles first and then one line per neighbor, except the neighbors
        that take the whole responsibility (or all of them, if ``const_alpha`` is null).
        """
        count = sim.getAgentNumORCALines(robot)
        lines = np.array([sim.getAgentORCALine(robot, k) for k in range(count)], dtype=np.float64)
        neighbors = sim.getAgentNumAgentNeighbors(robot)
        if self.const_alpha > 1.0:
            opinions = (
                sim.getAlpha(robot, sim.getAgentAgentNeighbor(robot, k)) for k in range(neighbors)
            )
            agents = sum(1.0 - (opinion + 1.0) * 0.5 > 0.0 for opinion in opinions)
        else:
            agents = neighbors if self.const_alpha > 0.0 else 0
        return lines.reshape(-1, 4), count - agents

    def _control(self, sim, robot: int, theta: float) -> np.ndarray:
        lines, num_static = self._constraints(sim, robot)
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, s], [-s, c]])  # R(theta) of Equation 14, for row vectors
        region = np.concatenate(
            [self._region[:, :2] @ rotation, self._region[:, 2:] @ rotation], axis=1
        )
        v_pref = np.array(sim.getAgentPrefVelocity(robot), dtype=np.float64)
        velocity = np.empty(2)
        solve(
            np.concatenate([region, lines]), len(region) + num_static, self.v_max, v_pref, velocity
        )
        speed = float(np.linalg.norm(velocity))
        if speed < 1e-9:
            return np.zeros(2)
        angle = np.arctan2(velocity[1], velocity[0]) - theta
        angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
        return optimal_control(
            speed, angle, self.T_maneuver, self.v_max, self.w_max, self.wheel_base, self.reverse
        )

    def compute_controls(
        self, positions, thetas, velocities, commands, goals, radii,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:  # fmt: skip
        """Commands [v, w] (N, 2), with all the robots in the same simulator."""
        del commands
        enlarged = self._enlarged(radii, obstacles)
        sim = self._step(-1, positions, velocities, goals, *enlarged)
        return np.stack([self._control(sim, i, float(t)) for i, t in enumerate(thetas)])

    def compute_control(
        self, index: int, positions, thetas, velocities, commands, goals, radii,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:  # fmt: skip
        """Command [v, w] of robot ``index``, in its own simulator."""
        del commands
        enlarged = self._enlarged(radii, obstacles)
        sim = self._step(index, positions, velocities, goals, *enlarged)
        return self._control(sim, index, float(thetas[index]))
