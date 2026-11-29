"""NH-ORCA: ORCA for non-holonomic robots, Alonso-Mora et al., DARS 2010.

A differential robot follows a holonomic velocity v_H with a position error of at most E. ORCA is
then solved for discs of radius r + E, with the solution restricted to the set S_AHV of the
velocities the robot can follow with that error, and v_H becomes [v, w] through Equation (9).

Algorithm 1 of the paper, per robot and per step:
  1. E_i is reduced in steps if the discs r + E overlap (Remark 4);
  2. ORCA constraints with radii r + E and current holonomic velocities (c = 1/2 between robots,
     c = 1 for a moving obstacle);
  3. P_AHV (convex polygon inside S_AHV, Theorem 2 and Remark 2) enters the linear program as a
     hard constraint: first the region on the side of the goal and, if it is infeasible, the
     other one; if both are infeasible, the constraints of the robots are relaxed (3-D program,
     Theorem 4);
  4. mapping of v_H to [v, w] (Equation 9).

The paper assumes a robot that reverses. For a robot without reverse (``v_min = 0``) the same
equations hold with |theta_H| up to pi: the backward region only has the velocities it follows by
turning in place.
"""

from __future__ import annotations

import numpy as np

from src.orca import PyORCA, solve
from src.scene import NO_OBSTACLES, Obstacles

# Values of the experiment of the paper (section 5, e-puck robots with a radius of 5 cm):
# E = 1 cm, or 0.2 of the radius, T = 0.35 s, and tau = 7 s.
ERROR_RATIO = 0.2
MANEUVER_TIME = 0.35  # s
TIME_HORIZON = 7.0  # s
E_STEPS = 10  # steps of the reduction of E (Remark 4)


def optimal_control(
    speed: float, theta: float, T: float, v_max: float, w_max: float,
    wheel_base: float = 0.0, reverse: bool = False,
) -> np.ndarray:  # fmt: skip
    """[v, w] with the least error when following (speed, theta), theta in the robot frame (Eq. 9)."""
    sign = 1.0
    if reverse and abs(theta) > np.pi / 2.0:
        theta -= np.copysign(np.pi, theta)
        sign = -1.0
    w = theta / T
    if abs(w) > w_max:  # R_B: turns in place
        return np.array([0.0, np.copysign(w_max, theta)])
    v = speed * _ratio(theta)  # Eq. (8)
    return np.array([sign * min(v, v_max - abs(w) * wheel_base / 2.0), w])


def _ratio(theta: float) -> float:
    """theta sin(theta) / (2 (1 - cos(theta))), which tends to 1 at theta = 0."""
    return 1.0 if abs(theta) < 1e-6 else theta / (2.0 * np.tan(theta / 2.0))


def tracking_error(speed: float, theta: float, control: np.ndarray, time: float) -> float:
    """Distance, after ``time``, between the holonomic and the differential robot (Eq. 2)."""
    v, w = control
    ideal = speed * time * np.array([np.cos(theta), np.sin(theta)])
    if abs(w) < 1e-12:
        real = np.array([v * time, 0.0])
    else:
        real = v / w * np.array([np.sin(w * time), 1.0 - np.cos(w * time)])
    return float(np.linalg.norm(ideal - real))


def max_holonomic_speed(
    theta: float, E: float, T: float, v_max: float, w_max: float,
    wheel_base: float = 0.0, reverse: bool = False,
) -> float:  # fmt: skip
    """Highest speed the robot follows in the direction theta with an error <= E (Theorem 2)."""
    theta = abs(theta)
    if reverse and theta > np.pi / 2.0:
        theta = np.pi - theta
    if theta < 1e-6:
        return v_max
    if theta / T > w_max:
        return min(E * w_max / theta, v_max)
    v_limit = v_max - theta * wheel_base / (2.0 * T)  # v_max,w
    # sqrt(2(1 - cos) / (2(1 - cos) - sin^2)) = 1 / sin(theta / 2)
    speed = E / T / np.sin(theta / 2.0)
    if speed * _ratio(theta) > v_limit:  # R_A2: larger root of alpha V^2 + beta V + gamma = 0
        alpha = T * T
        beta = -2.0 * T * T * np.sin(theta) / theta * v_limit
        gamma = 2.0 * T * T * (1.0 - np.cos(theta)) / theta**2 * v_limit**2 - E * E
        speed = (-beta + np.sqrt(max(beta**2 - 4.0 * alpha * gamma, 0.0))) / (2.0 * alpha)
    return min(speed, v_max)


def _clip(polygon: np.ndarray, normal: np.ndarray, limit: float) -> np.ndarray:
    """Part of a convex polygon with ``normal . p <= limit`` (Sutherland-Hodgman)."""
    kept = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        da, db = float(normal @ a) - limit, float(normal @ b) - limit
        if da <= 0.0:
            kept.append(a)
        if da * db < 0.0:
            kept.append(a + (b - a) * da / (da - db))
    return np.array(kept)


def _hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (monotone chain)."""
    ordered = sorted(set(map(tuple, points)))
    chains = []
    for sequence in (ordered, ordered[::-1]):
        chain: list[tuple[float, float]] = []
        for p in sequence:
            while len(chain) >= 2 and (
                (chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1])
                - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0])
            ) <= 1e-15:  # fmt: skip
                chain.pop()
            chain.append(p)
        chains.append(chain[:-1])
    return np.array(chains[0] + chains[1])


def _radial_extent(polygon: np.ndarray, direction: np.ndarray) -> float:
    """How far the convex polygon (which contains the origin) goes in that direction."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    normals = np.stack([edges[:, 1], -edges[:, 0]], axis=1)
    toward = normals @ direction
    offsets = np.sum(normals * polygon, axis=1)
    facing = toward > 1e-12 * np.linalg.norm(edges, axis=1)
    return float(np.min(offsets[facing] / toward[facing]))


def allowed_region(
    E: float, T: float, v_max: float, w_max: float,
    wheel_base: float = 0.0, reverse: bool = False, forward: bool = True, n_rays: int = 65,
) -> np.ndarray:  # fmt: skip
    """P_AHV,A (Remark 2): convex, counter-clockwise polygon inside one half of S_AHV."""
    angles = np.linspace(-np.pi / 2.0, np.pi / 2.0, n_rays)
    if not forward:
        angles = angles + np.pi
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    speeds = np.array(
        [
            max_holonomic_speed(
                float(np.arctan2(d[1], d[0])), E, T, v_max, w_max, wheel_base, reverse
            )
            for d in directions
        ]
    )
    polygon = _hull(np.concatenate([speeds[:, None] * directions, [[0.0, 0.0]]]))
    # In the recesses of S_AHV the convex hull leaves the set: cut parallel to the robot axis
    # (which keeps the forward speed) or, almost in reverse, perpendicular to it.
    for k in np.argsort(speeds * np.abs(directions[:, 1])):
        speed, direction = speeds[k], directions[k]
        if _radial_extent(polygon, direction) <= speed * (1.0 + 1e-9):
            continue
        sideways = forward or abs(direction[1]) > 0.5
        normal = np.array([0.0, np.copysign(1.0, direction[1])]) if sideways else direction
        polygon = _clip(polygon, normal, speed * float(normal @ direction))
    return polygon


def region_lines(polygon: np.ndarray) -> np.ndarray:
    """Sides of a counter-clockwise polygon as [point, direction] constraints."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    return np.concatenate([polygon, edges / np.linalg.norm(edges, axis=1, keepdims=True)], axis=1)


class PyNHORCA(PyORCA):
    """Outputs [v, w]. Each robot has E_i = ``error_ratio`` times its radius."""

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        t_h: float = TIME_HORIZON,
        t_h_obst: float = TIME_HORIZON,
        error_ratio: float = ERROR_RATIO,
        T_maneuver: float = MANEUVER_TIME,
        w_max: float = 1.5,
        v_min: float = 0.0,
        wheel_base: float = 0.0,
        n_rays: int = 65,
        **kwargs,
    ) -> None:
        # Without the RVO2 perturbation: in full symmetry the paper always chooses the right side,
        # which is what the projection on the right leg of the cone already does.
        super().__init__(dt, v_max, t_h, t_h_obst, **{"perturbation": 0.0, **kwargs})
        self.error_ratio = float(error_ratio)
        self.T_maneuver = float(T_maneuver)
        if self.error_ratio <= 0.0 or self.T_maneuver < self.dt:
            raise ValueError("error_ratio must be positive and T_maneuver at least one step.")
        self.w_max = float(w_max)
        self.reverse = v_min < 0.0
        # L of the wheels: couples the limits of v and w. 0 = independent limits (IR-Sim).
        self.wheel_base = float(wheel_base)
        self.n_rays = int(n_rays)
        self._regions: dict[tuple[float, bool], np.ndarray] = {}

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._planned: np.ndarray | None = None  # v_H of each robot, decided in the previous step

    def current_velocities(self, measured: np.ndarray, stopped: np.ndarray) -> np.ndarray:
        """Current v_H (the v^current of the paper): the planned ones, or zero for who is stopped.

        Called once per step, before the decisions, so that all of them use the same values.
        """
        if self._planned is None or len(self._planned) != len(measured):
            self._planned = measured.copy()
        self._planned[stopped] = 0.0
        return self._planned.copy()

    def _region(self, error: float, forward: bool) -> np.ndarray:
        key = (round(error, 9), forward)
        if key not in self._regions:
            polygon = allowed_region(
                error, self.T_maneuver, self.v_max, self.w_max, self.wheel_base, self.reverse,
                forward, self.n_rays,
            )  # fmt: skip
            self._regions[key] = region_lines(polygon)
        return self._regions[key]

    def errors(
        self, positions: np.ndarray, radii: np.ndarray, obstacles: Obstacles
    ) -> np.ndarray:
        """E of each robot, in steps: r_i + r_j + E_i + E_j <= distance (Remark 4)."""
        n = len(positions)
        slack = np.full(n, np.inf)
        if n > 1:
            gaps = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
            gaps -= radii[:, None] + radii[None]
            gaps[np.arange(n), np.arange(n)] = np.inf
            slack = np.minimum(slack, gaps.min(axis=1) / 2.0)
        for centers, sizes in (
            (obstacles.circle_pos, obstacles.circle_radii),
            (obstacles.moving_pos, obstacles.moving_radii),
        ):
            if len(centers):
                gaps = np.linalg.norm(positions[:, None] - centers[None], axis=-1)
                slack = np.minimum(slack, (gaps - sizes).min(axis=1) - radii)
        points, _, nexts, _, _ = self._obstacle_edges(obstacles.polygons)
        if len(points):
            edges = points[nexts] - points
            relative = positions[:, None] - points[None]
            t = np.clip(np.sum(relative * edges, axis=-1) / np.sum(edges**2, axis=-1), 0.0, 1.0)
            gaps = np.linalg.norm(relative - t[..., None] * edges, axis=-1).min(axis=1)
            slack = np.minimum(slack, gaps - radii)
        full = self.error_ratio * radii
        steps = np.floor(E_STEPS * np.clip(slack / full, 0.0, 1.0) + 1e-9)
        return np.maximum(steps / E_STEPS, 1e-3) * full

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
        """[v, w] command of robot ``index``; ``velocities`` are the current v_H of all."""
        del commands
        errors = self.errors(positions, radii, obstacles)
        lines, num_hard = self.constraints(
            index, positions, velocities, radii + errors, obstacles, self.v_max
        )
        v_pref = self.preferred_velocity(positions[index], goals[index], len(positions))
        theta = float(thetas[index])
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, s], [-s, c]])  # rows (row vectors) from the robot to the world
        ahead = c * v_pref[0] + s * v_pref[1] >= 0.0

        velocity = np.empty(2)
        fallback = None
        for forward in (ahead, not ahead):
            region = self._region(float(errors[index]), forward)
            region = np.concatenate([region[:, :2] @ rotation, region[:, 2:] @ rotation], axis=1)
            candidate = np.empty(2)
            feasible = solve(
                np.concatenate([region, lines]), len(region) + num_hard, self.v_max, v_pref, candidate
            )
            if fallback is None:
                fallback = candidate
            velocity = candidate
            if feasible:
                break
        else:
            velocity = fallback

        if self._planned is not None:
            self._planned[index] = velocity
        speed = float(np.linalg.norm(velocity))
        if speed < 1e-9:
            return np.zeros(2)
        angle = np.arctan2(velocity[1], velocity[0]) - theta
        angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
        return optimal_control(
            speed, angle, self.T_maneuver, self.v_max, self.w_max, self.wheel_base, self.reverse
        )
