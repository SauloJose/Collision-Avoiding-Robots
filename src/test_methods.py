"""Fidelity of the methods to their authors: official code, paper equations, and known cases.

Run with ``python -m unittest src.test_methods``.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.dwa import PyDWA, curvature_distance
from src.heterca import (
    PyHeterCA,
    convergence_distance,
    crossing_interval,
    preferred_control,
    static_obstacles,
    will_collide,
)
from src.nhorca import (
    PyNHORCA,
    allowed_region,
    max_holonomic_speed,
    optimal_control,
    tracking_error,
)
from src.orca import PyORCA, polygon_edges, solve
from src.rvo import PyRVO, select_velocity
from src.scene import NO_OBSTACLES, Obstacles, angular_bias, preferred_velocity
from src.sorca import PySORCA
from src.vo import PyVO

try:
    import avocado
except ImportError:  # the C++ module is optional
    avocado = None

EMPTY = np.empty((0, 2))


def obstacles(circles=(), polygons=(), moving=()) -> Obstacles:
    """circles: (x, y, r); moving: (x, y, vx, vy, r)."""
    c = np.array(circles, dtype=np.float64).reshape(-1, 3)
    m = np.array(moving, dtype=np.float64).reshape(-1, 5)
    polygons = [np.array(p, dtype=np.float64) for p in polygons]
    return Obstacles(c[:, :2], c[:, 2], polygons, m[:, :2], m[:, 2:4], m[:, 4])


def rectangle(x, y, width, height, angle=0.0) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    corners = np.array([[-width, -height], [width, -height], [width, height], [-width, height]]) / 2
    return corners @ np.array([[c, s], [-s, c]]) + [x, y]


class FixedPreference(PyORCA):
    """ORCA with v_pref given directly (in place of the goal), to compare with the C++ code."""

    def preferred_velocity(self, position, goal, n_robots):
        return goal


@unittest.skipIf(avocado is None, "avocado module (C++) is not installed")
class ORCAReferenceTests(unittest.TestCase):
    """PyORCA against RVO2 in C++ (the one of AVOCADO, with the adaptation turned off)."""

    @staticmethod
    def cpp(positions, velocities, preferences, radii, polygons, v_max, t_h, t_h_obst):
        sim = avocado.PyRVOSimulator(0.1, 15.0, 10, t_h, t_h_obst, 0.2, v_max)
        for polygon in polygons:
            sim.addObstacle([tuple(map(float, p)) for p in polygon])
        sim.processObstacles()
        for position, velocity, radius in zip(positions, velocities, radii):
            sim.addAgent(
                tuple(map(float, position)), 15.0, 10, t_h, t_h_obst, float(radius), v_max,
                tuple(map(float, velocity)), const_alpha=0.5,
            )  # fmt: skip
        for i, preference in enumerate(preferences):
            sim.setAgentPrefVelocity(i, tuple(map(float, preference)))
        sim.doStep()
        return np.array([sim.getAgentVelocity(i) for i in range(len(positions))])

    def compare(self, trials, count, box, make_polygons, seed, allowed=0):
        rng = np.random.default_rng(seed)
        different = 0
        for _ in range(trials):
            positions = rng.uniform(-box, box, (count, 2))
            radii = rng.uniform(0.15, 0.4, count)
            velocities = rng.uniform(-1.0, 1.0, (count, 2))
            preferences = rng.uniform(-1.4, 1.4, (count, 2))
            polygons = make_polygons(rng)
            expected = self.cpp(
                positions, velocities, preferences, radii, polygons, 1.5, 2.0, 1.0
            )
            planner = FixedPreference(0.1, 1.5, 2.0, 1.0, perturbation=0.0)
            actual = planner.compute_velocities(
                positions, velocities, preferences, radii, obstacles(polygons=polygons)
            )
            different += int(np.sum(np.linalg.norm(actual - expected, axis=1) > 1e-3))
        self.assertLessEqual(different, allowed)

    def test_robots(self):
        self.compare(100, 8, 6.0, lambda rng: [], 1)

    def test_dense_robots(self):
        # The 3-D program of the C++ code uses float32 and, in overlap, may even exceed v_max.
        self.compare(100, 12, 1.5, lambda rng: [], 2, allowed=8)

    def test_polygon(self):
        self.compare(
            100, 4, 3.0,
            lambda rng: [
                rectangle(*rng.uniform(-1, 1, 2), *rng.uniform(0.5, 2.5, 2), rng.uniform(0, 3.1))
            ],
            3,
        )  # fmt: skip

    def test_non_convex_polygon(self):
        shape = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=np.float64)
        # The kd-tree of the C++ code splits edges, which sometimes adds a constraint.
        self.compare(100, 4, 3.0, lambda rng: [shape + rng.uniform(-2, 1, 2)], 5, allowed=2)

    def test_walls(self):
        walls = [rectangle(0, 4.5, 20, 1), rectangle(0, -4.5, 20, 1)]
        self.compare(100, 6, 4.0, lambda rng: walls, 6)


class ORCATests(unittest.TestCase):
    def setUp(self):
        self.planner = PyORCA(0.1, 1.5, perturbation=0.0)

    def test_preferred_velocity_without_neighbors(self):
        v = self.planner.compute_velocities(
            np.zeros((1, 2)), np.zeros((1, 2)), np.array([[6.0, 8.0]]), np.array([0.2])
        )
        np.testing.assert_allclose(v, [[0.9, 1.2]], atol=1e-9)
        # RVO2: near the goal the preferred velocity is the distance left to travel (in 1 s).
        np.testing.assert_allclose(preferred_velocity([0, 0], [0.3, 0.0], 1.5), [0.3, 0.0])

    def test_angular_bias_shrinks_with_the_team(self):
        self.assertEqual(angular_bias(0.0, 10), 0.0)
        self.assertEqual(angular_bias(0.10, 6), 0.10)  # never exceeds the base value
        self.assertAlmostEqual(angular_bias(0.10, 14), 0.10 / np.sqrt(1.4))
        self.assertEqual(angular_bias(0.10, 1000), 0.03)  # nor goes below 0.03

    def test_angular_bias_and_noise_turn_the_preferred_velocity(self):
        planner = PyORCA(0.1, 1.5, perturbation=0.0, base_bias=0.10, noise_scale=0.02)
        here, goal = np.array([0.3, -0.7]), np.array([6.0, 8.0])
        for n_robots in (6, 14, 50):
            plain = preferred_velocity(here, goal, 1.5)
            turned = planner.preferred_velocity(here, goal, n_robots)
            self.assertAlmostEqual(np.linalg.norm(turned), np.linalg.norm(plain))
            angle = np.arctan2(turned[1], turned[0]) - np.arctan2(plain[1], plain[0])
            noise = 0.02 * np.sin(here[0] * 12.9898 + here[1] * 78.233)
            self.assertAlmostEqual(angle, angular_bias(0.10, n_robots) + noise)

    def test_defaults_have_no_angular_bias(self):
        for planner in (PyORCA(), PySORCA(), PyNHORCA()):
            self.assertEqual((planner.base_bias, planner.noise_scale), (0.0, 0.0))

    def test_moving_obstacle_takes_full_responsibility(self):
        positions = np.array([[0.0, 0.0], [4.0, 0.3]])
        velocities = np.array([[1.0, 0.0], [-1.0, 0.0]])
        radii = np.array([0.2, 0.2])
        shared, _ = self.planner.constraints(0, positions, velocities, radii, NO_OBSTACLES, 1.5)
        alone, _ = self.planner.constraints(
            0, positions[:1], velocities[:1], radii[:1],
            obstacles(moving=[(4.0, 0.3, -1.0, 0.0, 0.2)]), 1.5,
        )  # fmt: skip
        # Same line, displaced by twice as much: point = v + c u, with c = 1 in place of 1/2.
        np.testing.assert_allclose(shared[0, 2:], alone[0, 2:], atol=1e-12)
        np.testing.assert_allclose(
            alone[0, :2] - velocities[0], 2.0 * (shared[0, :2] - velocities[0]), atol=1e-12
        )

    def test_static_obstacles_are_hard_constraints(self):
        world = obstacles(circles=[(1.0, 0.0, 0.5)], polygons=[rectangle(0, 2, 4, 1)])
        _, num_hard = self.planner.constraints(
            0, np.array([[0.0, 0.0], [-1.0, 0.0]]), np.zeros((2, 2)), np.array([0.2, 0.2]), world, 1.5
        )
        self.assertEqual(num_hard, 2)  # the circle and the visible edge of the polygon

    def test_touching_a_static_obstacle_only_blocks_the_way_in(self):
        world = obstacles(circles=[(0.6, 0.0, 0.5)])
        v = self.planner.compute_velocities(
            np.zeros((1, 2)), np.zeros((1, 2)), np.array([[-8.0, 0.0]]), np.array([0.2]), world
        )
        np.testing.assert_allclose(v[0], [-1.5, 0.0], atol=1e-9)

    def test_infeasible_hard_constraints_stop_the_robot(self):
        # v >= 1 to the right and v <= -1: impossible; the way out is to stop.
        lines = np.array([[1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 1.0]])
        result = np.ones(2)
        self.assertFalse(solve(lines, 2, 1.5, np.array([1.5, 0.0]), result))
        np.testing.assert_allclose(result, 0.0)

    def test_polygon_chain(self):
        points, directions, nexts, prevs, convex = polygon_edges([rectangle(0, 0, 2, 1)])
        self.assertEqual(points.shape, (4, 2))
        np.testing.assert_allclose(directions[0], [1.0, 0.0], atol=1e-12)
        np.testing.assert_array_equal(nexts, [1, 2, 3, 0])
        np.testing.assert_array_equal(prevs, [3, 0, 1, 2])
        self.assertTrue(convex.all())


class SORCATests(unittest.TestCase):
    def test_wheel_speeds_follow_equations_2_and_3(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            theta, D, L = rng.uniform(-3, 3), rng.uniform(0.1, 0.4), rng.uniform(0.2, 0.8)
            v = rng.uniform(-1, 1, 2)
            left, right = PySORCA.wheel_speeds(v, theta, D, L)
            # Derivative of the effective center p = q + D (cos, sin) with the wheels (left, right).
            speed, turn = 0.5 * (left + right), (right - left) / L
            forward = np.array([np.cos(theta), np.sin(theta)])
            side = np.array([-np.sin(theta), np.cos(theta)])
            np.testing.assert_allclose(speed * forward + D * turn * side, v, atol=1e-12)

    def test_wheels_never_saturate(self):
        """Section III-B: with D = r and L = 2r, the limit v_max / sqrt(2) fits the wheels."""
        rng = np.random.default_rng(1)
        planner = PySORCA(0.1, 1.5)
        for _ in range(200):
            n = 5
            control = planner.compute_control(
                0, rng.uniform(-2, 2, (n, 2)), rng.uniform(-3, 3, n), np.zeros((n, 2)),
                rng.uniform(-1, 1, (n, 2)), rng.uniform(-5, 5, (n, 2)), np.full(n, 0.2),
            )  # fmt: skip
            wheels = control[0] + np.array([-1.0, 1.0]) * control[1] * 0.2  # L / 2 = r
            self.assertLessEqual(float(np.abs(wheels).max()), 1.5 + 1e-6)

    def test_robot_center_reaches_its_goal(self):
        planner = PySORCA(0.1, 1.5, perturbation=0.0)
        position, theta, command = np.zeros((1, 2)), np.array([2.5]), np.zeros((1, 2))
        goal = np.array([[4.0, -2.0]])
        for _ in range(150):
            command[0] = planner.compute_control(
                0, position, theta, np.zeros((1, 2)), command, goal, np.array([0.2])
            )
            theta = theta + 0.1 * command[0, 1]
            position = position + 0.1 * command[0, 0] * np.array([[np.cos(theta[0]), np.sin(theta[0])]])
        self.assertLess(float(np.linalg.norm(position - goal)), 0.05)

    def test_effective_disc_contains_the_robot(self):
        planner = PySORCA(0.1, 1.5)
        radii = np.array([0.2, 0.3816])
        centers, _, effective, distance = planner.effective(
            np.zeros((2, 2)), np.array([0.3, -1.0]), np.zeros((2, 2)), radii
        )
        np.testing.assert_allclose(distance, radii)  # D = r
        np.testing.assert_allclose(effective, 2.0 * radii)  # R = 2r
        np.testing.assert_allclose(np.linalg.norm(centers, axis=1), radii)


class NHORCATests(unittest.TestCase):
    EPUCK = dict(E=0.01, T=0.35, v_max=0.13, w_max=4.96)  # section 5 of the paper

    def test_theorem_2_is_the_fastest_trackable_speed(self):
        for E, T, v_max, w_max in ((0.01, 0.35, 0.13, 4.96), (0.04, 0.35, 1.5, 1.5)):
            for theta in np.linspace(0.05, np.pi - 0.05, 25):
                low, high = 0.0, v_max
                for _ in range(60):
                    middle = 0.5 * (low + high)
                    control = optimal_control(middle, theta, T, v_max, w_max)
                    ok = tracking_error(middle, theta, control, max(T, theta / w_max)) <= E
                    low, high = (middle, high) if ok else (low, middle)
                self.assertAlmostEqual(low, max_holonomic_speed(theta, E, T, v_max, w_max), places=9)

    def test_region_matches_figure_3(self):
        region = allowed_region(**self.EPUCK, wheel_base=0.0525, reverse=True)
        self.assertAlmostEqual(region[:, 0].max(), 0.13)  # v_max
        self.assertTrue(0.050 < region[:, 1].max() < 0.057)  # peak of the curve E = 0.01 m

    def test_region_is_convex_and_inside_the_allowed_set(self):
        rng = np.random.default_rng(0)
        for E, T, v_max, w_max, reverse in (
            (0.01, 0.35, 0.13, 4.96, True),
            (0.04, 0.35, 1.5, 1.5, False),
            (4e-5, 0.35, 1.5, 1.5, False),
        ):
            for forward in (True, False):
                region = allowed_region(E, T, v_max, w_max, 0.0, reverse, forward)
                edges = np.roll(region, -1, axis=0) - region
                following = np.roll(edges, -1, axis=0)
                cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
                self.assertTrue((cross > -1e-9).all())
                for _ in range(300):
                    v = rng.dirichlet(np.full(len(region), 0.1)) @ region
                    speed, theta = float(np.linalg.norm(v)), float(np.arctan2(v[1], v[0]))
                    control = optimal_control(speed, theta, T, v_max, w_max, 0.0, reverse)
                    turn = min(abs(theta), np.pi - abs(theta)) if reverse else abs(theta)
                    end = max(T, turn / w_max)
                    error = max(
                        tracking_error(speed, theta, control, t) for t in np.linspace(0.1, 1, 6) * end
                    )
                    self.assertLessEqual(error, E * 1.01)
                    if not reverse:
                        self.assertGreaterEqual(control[0], 0.0)

    def test_error_shrinks_when_discs_would_overlap(self):
        planner = PyNHORCA(0.1, 1.5)
        radii = np.array([0.2, 0.2])
        far = planner.errors(np.array([[0.0, 0.0], [5.0, 0.0]]), radii, NO_OBSTACLES)
        np.testing.assert_allclose(far, 0.2 * radii)
        for gap in (0.05, 0.03, 0.0):
            near = planner.errors(np.array([[0.0, 0.0], [0.4 + gap, 0.0]]), radii, NO_OBSTACLES)
            self.assertLessEqual(near.sum(), max(gap, 1e-4))

    def test_commands_respect_robot_limits(self):
        rng = np.random.default_rng(2)
        planner = PyNHORCA(0.1, 1.5, w_max=1.5, v_min=0.0)
        for _ in range(100):
            n = 5
            control = planner.compute_control(
                0, rng.uniform(-1.5, 1.5, (n, 2)), rng.uniform(-3, 3, n), rng.uniform(-0.5, 0.5, (n, 2)),
                np.zeros((n, 2)), rng.uniform(-5, 5, (n, 2)), np.full(n, 0.2),
            )  # fmt: skip
            self.assertTrue(-1e-9 <= control[0] <= 1.5 + 1e-9)
            self.assertLessEqual(abs(control[1]), 1.5 + 1e-9)

    def test_decisions_use_the_previous_holonomic_velocities(self):
        planner = PyNHORCA(0.1, 1.5)
        measured = np.array([[0.5, 0.0], [0.0, 0.5]])
        still = np.array([False, False])
        np.testing.assert_allclose(planner.current_velocities(measured, still), measured)
        planner._planned[0] = [0.3, 0.1]
        stopped = np.array([False, True])
        np.testing.assert_allclose(
            planner.current_velocities(measured, stopped), [[0.3, 0.1], [0.0, 0.0]]
        )


def library_penalty(candidate, v_pref, vel, v_max, dt, weight, discs, lines, radius, collision):
    """Transcription of ``Agent::computeNewVelocity`` of RVO Library 1.1.1 for one candidate."""

    def to_disc(v, d, r):
        speed, det = v @ v, v[0] * d[1] - v[1] * d[0]
        discriminant = r * r * speed - det * det
        if discriminant <= 0:
            return -np.inf if collision else np.inf
        root = np.sqrt(discriminant)
        time = (v @ d + root) / speed if collision else (v @ d - root) / speed
        if time < 0:
            return -np.inf if collision else np.inf
        return time

    def to_segment(v, a, b):
        e = b - a
        D = v[0] * e[1] - v[1] * e[0]
        if D != 0:
            t = (a[0] * e[1] - a[1] * e[0]) / D
            s = (-a[0] * v[1] + a[1] * v[0]) / -D
            if t >= 0 and 0 <= s <= 1:
                return t
        return -np.inf if collision else np.inf

    shortest = np.inf
    for offset, velocity, size, reciprocal in discs:
        if collision and np.linalg.norm(offset) >= size:
            continue
        relative = 2 * candidate - vel - velocity if reciprocal else candidate - velocity
        time = to_disc(relative, offset, size)
        if collision:
            time = -np.ceil(time / dt) - candidate @ candidate / v_max**2
        shortest = min(shortest, time)
    for a, b in lines:
        normal = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * radius
        times = (
            to_disc(candidate, a, radius), to_disc(candidate, b, radius),
            to_segment(candidate, a + normal, b + normal), to_segment(candidate, a - normal, b - normal),
        )  # fmt: skip
        t = np.clip(-(a @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        if collision:
            if np.linalg.norm(a + t * (b - a)) >= radius:
                continue
            time = -np.ceil(max(times) / dt) - candidate @ candidate / v_max**2
        else:
            time = min(times)
        shortest = min(shortest, time)
    deviation = 0.0 if collision else np.linalg.norm(candidate - v_pref)
    return (weight / shortest if shortest != 0 else np.inf) + deviation


class RVOTests(unittest.TestCase):
    def test_chosen_velocity_has_the_lowest_library_penalty(self):
        rng = np.random.default_rng(0)
        for trial in range(150):
            n = int(rng.integers(1, 7))
            offsets = rng.uniform(-3, 3, (n, 2))
            if trial % 5 == 0:
                offsets[0] = rng.uniform(-0.2, 0.2, 2)  # in contact
            velocities = rng.uniform(-1.5, 1.5, (n, 2))
            sizes = rng.uniform(0.3, 0.6, n)
            reciprocal = rng.random(n) < 0.7
            segments = rng.uniform(-4, 4, (int(rng.integers(0, 3)), 4))
            candidates = rng.uniform(-1.0, 1.0, (40, 2))
            v_pref, vel = rng.uniform(-1, 1, 2), rng.uniform(-1, 1, 2)
            discs = list(zip(offsets, velocities, sizes, reciprocal))
            lines = [(s[:2], s[2:]) for s in segments]

            def distance(a, b):
                t = np.clip(-(a @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
                return np.linalg.norm(a + t * (b - a))

            collision = bool(
                np.any(np.linalg.norm(offsets, axis=1) < sizes)
                or any(distance(a, b) < 0.2 for a, b in lines)
            )
            expected = [
                library_penalty(c, v_pref, vel, 1.5, 0.1, 7.5, discs, lines, 0.2, collision)
                for c in candidates
            ]
            result = np.empty(2)
            penalty = select_velocity(
                candidates, v_pref, vel, 1.5, 0.1, 7.5, offsets, velocities, sizes, reciprocal,
                segments, 0.2, np.inf, 100, result,
            )  # fmt: skip
            self.assertAlmostEqual(penalty, min(expected), places=9)

    def test_reciprocal_velocity_obstacle_has_the_averaged_apex(self):
        """Definition 5: 2v' - v_A in the VO of B is equivalent to the cone with apex (v_A + v_B) / 2."""
        planner = PyRVO(0.1, 1.5)
        positions = np.array([[0.0, 0.0], [3.0, 0.0]])
        velocities = np.array([[1.0, 0.0], [-1.0, 0.0]])
        _, _, sizes, reciprocal, _, _ = planner.neighborhood(
            0, positions, velocities, np.array([0.2, 0.2]), NO_OBSTACLES
        )
        self.assertTrue(reciprocal.all())
        np.testing.assert_allclose(sizes, 0.4)

    def test_obstacles_are_seen_as_plain_velocity_obstacles(self):
        world = obstacles([(2, 0, 0.5)], [rectangle(0, 3, 1, 1)], [(1, 1, 0.2, 0, 0.15)])
        _, _, sizes, reciprocal, segments, _ = PyRVO(0.1, 1.5).neighborhood(
            0, np.zeros((1, 2)), np.zeros((1, 2)), np.array([0.2]), world
        )
        self.assertFalse(reciprocal.any())
        np.testing.assert_allclose(sizes, [0.7, 0.35])
        self.assertEqual(len(segments), 4)

    def test_null_preferred_velocity_at_the_goal(self):
        planner = PyRVO(0.1, 1.5, goal_tolerance=0.2)
        np.testing.assert_allclose(planner.preferred_velocity(np.zeros(2), np.array([0.1, 0.0])), 0.0)
        np.testing.assert_allclose(
            planner.preferred_velocity(np.zeros(2), np.array([3.0, 0.0])), [1.5, 0.0]
        )

    def test_candidates_are_250_velocities_inside_the_disc(self):
        planner = PyRVO(0.1, 1.5)
        v_pref = np.array([1.0, 0.5])
        candidates = planner.candidates(v_pref)
        self.assertEqual(candidates.shape, (250, 2))
        np.testing.assert_allclose(candidates[0], v_pref)
        self.assertLessEqual(float(np.linalg.norm(candidates, axis=1).max()), 1.5 + 1e-12)
        planner.reset(7)
        first = planner.candidates(v_pref)
        planner.reset(7)
        np.testing.assert_allclose(planner.candidates(v_pref), first)

    def test_robot_avoids_a_circle_in_the_way(self):
        planner = PyRVO(0.1, 1.5)
        world = obstacles([(2.0, 0.05, 0.4)])
        position, velocity, clearance = np.zeros((1, 2)), np.zeros((1, 2)), np.inf
        goal = np.array([[5.0, 0.0]])
        for _ in range(120):
            velocity = planner.compute_velocities(position, velocity, goal, np.array([0.2]), world)
            position = position + 0.1 * velocity
            clearance = min(clearance, float(np.linalg.norm(position[0] - [2.0, 0.05])) - 0.6)
        self.assertGreater(clearance, 0.0)
        self.assertLess(float(np.linalg.norm(position - goal)), 0.3)


class VOTests(unittest.TestCase):
    def one(self, world=NO_OBSTACLES, others=(), goal=(6.0, 0.0), **parameters):
        others = np.array(others, dtype=np.float64).reshape(-1, 4)
        planner = PyVO(0.1, 1.5, **parameters)
        return planner.compute_velocity(
            0,
            np.concatenate([[[0.0, 0.0]], others[:, :2]]),
            np.concatenate([[[0.0, 0.0]], others[:, 2:]]),
            np.tile(np.array(goal, dtype=np.float64), (1 + len(others), 1)),
            np.full(1 + len(others), 0.2),
            world,
        )

    def test_free_way_goes_straight_at_full_speed(self):
        np.testing.assert_allclose(self.one(), [1.5, 0.0], atol=1e-9)

    def test_mv_keeps_full_speed_and_turns_the_least(self):
        velocity = self.one(obstacles([(2.0, 0.0, 0.4)]))
        self.assertAlmostEqual(float(np.linalg.norm(velocity)), 1.5)
        angle = abs(float(np.arctan2(velocity[1], velocity[0])))
        needed = float(np.arcsin(0.6 / 2.0))
        self.assertTrue(needed - 1e-9 <= angle <= needed + np.deg2rad(2.0))

    def test_tg_slows_down_on_the_line_to_the_goal(self):
        velocity = self.one(obstacles([(2.0, 0.0, 0.4)]), heuristic="TG", t_h=5.0)
        self.assertAlmostEqual(float(velocity[1]), 0.0)
        # The collision (at 1.4 m) is only non-imminent below 1.4 / 5 m/s.
        self.assertTrue(0.0 < velocity[0] <= 1.4 / 5.0)

    def test_collision_beyond_the_horizon_is_not_an_obstacle(self):
        np.testing.assert_allclose(
            self.one(obstacles([(4.0, 0.0, 0.4)]), t_h=2.0), [1.5, 0.0], atol=1e-9
        )

    def test_other_robot_is_a_moving_obstacle_without_reciprocity(self):
        velocity = self.one(others=[(3.0, 0.0, -1.5, 0.0)])
        relative = velocity - [-1.5, 0.0]
        miss = abs(relative[0] * 0.0 - relative[1] * 3.0) / np.linalg.norm(relative)
        self.assertGreaterEqual(miss, 0.4 - 1e-9)  # on its own, it already avoids the whole collision

    def test_reachable_velocities_respect_the_acceleration(self):
        velocity = self.one(a_max=2.0)
        self.assertLessEqual(float(np.linalg.norm(velocity)), 0.2 + 1e-9)

    def test_unknown_heuristic_is_rejected(self):
        with self.assertRaises(ValueError):
            PyVO(heuristic="XX")


class DWATests(unittest.TestCase):
    def test_curvature_distance_matches_a_simulated_arc(self):
        rng = np.random.default_rng(0)
        for _ in range(150):
            discs = np.concatenate([rng.uniform(-3, 3, (2, 2)), rng.uniform(0.1, 0.5, (2, 1))], axis=1)
            a, b = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
            segments = np.concatenate([a, b])[None]
            v, w = rng.uniform(0.2, 1.5), rng.uniform(-1.5, 1.5)
            radius = 0.25

            def clearance(p):
                t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
                return min(
                    np.linalg.norm(p - a - t * (b - a)) - radius,
                    *(np.linalg.norm(p - d[:2]) - d[2] - radius for d in discs),
                )

            if clearance(np.zeros(2)) <= 0.01:
                continue
            length = min(5.0, 2.0 * np.pi * v / max(abs(w), 1e-9))
            arc = np.arange(0.0, length, 0.002)
            angle = arc * w / v
            points = np.stack([v / w * np.sin(angle), v / w * (1 - np.cos(angle))], axis=1)
            hits = [s for s, p in zip(arc, points) if clearance(p) <= 0.0]
            expected = hits[0] if hits else 5.0
            actual = curvature_distance(v, w, discs, segments, radius, 5.0)
            grazing = hits and min(clearance(p) for p in points) > -0.002
            if not grazing:
                self.assertAlmostEqual(actual, expected, delta=0.01)

    def drive(self, world, goal, dt=0.25, radius=0.27, limit=240, **parameters):
        """Simulates a robot with the limits of RHINO (section 5.4 of the paper)."""
        planner = PyDWA(
            dt, 0.95, np.deg2rad(90.0), goal_tolerance=0.3, **parameters
        )
        position, theta, command = np.zeros((1, 2)), np.zeros(1), np.zeros((1, 2))
        speeds, clearance = [], np.inf
        for _ in range(limit):
            command[0] = planner.compute_control(
                0, position, theta, np.zeros((1, 2)), command, np.array([goal]), np.array([radius]), world
            )
            for _ in range(10):
                heading = np.array([[np.cos(theta[0]), np.sin(theta[0])]])
                position = position + dt / 10 * command[0, 0] * heading
                theta = theta + dt / 10 * command[0, 1]
                gaps = np.linalg.norm(world.circle_pos - position[0], axis=1) - world.circle_radii
                clearance = min(clearance, float(np.min(gaps, initial=np.inf)) - radius)
            speeds.append(command[0, 0])
            if np.linalg.norm(position[0] - goal) <= 0.3:
                return True, clearance, float(np.mean(speeds)), command[0, 0]
        return False, clearance, float(np.mean(speeds)), command[0, 0]

    def test_reproduces_the_corridor_experiments(self):
        """Figs. 21 and 22: averages of 0.72 and 0.65 m/s in the paper."""

        def walls(low, high):
            return [
                rectangle(6.5, high + 0.25, 19, 0.5), rectangle(6.5, low - 0.25, 19, 0.5)
            ]  # fmt: skip

        person = obstacles([(5.1, 0.0, 0.25)], walls(-1.45, 1.83))
        arrived, clearance, speed, _ = self.drive(person, (12.9, 0.1))
        self.assertTrue(arrived and clearance > 0.0)
        self.assertTrue(0.6 < speed < 0.9, speed)

        people = [(3.04, 0.29, 0.22), (5.43, -0.11, 0.22), (6.75, 1.32, 0.22), (8.18, 0.43, 0.22)]
        door = rectangle(8.04, -0.93, 0.08, 0.5)
        crowd = obstacles(people, [*walls(-1.18, 1.96), door])
        arrived, clearance, speed, _ = self.drive(crowd, (11.75, 1.07))
        self.assertTrue(arrived and clearance > 0.0)
        self.assertTrue(0.5 < speed < 0.8, speed)

    def test_brakes_before_the_goal(self):
        arrived, _, _, final_speed = self.drive(NO_OBSTACLES, (6.0, 1.0))
        self.assertTrue(arrived)
        self.assertLess(final_speed, 0.6)

    def test_window_follows_the_accelerations(self):
        planner = PyDWA(0.1, 1.5, 1.5)
        linear, angular = planner.window(np.array([1.0, 0.5]))
        np.testing.assert_allclose([linear[0], linear[-1]], [0.95, 1.05])
        delta = 0.1 * np.deg2rad(60.0)
        np.testing.assert_allclose([angular[0], angular[-1]], [0.5 - delta, 0.5 + delta])

    def test_weights_are_the_authors(self):
        np.testing.assert_allclose(PyDWA().weights, [0.8, 0.1, 0.1])

    def test_reverse_is_rejected(self):
        with self.assertRaises(ValueError):
            PyDWA(0.1, 1.5, 1.5, v_min=-0.5)

    def test_rotates_away_when_translation_is_not_admissible(self):
        planner = PyDWA(0.1, 1.5, 1.5)
        world = obstacles([(0.5, 0.1, 0.3)])  # in contact, ahead and to the left
        control = planner.compute_control(
            0, np.zeros((1, 2)), np.zeros(1), np.zeros((1, 2)), np.zeros((1, 2)),
            np.array([[5.0, 0.0]]), np.array([0.22]), world,
        )  # fmt: skip
        self.assertEqual(control[0], 0.0)
        self.assertLess(control[1], 0.0)  # turns to the right, away from the obstacle


@unittest.skipIf(avocado is None, "avocado module (C++) is not installed")
class AVOCADOTests(unittest.TestCase):
    @staticmethod
    def planner(**parameters):
        from src.avocado import PyAVOCADO

        return PyAVOCADO(0.1, 1.0, **parameters)

    def test_table_1_and_adaptation_are_the_defaults(self):
        planner = self.planner()
        self.assertGreater(planner.const_alpha, 1.0)  # below 1 it would be ORCA with a fixed share
        self.assertEqual(
            planner.opinion,
            {"a": 0.3, "b": 0.0, "c": 0.7, "d": 2.0, "kappa": 14.15, "epsilon": 3.22, "delta": 0.57},
        )
        self.assertEqual(
            (planner.neighbor_dist, planner.max_neighbors, planner.time_horizon), (2.5, 15, 2.5)
        )

    def test_opinion_falls_against_a_blind_agent_and_rises_against_a_cooperative_one(self):
        def final_opinion(cooperative):
            planner = self.planner(max_noise=0.0)
            positions = np.array([[-2.0, 0.02], [2.0, -0.02]])
            velocities = np.array([[1.0, 0.0], [-1.0, 0.0]])
            goals = -positions
            history = []
            for _ in range(30):
                new = planner.compute_velocities(positions, velocities, goals, np.array([0.2, 0.2]))
                history.append(planner.cooperation(0, 1))
                velocities = new if cooperative else np.stack([new[0], [-1.0, 0.0]])
                positions = positions + 0.1 * velocities
            return min(history), max(history)

        blind, cooperative = final_opinion(False), final_opinion(True)
        self.assertLess(blind[0], cooperative[0])

    def test_angular_bias_and_noise_turn_the_preferred_velocity(self):
        # A robot alone executes its own preferred velocity.
        def angles(seed):
            planner = self.planner(base_bias=0.15, noise_scale=0.02, max_noise=0.0)
            planner.reset(seed)
            args = (np.zeros((1, 2)), np.zeros((1, 2)), np.array([[8.0, 0.0]]), np.array([0.2]))
            velocities = [planner.compute_velocities(*args)[0] for _ in range(20)]
            return np.array([np.arctan2(v[1], v[0]) for v in velocities])

        values = angles(1)
        self.assertTrue((np.abs(values - 0.15) <= 0.02 + 1e-6).all())
        self.assertGreater(values.std(), 0.0)
        np.testing.assert_array_equal(values, angles(1))  # the noise follows the seed of the episode
        self.assertFalse(np.array_equal(values, angles(2)))

    def test_fixed_half_responsibility_is_plain_orca(self):
        rng = np.random.default_rng(0)
        planner = self.planner(
            const_alpha=0.5, neighbor_dist=15.0, max_neighbors=10, time_horizon=2.0, max_noise=0.0
        )
        orca = PyORCA(0.1, 1.0, 2.0, 2.5, perturbation=0.0)
        for _ in range(20):
            positions, goals = rng.uniform(-4, 4, (6, 2)), rng.uniform(-6, 6, (6, 2))
            velocities, radii = rng.uniform(-0.5, 0.5, (6, 2)), np.full(6, 0.2)
            planner.reset()
            np.testing.assert_allclose(
                planner.compute_velocities(positions, velocities, goals, radii),
                orca.compute_velocities(positions, velocities, goals, radii),
                atol=2e-3,
            )

    def test_static_circle_polygon_contains_the_disc(self):
        from src.avocado import circle_polygon

        polygon = circle_polygon(np.array([1.0, 2.0]), 0.5)
        edges = np.roll(polygon, -1, axis=0) - polygon
        toward = np.array([1.0, 2.0]) - polygon
        distance = (edges[:, 0] * toward[:, 1] - edges[:, 1] * toward[:, 0]) / np.linalg.norm(
            edges, axis=1
        )
        np.testing.assert_allclose(distance, 0.5)  # positive: counter-clockwise and tangent to the disc

    def test_each_observer_can_have_its_own_world(self):
        planner = self.planner(max_noise=0.0)
        positions = np.array([[-2.0, 0.0], [2.0, 0.1]])
        args = (np.zeros((2, 2)), -positions, np.array([0.2, 0.2]))
        joint = planner.compute_velocities(positions, *args)
        planner.reset()
        own = np.stack([planner.compute_velocity(i, positions, *args) for i in range(2)])
        np.testing.assert_allclose(joint, own, atol=1e-6)


@unittest.skipIf(avocado is None, "avocado module (C++) is not installed")
class DDAVOCADOTests(unittest.TestCase):
    @staticmethod
    def planner(**parameters):
        from src.ddavocado import PyDDAVOCADO

        return PyDDAVOCADO(0.1, 1.5, **parameters)

    @staticmethod
    def scene(rng, n=6):
        positions = rng.uniform(-2.5, 2.5, (n, 2))
        thetas = rng.uniform(-np.pi, np.pi, n)
        speeds = rng.uniform(0.0, 1.0, n)[:, None]
        velocities = speeds * np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
        commands = np.concatenate([speeds, np.zeros((n, 1))], axis=1)
        goals = rng.uniform(-6.0, 6.0, (n, 2))
        return positions, thetas, velocities, commands, goals, np.full(n, 0.22)

    def test_values_are_the_authors(self):
        planner = self.planner()
        self.assertEqual((planner.error_max, planner.T_maneuver), (0.1, 0.35))  # section 5.4
        self.assertEqual((planner.base_bias, planner.noise_scale), (0.0, 0.0))
        self.assertGreater(planner.const_alpha, 1.0)
        self.assertEqual(
            (planner.neighbor_dist, planner.max_neighbors, planner.time_horizon), (2.5, 15, 2.5)
        )

    def test_equation_11_is_the_error_of_the_simulated_robot(self):
        from src.ddavocado import tracking_errors

        rng = np.random.default_rng(0)
        for T, v_max, w_max, base in ((0.35, 1.5, 1.5, 0.0), (0.35, 0.65, np.pi, 0.23)):
            for _ in range(300):
                speed, theta = rng.uniform(0.01, v_max), rng.uniform(-np.pi, np.pi) * 0.99
                control = optimal_control(speed, theta, T, v_max, w_max, base)
                if control[0] < 0.0:  # the wheels cannot turn that much in T
                    continue
                end = max(T, abs(theta) / w_max)
                expected = tracking_error(speed, theta, control, end)
                v = speed * np.array([np.cos(theta), np.sin(theta)])
                error = tracking_errors(v[:1], v[1:], T, v_max, w_max, base)
                self.assertAlmostEqual(float(error[0]), expected, places=6)

    def test_admissible_set_matches_figure_2(self):
        # Points of the border of S_AHV (error of 0.03 m) read in the figure. Its caption says
        # v_max = 0.15 m/s, but the border is the one of 0.13 m/s, the e-puck of NH-ORCA.
        from src.ddavocado import tracking_errors

        x, y = np.array([0.0, 0.06, 0.164, 0.2]), np.array([0.092, 0.108, 0.072, 0.034])
        error = tracking_errors(x, y, 0.35, 0.13, 4.96, 0.0525, reverse=True)
        np.testing.assert_allclose(error, 0.03, atol=1e-3)
        error = tracking_errors(x, y, 0.35, 0.15, 4.96, 0.0525, reverse=True)
        self.assertTrue((error < 0.028).all())

    def test_rectangle_is_the_largest_one_inside_the_admissible_set(self):
        from src.ddavocado import admissible_rectangle, tracking_errors

        rng = np.random.default_rng(1)
        for error_max, v_max, w_max, base, reverse in (
            (0.1, 1.5, 1.5, 0.0, False),
            (0.1, 0.65, np.pi, 0.23, True),
            (0.03, 0.13, 4.96, 0.0525, True),
        ):
            limits = (0.35, v_max, w_max, base, reverse)
            back, front, side = admissible_rectangle(error_max, *limits)
            self.assertTrue(back >= 0.0 and front > 0.0 and side > 0.0)
            x, y = rng.uniform(-back, front, 4000), rng.uniform(-side, side, 4000)
            self.assertTrue((tracking_errors(x, y, *limits) <= error_max * 1.02).all())
            areas = []
            for _ in range(400):  # no other rectangle of the same kind is larger
                f = rng.uniform(0.0, v_max + error_max / 0.35)
                b = f if reverse else rng.uniform(0.0, f)
                s = rng.uniform(0.0, v_max)
                gx, gy = np.meshgrid(np.linspace(-b, f, 41), np.linspace(-s, s, 41))
                if (tracking_errors(gx, gy, *limits) <= error_max).all():
                    areas.append((f + b) * 2.0 * s)
            self.assertLessEqual(max(areas, default=0.0), (front + back) * 2.0 * side * 1.05)

    def test_half_planes_have_the_radii_of_equation_15(self):
        # With a fixed share the library is ORCA, so its half-planes are known.
        rng = np.random.default_rng(2)
        planner = self.planner(const_alpha=0.5, max_noise=0.0, neighbor_dist=15.0)
        orca = PyORCA(0.1, 1.5, 2.5, 2.5, 15.0, 15, perturbation=0.0)
        for _ in range(10):
            positions, thetas, velocities, commands, goals, radii = self.scene(rng)
            planner.reset()
            planner.compute_controls(positions, thetas, velocities, commands, goals, radii)
            for i in range(len(positions)):
                lines, static = planner._constraints(planner._sims[-1], i)
                expected, _ = orca.constraints(
                    i, positions, velocities, radii + 0.1, NO_OBSTACLES, 1.5
                )
                self.assertEqual(static, 0)
                np.testing.assert_allclose(lines, expected, atol=1e-3)

    def test_without_the_rectangle_the_solution_is_the_one_of_the_library(self):
        # Same half-planes, static ones first, and same linear programs.
        rng = np.random.default_rng(3)
        world = obstacles([(1.0, 1.0, 0.3)], [rectangle(-1.5, 0.5, 1.0, 0.6)], [(0, -2, 0.3, 0, 0.2)])
        compared = 0
        for world in (NO_OBSTACLES, world):
            planner = self.planner(max_noise=0.0)
            positions, thetas, velocities, commands, goals, radii = self.scene(rng)
            for _ in range(15):
                planner.compute_controls(positions, thetas, velocities, commands, goals, radii, world)
                sim = planner._sims[-1]
                for i in range(len(positions)):
                    lines, static = planner._constraints(sim, i)
                    result, v_pref = np.empty(2), np.array(sim.getAgentPrefVelocity(i))
                    if solve(lines, static, 1.5, v_pref, result):
                        np.testing.assert_allclose(result, sim.getAgentVelocity(i), atol=2e-3)
                        compared += 1
                velocities = np.clip(velocities + rng.normal(0.0, 0.05, velocities.shape), -1.0, 1.0)
                positions = positions + 0.02 * velocities
        self.assertGreater(compared, 60)

    def test_commands_respect_the_limits_of_the_robot(self):
        rng = np.random.default_rng(4)
        planner = self.planner(max_noise=0.0)
        for _ in range(30):
            planner.reset()
            controls = planner.compute_controls(*self.scene(rng))
            self.assertTrue((controls[:, 0] >= -1e-9).all() and (controls[:, 0] <= 1.5 + 1e-9).all())
            self.assertTrue((np.abs(controls[:, 1]) <= 1.5 + 1e-9).all())

    def test_each_observer_can_have_its_own_world(self):
        planner = self.planner(max_noise=0.0)
        scene = self.scene(np.random.default_rng(5))
        joint = planner.compute_controls(*scene)
        planner.reset()
        own = np.stack([planner.compute_control(i, *scene) for i in range(len(joint))])
        np.testing.assert_allclose(joint, own, atol=1e-6)

    def test_cooperative_circle_has_no_collisions(self):
        """Scenario E5 of the article: 10 agents, 0.5 m/s, 2.5 rad/s, collision rate of 0%."""
        from src.ddavocado import PyDDAVOCADO

        planner = PyDDAVOCADO(
            0.05, 0.5, 2.5, v_min=-0.5, error_max=0.03, wheel_base=0.23, max_noise=0.0
        )
        angles = 2.0 * np.pi * np.arange(10) / 10
        circle = 1.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        for seed in range(3):
            rng = np.random.default_rng(seed)
            planner.reset()
            positions = circle + rng.uniform(-0.02, 0.02, (10, 2))
            goals, velocities = circle[rng.permutation(10)], np.zeros((10, 2))
            thetas = np.arctan2(*(goals - positions)[:, ::-1].T)
            arrived, slack = np.zeros(10, dtype=bool), np.inf
            for _ in range(600):
                controls = planner.compute_controls(
                    positions, thetas, velocities, None, goals, np.full(10, 0.2)
                )
                controls[arrived] = 0.0
                thetas = thetas + 0.05 * controls[:, 1]
                velocities = controls[:, :1] * np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
                positions = positions + 0.05 * velocities
                arrived |= np.linalg.norm(positions - goals, axis=1) < 0.1
                gaps = np.linalg.norm(positions[:, None] - positions[None], axis=-1) + np.eye(10)
                slack = min(slack, gaps.min() - 0.4)
            self.assertTrue(arrived.all())
            self.assertGreater(slack, 0.0)  # it uses part of the 2 error_max of the discs
            self.assertLess(slack, 2.0 * 0.03)

    def test_opinions_are_updated_once_per_step_for_the_team(self):
        from src.adapter import IRSimAdapter

        class Counter(type(self.planner())):
            steps = 0

            def _step(self, *args):
                self.steps += 1
                return super()._step(*args)

        planner = Counter(0.1, 1.5)
        adapter = IRSimAdapter(planner)
        from src.bench.benchmark import resolve_scenario
        from src.gymnasium_env import IRSimGymEnv

        env = IRSimGymEnv(resolve_scenario("NO_NH_R6_env0"), seed=0)
        self.addCleanup(env.close)
        adapter.reset(0)
        adapter.act(env.sim)
        self.assertEqual(planner.steps, 1)


class HeterCATests(unittest.TestCase):
    RADIUS = 0.2

    def planner(self, **parameters):
        return PyHeterCA(0.1, **parameters)

    def command(self, planner, positions, thetas, speeds, goal=(6.0, 0.0), radii=None):
        positions = np.array(positions, dtype=np.float64)
        commands = np.stack([np.array(speeds, dtype=np.float64), np.zeros(len(speeds))], axis=1)
        radii = np.full(len(positions), self.RADIUS) if radii is None else np.array(radii)
        goals = np.tile(np.array(goal, dtype=np.float64), (len(positions), 1))
        return planner.compute_control(
            0, positions, np.array(thetas, dtype=np.float64), np.zeros_like(positions), commands,
            goals, radii,
        )  # fmt: skip

    def scan(self, planner, circles=(), theta=0.0):
        circles = np.array(circles, dtype=np.float64).reshape(-1, 3)
        planner.scans = planner.lidar.scan(np.zeros(2), theta, circles, np.empty((0, 2, 2)))[None]

    def test_values_are_the_authors(self):
        planner = self.planner()
        self.assertEqual((planner.fov_depth, planner.n_sep, planner.delta), (1.2, 4, np.pi / 2))
        self.assertAlmostEqual(np.rad2deg(2.0 * planner.half_fov), 220.0)
        self.assertEqual((planner.position_error, planner.range_error), (0.0004, -0.01))
        self.assertEqual((planner.lidar.num_beams, planner.lidar.max_range), (221, 3.5))
        np.testing.assert_allclose(np.diff(planner.lidar.relative_angles), np.deg2rad(1.0))

    def test_equation_1(self):
        np.testing.assert_allclose(preferred_control(5.0, 0.3, 1.5, 1.0, 0.1), [1.5, 0.3])
        np.testing.assert_allclose(preferred_control(0.6, 0.3, 1.5, 1.0, 0.1), [0.75, 0.3])
        self.assertEqual(preferred_control(0.05, 0.0, 1.5, 1.0, 0.1)[0], 0.0)

    def test_final_mode_distance_satisfies_equation_38(self):
        for v_max, w_max in ((1.5, 1.5), (0.45, 2.84), (0.5, 1.82)):
            d_max = convergence_distance(v_max, w_max)
            w = min(np.pi / 2.0, w_max)
            for d in np.linspace(0.15, d_max, 10):
                self.assertLess(preferred_control(d, 0.0, v_max, d_max, 0.1)[0] / w, d)

    def test_intervals_of_equation_5(self):
        np.testing.assert_allclose(crossing_interval(3.0, 0.5, 2.0), (1.25, 1.75))
        np.testing.assert_allclose(crossing_interval(0.2, 0.5, 1.0), (0.0, 0.7))
        self.assertIsNone(crossing_interval(-1.0, 0.5, 1.0))  # it already passed
        self.assertEqual(crossing_interval(0.1, 0.5, 0.0), (0.0, np.inf))  # still, on the crossing
        self.assertIsNone(crossing_interval(0.6, 0.5, 0.0))

    def test_condition_of_collision(self):
        def predicted(x, y, theta, speed_a=1.0, speed_b=1.0):
            relative = np.array([x, y], dtype=np.float64)
            return will_collide(
                relative, 0.0, theta, speed_a, speed_b, 0.2, 0.2, 0.0004, np.deg2rad(1.0)
            )

        self.assertTrue(predicted(1.0, -1.0, np.pi / 2))  # both reach the crossing together
        self.assertFalse(predicted(1.0, -1.0, np.pi / 2, 1.0, 0.2))  # the other one comes later
        self.assertFalse(predicted(1.0, 1.0, np.pi / 2))  # it moves away from the path
        self.assertTrue(predicted(1.0, 0.39, np.pi))  # parallel and opposite, r_a + r_b = 0.4
        self.assertTrue(predicted(1.0, 0.4005, np.pi))  # Equation 7 enlarges the radii
        self.assertFalse(predicted(1.0, 0.42, np.pi))
        self.assertFalse(predicted(1.0, -0.42, 0.0))

    def test_intersection_condition_never_misses_a_real_collision(self):
        # Constant velocities: if the discs meet, the condition must have predicted it.
        rng = np.random.default_rng(0)
        missed = predicted = 0
        for _ in range(2000):
            relative = rng.uniform(-3.0, 3.0, 2)
            theta_b = rng.uniform(-np.pi, np.pi)
            speed_a, speed_b = rng.uniform(0.2, 1.5, 2)
            if np.linalg.norm(relative) <= 0.4 or abs(np.sin(theta_b)) < 0.05:
                continue
            v = np.array([np.cos(theta_b), np.sin(theta_b)]) * speed_b - [speed_a, 0.0]
            t = np.linspace(0.0, 12.0, 1201)
            meets = np.linalg.norm(relative + t[:, None] * v, axis=1).min() < 0.4
            said = will_collide(relative, 0.0, theta_b, speed_a, speed_b, 0.2, 0.2, 0.0, 0.01)
            missed += meets and not said
            predicted += said
        self.assertGreater(predicted, 100)
        self.assertEqual(missed, 0)

    def test_algorithm_3_estimates_distance_angle_and_size(self):
        planner = self.planner()
        self.scan(planner, [(0.8 * np.cos(0.5), 0.8 * np.sin(0.5), 0.25)])
        ((distance, angle, radius),) = planner.obstacles_ahead(0, None, None, None)
        self.assertAlmostEqual(angle, 0.5, delta=np.deg2rad(1.0))
        self.assertTrue(0.54 < distance < 0.70)  # mean of the readings, minus 1 cm
        self.assertTrue(0.15 < radius < 0.25)
        self.scan(planner, [(1.5, 0.0, 0.2)])  # beyond the depth of the field of view
        self.assertEqual(planner.obstacles_ahead(0, None, None, None), [])

    def test_algorithm_3_separates_with_n_sep_beams(self):
        angles = np.deg2rad(np.arange(-110.0, 111.0))
        for gap, count in ((3, 1), (4, 2)):
            ranges = np.full(221, 3.5)
            ranges[100:110] = 1.0
            ranges[110 + gap : 120 + gap] = 1.0
            found = static_obstacles(ranges, angles, 1.2, 4, np.deg2rad(1.0), -0.01)
            self.assertEqual(len(found), count)
        ranges = np.full(221, 3.5)
        ranges[-10:] = 1.0  # cut by the edge of the field of view
        self.assertEqual(
            len(static_obstacles(ranges, angles, 1.2, 4, np.deg2rad(1.0), -0.01)), 1
        )

    def test_equations_13_and_14_turn_right_and_slow_down(self):
        planner = self.planner(w_max=100.0)
        r_star = self.RADIUS + np.sqrt(2.0) * 0.0004
        for distance in (1.0, 0.6):
            v, w = self.command(planner, [(0, 0), (distance, 0)], [0, np.pi], [1.5, 1.5])
            gain = (self.RADIUS + r_star) / distance
            self.assertAlmostEqual(v, (1.0 - gain) * 1.5)
            self.assertAlmostEqual(w, gain / 0.5 * (0.0 - np.pi / 2.0))
            self.assertLess(w, 0.0)  # clockwise: to the right
        # In contact the linear velocity is null.
        self.assertEqual(self.command(planner, [(0, 0), (0.4, 0)], [0, np.pi], [1.5, 1.5])[0], 0.0)

    def test_equation_15_takes_the_smaller_turn(self):
        planner = self.planner(w_max=100.0)
        for y, sign in ((0.3, -1.0), (-0.3, 1.0), (0.0, -1.0)):
            self.scan(planner, [(0.8, y, 0.2)])
            _, w = self.command(planner, [(0, 0)], [0], [1.5])
            self.assertEqual(np.sign(w), sign)

    def test_algorithm_4_tells_an_obstacle_from_the_robot_itself(self):
        planner = self.planner()
        robots = [(1.0, 0.0, 0.2)]
        same, other = [(0.8, 0.05, 0.15)], [(0.8, 1.0, 0.15)]
        avoided_robot = planner.avoidance_control(robots, [], 1.5, 0.2)
        np.testing.assert_allclose(planner.avoidance_control(robots, same, 1.5, 0.2), avoided_robot)
        np.testing.assert_allclose(
            planner.avoidance_control(robots, other, 1.5, 0.2),
            planner.avoidance_control([], other, 1.5, 0.2),
        )
        farther = [(1.1, 1.0, 0.15)]
        np.testing.assert_allclose(
            planner.avoidance_control(robots, farther, 1.5, 0.2), avoided_robot
        )

    def test_nearest_robot_or_the_right_most_one(self):
        robots = [(0.7, 0.4, 0.2), (1.0, -0.5, 0.2)]
        nearest = self.planner().avoidance_control(robots, [], 1.5, 0.2)
        right = self.planner(rightmost=True).avoidance_control(robots, [], 1.5, 0.2)
        np.testing.assert_allclose(nearest, self.planner().avoidance_control(robots[:1], [], 1.5, 0.2))
        np.testing.assert_allclose(right, self.planner().avoidance_control(robots[1:], [], 1.5, 0.2))

    def test_only_the_field_of_view_is_considered(self):
        planner = self.planner()
        for position, speed in (((1.3, 0.0), 1.5), ((-0.8, 0.0), 1.5)):
            command = self.command(planner, [(0, 0), position], [0, np.pi], [1.5, speed])
            np.testing.assert_allclose(command, [1.5, 0.0], atol=1e-12)

    def test_final_mode_ignores_what_is_around(self):
        # Line 8 of Algorithm 1.
        planner = self.planner()
        self.scan(planner, [(0.5, 0.0, 0.2)])
        command = self.command(
            planner, [(0, 0), (0.5, 0)], [0, np.pi], [1.5, 1.5], goal=(0.9, 0.0)
        )
        np.testing.assert_allclose(command, [1.5 * 0.8, 0.0], atol=1e-12)

    def test_readings_of_the_robots_can_be_discarded(self):
        for ignore, expected in ((False, 2), (True, 1)):
            planner = self.planner(ignore_robots=ignore)
            self.scan(planner, [(0.8, 0.0, 0.2), (0.0, 0.9, 0.2)])
            positions, radii = np.array([[0.0, 0.0], [0.8, 0.0]]), np.array([0.2, 0.2])
            found = planner.obstacles_ahead(0, positions, np.zeros(2), radii)
            self.assertEqual(len(found), expected)

    def test_each_robot_has_its_own_limits(self):
        planner = self.planner(v_max=np.array([0.45, 0.5]), w_max=np.array([2.84, 1.82]))
        positions, commands = np.array([[0.0, 0.0], [5.0, 5.0]]), np.zeros((2, 2))
        goals = np.array([[-6.0, 0.1], [0.0, 5.1]])
        args = (positions, np.zeros(2), np.zeros((2, 2)), commands, goals, np.full(2, 0.2))
        np.testing.assert_allclose(planner.compute_control(0, *args), [0.45, 2.84])
        np.testing.assert_allclose(planner.compute_control(1, *args), [0.5, 1.82])

    def test_reproduces_the_circle_of_six_heterogeneous_robots(self):
        """Table II, circle of 6 m: 100% of success at 0.33 m/s, without collisions."""
        radii = np.array([0.105, 0.220, 0.230] * 2)
        v_max, w_max = np.array([0.45, 0.5, 0.45] * 2), np.array([2.84, 1.82, 1.85] * 2)
        planner = PyHeterCA(0.1, v_max, w_max, goal_tolerance=0.1)
        rng = np.random.default_rng(0)
        angles = 2.0 * np.pi * np.arange(6) / 6
        goals = -3.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        positions = -goals + rng.uniform(-0.05, 0.05, (6, 2))
        thetas, commands = angles + np.pi, np.zeros((6, 2))
        arrival, distance = np.full(6, np.nan), np.zeros(6)
        for step in range(600):
            discs = np.concatenate([positions, radii[:, None]], axis=1)
            planner.scans = np.stack(
                [
                    planner.lidar.scan(
                        positions[i], thetas[i], np.delete(discs, i, axis=0), np.empty((0, 2, 2))
                    )
                    for i in range(6)
                ]
            )
            args = (positions, thetas, np.zeros((6, 2)), commands, goals, radii)
            commands = np.stack([planner.compute_control(i, *args) for i in range(6)])
            commands[~np.isnan(arrival)] = 0.0
            heading = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
            positions = positions + 0.1 * commands[:, :1] * heading
            thetas = thetas + 0.1 * commands[:, 1]
            distance += 0.1 * commands[:, 0]
            gaps = np.linalg.norm(positions[:, None] - positions[None], axis=-1) + 10.0 * np.eye(6)
            self.assertTrue((gaps > radii[:, None] + radii[None]).all())
            arrived = np.isnan(arrival) & (np.linalg.norm(positions - goals, axis=1) <= 0.1)
            arrival[arrived] = 0.1 * (step + 1)
        self.assertFalse(np.isnan(arrival).any())
        speed = float(np.mean(distance / arrival))
        self.assertTrue(0.28 < speed < 0.38, speed)


if __name__ == "__main__":
    unittest.main()
