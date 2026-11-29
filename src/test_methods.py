"""Fidelity of the methods to their authors: official code, paper equations, and known cases.

Run with ``python -m unittest src.test_methods``.
"""

from __future__ import annotations

import unittest

import numpy as np

from src.dwa import PyDWA, curvature_distance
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


if __name__ == "__main__":
    unittest.main()
