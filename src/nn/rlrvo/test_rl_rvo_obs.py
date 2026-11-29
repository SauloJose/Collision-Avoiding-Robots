"""Numpy-only tests for the RL-RVO feature layer (no torch needed).

From the repository root: ``python -m unittest src.nn.rlrvo.test_rl_rvo_obs``.
The expected numbers come from the equations of ``rvo_inter.py`` (hanruihua/rl_rvo_nav).
"""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from src.nn.rlrvo.rl_rvo_obs import (
    build_self_state,
    clip_segment,
    expected_collision_time,
    get_robot_mode,
    get_world_velocity,
    is_in_neighbor_region,
    line_features,
    neighbor_features,
    omni_to_diff,
    select_neighbors,
)


class SelfStateTests(unittest.TestCase):
    def test_order_matches_training_code(self):
        # checkpoint order: [vx, vy, vxd, vyd, theta, radius]
        s = build_self_state(0.1, 0.2, 0.3, 3.0, 4.0, 0.0, 0.0, 0.4, v_max=1.5)
        np.testing.assert_allclose(s, [0.1, 0.2, 0.9, 1.2, 0.3, 0.4], atol=1e-6)

    def test_desired_velocity_zero_after_arrival(self):
        s = build_self_state(0, 0, 0, 0.1, 0.0, 0.0, 0.0, 0.4, arrival_thresh=0.2)
        self.assertEqual((s[2], s[3]), (0.0, 0.0))


class NeighborTests(unittest.TestCase):
    def test_reciprocal_head_on_record(self):
        # Right after a reset the action is zero; the distance is real_dis - r_other.
        rec = neighbor_features(
            [0, 0], [0, 0], 0.4, [4, 0], [-1, 0], 0.2, reciprocal=True
        )
        half = math.asin(0.6 / 4)
        np.testing.assert_allclose(
            rec,
            [-0.5, 0, math.cos(half), math.sin(half), math.cos(-half), math.sin(-half),
             3.8, 1 / (3.4 + 0.2)],
            atol=1e-5,
        )

    def test_stationary_neighbor_is_plain_vo(self):
        rec = neighbor_features([0, 0], [1, 0], 0.4, [4, 0], [0, 0], 0.2, reciprocal=True)
        np.testing.assert_allclose(rec[:2], [0.0, 0.0])

    def test_risk_follows_the_previous_action_not_the_current_velocity(self):
        args = ([0, 0], [1.0, 0], 0.4, [4, 0], [0, 0], 0.2)
        self.assertEqual(neighbor_features(*args, reciprocal=False, action=(-1.0, 0.0))[7], 0.0)
        rec = neighbor_features(*args, reciprocal=False, action=(1.0, 0.0))
        self.assertAlmostEqual(float(rec[7]), 1 / (3.4 + 0.2), places=5)

    def test_distance_goes_below_zero_inside_the_inflated_radius(self):
        rec = neighbor_features([0, 0], [0, 0], 0.4, [0.5, 0], [0, 0], 0.2, reciprocal=True)
        self.assertAlmostEqual(float(rec[6]), 0.3, places=6)  # 0.5 - 0.2, without clamping

    def test_collision_beyond_five_seconds_is_ignored(self):
        near = neighbor_features([0, 0], [0, 0], 0.4, [4, 0], [0, 0], 0.2, reciprocal=False,
                                 action=(0.7, 0.0))
        far = neighbor_features([0, 0], [0, 0], 0.4, [4, 0], [0, 0], 0.2, reciprocal=False,
                                action=(0.6, 0.0))
        self.assertGreater(float(near[7]), 0.0)   # 3.4 / 0.7 < 5 s
        self.assertEqual(float(far[7]), 0.0)      # 3.4 / 0.6 > 5 s

    def test_collision_time_limits(self):
        self.assertEqual(expected_collision_time(0.1, 0.0, 1.0, 0.0, 0.6), 0.0)
        self.assertTrue(math.isinf(expected_collision_time(-4, 0, 0, 0, 0.6)))

    def test_neighbor_region(self):
        self.assertTrue(is_in_neighbor_region([0, 0], [4.0, 0.0]))
        self.assertFalse(is_in_neighbor_region([0, 0], [4.01, 0.0]))
        self.assertFalse(is_in_neighbor_region([0, 0], [0.0, 0.0]))


class LineTests(unittest.TestCase):
    def test_wall_is_clipped_to_the_region(self):
        first, second = clip_segment([0, 0], [-10, 3], [10, 3], 4.0)
        half = math.sqrt(16 - 9)
        np.testing.assert_allclose(sorted([first[0], second[0]]), [-half, half])
        self.assertIsNone(clip_segment([0, 0], [-10, 5], [10, 5], 4.0))
        inside = clip_segment([0, 0], [-1, 1], [1, 1], 4.0)
        np.testing.assert_allclose(inside, [[-1, 1], [1, 1]])

    def test_wall_record(self):
        rec = line_features([0, 0], 0.4, [-1, 2], [1, 2], action=(0.0, 1.0))
        spread = math.asin(0.4 / math.sqrt(5))
        left, right = math.atan2(2, -1) + spread, math.atan2(2, 1) - spread
        np.testing.assert_allclose(rec[:2], 0.0)  # walls do not move
        np.testing.assert_allclose(rec[2:4], [math.cos(left), math.sin(left)], atol=1e-6)
        np.testing.assert_allclose(rec[4:6], [math.cos(right), math.sin(right)], atol=1e-6)
        self.assertAlmostEqual(float(rec[6]), 2.0, places=6)  # to the center, no radius
        self.assertEqual(float(rec[7]), 0.0)  # 1.6 s: above the 1 s threshold of the lines

    def test_wall_risk_threshold_is_one_second(self):
        rec = line_features([0, 0], 0.4, [-1, 1], [1, 1], action=(0.0, 1.0))
        self.assertAlmostEqual(float(rec[7]), 1 / (0.6 + 0.2), places=5)


class SelectionTests(unittest.TestCase):
    @staticmethod
    def _rec(risk, dist):
        r = np.zeros(8, np.float32)
        r[6], r[7] = dist, risk
        return r

    def test_most_risky_neighbor_is_last_and_list_is_capped(self):
        recs = [self._rec(0.1 * k, 3.0) for k in (3, 0, 6, 1, 5, 2, 4)]
        sel = select_neighbors(recs)
        self.assertEqual(sel.shape, (5, 8))
        np.testing.assert_allclose(sel[:, 7], [0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-6)

    def test_ties_put_nearest_last(self):
        sel = select_neighbors([self._rec(0.0, 1.0), self._rec(0.0, 3.0), self._rec(0.0, 2.0)])
        np.testing.assert_allclose(sel[:, 6], [3.0, 2.0, 1.0])

    def test_empty_gives_single_zero_record(self):
        np.testing.assert_array_equal(select_neighbors([]), np.zeros((1, 8)))


class KinematicsTests(unittest.TestCase):
    def test_world_velocity_points_along_the_heading(self):
        robot = SimpleNamespace(
            velocity=np.array([0.2, 0.5]), state=np.array([[0], [0], [np.pi]])
        )
        np.testing.assert_allclose(get_world_velocity(robot), [-0.2, 0.0], atol=1e-7)

    def test_only_differential_robots_are_accepted(self):
        self.assertEqual(get_robot_mode(SimpleNamespace(kinematics="diff")), "diff")
        with self.assertRaises(NotImplementedError):
            get_robot_mode(SimpleNamespace(kinematics="omni"))

    def test_omni_to_diff_matches_original_rules(self):
        kw = dict(v_max=1.5, w_max=1.5)
        self.assertEqual(omni_to_diff(1.0, 0.0, 0.0, **kw), (1.0, 0.0))        # aligned
        self.assertEqual(omni_to_diff(1.0, 0.0, 0.05, **kw)[1], 0.0)           # dead zone
        v, w = omni_to_diff(1.0, 0.0, math.pi, **kw)                           # behind: no reverse
        self.assertEqual(v, 0.0)
        self.assertEqual(omni_to_diff(0.01, 0.0, 1.0, **kw), (0.0, 0.0))       # below min speed
        self.assertLessEqual(omni_to_diff(3.0, 0.0, 0.0, **kw)[0], 1.5)        # speed cap
        self.assertEqual(omni_to_diff(0.0, 1.0, 0.0, **kw)[1], 1.5)            # both sides of w
        self.assertEqual(omni_to_diff(0.0, -1.0, 0.0, **kw)[1], -1.5)

    def test_components_are_clipped_before_the_conversion(self):
        # move_forward clips [2.5, 0.5] to [1.5, 0.5], which changes the direction.
        v, w = omni_to_diff(2.5, 0.5, 0.0, v_max=1.5, w_max=10.0)
        self.assertAlmostEqual(w, round(math.atan2(0.5, 1.5) / 0.2, 2), places=6)


if __name__ == "__main__":
    unittest.main()
