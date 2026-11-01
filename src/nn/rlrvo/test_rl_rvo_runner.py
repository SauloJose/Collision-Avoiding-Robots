import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.nn.rlrvo.rl_rvo_runner import (
    build_neighbor_obs,
    expected_collision_time,
    get_world_velocity,
    is_in_neighbor_region,
    predict_action,
    select_neighbors,
)


class RLRVOObservationTests(unittest.TestCase):
    def test_neighbor_record_matches_checkpoint_order(self):
        record = build_neighbor_obs(
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0]),
            0.2,
            np.array([4.0, 0.0]),
            np.array([0.0, 0.0]),
            0.3,
            is_robot=True,
        )

        self.assertEqual(record.shape, (8,))
        np.testing.assert_allclose(record[:2], [0.0, 0.0])
        self.assertGreater(record[3], 0.0)
        self.assertLess(record[5], 0.0)
        self.assertAlmostEqual(float(record[6]), 3.7, places=5)
        self.assertAlmostEqual(float(record[7]), 1.0 / 3.7, places=5)

    def test_neighbor_sequence_is_variable_length_and_capped(self):
        records = [np.full(8, value, dtype=np.float32) for value in range(7)]

        selected = select_neighbors(records)

        self.assertEqual(selected.shape, (5, 8))
        self.assertEqual(select_neighbors([]).shape, (1, 8))
        np.testing.assert_array_equal(select_neighbors([]), np.zeros((1, 8)))

    def test_neighbor_region_uses_checkpoint_distance_limit(self):
        self.assertTrue(is_in_neighbor_region([0.0, 0.0], [4.0, 0.0]))
        self.assertFalse(is_in_neighbor_region([0.0, 0.0], [4.01, 0.0]))
        self.assertFalse(is_in_neighbor_region([0.0, 0.0], [0.0, 0.0]))

    def test_collision_risk_is_limited_to_five_seconds(self):
        self.assertAlmostEqual(
            expected_collision_time(np.array([5.0, 0.0]), np.array([1.0, 0.0]), 0.5),
            4.5,
        )
        self.assertTrue(
            np.isinf(
                expected_collision_time(
                    np.array([6.0, 0.0]), np.array([1.0, 0.0]), 0.5
                )
            )
        )

    def test_prediction_rounds_and_preserves_feature_order(self):
        class Policy:
            def act(self, observation, std_factor):
                self.observation = observation.detach().cpu().numpy()
                self.std_factor = std_factor
                return torch.tensor([0.1, -0.2])

        policy = Policy()
        state = np.array([0.1234, 0, 0, 0, 0, 0], dtype=np.float32)
        neighbors = np.full((2, 8), 0.9876, dtype=np.float32)

        action = predict_action(policy, state, neighbors, "cpu")

        np.testing.assert_allclose(action, [0.1, -0.2])
        self.assertEqual(policy.observation.shape, (22,))
        self.assertAlmostEqual(float(policy.observation[0]), 0.12, places=5)
        self.assertAlmostEqual(float(policy.observation[6]), 0.99, places=5)
        self.assertEqual(policy.std_factor, 1e-5)

    def test_velocity_frames_match_irsim(self):
        omni_robot = SimpleNamespace(
            velocity=np.array([0.2, 0.0]),
            state=np.array([[0.0], [0.0], [np.pi / 2]]),
        )
        diff_robot = SimpleNamespace(
            velocity=np.array([0.2, 0.0]),
            state=np.array([[0.0], [0.0], [np.pi]]),
        )

        np.testing.assert_allclose(
            get_world_velocity(omni_robot, "omni"), [0.2, 0.0], atol=1e-7
        )
        np.testing.assert_allclose(
            get_world_velocity(diff_robot, "diff"), [-0.2, 0.0], atol=1e-7
        )


if __name__ == "__main__":
    unittest.main()
