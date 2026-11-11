"""Torch-dependent tests (predict_action / loader); run in your env."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.nn.rlrvo.rl_rvo_policy import RLRVOConfig, RLRVOPolicy, predict_action


class PredictActionTests(unittest.TestCase):
    def test_rounds_observation_and_action_and_keeps_feature_order(self):
        class Policy:
            def act(self, observation, std_factor):
                self.observation = observation.detach().cpu().numpy()
                self.std_factor = std_factor
                return torch.tensor([0.1234, -0.2049])

        policy = Policy()
        state = np.array([0.1234, 0, 0, 0, 0, 0], dtype=np.float32)
        neighbors = np.full((2, 8), 0.9876, dtype=np.float32)

        action = predict_action(policy, state, neighbors, "cpu")

        np.testing.assert_allclose(action, [0.12, -0.2])
        self.assertEqual(policy.observation.shape, (22,))
        self.assertAlmostEqual(float(policy.observation[0]), 0.12, places=5)
        self.assertAlmostEqual(float(policy.observation[6]), 0.99, places=5)
        self.assertEqual(policy.std_factor, 1e-5)

    def test_deterministic_uses_distribution_mean(self):
        class Dist:
            mean = torch.tensor([0.5, -0.5])

        class Pi:
            def _distribution(self, obs, std_factor):
                return Dist()

        class Model:
            pi = Pi()

        action = predict_action(Model(), np.zeros(6), np.zeros((1, 8)), "cpu", deterministic=True)
        np.testing.assert_allclose(action, [0.5, -0.5])


class PolicyKinematicsTests(unittest.TestCase):
    @staticmethod
    def _policy(mode):
        policy = RLRVOPolicy.__new__(RLRVOPolicy)
        policy.cfg = RLRVOConfig(
            radius_margin=0.0,
            v_max=1.0,
            guarantee_time=0.2,
            heading="auto",
        )
        policy.n = 1
        policy._v_max = np.array([1.0])
        policy._low = np.array([[-1.5, -1.5]])
        policy._high = np.array([[1.5, 1.5]])
        policy.modes = [mode]
        policy.model = object()
        policy.device = "cpu"
        policy._last_heading = np.zeros(1)
        return policy

    @staticmethod
    def _run_action(policy):
        robots = np.array([[0, 0, 0, 5, 5, 0, 0, 0.3]], dtype=np.float64)
        with patch(
            "src.nn.rlrvo.rl_rvo_policy.predict_action",
            return_value=np.array([1.0, 1.0]),
        ):
            return policy._act_one(0, robots, np.zeros((1, 2)), np.empty((0, 5)))

    def test_omni_resultant_speed_is_capped_at_one_meter_per_second(self):
        action = self._run_action(self._policy("omni"))
        self.assertAlmostEqual(float(np.linalg.norm(action)), 1.0)

    def test_omni_world_velocity_is_converted_to_body_command(self):
        policy = self._policy("omni")
        robots = np.array([[0, 0, np.pi / 2, 5, 5, 0, 0, 0.3]], dtype=np.float64)
        with patch(
            "src.nn.rlrvo.rl_rvo_policy.predict_action",
            return_value=np.array([1.0, 0.0]),
        ):
            action = policy._act_one(0, robots, np.zeros((1, 2)), np.empty((0, 5)))
        np.testing.assert_allclose(action, [0.0, -1.0], atol=1e-6)

    def test_diff_forward_speed_is_capped_at_one_meter_per_second(self):
        action = self._run_action(self._policy("diff"))
        self.assertLessEqual(float(action[0]), 1.0)
        self.assertGreater(float(action[0]), 0.0)


if __name__ == "__main__":
    unittest.main()