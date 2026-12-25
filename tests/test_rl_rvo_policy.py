"""Torch-dependent tests of the RL-RVO policy.

From the root: ``python -m unittest tests.test_rl_rvo_policy``.
"""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.bench.scenarios import resolve_scenario
from src.gymnasium_env import IRSimGymEnv
from src.nn.rlrvo.rl_rvo_obs import neighbor_features
from src.nn.rlrvo.rl_rvo_policy import RLRVOPolicy, predict_action

PREDICT = "src.nn.rlrvo.rl_rvo_policy.predict_action"
FEATURES = "src.nn.rlrvo.rl_rvo_policy.neighbor_features"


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

        np.testing.assert_allclose(action, [0.12, -0.2], atol=1e-6)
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


class PolicyTests(unittest.TestCase):
    def policy(self, scenario: str):
        env = IRSimGymEnv(resolve_scenario(scenario), seed=1)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=1)
        policy = RLRVOPolicy(env)
        policy.reset()
        return env, policy, observation

    def test_risk_is_computed_for_the_current_velocity(self):
        # Paper, section III: "expected collision time [...] under the current velocity".
        env, policy, observation = self.policy("NO_NH_env2")
        used = []
        original = neighbor_features

        def spy(p, v, *args, action, **options):
            used.append((np.array(v), np.array(action)))
            return original(p, v, *args, action=action, **options)

        with patch(PREDICT, return_value=np.array([1.0, -0.5])), patch(FEATURES, side_effect=spy):
            for _ in range(3):
                command = policy.act(observation)
                self.assertTrue(np.all(np.abs(command) <= 1.5))
                observation, *_ = env.step(command)
        self.assertGreater(max(float(np.abs(v).max()) for v, _ in used), 0.1)
        for velocity, action in used:
            np.testing.assert_array_equal(velocity, action)

    def test_polygons_are_observed_as_wall_segments(self):
        _, policy, observation = self.policy("NH_env3")
        with patch(PREDICT, return_value=np.zeros(2)):
            policy.act(observation)
        robots = np.asarray(observation["robots"], np.float64)
        still = np.zeros((policy.n, 2))
        self.assertGreater(len(policy._obstacles.polygons), 0)
        records = policy._records(0, robots, robots[:, :2], still, policy._obstacles, 0.4)
        without = policy._records(
            0, robots, robots[:, :2], still, policy._obstacles._replace(polygons=[]), 0.4
        )
        self.assertGreater(len(records), len(without))

    def test_own_radius_is_inflated_and_rounded(self):
        _, policy, observation = self.policy("NO_NH_env2")
        seen = []

        def spy(model, state6, neighbors, device, **_):
            seen.append(float(state6[5]))
            return np.zeros(2)

        with patch(PREDICT, side_effect=spy):
            policy.act(observation)
        expected = np.round(np.asarray(observation["robots"])[:, 7].astype(float) + 0.2, 2)
        np.testing.assert_allclose(seen, expected, atol=1e-6)

    def test_arrived_robot_stays(self):
        _, policy, observation = self.policy("NO_NH_env2")
        robots = np.array(observation["robots"])
        robots[0, :2] = robots[0, 3:5]
        with patch(PREDICT, return_value=np.ones(2)):
            command = policy.act({"robots": robots})
        np.testing.assert_array_equal(command[0], 0.0)

    def test_only_differential_robots_are_accepted(self):
        with self.assertRaisesRegex(ValueError, "differential-drive"):
            self.policy("H_env3")

    def test_checkpoints_have_the_same_weights(self):
        from src.nn.rlrvo.rl_rvo_policy import DEFAULT_CHECKPOINT, load_rl_rvo_model

        first = load_rl_rvo_model(DEFAULT_CHECKPOINT).state_dict()
        second = load_rl_rvo_model(DEFAULT_CHECKPOINT.with_name("pre_train_1000.pt")).state_dict()
        for name, values in first.items():
            self.assertTrue(torch.equal(values, second[name]), name)


if __name__ == "__main__":
    unittest.main()
