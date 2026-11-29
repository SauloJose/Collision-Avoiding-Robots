"""Observations of RL-RAW and HPSTN. From the root: python -m unittest src.nn.test_observations"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.rlraw.rl_raw_observation import RLRAWObservationAdapter
from src.nn.rlraw.rl_raw_policy import RLRAWConfig, RLRAWPolicy
from src.scene import is_circle

BENCHMARK = Path(__file__).resolve().parents[2] / "environments" / "benchmark"


class RLRAWTests(unittest.TestCase):
    def env(self, scenario: str, seed: int = 1):
        adapter = RLRAWObservationAdapter()
        env = IRSimGymEnv(BENCHMARK / scenario, observation_adapter=adapter, seed=seed)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=seed)
        return env, adapter, observation

    def test_stack_has_the_last_three_consecutive_scans(self):
        # Regression: the frames were 0.2 s apart; the authors use one per step.
        env, _, observation = self.env("cenario0/NH_R6_env0.yaml")
        self.assertEqual(observation["scan"].shape, (6, 3, 512))
        np.testing.assert_array_equal(observation["scan"][:, 0], observation["scan"][:, 2])
        frames = [observation["scan"][:, -1]]
        for _ in range(3):
            observation, *_ = env.step(np.tile([1.0, 0.3], (6, 1)).astype(np.float32))
            frames.append(observation["scan"][:, -1])
        for age in range(3):
            np.testing.assert_array_equal(observation["scan"][:, 2 - age], frames[-1 - age])

    def test_rectangular_robots_are_seen_with_their_real_shape(self):
        # Regression: the other robots appeared as their bounding circle.
        env, adapter, _ = self.env("cenario1/NH_env1.yaml")
        robots = env.sim.robot_list
        target = next(i for i, r in enumerate(robots) if not is_circle(r))
        observer = next(i for i in range(len(robots)) if i != target)
        for i, robot in enumerate(robots):
            robot.set_state(np.array([[100.0 + 10 * i], [100.0], [0.0]]))
        robots[target].set_state(np.array([[60.0], [50.0], [0.0]]))
        robots[observer].set_state(np.array([[58.0], [50.0], [0.0]]))
        around = (np.empty((0, 3)), np.empty((0, 2, 2)))
        ranges = adapter._ranges(env.sim, observer, around)
        # Head-on, the 0.65 x 0.4 rectangle starts at 2 - 0.325 m; the circle, at 2 - 0.38 m.
        self.assertAlmostEqual(float(ranges[255]), 2.0 - 0.325, places=3)

    def test_noise_of_the_yaml_lidar_reaches_the_scan(self):
        # Regression: the synthetic LiDAR did not have the noise of scenario 5.
        clean = self.env("cenario5/NH_env5.yaml")[2]["scan"][:, -1]
        noisy = self.env("cenario5/NH_env5_high.yaml")[2]["scan"][:, -1]
        hit = (clean > -0.35) & (clean < 0.4)
        spread = float(np.std((noisy - clean)[hit]) * 6.0)
        self.assertTrue(0.12 < spread < 0.18, spread)  # std = 0.15 m in the YAML
        self.assertTrue(np.all((noisy >= -0.5) & (noisy <= 0.5)))

    def test_goal_and_speed_are_in_the_robot_frame(self):
        env, _, observation = self.env("cenario0/NH_R6_env0.yaml")
        for robot, goal in zip(env.sim.robot_list, observation["goal"]):
            x, y, theta = np.asarray(robot.state).reshape(-1)[:3]
            dx, dy = np.asarray(robot.goal).reshape(-1)[:2] - [x, y]
            expected = [dx * np.cos(theta) + dy * np.sin(theta), dy * np.cos(theta) - dx * np.sin(theta)]
            np.testing.assert_allclose(goal, expected, atol=1e-5)
        observation, *_ = env.step(np.tile([0.5, -0.2], (6, 1)).astype(np.float32))
        np.testing.assert_allclose(observation["speed"], np.tile([0.5, -0.2], (6, 1)), atol=1e-6)

    def test_policy_output_is_the_clipped_mean_and_the_robot_stops_at_the_goal(self):
        policy = RLRAWPolicy(config=RLRAWConfig(arrival_threshold=0.2))
        rng = np.random.default_rng(0)
        scan = rng.uniform(-0.5, 0.5, (4, 3, 512)).astype(np.float32)
        goal = np.array([[5.0, 1.0], [0.1, 0.05], [0.0, -3.0], [0.5, 0.0]], dtype=np.float32)
        observation = {"scan": scan, "goal": goal, "speed": np.zeros((4, 2), dtype=np.float32)}
        action = policy.act(observation)
        self.assertTrue(np.all((action[:, 0] >= 0.0) & (action[:, 0] <= 1.0)))
        self.assertTrue(np.all(np.abs(action[:, 1]) <= 1.0))
        np.testing.assert_array_equal(action[1], [0.0, 0.0])  # arrived: stopped
        self.assertTrue(np.all(np.abs(action[[0, 2, 3]]).max(axis=1) > 0.0))
        self.assertGreater(action[3, 0], 0.0)  # no final phase at 0.5 m from the goal


class HPSTNTests(unittest.TestCase):
    def env(self, scenario: str):
        adapter = HPSTNObservationAdapter(observation_radius=5, max_obstacles=5, max_neighbors=5)
        env = IRSimGymEnv(BENCHMARK / scenario, observation_adapter=adapter, seed=1)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=1)
        return env, adapter, observation

    def test_rectangular_robots_are_observed_as_polygons(self):
        env, adapter, observation = self.env("cenario1/NH_env1.yaml")
        robots = env.sim.robot_list
        shapes = [is_circle(robot) for robot in robots]
        self.assertTrue(any(shapes) and not all(shapes))
        seen = []
        builder = adapter._observation_builder
        original = builder.lo.config_lo_info

        def spy(robot):
            seen.append((robot.shape, robot))
            return original(robot)

        builder.lo.config_lo_info = spy
        adapter._make_frame(env.sim)
        for (shape, proxy), circle in zip(seen, shapes):
            self.assertEqual(shape, "circle" if circle else "polygon")
            if not circle:
                self.assertEqual(len(proxy.vertex_list), 4)
        self.assertEqual(observation["ego"].shape, (len(robots), 3, 6))

    def test_ego_radius_is_the_bounding_radius_of_a_rectangle(self):
        env, _, observation = self.env("cenario1/NH_env1.yaml")
        index = next(i for i, r in enumerate(env.sim.robot_list) if not is_circle(r))
        self.assertAlmostEqual(
            float(observation["ego"][index, -1, 2]), float(np.hypot(0.325, 0.2)), places=4
        )

    def test_noisy_ranges_are_clipped_to_the_sensor_limits(self):
        from src.nn.hpstn.hpstn_observation import _LidarObservation

        env, _, _ = self.env("cenario5/NH_env5_high.yaml")
        sensor = env.sim.robot_list[0].lidar
        sensor.range_data[:3] = [-0.2, 5.4, 2.0]
        ranges = _LidarObservation(sensor).ranges
        np.testing.assert_allclose(ranges[:3], [0.0, 5.0, 2.0])


if __name__ == "__main__":
    unittest.main()
