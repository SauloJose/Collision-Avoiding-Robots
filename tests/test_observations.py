"""Hybrid-RL (observation and Algorithm 2) and HPSTN (observation, actions, and reward).

From the root: python -m unittest tests.test_observations
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import math
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.bench.controllers import load_policy
from src.bench.perception import PerceptionConfig, PerceptionNoise
from src.bench.scenarios import resolve_scenario
from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn import train
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.hpstn.hpstn_policy import HPSTNPolicy
from src.nn.hpstn.hpstn_reward import hpstn_reward_function
from src.nn.hpstn.utils import geometry
from src.nn.hybridrl.hybrid_rl_observation import HybridRLObservationAdapter
from src.nn.hybridrl.hybrid_rl_policy import HybridRLConfig, HybridRLPolicy, pid_command
from src.scene import is_circle


class HybridRLTests(unittest.TestCase):
    def env(self, scenario: str, seed: int = 1):
        adapter = HybridRLObservationAdapter()
        env = IRSimGymEnv(resolve_scenario(scenario), observation_adapter=adapter, seed=seed)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=seed)
        return env, adapter, observation

    def test_stack_has_the_last_three_consecutive_scans(self):
        # Regression: the frames were 0.2 s apart; the training used one per step.
        env, _, observation = self.env("NH_R6_env0")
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
        env, adapter, _ = self.env("NH_env1")
        robots = env.sim.robot_list
        target = next(i for i, r in enumerate(robots) if not is_circle(r))
        observer = next(i for i in range(len(robots)) if i != target)
        for i, robot in enumerate(robots):
            robot.set_state(np.array([[100.0 + 10 * i], [100.0], [0.0]]))
        robots[target].set_state(np.array([[60.0], [50.0], [0.0]]))
        robots[observer].set_state(np.array([[58.0], [50.0], [0.0]]))
        ranges = adapter.lidar.scan_team(env.sim)[observer]
        # Head-on, the 0.65 x 0.4 rectangle starts at 2 - 0.325 m; the circle, at 2 - 0.38 m.
        self.assertAlmostEqual(float(ranges[255]), 2.0 - 0.325, places=3)

    def test_noise_of_the_yaml_lidar_reaches_the_scan(self):
        # Regression: the synthetic LiDAR did not have the noise of scenario 5.
        clean = self.env("NH_env5")[2]["scan"][:, -1]
        noisy = self.env("NH_env5_high")[2]["scan"][:, -1]
        hit = (clean > -0.35) & (clean < 0.4)
        spread = float(np.std((noisy - clean)[hit]) * 6.0)
        self.assertTrue(0.12 < spread < 0.18, spread)  # std = 0.15 m in the YAML
        self.assertTrue(np.all((noisy >= -0.5) & (noisy <= 0.5)))

    def test_goal_and_speed_are_in_the_robot_frame(self):
        env, _, observation = self.env("NH_R6_env0")
        for robot, goal in zip(env.sim.robot_list, observation["goal"]):
            x, y, theta = np.asarray(robot.state).reshape(-1)[:3]
            dx, dy = np.asarray(robot.goal).reshape(-1)[:2] - [x, y]
            expected = [dx * np.cos(theta) + dy * np.sin(theta), dy * np.cos(theta) - dx * np.sin(theta)]
            np.testing.assert_allclose(goal, expected, atol=1e-5)
        observation, *_ = env.step(np.tile([0.5, -0.2], (6, 1)).astype(np.float32))
        np.testing.assert_allclose(observation["speed"], np.tile([0.5, -0.2], (6, 1)), atol=1e-6)

    def test_radius_of_the_robot_is_observed(self):
        env, _, observation = self.env("NH_env1")
        real = [float(np.asarray(r.radius).reshape(-1)[0]) for r in env.sim.robot_list]
        np.testing.assert_allclose(observation["radius"], real, atol=1e-6)
        self.assertTrue(env.observation_space.contains(observation))

    @staticmethod
    def observation(nearest, goal, speed=0.0, radius=0.2):
        """Robots that see one obstacle at ``nearest`` m, in the middle of the scan."""
        n = len(nearest)
        scan = np.full((n, 3, 512), 0.5, dtype=np.float32)  # 6 m: nothing
        scan[:, :, 200:300] = (np.asarray(nearest, dtype=np.float32) / 6.0 - 0.5)[:, None, None]
        return {
            "scan": scan,
            "goal": np.asarray(goal, dtype=np.float32),
            "speed": np.tile(np.array([speed, 0.0], dtype=np.float32), (n, 1)),
            "radius": np.full(n, radius, dtype=np.float32),
        }

    def network(self, policy, observation):
        return policy._network(*(observation[key] for key in ("scan", "goal", "speed")))

    def test_network_alone_is_the_clipped_mean_and_the_robot_stops_at_the_goal(self):
        policy = HybridRLPolicy(config=HybridRLConfig(arrival_threshold=0.2, hybrid=False))
        rng = np.random.default_rng(0)
        scan = rng.uniform(-0.5, 0.5, (4, 3, 512)).astype(np.float32)
        goal = np.array([[5.0, 1.0], [0.1, 0.05], [0.0, -3.0], [0.5, 0.0]], dtype=np.float32)
        observation = {
            "scan": scan, "goal": goal, "speed": np.zeros((4, 2), dtype=np.float32),
            "radius": np.full(4, 0.2, dtype=np.float32),
        }  # fmt: skip
        action = policy.act(observation)
        self.assertTrue(np.all((action[:, 0] >= 0.0) & (action[:, 0] <= 1.0)))
        self.assertTrue(np.all(np.abs(action[:, 1]) <= 1.0))
        np.testing.assert_array_equal(action[1], [0.0, 0.0])  # arrived: stopped
        moving = [0, 2, 3]
        np.testing.assert_array_equal(action[moving], self.network(policy, observation)[moving])

    def test_pid_takes_the_robot_when_the_goal_is_nearer_than_every_reading(self):
        config = HybridRLConfig(r_safe=None, r_risk=None, arrival_threshold=0.2)
        policy = HybridRLPolicy(config=config)
        goal = [[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [0.1, 0.0]]
        observation = self.observation([1.1, 0.9, 5.0, 0.3], goal)
        pid, safe = policy.sub_policies(observation)
        self.assertEqual(pid.tolist(), [True, False, True, True])
        self.assertFalse(safe.any())
        action, network = policy.act(observation), self.network(policy, observation)
        expected = pid_command(observation["goal"], config)
        np.testing.assert_array_equal(action[[0, 2]], expected[[0, 2]])
        np.testing.assert_array_equal(action[1], network[1])  # an obstacle before the goal
        np.testing.assert_array_equal(action[3], [0.0, 0.0])  # arrived
        self.assertGreater(float(np.abs(expected - network)[[0, 2]].max()), 0.1)

    def test_only_the_last_scan_chooses_the_sub_policy(self):
        policy = HybridRLPolicy(config=HybridRLConfig(r_safe=None, r_risk=None))
        observation = self.observation([0.5], [[1.0, 0.0]])
        observation["scan"][:, -1] = 0.5
        self.assertTrue(policy.sub_policies(observation)[0][0])
        observation["scan"][:, :2], observation["scan"][:, -1, 10] = 0.5, 0.9 / 6.0 - 0.5
        self.assertFalse(policy.sub_policies(observation)[0][0])

    def test_complete_algorithm_2(self):
        # r_safe = 0.8 and r_risk = 0.1, from the surface of a robot of 0.2 m.
        policy = HybridRLPolicy(config=HybridRLConfig())
        far = [[5.0, 0.0]] * 4
        pid, safe = policy.sub_policies(self.observation([1.05, 0.95, 0.35, 0.25], far))
        self.assertEqual(pid.tolist(), [True, False, False, False])
        self.assertEqual(safe.tolist(), [False, False, False, True])
        near_goal = self.observation([0.25], [[0.22, 0.0]])  # the first condition comes first
        self.assertEqual([x[0] for x in policy.sub_policies(near_goal)], [True, False])
        # With the values as printed in Table 2, the network is never used.
        literal = HybridRLPolicy(config=HybridRLConfig(r_safe=0.1, r_risk=0.8))
        nearest = np.linspace(0.2, 5.9, 60)
        pid, safe = literal.sub_policies(self.observation(nearest, [[8.0, 0.0]] * 60))
        self.assertTrue(np.all(pid | safe))

    def test_safe_policy_is_algorithm_3(self):
        policy = HybridRLPolicy(config=HybridRLConfig())
        observation = self.observation([0.25], [[5.0, 0.5]], speed=0.4)
        ranges = (observation["scan"] + 0.5) * 6.0
        scaled = {**observation, "scan": ranges / 1.25 / 6.0 - 0.5}
        expected = np.clip(self.network(policy, scaled), -0.5, 0.5)
        np.testing.assert_allclose(policy.act(observation), expected, atol=1e-6)
        # With other scans, so that the limits do not hide the scale.
        rng = np.random.default_rng(3)
        ranges = rng.uniform(0.3, 6.0, (16, 3, 512)).astype(np.float32)
        goal = rng.uniform(-4.0, 4.0, (16, 2)).astype(np.float32)
        speed = np.zeros((16, 2), dtype=np.float32)
        by_scale = {
            scale: np.clip(policy._network(ranges / scale / 6.0 - 0.5, goal, speed), -0.5, 0.5)
            for scale in (1.25, 1.0, 1.0 / 1.25)
        }
        action = policy._safe(ranges / 6.0 - 0.5, goal, speed)
        np.testing.assert_allclose(action, by_scale[1.25], atol=1e-5)
        for scale in (1.0, 1.0 / 1.25):
            self.assertGreater(float(np.abs(action - by_scale[scale]).max()), 1e-3)
        fast = self.observation([0.25], [[5.0, 0.5]], speed=0.6)
        np.testing.assert_array_equal(policy.act(fast), [[0.0, 0.0]])

    def test_pid_reaches_the_goal_from_every_side_and_respects_the_limits(self):
        config = HybridRLConfig()
        for angle in np.linspace(-np.pi, np.pi, 17):
            for distance in (0.5, 1.0, 4.0):
                state = np.array([0.0, 0.0, 0.0])
                target = distance * np.array([np.cos(angle), np.sin(angle)])
                for _ in range(300):
                    (dx, dy), (c, s) = target - state[:2], (np.cos(state[2]), np.sin(state[2]))
                    goal = np.array([[dx * c + dy * s, dy * c - dx * s]])
                    v, w = pid_command(goal, config)[0]
                    self.assertTrue(0.0 <= v <= 1.0 and abs(w) <= 1.0)
                    state += 0.1 * np.array([v * c, v * s, w])
                self.assertLess(float(np.linalg.norm(target - state[:2])), 0.1, (angle, distance))

    def test_benchmark_uses_the_complete_algorithm_2(self):
        policy = load_policy("hybridrl", {"arrival_threshold": 0.2}).make_policy(None, {})
        config = policy.config
        self.assertTrue(config.hybrid)
        self.assertEqual((config.r_safe, config.r_risk), (0.8, 0.1))
        self.assertEqual((config.p_scale, config.v_safe), (1.25, 0.5))
        self.assertEqual((config.k_v, config.k_w, config.arrival_threshold), (1.5, 2.5, 0.2))


class HPSTNTests(unittest.TestCase):
    def env(self, scenario: str, noise: PerceptionConfig | None = None):
        adapter = HPSTNObservationAdapter(observation_radius=5, max_obstacles=5, max_neighbors=5)
        if noise is not None:
            adapter.perception = PerceptionNoise(noise, dt=0.1)
        env = IRSimGymEnv(resolve_scenario(scenario), observation_adapter=adapter, seed=1)
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=1)
        return env, adapter, observation

    def test_history_starts_with_the_first_frame_repeated(self):
        # Regression: the first step was observed twice, and the two frames had different noises.
        env, _, first = self.env("NH_env3", PerceptionConfig(pos_std=0.1, localization_std=0.1))
        for values in first.values():
            self.assertEqual(values.shape[1], 3)
            for age in range(2):
                np.testing.assert_array_equal(values[:, age], values[:, 2])
        second, *_ = env.step(np.zeros_like(env.action_space.low))
        for name, values in second.items():
            np.testing.assert_array_equal(values[:, :2], first[name][:, 1:])
        self.assertFalse(np.array_equal(second["ego"][:, 2], first["ego"][:, 2]))

    def test_action_scale_is_the_one_of_the_training(self):
        # Regression: world.yaml limited the robots to 1.0 m/s; the authors trained with 1.5 m/s.
        for checkpoint in ("O_HPSTN", "R_HPSTN", "C_HPSTN"):
            np.testing.assert_array_equal(HPSTNPolicy(checkpoint).action_scale, [1.5, 1.5])

    def test_actions_are_in_the_frame_of_the_observation(self):
        # Regression: with the localization error, the action was turned by the true direction of
        # the goal, and the observation by the one the robot believes in.
        env, adapter, observation = self.env("NH_env3", PerceptionConfig(localization_std=0.3))
        ahead = np.tile([1.0, 0.0], (len(env.sim.robot_list), 1))  # straight to the goal
        commands = adapter.to_native_actions(env.sim, ahead, np.array([1.0, 1.0]))
        yaw = observation["ego"][:, -1, 3]  # of the robot, from the direction of the goal
        np.testing.assert_allclose(commands[:, 0], np.clip(np.cos(yaw), 0.0, 1.5), atol=1e-5)
        np.testing.assert_allclose(commands[:, 1], np.clip(-yaw / 0.1, -1.5, 1.5), atol=1e-4)
        self.assertGreater(float(np.abs(yaw).max()), 0.01)

    def test_reward_is_the_one_of_the_authors(self):
        # env_base.cal_reward_done_info, with d_safe = 0.5 m, k2 = 3, and k3 = 3.
        def world(*robots):
            return np.array([(x, 0.0, 0.0, goal, 0.0, 0.0, 0.0, 0.2) for x, goal in robots])

        before = {
            "robots": world((0.0, 5.0), (0.0, 5.0), (0.0, 5.0), (0.05, 0.0), (0.0, 5.0)),
            "hpstn_collided": np.array([False, False, False, False, True]),
        }
        clearances = np.array([0.3, np.inf, 0.0, 0.3, 0.0])
        now = {
            "robots": world((0.1, 5.0), (0.1, 0.15), (0.1, 5.0), (0.05, 0.0), (0.0, 5.0)),
            "hpstn_clearance": clearances,
        }
        info = {"robot_collisions": [False, False, True, False, True]}
        near = np.tanh(3.0 * 0.3 / 0.5) / np.tanh(3.0) - 1.0
        expected = [near + 3.0 * 0.1, 20.0, -20.0 + 3.0 * 0.1, 0.0, 0.0]  # the last two are done
        reward = hpstn_reward_function(before, np.zeros((5, 2)), now, False, False, info)
        self.assertAlmostEqual(reward, float(np.mean(expected)), places=6)

    def test_training_writes_a_checkpoint_that_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            options = ["--total-steps", "4", "--rollout-steps", "2", "--update-epochs", "1"]
            argv = ["train", "--benchmark", "NH_R6_env0", "--output-dir", folder, *options]
            with mock.patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                train.main()
            policy = HPSTNPolicy(folder)
        env = IRSimGymEnv(
            resolve_scenario("NH_R6_env0"), observation_adapter=policy.observation_adapter
        )
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=1)
        commands = policy.native_actions(env.sim, policy.act(observation))
        self.assertTrue(env.action_space.contains(commands))

    def test_training_keeps_the_value_of_an_episode_that_ran_out_of_time(self):
        # Regression: an episode cut by max_episode_steps counted as finished, and the critic
        # learned that nothing would come after it.
        trainer = train.HPSTNPPOTrainer
        with tempfile.TemporaryDirectory() as folder:
            options = ["--total-steps", "2", "--rollout-steps", "2", "--max-episode-steps", "1"]
            argv = ["train", "--benchmark", "NH_R6_env0", "--output-dir", folder, *options]
            with (
                mock.patch("sys.argv", argv),
                mock.patch.object(train, "hpstn_reward_function", lambda *_: 0.0),
                mock.patch.object(trainer, "_values", return_value=np.full(6, 10.0)),
                mock.patch.object(trainer, "_update", return_value=(0.0, 0.0)) as update,
                redirect_stdout(io.StringIO()),
            ):
                train.main()
        returns = update.call_args.args[4]
        np.testing.assert_allclose(returns, np.full(12, 0.99 * 10.0), rtol=1e-6)  # gamma V

    def test_rectangular_robots_are_observed_as_polygons(self):
        env, adapter, observation = self.env("NH_env1")
        robots = env.sim.robot_list
        shapes = [is_circle(robot) for robot in robots]
        self.assertTrue(any(shapes) and not all(shapes))
        seen = []
        original = adapter._lo.config_lo_info

        def spy(robot):
            seen.append((robot.shape, robot))
            return original(robot)

        adapter._lo.config_lo_info = spy
        adapter._make_frame(env.sim)
        for (shape, proxy), circle in zip(seen, shapes):
            self.assertEqual(shape, "circle" if circle else "polygon")
            if not circle:
                self.assertEqual(len(proxy.vertex_list), 4)
        self.assertEqual(observation["ego"].shape, (len(robots), 3, 6))

    def test_ego_radius_is_the_bounding_radius_of_a_rectangle(self):
        env, _, observation = self.env("NH_env1")
        index = next(i for i, r in enumerate(env.sim.robot_list) if not is_circle(r))
        self.assertAlmostEqual(
            float(observation["ego"][index, -1, 2]), float(np.hypot(0.325, 0.2)), places=4
        )

    def test_localization_error_does_not_move_what_the_lidar_sees(self):
        # The LiDAR measures from the robot: only the goal and the neighbors change place.
        for scenario in ("NH_env1", "NH_env5"):
            env, adapter, _ = self.env(scenario)
            seen = []
            original = adapter._lo.config_lo_info

            def spy(robot):
                seen.append((robot.state[:2].copy(), original(robot)[1]))
                return original(robot)

            adapter._lo.config_lo_info = spy
            exact = adapter._make_frame(env.sim)
            adapter.perception = PerceptionNoise(PerceptionConfig(localization_std=0.3), dt=0.1)
            noisy = adapter._make_frame(env.sim)
            count = len(env.sim.robot_list)
            for (true, distance), (believed, same) in zip(seen[:count], seen[count:]):
                self.assertGreater(float(np.linalg.norm(true - believed)), 1e-3)
                if np.isfinite(distance):
                    self.assertAlmostEqual(distance, same, places=6)
            self.assertFalse(np.allclose(exact["ego"][:, 5], noisy["ego"][:, 5], atol=1e-3))

    def test_noisy_ranges_are_clipped_to_the_sensor_limits(self):
        from src.nn.hpstn.hpstn_observation import _Lidar

        env, _, _ = self.env("NH_env5_high")
        sensor = env.sim.robot_list[0].lidar
        sensor.range_data[:3] = [-0.2, 5.4, 2.0]
        ranges = _Lidar(sensor).ranges
        np.testing.assert_allclose(ranges[:3], [0.0, 5.0, 2.0])

    def test_compiled_geometry_gives_the_numbers_of_the_authors(self):
        # Numba only changes how their functions run; py_func is the one in Python.
        rng = np.random.default_rng(0)

        def polygon(vertices):
            return rng.uniform(-3.0, 3.0, 2) + rng.normal(0.0, 0.5, (vertices, 2))

        for case in range(50):
            bodies = {
                "circle": np.append(rng.uniform(-3.0, 3.0, (2, 2)), [[0.2], [0.4]], axis=1),
                "polygon": (polygon(4), polygon(20)),
            }
            velocity = rng.uniform(-1.5, 1.5, 2)
            for pair in ("circle2circle", "circle2polygon", "polygon2circle", "polygon2polygon"):
                first, second = pair.split("2")
                pair_bodies = (bodies[first][0], bodies[second][1])
                for name, arguments in (
                    (pair, pair_bodies),
                    (f"{pair}_collision_time", (*pair_bodies, *velocity)),
                ):
                    compiled = getattr(geometry, name)
                    values = compiled(*arguments), compiled.py_func(*arguments)
                    self.assertTrue(math.isclose(*values, rel_tol=1e-12), (case, name, values))


if __name__ == "__main__":
    unittest.main()
