"""The port against the benchmark, without ROS 2 and without CoppeliaSim.

``IdealScene`` puts each body exactly where it was asked, so the kinematic drive must give the
episode of the benchmark: the same positions, contacts, and arrivals.
"""

import unittest

import numpy as np

from coppelia_ros2_port.episode import Episode
from coppelia_ros2_port.team_controller import TeamController
from coppelia_ros2_port.world import BodyState, EpisodeOptions

from src.bench.controllers import create_controller
from src.bench.metrics import MetricCollector
from src.bench.perception import PerceptionNoise
from src.bench.scenarios import command_kinematics, resolve_scenario
from src.gymnasium_env import IRSimGymEnv
from src.scene import position


class IdealScene:
    def build(self, world, wheeled):
        self.poses = dict(zip(world.names, world.states()))

    def place(self, name, state):
        self.poses[name] = state

    def drive(self, name, v, w):
        raise AssertionError("the kinematic drive has no wheels")

    def advance(self, dt):
        pass

    def measure(self, name):
        return BodyState(*self.poses[name][:3])

    def close(self):
        pass


def benchmark_positions(options, steps):
    """The loop of BenchmarkRunner._run_episode, with the positions of every step."""
    bench, seed = options.bench, options.episode_seed
    path = resolve_scenario(options.scenario)
    env = IRSimGymEnv(
        path,
        max_episode_steps=bench.max_steps,
        arrival_threshold=bench.goal_tolerance,
        seed=seed,
        command_kinematics=command_kinematics(bench.method, path),
        start_jitter=bench.start_jitter,
    )
    perception = PerceptionNoise(bench.perception_config(options.scenario), dt=env.sim.step_time)
    controller = create_controller(
        bench.method, env, {"arrival_threshold": bench.goal_tolerance, "perception": perception}
    )
    perception.reset(seed)
    observation, _ = env.reset(seed=seed)
    controller.reset(seed)
    collector = MetricCollector(
        env.sim, dt=env.sim.step_time, max_steps=bench.max_steps,
        goal_tolerance=bench.goal_tolerance, velocity_epsilon=bench.velocity_epsilon,
        deadlock_time=bench.deadlock_time, contact_tolerance=bench.contact_tolerance,
    )  # fmt: skip
    positions = []
    for step in range(1, steps + 1):
        controller.sense(env.sim)
        commands = np.asarray(controller.act(env.sim, observation), dtype=np.float64)
        collector.record_commands(commands)
        space = env.action_space
        observation, _, terminated, truncated, _ = env.step(
            np.clip(commands, space.low, space.high).astype(np.float32)
        )
        collector.record_step(step * env.sim.step_time)
        positions.append([position(b) for b in (*env.sim.robot_list, *env.sim.obstacle_list)])
        if terminated or truncated:
            break
    env.close()
    return np.array(positions), collector.finish(options.scenario, seed).to_dict()


class SameEpisodeAsTheBenchmark(unittest.TestCase):
    def compare(self, method, scenario, max_steps):
        options = EpisodeOptions(method=method, scenario=scenario, max_steps=max_steps)
        expected, metrics = benchmark_positions(options, max_steps)
        controller = TeamController(options)
        episode = Episode(options, IdealScene())
        positions = []
        while not episode.finished:
            episode.step(controller.decide(episode.states()))
            sim = episode.world.sim
            positions.append([position(b) for b in (*sim.robot_list, *sim.obstacle_list)])
        self.assertEqual(len(positions), len(expected))
        np.testing.assert_allclose(np.array(positions), expected, atol=1e-6)
        result = episode.result()
        for key in ("steps", "success", "successful_robots", "collisions_total"):
            self.assertEqual(result[key], metrics[key], key)
        self.assertAlmostEqual(result["mean_arrival_time"], metrics["mean_arrival_time"])
        controller.close()
        episode.close()

    def test_omni_robots_with_moving_obstacles(self):
        self.compare("orca", "H_env2", 300)

    def test_differential_robots(self):
        self.compare("nhorca", "NH_R6_env0", 300)

    def test_mixed_team_commanded_as_omni(self):
        self.compare("orca", "env1", 150)

    def test_mixed_team_commanded_as_differential(self):
        self.compare("nhorca", "env1", 150)

    def test_perception_noise(self):
        self.compare("orca", "H_env5_medium", 80)

    def test_team_with_different_starts_is_refused(self):
        options = EpisodeOptions(scenario="H_env2")
        controller = TeamController(options)
        states = controller.world.states()
        states[0] = states[0]._replace(x=states[0].x + 1.0)
        with self.assertRaises(ValueError):
            controller.decide(states)
        controller.close()


if __name__ == "__main__":
    unittest.main()
