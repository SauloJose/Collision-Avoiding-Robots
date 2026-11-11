from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import yaml

from src.bench.benchmark import (
    BenchmarkConfig,
    BenchmarkSummary,
    default_scenarios_for_method,
    format_summary_table,
    resolve_scenario,
)
from src.bench.controllers import available_methods, create_controller
from src.adapter import IRSimAdapter, Mode
from src.bench.metrics import MetricCollector
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.dwa import DWA


class _Circle:
    def __init__(self, x: float, *, kinematics: str = "omni") -> None:
        self.state = np.array([[x], [0.0], [0.0]])
        self.goal = np.array([[9.0], [0.0]])
        self.radius = 0.5
        self.shape = "circle"
        self.kinematics = kinematics
        self.velocity = np.zeros((2, 1))
        self.vel_min = np.array([[-1.0], [-1.0]])
        self.vel_max = np.array([[1.0], [1.0]])
        self.vertices = None


class _Sim:
    step_time = 0.1

    def __init__(self) -> None:
        self.robot_list = [_Circle(0.0), _Circle(1.0)]
        self.obstacle_list = [_Circle(8.0, kinematics="static")]


class _EastwardPlanner:
    def compute_velocities(
        self, *, positions, velocities, goals, radii,
        static_pos, static_radii, static_lines,
    ) -> np.ndarray:
        del velocities, goals, radii, static_pos, static_radii, static_lines
        return np.tile([0.5, 0.0], (len(positions), 1))


class BenchmarkMetricsTests(unittest.TestCase):
    def test_shared_runner_steps_and_closes_gym_environment(self) -> None:
        environment_path = (
            Path(__file__).resolve().parents[2]
            / "environments"
            / "teste"
            / "homo"
            / "circular"
            / "holonomic"
            / "objects"
            / "none"
            / "homo_env_2.yaml"
        )
        env = IRSimGymEnv(environment_path, max_episode_steps=1)

        result = run_gymnasium_policy(
            env,
            lambda sim, observation: np.zeros(
                (len(sim.robot_list), 2),
                dtype=np.float32,
            ),
            max_steps=1,
        )

        self.assertEqual(result.steps, 1)
        self.assertTrue(result.truncated)
        self.assertIsNone(env.sim)

    def test_omni_world_velocity_is_converted_to_body_command(self) -> None:
        environment_path = resolve_scenario("H_env4")
        env = IRSimGymEnv(environment_path, max_episode_steps=1)
        adapter = IRSimAdapter(_EastwardPlanner(), mode=Mode.OMNI)
        try:
            observation, _ = env.reset(seed=11)
            robot = env.sim.robot_list[0]
            start = np.asarray(robot.state, dtype=np.float64).reshape(-1)[:2].copy()
            action = adapter.act(env.sim, observation)
            np.testing.assert_allclose(action[0], [0.0, 0.5], atol=3e-6)

            observation, _, _, _, _ = env.step(action)
            position = np.asarray(env.sim.robot_list[0].state).reshape(-1)[:2]
            np.testing.assert_allclose(position - start, [0.05, 0.0], atol=1e-5)
            np.testing.assert_allclose(observation["robots"][0, 5:7], [0.5, 0.0], atol=1e-5)
        finally:
            env.close()

    def test_dwa_uses_polygon_geometry_and_supports_differential_teams(self) -> None:
        vertices = np.array(
            [[0.0, 7.5], [4.0, 7.5], [4.0, 12.0], [0.0, 12.0]]
        )
        points = np.array([[[1.0, 7.0]], [[2.0, 8.0]]])
        clearances, inside = DWA._polygon_clearance(points, vertices)
        np.testing.assert_allclose(clearances[:, 0], [0.5, 0.5])
        np.testing.assert_array_equal(inside[:, 0], [False, True])

        env = IRSimGymEnv(resolve_scenario("NH_env2"), max_episode_steps=1)
        try:
            observation, _ = env.reset(seed=7)
            controller = create_controller("dwa", env, {})
            commands = controller.act(env.sim, observation)
            self.assertEqual(commands.shape, (len(env.sim.robot_list), 2))
            self.assertTrue(np.isfinite(commands).all())
            self.assertTrue(np.any(commands[:, 0] > 0.0))
        finally:
            env.close()

    def test_default_scenarios_follow_method_kinematics(self) -> None:
        self.assertEqual(
            BenchmarkConfig(method="orca").scenarios,
            ("env1", "H_env2", "H_env3", "H_env4", "H_env5", "env6"),
        )
        self.assertEqual(
            BenchmarkConfig(method="nhorca").scenarios,
            ("env1", "NH_env2", "NH_env3", "NH_env4", "NH_env5", "env6"),
        )
        self.assertEqual(
            BenchmarkConfig(method="dwa").scenarios,
            ("NH_env2", "NH_env3", "NH_env4", "NH_env5"),
        )
        self.assertEqual(
            BenchmarkConfig(method="hpstn").scenarios,
            ("NH_env2", "NH_env3", "NH_env4", "NH_env5"),
        )
        self.assertEqual(
            default_scenarios_for_method("rlrvo"),
            ("env1", "H_env2", "NH_env2", "H_env3", "NH_env3",
             "H_env4", "NH_env4", "H_env5", "NH_env5", "env6"),
        )
        self.assertEqual(
            BenchmarkConfig(method="orca", scenarios=("H_env3",)).scenarios,
            ("H_env3",),
        )

    def test_benchmark_robot_and_goal_labels_are_sequential(self) -> None:
        benchmark_dir = Path(__file__).resolve().parents[2] / "environments" / "benchmark"
        scenario_files = sorted(benchmark_dir.glob("cenario[1-6]/*.yaml"))
        self.assertEqual(len(scenario_files), 14)
        for scenario_file in scenario_files:
            environment = yaml.safe_load(scenario_file.read_text(encoding="utf-8"))
            robots = environment["robot"]
            for robot_id, robot in enumerate(robots):
                self.assertEqual(robot["name"], f"r{robot_id}", scenario_file.name)
                self.assertTrue(robot["plot"]["show_text"])
                self.assertTrue(robot["plot"]["show_goal_text"])

        env = IRSimGymEnv(resolve_scenario("NH_env4"), max_episode_steps=1)
        try:
            for robot_id, robot in enumerate(env.sim.robot_list):
                self.assertEqual(robot._get_text(), f"r{robot_id}")
                self.assertEqual(robot._get_goal_text(), f"g{robot_id}")
        finally:
            env.close()

    def test_summary_table_formats_episode_mean_and_standard_deviation(self) -> None:
        def episode(success: bool, completion: float) -> dict:
            return {
                "success": success,
                "collisions_total": 1,
                "collisions_dynamic": 0,
                "robots": [{"collisions_robot": 0, "collisions_static": 1}],
                "kinematic_violations": 0,
                "decision_count": 10,
                "mean_freeze_time_per_robot": 0.0,
                "freeze_incident": False,
                "min_clearance": 0.25,
                "mean_arrival_time": completion - 0.2,
                "time_to_completion": completion,
                "mean_distance_travelled": 3.5,
                "decision_times_ms": {"median": 1.0, "p95": 2.0},
            }

        summary = BenchmarkSummary(
            method="orca",
            config={"episodes": 2},
            scenarios={
                "H_env2": {
                    "episode_results": [
                        episode(True, 4.0),
                        episode(False, 6.0),
                    ]
                }
            },
        )

        table = format_summary_table(summary)

        self.assertIn("Método: ORCA | Episódios por cenário: 2", table)
        self.assertIn("H_env2", table)
        self.assertIn("50.00 ± 70.71", table)
        self.assertIn("5.00 ± 1.41", table)

    def test_contact_transitions_freeze_and_clearance(self) -> None:
        sim = _Sim()
        metrics = MetricCollector(
            sim,
            dt=sim.step_time,
            max_steps=4,
            goal_tolerance=0.1,
            velocity_epsilon=0.02,
            deadlock_time=0.05,
        )
        metrics.record_commands(np.zeros((2, 2)))
        metrics.record_step(0.1)
        self.assertEqual([robot.collisions_robot for robot in metrics.robots], [1, 1])
        self.assertEqual([robot.min_clearance for robot in metrics.robots], [0.0, 0.0])
        self.assertTrue(metrics.finish("unit", 0).freeze_incident)

        metrics.record_commands(np.zeros((2, 2)))
        sim.robot_list[1].state[0, 0] = 2.0
        metrics.record_step(0.2)
        metrics.record_commands(np.zeros((2, 2)))
        sim.robot_list[1].state[0, 0] = 1.0
        metrics.record_step(0.3)
        self.assertEqual([robot.collisions_robot for robot in metrics.robots], [2, 2])

    def test_kinematic_violations_use_pre_clipped_command(self) -> None:
        sim = _Sim()
        metrics = MetricCollector(
            sim,
            dt=sim.step_time,
            max_steps=1,
            goal_tolerance=0.1,
            velocity_epsilon=0.02,
            deadlock_time=1.0,
            acceleration_limits=(1.0, 1.0),
        )
        metrics.record_commands(np.array([[2.0, 0.0], [0.0, 0.0]]))
        self.assertEqual([robot.kinematic_violations for robot in metrics.robots], [1, 0])

    def test_scenarios_and_methods_are_registered(self) -> None:
        scenarios = ("env1", "env6") + tuple(
            f"{variant}_env{index}"
            for index in range(2, 6)
            for variant in ("H", "NH")
        )
        for scenario in scenarios:
            self.assertTrue(resolve_scenario(scenario).is_file())
        for scenario in scenarios[2:]:
            environment_path = resolve_scenario(scenario)
            environment = yaml.safe_load(
                Path(environment_path).read_text(encoding="utf-8")
            )
            original = yaml.safe_load(
                (Path(environment_path).parent / f"env{scenario[-1]}.yaml").read_text(
                    encoding="utf-8"
                )
            )
            robots = environment["robot"]
            expected_kinematics = "omni" if scenario.startswith("H_") else "diff"
            self.assertTrue(
                all(
                    robot["kinematics"]["name"] == expected_kinematics
                    for robot in robots
                )
            )
            expected_color = "g" if expected_kinematics == "omni" else "b"
            self.assertTrue(all(robot["color"] == expected_color for robot in robots))
            self.assertEqual(environment["obstacle"], original["obstacle"])
            self.assertEqual(len(robots), len(original["robot"]))
            for robot, original_robot in zip(robots, original["robot"]):
                self.assertEqual(robot["state"], original_robot["state"])
                self.assertEqual(robot["goal"], original_robot["goal"])
                self.assertEqual(robot["shape"], original_robot["shape"])
                self.assertEqual(
                    robot["vel_max"],
                    [1.0, 1.0] if expected_kinematics == "omni" else [1.0, 3.1416],
                )
                self.assertEqual(
                    robot["vel_min"],
                    [-1.0, -1.0] if expected_kinematics == "omni" else [-1.0, -3.1416],
                )
        self.assertTrue(
            {
                "orca",
                "rvo",
                "sorca",
                "nhorca",
                "vo",
                "dwa",
                "rlrvo",
                "hpstn",
            }.issubset(available_methods())
        )


if __name__ == "__main__":
    unittest.main()
