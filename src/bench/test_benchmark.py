from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import yaml

from src.bench.benchmark import resolve_scenario
from src.bench.controllers import available_methods
from src.bench.metrics import MetricCollector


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


class BenchmarkMetricsTests(unittest.TestCase):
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
                    [1.5, 1.5] if expected_kinematics == "omni" else [1.0, 3.1416],
                )
                self.assertEqual(
                    robot["vel_min"],
                    [-1.5, -1.5] if expected_kinematics == "omni" else [0.0, -3.1416],
                )
        self.assertTrue({"orca", "rvo", "sorca", "nhorca", "vo", "dwa", "rlrvo"}.issubset(
            available_methods()
        ))


if __name__ == "__main__":
    unittest.main()
