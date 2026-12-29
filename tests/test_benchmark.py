"""Tests of the benchmark. From the root: python -m unittest tests.test_benchmark"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import matplotlib
import numpy as np
import yaml

from src.adapter import RADIUS_FACTOR, IRSimAdapter
from src.bench import benchmark, check_methods, command_line, config_file, methods
from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner
from src.bench.controllers import create_controller, load_policy, planner_parameters
from src.bench.methods import ROOT_DIR, all_methods, available_methods, get_method
from src.bench.metrics import MetricCollector
from src.bench.perception import PerceptionConfig, PerceptionNoise
from src.bench.progress import ScenarioLoad, TimeEstimator, format_duration, team_size
from src.bench.report import REPORT_PATH, BenchmarkSummary, format_summary_table
from src.bench.scenarios import (
    BENCHMARK_DIR,
    command_kinematics,
    episode_seeds,
    method_scenarios,
    noise_level_of,
    read_world,
    resolve_scenario,
    scenario_catalog,
)
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.scene import final_goal, goals_left, is_moving, read_obstacles, update_moving, vertices

# Every planner of conf/methods: a new one is tested without changing this file.
PLANNERS = tuple(m.name for m in all_methods().values() if not m.is_learned)
# Kinematics of the methods of the repository.
BUILT_IN = {
    "orca": "omni", "rvo": "omni", "vo": "omni", "avocado": "omni", "sorca": "diff",
    "nhorca": "diff", "ddavocado": "diff", "dwa": "diff", "heterca": "diff",
    "rlrvo": "diff", "hpstn": "diff", "hybridrl": "diff",
}  # fmt: skip
LEARNED = {"rlrvo", "hpstn", "hybridrl"}
# YAMLs of environments/benchmark that mix omni and diff robots.
MIXED = ("NO_env1", "env1", "NO_C_env1", "C_env1", "NO_COR_env1", "COR_env1", "env6")


def robot_kinematics(scenario: str) -> set[str]:
    return {r["kinematics"]["name"] for r in read_world(resolve_scenario(scenario))["robot"]}


def make_env(scenario: str, **options) -> IRSimGymEnv:
    return IRSimGymEnv(resolve_scenario(scenario), **options)


# r0 goes to (6, 2) and then to (6, 8) when GOAL is a sequence; r1 has a single goal, far away.
WAYPOINT_WORLD = """\
world: {width: 12, height: 12, offset: [0, 0], step_time: 0.1, control_mode: manual}
robot:
  - {kinematics: {name: KIN}, name: r0, shape: {name: circle, radius: 0.2}, state: [2.0, 2.0, 0.0],
     goal: GOAL, vel_max: [1.5, 1.5], vel_min: VMIN, color: 'g'}
  - {kinematics: {name: KIN}, name: r1, shape: {name: circle, radius: 0.2}, state: [10.0, 10.0, 1.5708],
     goal: [10.0, 10.5, 0.0], vel_max: [1.5, 1.5], vel_min: VMIN, color: 'g'}
"""
THREE_LEVELS = "[[[6.0, 2.0, 0.0], [6.0, 8.0, 0.0]]]"


def final_goal_of_yaml(goal: list) -> list:
    """[x, y, theta], or the last goal of a sequence of one robot ([[[x, y, theta], ...]])."""
    return goal[0][-1] if isinstance(goal[0], list) else goal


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


class _Recorder:
    """Holonomic planner that only keeps what it received and sends every robot to the east."""

    def reset(self, seed=None):
        self.calls = []

    def compute_velocities(self, positions, velocities, goals, radii, obstacles):
        self.calls.append((positions, velocities, goals, radii, obstacles))
        return np.tile([0.5, 0.0], (len(positions), 1))

    def compute_velocity(self, index, positions, velocities, goals, radii, obstacles):
        self.calls.append((positions, velocities, goals, radii, obstacles))
        return np.array([0.5, 0.0])


class SceneTests(unittest.TestCase):
    def test_circles_are_circles_although_they_expose_vertices(self) -> None:
        # Regression: the circle of IR-Sim has 64 vertices and became a polygon.
        env = make_env("H_R6_env0")
        self.addCleanup(env.close)
        world = read_obstacles(env.sim)
        circles = [o for o in env.sim.obstacle_list if o.shape == "circle"]
        self.assertTrue(circles)
        self.assertEqual(len(world.circle_pos), len(circles))
        self.assertTrue(all(len(p) == 4 for p in world.polygons))

    def test_polygons_are_counter_clockwise(self) -> None:
        for points in ([[0, 0], [2, 0], [2, 1], [0, 1]], [[0, 1], [2, 1], [2, 0], [0, 0]]):
            polygon = vertices(SimpleNamespace(vertices=np.array(points, dtype=float).T))
            x, y = polygon[:, 0], polygon[:, 1]
            area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
            self.assertAlmostEqual(float(area), 2.0)

    def test_moving_obstacles_are_read_again_every_step(self) -> None:
        # Regression: in the ORCA family they stayed frozen at their initial position.
        env = make_env("H_env2", seed=3)
        self.addCleanup(env.close)
        first = read_obstacles(env.sim)
        self.assertEqual(len(first.moving_pos), sum(is_moving(o) for o in env.sim.obstacle_list))
        self.assertGreater(len(first.moving_pos), 0)
        for _ in range(20):
            env.step(np.zeros_like(env.action_space.low))
        later = update_moving(env.sim, first)
        self.assertGreater(float(np.abs(later.moving_pos - first.moving_pos).max()), 0.01)
        self.assertIs(later.polygons, first.polygons)


class AdapterTests(unittest.TestCase):
    def test_omni_world_velocity_is_converted_to_body_command(self) -> None:
        env = make_env("H_env4", max_episode_steps=1)
        self.addCleanup(env.close)
        adapter = IRSimAdapter(_Recorder())
        adapter.reset()
        observation, _ = env.reset(seed=11)
        start = np.asarray(env.sim.robot_list[0].state).reshape(-1)[:2].copy()
        action = adapter.act(env.sim, observation)
        np.testing.assert_allclose(action[0], [0.0, 0.5], atol=3e-6)

        observation, _, _, _, _ = env.step(action.astype(np.float32))
        position = np.asarray(env.sim.robot_list[0].state).reshape(-1)[:2]
        np.testing.assert_allclose(position - start, [0.05, 0.0], atol=1e-5)
        np.testing.assert_allclose(observation["robots"][0, 5:7], [0.5, 0.0], atol=1e-5)

    def test_planner_sees_enlarged_robots_and_the_obstacles(self) -> None:
        env = make_env("H_env2")
        self.addCleanup(env.close)
        planner = _Recorder()
        adapter = IRSimAdapter(planner)
        adapter.reset()
        adapter.act(env.sim)
        _, _, _, radii, world = planner.calls[-1]
        real = [float(r.radius) for r in env.sim.robot_list]
        np.testing.assert_allclose(radii, RADIUS_FACTOR * np.array(real))
        truth = read_obstacles(env.sim)
        np.testing.assert_allclose(world.moving_radii, RADIUS_FACTOR * truth.moving_radii)
        self.assertGreater(len(world.polygons) + len(world.circle_pos), 0)

    def test_perception_noise_reaches_every_planner(self) -> None:
        # Regression: the noise did not reach ORCA, RVO, S-ORCA, NH-ORCA, and DWA.
        for method in set(BUILT_IN) - LEARNED:  # a new method may not use the other robots
            with self.subTest(method=method):
                omni = get_method(method).holonomic
                env = make_env("H_env5_high" if omni else "NH_env5_high", seed=1)
                self.addCleanup(env.close)
                noise = PerceptionNoise(PerceptionConfig(pos_std=0.3), dt=0.1)
                noise.reset(5)
                clear = create_controller(method, env, {})
                noisy = create_controller(method, env, {"perception": noise})
                for controller in (clear, noisy):
                    controller.reset(5)
                different = False
                for _ in range(40):
                    reference = clear.act(env.sim, {})
                    different |= not np.allclose(reference, noisy.act(env.sim, {}), atol=1e-3)
                    env.step(
                        np.clip(reference, env.action_space.low, env.action_space.high).astype(
                            np.float32
                        )
                    )
                self.assertTrue(different)

    def test_localization_error_reaches_every_method(self) -> None:
        # Only this error: the others stay exact, so any difference comes from the own position.
        for method in BUILT_IN:
            with self.subTest(method=method):
                omni = get_method(method).holonomic
                noise = PerceptionNoise(PerceptionConfig(localization_std=0.3), dt=0.1)
                commands = []
                for perception in (None, noise):
                    env = make_env("H_R6_env0" if omni else "NH_R6_env0", seed=1)
                    self.addCleanup(env.close)
                    observation, _ = env.reset(seed=1)
                    controller = create_controller(method, env, {"perception": perception})
                    controller.reset(5)
                    commands.append(np.array(controller.act(env.sim, observation)))
                self.assertFalse(np.allclose(*commands, atol=1e-3))

    def test_localization_error_is_only_of_the_own_position(self) -> None:
        pos = np.arange(8.0).reshape(4, 2)
        vel = np.ones((4, 2))
        both = PerceptionNoise(PerceptionConfig(pos_std=0.1, localization_std=0.2), dt=0.1)
        others = PerceptionNoise(PerceptionConfig(pos_std=0.1), dt=0.1)
        alone = PerceptionNoise(PerceptionConfig(localization_std=0.2), dt=0.1)
        for noise in (both, others, alone):
            noise.reset(7)
        own = np.arange(3)
        neighbor = ~np.eye(3, 4, dtype=bool)
        errors = []
        for _ in range(2000):
            seen, seen_vel = both.observe_per_observer(pos, vel, 3)
            reference, reference_vel = others.observe_per_observer(pos, vel, 3)
            # The noise of the others is the same with and without the localization error.
            np.testing.assert_array_equal(seen[neighbor], reference[neighbor])
            np.testing.assert_array_equal(seen_vel, reference_vel)
            np.testing.assert_array_equal(reference[own, own], pos[:3])
            np.testing.assert_array_equal(seen_vel[own, own], vel[:3])
            exact, exact_vel = alone.observe_per_observer(pos, vel, 3)
            np.testing.assert_array_equal(exact[neighbor], np.stack([pos] * 3)[neighbor])
            np.testing.assert_array_equal(exact_vel, np.ones((3, 4, 2)))
            np.testing.assert_array_equal(exact[own, own], seen[own, own])  # same seed
            errors.append(seen[own, own] - pos[:3])
        self.assertAlmostEqual(float(np.std(errors)), 0.2, delta=0.01)
        self.assertAlmostEqual(float(np.mean(errors)), 0.0, delta=0.01)

    def test_every_planner_runs_on_every_kind_of_scenario(self) -> None:
        for method in PLANNERS:
            for base in ("env2", "env3", "R6_env0"):
                scenario = f"{'H' if get_method(method).holonomic else 'NH'}_{base}"
                with self.subTest(method=method, scenario=scenario):
                    env = make_env(scenario, seed=2)
                    controller = create_controller(method, env, {"arrival_threshold": 0.2})
                    controller.reset()
                    for _ in range(5):
                        command = np.asarray(controller.act(env.sim, {}), dtype=np.float64)
                        self.assertEqual(command.shape, env.action_space.shape)
                        self.assertTrue(np.isfinite(command).all())
                        env.step(
                            np.clip(command, env.action_space.low, env.action_space.high).astype(
                                np.float32
                            )
                        )
                    env.close()

    def test_wrong_kinematics_is_refused(self) -> None:
        env = make_env("NH_env3")
        self.addCleanup(env.close)
        with self.assertRaises(ValueError):
            create_controller("orca", env, {})

    def test_only_orca_and_the_avocado_methods_use_calibrated_values(self) -> None:
        calibrated = {m.name: m.calibrated for m in all_methods().values() if m.calibrated}
        self.assertTrue({"orca", "avocado", "ddavocado"} <= set(calibrated))
        self.assertFalse({"vo", "rvo", "sorca", "nhorca", "dwa", "heterca"} & set(calibrated))
        self.assertEqual(calibrated["ddavocado"], calibrated["avocado"])
        for method in PLANNERS:
            with self.subTest(method=method):
                env = make_env("H_env3" if get_method(method).holonomic else "NH_env3")
                self.addCleanup(env.close)
                planner = create_controller(method, env, {}).planner
                table = get_method(method).calibrated
                self.assertEqual({k: getattr(planner, k) for k in table}, table)
                if method == "orca":  # literal values, not read from the YAML
                    self.assertEqual(
                        (planner.d_max, planner.max_neighbors, planner.t_h, planner.t_h_obst),
                        (3.0, 10, 1.0, 1.0),
                    )
                    self.assertEqual((planner.base_bias, planner.noise_scale), (0.10, 0.02))
                if method in ("sorca", "nhorca"):  # they are subclasses of ORCA
                    self.assertEqual((planner.base_bias, planner.d_max), (0.0, 15.0))
                if method in ("avocado", "ddavocado"):  # literal values, not read from the YAML
                    self.assertEqual(
                        (planner.max_neighbors, planner.time_horizon, planner.time_horizon_obst),
                        (14, 1.0, 1.5),
                    )
                    self.assertEqual((planner.base_bias, planner.noise_scale), (0.15, 0.02))
                    self.assertEqual((planner.neighbor_dist, planner.max_noise), (2.5, 5e-4))
                if method == "ddavocado":  # what is its own is not calibrated
                    self.assertEqual((planner.error_max, planner.T_maneuver), (0.1, 0.35))
                if method == "heterca":  # as written in the article
                    self.assertFalse(planner.ignore_robots or planner.rightmost)
                if method in ("avocado", "ddavocado"):  # below 1 the adaptation is off and it becomes plain ORCA
                    self.assertGreater(planner.const_alpha, 1.0)

    def test_planner_parameters_can_be_overridden(self) -> None:
        env = make_env("H_env3")
        self.addCleanup(env.close)
        controller = create_controller("orca", env, {"planner": {"t_h": 3.5}, "radius_factor": 1.0})
        self.assertEqual(controller.planner.t_h, 3.5)
        self.assertEqual(controller.radius_factor, 1.0)
        parameters = planner_parameters("dwa", make_env("NH_env3"), {"arrival_threshold": 0.3})
        self.assertEqual(
            (parameters["v_max"], parameters["w_max"], parameters["v_min"]), (1.5, 1.5, 0.0)
        )
        self.assertEqual(parameters["goal_tolerance"], 0.3)

    def test_heter_ca_receives_the_limits_of_each_robot(self):
        env = make_env("NH_env1")
        self.addCleanup(env.close)
        parameters = planner_parameters("heterca", env, {})
        self.assertEqual(len(parameters["v_max"]), len(env.sim.robot_list))
        self.assertEqual(len(parameters["w_max"]), len(env.sim.robot_list))

    def test_sensor_is_read_once_per_step(self):
        env = make_env("NH_R6_env0")
        self.addCleanup(env.close)
        controller = create_controller("heterca", env, {})
        controller.reset()
        planner, calls = controller.planner, []
        read = planner.sense
        planner.sense = lambda sim: (calls.append(1), read(sim))
        for _ in range(3):  # the runner reads it before the decision time
            controller.sense(env.sim)
            controller.act(env.sim, {})
        self.assertEqual(len(calls), 3)
        controller.act(env.sim, {})  # without the runner, the decision reads it
        self.assertEqual(len(calls), 4)
        self.assertEqual(planner.scans.shape, (6, 221))


class EnvironmentTests(unittest.TestCase):
    @staticmethod
    def starts(env: IRSimGymEnv) -> np.ndarray:
        return np.array([np.asarray(r.state).reshape(-1)[:3] for r in env.sim.robot_list])

    def waypoint_env(self, kinematics: str, goal: str = THREE_LEVELS, **options) -> IRSimGymEnv:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / f"waypoints_{kinematics}.yaml"
        vmin = "[-1.5, -1.5]" if kinematics == "omni" else "[0, -1.5]"
        text = WAYPOINT_WORLD.replace("KIN", kinematics).replace("GOAL", goal)
        path.write_text(text.replace("VMIN", vmin), encoding="utf-8")
        env = IRSimGymEnv(path, max_episode_steps=300, **options)
        self.addCleanup(env.close)
        return env

    def test_a_sequence_of_goals_needs_three_levels_in_the_yaml(self) -> None:
        env = self.waypoint_env("omni", start_jitter=0.05)
        for seed in (1, 2):  # every reset restores the sequence
            env.reset(seed=seed)
            first, other = env.sim.robot_list
            self.assertEqual((goals_left(first), goals_left(other)), (2, 1))
            np.testing.assert_allclose(final_goal(first), [6.0, 8.0])
            np.testing.assert_allclose(np.asarray(first.goal).reshape(-1)[:2], [6.0, 2.0])
        # Two levels are the goals of two objects: IR-Sim keeps only the first, without a warning.
        env = self.waypoint_env("omni", goal="[[6.0, 2.0, 0.0], [6.0, 8.0, 0.0]]")
        env.reset(seed=1)
        self.assertEqual(goals_left(env.sim.robot_list[0]), 1)

    def test_the_episode_ends_only_at_the_last_goal(self) -> None:
        # DWA stops inside the tolerance: IR-Sim alone (0.1 m) would never move it on.
        for method, kinematics in (("orca", "omni"), ("dwa", "diff")):
            with self.subTest(method=method):
                env = self.waypoint_env(kinematics, arrival_threshold=0.2)
                observation, _ = env.reset(seed=1)
                controller = create_controller(method, env, {"arrival_threshold": 0.2})
                controller.reset()
                metrics = MetricCollector(
                    env.sim, dt=0.1, max_steps=300, goal_tolerance=0.2,
                    velocity_epsilon=0.01, deadlock_time=2.0,
                )  # fmt: skip
                robot, moved_on = env.sim.robot_list[0], None
                for step in range(1, 301):
                    commands = np.asarray(controller.act(env.sim, observation), dtype=np.float64)
                    commands = np.clip(commands, env.action_space.low, env.action_space.high)
                    observation, _, terminated, truncated, info = env.step(commands.astype(np.float32))
                    metrics.record_step(step * 0.1)
                    if moved_on is None and goals_left(robot) == 1:
                        moved_on = step * 0.1
                        position = np.asarray(robot.state).reshape(-1)[:2]
                        self.assertLessEqual(np.linalg.norm(position - [6.0, 2.0]), 0.2)
                        self.assertFalse(terminated)
                    if terminated or truncated:
                        break
                self.assertTrue(terminated and info["is_success"])
                self.assertIsNotNone(moved_on)
                position = np.asarray(robot.state).reshape(-1)[:2]
                self.assertLessEqual(np.linalg.norm(position - [6.0, 8.0]), 0.2)
                arrival = metrics.robots[0].arrival_time
                self.assertGreater(arrival, moved_on + 2.0)  # 6 m after the first goal
                self.assertAlmostEqual(arrival, step * 0.1)

    def test_start_jitter_is_bounded_seeded_and_keeps_goals(self) -> None:
        fixed, jittered = make_env("NH_R14_env0"), make_env("NH_R14_env0", start_jitter=0.05)
        self.addCleanup(fixed.close)
        self.addCleanup(jittered.close)
        fixed.reset(seed=4)
        original, goals = self.starts(fixed), [r.goal for r in fixed.sim.robot_list]
        seen = []
        for seed in (4, 5, 4):
            jittered.reset(seed=seed)
            moved = self.starts(jittered)
            displacement = np.linalg.norm(moved[:, :2] - original[:, :2], axis=1)
            self.assertTrue(np.all(displacement <= 0.05 + 1e-9))
            self.assertGreater(float(displacement.max()), 0.0)
            np.testing.assert_allclose(moved[:, 2], original[:, 2])  # the heading does not change
            for robot, goal in zip(jittered.sim.robot_list, goals):
                np.testing.assert_allclose(robot.goal, goal)
            seen.append(moved)
        np.testing.assert_allclose(seen[0], seen[2])
        self.assertGreater(float(np.abs(seen[0] - seen[1]).max()), 1e-4)

    def test_start_jitter_is_the_same_for_every_method(self) -> None:
        omni = make_env("env1", start_jitter=0.05, command_kinematics="omni")
        diff = make_env("env1", start_jitter=0.05, command_kinematics="diff")
        self.addCleanup(omni.close)
        self.addCleanup(diff.close)
        omni.reset(seed=9)
        diff.reset(seed=9)
        np.testing.assert_allclose(self.starts(omni), self.starts(diff))

    def test_without_jitter_the_yaml_starts_are_kept(self) -> None:
        env = make_env("NH_R6_env0")
        self.addCleanup(env.close)
        env.reset(seed=1)
        first = self.starts(env)
        env.reset(seed=2)
        np.testing.assert_allclose(self.starts(env), first)

    def test_step_time_replaces_the_yaml_one_after_every_reset(self) -> None:
        default, fast = make_env("H_R6_env0"), make_env("H_R6_env0", step_time=0.05)
        self.addCleanup(default.close)
        self.addCleanup(fast.close)
        self.assertAlmostEqual(float(default.sim.step_time), 0.1)
        for env in (default, fast):
            env.reset(seed=3)
        self.assertAlmostEqual(float(fast.sim.step_time), 0.05)
        self.assertAlmostEqual(float(fast.sim.world_param.step_time), 0.05)
        before = [self.starts(env) for env in (default, fast)]
        command = np.zeros((len(fast.sim.robot_list), 2), dtype=np.float32)
        command[:, 0] = 1.0  # 1 m/s forward
        for env in (default, fast):
            env.step(command)
        moved = [
            np.linalg.norm(self.starts(env)[:, :2] - start[:, :2], axis=1)
            for env, start in zip((default, fast), before)
        ]
        np.testing.assert_allclose(moved[0], 0.1, atol=1e-6)
        np.testing.assert_allclose(moved[1], 0.05, atol=1e-6)
        with self.assertRaises(ValueError):
            make_env("H_R6_env0", step_time=0.0)

    def test_lidar_std_replaces_the_noise_of_the_yaml_after_every_reset(self) -> None:
        def stds(env: IRSimGymEnv) -> set[float]:
            return {
                float(sensor.std)
                for robot in env.sim.robot_list
                for sensor in robot.sensors
                if sensor.sensor_type == "lidar2d"
            }

        default, noisier = make_env("H_env5_high"), make_env("H_env5_high", lidar_std=0.3)
        self.addCleanup(default.close)
        self.addCleanup(noisier.close)
        for env in (default, noisier):
            env.reset(seed=1)
        self.assertEqual(stds(default), {0.15})
        self.assertEqual(stds(noisier), {0.3})
        with self.assertRaises(ValueError):
            make_env("H_env5_high", lidar_std=-0.1)

    def test_robot_speed_limits_replace_the_yaml_after_every_reset(self) -> None:
        env = make_env("NO_C_env1", command_kinematics="omni", robot_v_max=0.8, robot_w_max=2.5)
        self.addCleanup(env.close)
        env.reset(seed=1)
        for robot in env.sim.robot_list:
            np.testing.assert_allclose(robot.vel_max.reshape(-1), [0.8, 0.8])  # of the commands
            if hasattr(robot.kf, "drive_max"):  # differential robot, behind the converter
                np.testing.assert_allclose(robot.kf.drive_max, [0.8, 2.5])
                np.testing.assert_allclose(robot.kf.drive_min, [0.0, -2.5])
        np.testing.assert_allclose(env.action_space.high, 0.8)
        config = BenchmarkConfig(method="orca", robot_v_max=0.8, robot_w_max=2.5)
        self.assertIn("_vmax0.8_wmax2.5", config.output_path.name)
        with self.assertRaises(ValueError):
            make_env("NO_C_env1", robot_v_max=0.0)

    def test_show_lidar_draws_or_hides_the_lidars(self) -> None:
        # Regression: the ones that the observation of HPSTN adds were never drawn.
        backend = matplotlib.get_backend()
        self.addCleanup(matplotlib.use, backend)
        matplotlib.use("Agg")  # no window
        for method, show in (("hpstn", True), ("hpstn", False), ("dwa", True), ("dwa", False)):
            with self.subTest(method=method, show=show):
                env = make_env(
                    "NH_env4" if method == "dwa" else "NH_env3", render_mode="human",
                    render_interval=0.001, show_lidar=show,
                )  # fmt: skip
                observation, _ = env.reset(seed=1)
                create_controller(method, env, {}).act(env.sim, observation)
                env.step(np.zeros_like(env.action_space.low))
                sensors = [sensor for robot in env.sim.robot_list for sensor in robot.sensors]
                drawn = [any(a.axes is not None for a in s.plot_patch_list) for s in sensors]
                env.close()
                self.assertEqual(set(drawn), {show})

    def test_shared_runner_steps_and_closes_gym_environment(self) -> None:
        path = (
            BENCHMARK_DIR.parent / "teste" / "homo" / "circular" / "holonomic" / "objects" / "none"
            / "homo_env_2.yaml"
        )  # fmt: skip
        env = IRSimGymEnv(path, max_episode_steps=1)
        result = run_gymnasium_policy(
            env, lambda sim, _: np.zeros((len(sim.robot_list), 2), dtype=np.float32), max_steps=1
        )
        self.assertEqual((result.steps, result.info["step"]), (1, 1))
        self.assertIsNone(env.sim)


class ScenarioTests(unittest.TestCase):
    def test_default_scenarios_follow_method_kinematics(self) -> None:
        # conf/scenarios.yaml in its order: the scenarios of the kinematics of the method and the
        # mixed ones. Every scenario of the file is run by some method.
        listed = [name for names in scenario_catalog().values() for name in names]
        run = set()
        for method in available_methods():
            scenarios = method_scenarios(method)
            run.update(scenarios)
            self.assertEqual(scenarios, tuple(name for name in listed if name in scenarios))
            for scenario in listed:
                kinds = robot_kinematics(scenario)
                expected = kinds == {get_method(method).kinematics} or len(kinds) > 1
                self.assertEqual(scenario in scenarios, expected, (method, scenario))
        self.assertEqual(run, set(listed))
        self.assertEqual(
            BenchmarkConfig(method="orca", scenarios=("H_env3",)).scenarios, ("H_env3",)
        )

    def test_environment_n_keeps_the_scenarios_of_n_of_the_method(self) -> None:
        for method in available_methods():
            scenarios = method_scenarios(method)
            for n, names in scenario_catalog().items():
                expected = tuple(name for name in scenarios if name in names)
                if not expected:
                    with self.assertRaisesRegex(ValueError, f"no scenarios of environment {n}"):
                        method_scenarios(method, (n,))
                    continue
                config = BenchmarkConfig(method=method, environments=(n,))
                self.assertEqual(config.scenarios, expected, (method, n))
                self.assertEqual(config.output_path.name, f"results_{method}_env{n}.json")
        config = BenchmarkConfig(method="orca", environments=(6,))
        self.assertEqual(config.scenarios, scenario_catalog()[6])  # the warehouses, for every method

    def test_a_new_scenario_is_one_line_of_the_scenarios_file(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        (folder / "cenario7").mkdir()
        new = folder / "cenario7" / "H_env7.yaml"
        new.write_text(resolve_scenario("H_env3").read_text(encoding="utf-8-sig"), encoding="utf-8")
        listed = folder / "scenarios.yaml"
        listed.write_text("7:\n  - H_env7\n", encoding="utf-8")
        for name, value in (("BENCHMARK_DIR", folder), ("SCENARIOS_FILE", listed)):
            patch = mock.patch(f"src.bench.scenarios.{name}", value)
            patch.start()
            self.addCleanup(patch.stop)

        self.assertEqual(method_scenarios("orca"), ("H_env7",))
        self.assertEqual(method_scenarios("nhorca"), ())  # omni robots only
        self.assertEqual(resolve_scenario("H_env7"), new.resolve())
        with redirect_stdout(io.StringIO()):  # --environment accepts the numbers of the file
            (config,), _ = command_line.parse_args(
                ["--method", "orca", "--environment", "7", "--episodes", "1", "--max-steps", "2",
                 "--output", str(folder / "out" / "results.json")],
                config_dir=folder,
            )  # fmt: skip
        self.assertEqual(config.scenarios, ("H_env7",))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            summary = BenchmarkRunner(config).run()
        self.assertEqual(set(summary.scenarios), {"H_env7"})
        with self.assertRaisesRegex(ValueError, "no scenarios of environment 7"):
            BenchmarkConfig(method="nhorca", environments=(7,))
        with self.assertRaisesRegex(ValueError, "At least one scenario"):
            BenchmarkConfig(method="nhorca")

    def test_invalid_scenarios_files_name_the_file_and_the_reason(self) -> None:
        cases = {
            "1: [H_env1, H_env1]": "H_env1 appears more than once",
            "1: H_env1": "expected a list of scenario names",
            "one: [H_env1]": "'one' is not the number of an environment",
            "1: [H_env1.yaml]": "H_env1.yaml has no YAML",
            "3: [H_env1]": "H_env1 has no YAML",  # it is in cenario1/
            "- H_env1": "expected the scenarios of each environment",
            "1: [H_env1": "cannot be read",
        }
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for number, (text, reason) in enumerate(cases.items()):
            with self.subTest(text=text):
                path = Path(folder.name) / f"scenarios_{number}.yaml"
                path.write_text(text, encoding="utf-8")
                with mock.patch("src.bench.scenarios.SCENARIOS_FILE", path):
                    with self.assertRaisesRegex(ValueError, reason) as raised:
                        scenario_catalog()
                self.assertIn(path.name, str(raised.exception))
        # A whole environment commented out has no scenarios.
        path = Path(folder.name) / "commented.yaml"
        path.write_text("0:\n  # - H_R6_env0\n1: [H_env1]\n", encoding="utf-8")
        with mock.patch("src.bench.scenarios.SCENARIOS_FILE", path):
            self.assertEqual(scenario_catalog(), {0: (), 1: ("H_env1",)})
            self.assertEqual(method_scenarios("orca"), ("H_env1",))

    def test_names_outside_the_scenarios_file_are_found_by_file_name(self) -> None:
        self.assertNotIn("SO_env2", method_scenarios("nhorca"))
        self.assertEqual(resolve_scenario("SO_env2"), BENCHMARK_DIR / "cenario2" / "SO_env2.yaml")
        self.assertEqual(resolve_scenario("worlds/world"), BENCHMARK_DIR / "worlds" / "world.yaml")
        with self.assertRaisesRegex(FileNotFoundError, "missing_scenario"):
            resolve_scenario("missing_scenario")

    def test_a_scenario_given_by_its_path_is_the_same_scenario(self) -> None:
        # Regression: the path of a YAML lost the noise of its level and changed the seeds.
        name, path = "NH_env5_high", "environments/benchmark/cenario5/NH_env5_high.yaml"
        self.assertEqual(noise_level_of(path), "high")
        self.assertEqual(episode_seeds(3, path, 4), episode_seeds(3, name, 4))
        results = []
        for scenario in (name, path):
            with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
                config = BenchmarkConfig(
                    method="dwa", scenarios=(scenario,), episodes=1, max_steps=5,
                    lidar_level_std={"high": 0.3}, output_path=Path(folder) / "results.json",
                )  # fmt: skip
                summary = BenchmarkRunner(config).run()
            (std,) = summary.config["perception_pos_std_by_scenario"].values()
            self.assertEqual(std, 0.10)
            (episode,) = summary.scenarios[scenario]["episode_results"]
            results.append([(r["distance_travelled"], r["min_clearance"]) for r in episode["robots"]])
        self.assertEqual(*results)

    def test_a_repeated_scenario_runs_once(self) -> None:
        # Regression: it was counted twice in the progress bar and in the remaining time.
        config = BenchmarkConfig(method="orca", scenarios=("H_env3", "H_env2", "H_env3"))
        self.assertEqual(config.scenarios, ("H_env3", "H_env2"))

    def test_seeds_are_paired_between_the_noise_levels(self) -> None:
        seeds = [episode_seeds(0, f"H_env5{suffix}", 3) for suffix in ("", "_low", "_medium", "_high")]
        self.assertEqual([seeds[0]] * 3, seeds[1:])
        self.assertNotEqual(seeds[0], episode_seeds(0, "NH_env5", 3))
        self.assertEqual(len(set(seeds[0])), 3)

    def test_mixed_geometry_of_scenario_4_only_changes_the_shapes(self) -> None:
        for kind in ("H", "NH"):
            plain, mixed = (
                read_world(resolve_scenario(name)) for name in (f"{kind}_env4", f"{kind}_G_env4")
            )
            self.assertEqual(plain["obstacle"], mixed["obstacle"])
            self.assertEqual(plain["world"], mixed["world"])
            shapes = [robot.pop("shape")["name"] for robot in mixed["robot"]]
            self.assertEqual({robot.pop("shape")["name"] for robot in plain["robot"]}, {"circle"})
            self.assertEqual(sorted(shapes), ["circle"] * 5 + ["rectangle"] * 5)
            self.assertEqual(plain["robot"], mixed["robot"])
            # Paired: the same seeds, so the same displacement of the starts.
            self.assertEqual(
                episode_seeds(0, f"{kind}_env4", 1), episode_seeds(0, f"{kind}_G_env4", 1)
            )
            # Who exchanges places with whom: always a circle and a rectangle.
            at = {tuple(r["state"][:2]): s for r, s in zip(mixed["robot"], shapes)}
            for robot, shape in zip(mixed["robot"], shapes):
                self.assertNotEqual(at[tuple(robot["goal"][:2])], shape)

    def test_moving_obstacles_of_scenario_2(self) -> None:
        for name in ("H_env2", "NH_env2"):
            world = read_world(resolve_scenario(name))
            moving = [o for o in world["obstacle"] if "behavior" in o]
            self.assertEqual([o["number"] for o in moving], [2, 2])
            self.assertEqual(
                [o["behavior"].get("target_roles", "all") for o in moving], ["all", "obstacle"]
            )

    def test_moving_obstacles_of_scenario_6(self) -> None:
        # rvo: avoids the robots; dash: ignores them. Every one is red.
        for name in scenario_catalog()[6]:
            with self.subTest(scenario=name):
                world = read_world(resolve_scenario(name))
                moving = [o for o in world["obstacle"] if "behavior" in o]
                self.assertEqual({o["behavior"]["name"] for o in moving}, {"rvo", "dash"})
                self.assertEqual({o["color"] for o in moving}, {"r"})
                for obstacle in moving:
                    self.assertEqual(obstacle["number"], 1)
                    if obstacle["behavior"]["name"] == "dash":  # IR-Sim does not rotate its velocity
                        area = obstacle["distribution"]
                        self.assertEqual((area["range_low"][2], area["range_high"][2]), (0.0, 0.0))

    def test_moving_obstacles_keep_moving(self) -> None:
        # Regression: rvo of IR-Sim sees a rack as the circle around it, and the obstacles of the
        # aisles of scenario 6 stopped inside that circle.
        for name in ("H_env2", *scenario_catalog()[6]):
            with self.subTest(scenario=name):
                env = make_env(name, seed=0)
                for i, robot in enumerate(env.sim.robot_list):  # out of the way
                    robot.sensors, robot.lidar = [], None
                    robot.set_state(np.array([[-50.0 - 5 * i], [-50.0], [0.0]]), init=True)
                moving = [o for o in env.sim.obstacle_list if o.kinematics == "omni"]
                goals = np.array([np.ravel(o.goal)[:2] for o in moving])
                before = np.array([np.ravel(o.state)[:2] for o in moving])
                far = np.linalg.norm(goals - before, axis=1) > 0.5  # start and goal are random
                travel = np.zeros(len(moving))
                for _ in range(200):
                    env.sim.step(action=[np.zeros((2, 1))] * len(env.sim.robot_list))
                    now = np.array([np.ravel(o.state)[:2] for o in moving])
                    travel += np.linalg.norm(now - before, axis=1)
                    before = now
                self.assertGreater(float(travel[far].min()), 7.0)  # 10 m at 0.5 m/s

    def test_converter_is_used_only_in_mixed_scenarios(self) -> None:
        for scenario in MIXED:
            path = resolve_scenario(scenario)
            self.assertEqual(command_kinematics("orca", path), "omni")
            self.assertEqual(command_kinematics("nhorca", path), "diff")
            self.assertEqual(command_kinematics("hpstn", path), "diff")
        for scenario in ("H_env1", "NH_env1", "NO_env2", "NO_NH_env2", "NH_env5_high"):
            self.assertIsNone(command_kinematics("orca", resolve_scenario(scenario)))

    def test_every_benchmark_yaml_is_consistent(self) -> None:
        files = sorted(BENCHMARK_DIR.glob("cenario[0-6]/*.yaml"))
        self.assertGreater(len(files), 40)
        for path in files:
            with self.subTest(yaml=path.name):
                robots = read_world(path)["robot"]
                for index, robot in enumerate(robots):
                    self.assertEqual(robot["name"], f"r{index}")
                    # One robot per entry: a sequence of goals needs three levels. With two,
                    # IR-Sim keeps only the first goal, silently (docs/waypoints.md).
                    goal = robot["goal"]
                    self.assertFalse(
                        isinstance(goal[0], list) and not isinstance(goal[0][0], list),
                        f"{robot['name']}: write a sequence of goals as [[[x, y, theta], ...]]",
                    )
                    diff = robot["kinematics"]["name"] == "diff"
                    # Green: holonomic (omni). Blue: non-holonomic (diff).
                    self.assertEqual(robot["color"], "b" if diff else "g")
                    self.assertEqual(robot["vel_max"], [1.5, 1.5])
                    self.assertEqual(robot["vel_min"], [0, -1.5] if diff else [-1.5, -1.5])
                sizes = [
                    robot["shape"].get("radius")
                    or 0.5 * np.hypot(robot["shape"]["length"], robot["shape"]["width"])
                    for robot in robots
                ]
                ends = {
                    "state": [robot["state"] for robot in robots],
                    "goal": [final_goal_of_yaml(robot["goal"]) for robot in robots],
                }
                for key, values in ends.items():
                    points = np.array([value[:2] for value in values], dtype=float)
                    for i in range(len(robots)):
                        for j in range(i):
                            distance = float(np.linalg.norm(points[i] - points[j]))
                            self.assertGreaterEqual(distance, sizes[i] + sizes[j], (key, i, j))

    def test_robot_and_goal_labels_are_sequential(self) -> None:
        env = make_env("NH_env4", max_episode_steps=1)
        self.addCleanup(env.close)
        for robot_id, robot in enumerate(env.sim.robot_list):
            self.assertEqual(robot._get_text(), f"r{robot_id}")
            self.assertEqual(robot._get_goal_text(), f"g{robot_id}")

    def test_methods_are_registered(self) -> None:
        self.assertTrue(set(BUILT_IN) <= set(available_methods()))
        self.assertEqual({n: get_method(n).kinematics for n in BUILT_IN}, BUILT_IN)
        self.assertEqual({n for n in BUILT_IN if get_method(n).is_learned}, LEARNED)
        hidden = {n for n in BUILT_IN if not get_method(n).draw_lidar}
        self.assertEqual(hidden, {"orca", "nhorca", "avocado", "ddavocado", "rlrvo"})
        with self.assertRaisesRegex(ValueError, "Unknown benchmark method 'missing'"):
            BenchmarkConfig(method="missing")


class RegistrationTests(unittest.TestCase):
    """A method is one YAML: nothing else has to change to run it."""

    PLANNER = {"label": "New", "file": "src/orca.py", "class": "PyORCA", "kinematics": "omni"}

    def registry(self, **files: dict) -> Path:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for name, data in files.items():
            (Path(folder.name) / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
        patch = mock.patch.object(methods, "METHODS_DIR", Path(folder.name))
        patch.start()
        self.addCleanup(patch.stop)
        return Path(folder.name)

    def test_new_yaml_is_enough_to_run_a_method(self) -> None:
        omni_scenarios = method_scenarios("orca")
        folder = self.registry(
            new={
                **self.PLANNER,
                "draw_lidar": False,
                "parameters": {"t_h": 2.5},
                "calibrated": {"d_max": 4.0},
            },
            _draft={"anything": 1},  # files that start with "_" are not methods
        )
        self.assertEqual(available_methods(), ("new",))
        config = BenchmarkConfig(
            method="new", scenarios=("H_R6_env0", "C_env1"), episodes=1, max_steps=5,
            output_path=folder / "out" / "results.json",
        )  # fmt: skip
        self.assertFalse(config.show_lidar)
        summary = BenchmarkRunner(config).run()
        self.assertEqual(set(summary.scenarios), {"H_R6_env0", "C_env1"})
        self.assertEqual(summary.config["planner_parameters"], {"t_h": 2.5})
        self.assertEqual(summary.config["planner_calibration"], {"d_max": 4.0})
        self.assertIn("Method: NEW", format_summary_table(summary))
        self.assertEqual(method_scenarios("new"), omni_scenarios)
        with self.assertRaisesRegex(ValueError, "always runs on the CPU"):
            BenchmarkConfig(method="new", device="cuda")
        env = make_env("H_env3")
        self.addCleanup(env.close)
        planner = create_controller("new", env, {}).planner
        self.assertEqual((planner.t_h, planner.d_max, planner.dt, planner.v_max), (2.5, 4.0, 0.1, 1.5))
        # What is asked for a single run comes before the YAML.
        options = {"planner": {"t_h": 3.0, "d_max": 5.0}}
        planner = create_controller("new", env, options).planner
        self.assertEqual((planner.t_h, planner.d_max), (3.0, 5.0))

    def test_calibration_can_be_the_one_of_another_method(self) -> None:
        self.registry(
            new={**self.PLANNER, "calibrated": {"t_h": 1.0}}, other={**self.PLANNER, "calibrated": "new"}
        )
        self.assertEqual(get_method("other").calibrated, {"t_h": 1.0})

    def test_scenario_chooses_what_the_constructor_receives(self) -> None:
        self.registry(new={**self.PLANNER, "scenario": {"dt": "time_step", "v_max": "v_max_per_robot"}})
        env = make_env("H_env3")
        self.addCleanup(env.close)
        parameters = planner_parameters("new", env, {})
        self.assertEqual(set(parameters), {"dt", "v_max"})
        self.assertEqual(len(parameters["v_max"]), len(env.sim.robot_list))

    def test_mistakes_in_the_yaml_are_explained(self) -> None:
        cases = {
            "unknown fields": {"kinematic": "omni"},
            "missing fields": {"label": None},
            "kinematics must be one of": {"kinematics": "ackermann"},
            "must be a .py of the repository": {"file": "src/missing.py"},
            "one of them": {"loader": "load"},
            "draw_lidar must be": {"draw_lidar": "no"},
            "parameters must map": {"parameters": [1]},
            "unknown scenario values": {"scenario": {"dt": "step"}},
            "must be the name of a method": {"calibrated": "missing"},
            "calibrated must map": {"calibrated": [1]},
            "more than one of": {"parameters": {"t_h": 1.0}, "calibrated": {"t_h": 2.0}},
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                self.registry(new={**self.PLANNER, **change})
                with self.assertRaisesRegex(ValueError, f"new.yaml: .*{message}"):
                    available_methods()
        self.registry(new={**self.PLANNER, "class": "PyMissing"})
        with self.assertRaisesRegex(ValueError, "has no 'PyMissing'"):
            get_method("new").load()

    def test_wrong_parameter_is_refused_instead_of_ignored(self) -> None:
        self.registry(new={**self.PLANNER, "parameters": {"horizon": 1.0}})
        env = make_env("H_env3")
        with self.assertRaisesRegex(TypeError, "horizon"):
            create_controller("new", env, {})
        env.close()
        self.assertIn("horizon", check_methods.check(get_method("new")))

    def test_check_accepts_a_correct_method(self) -> None:
        self.registry(new=self.PLANNER)
        self.assertIsNone(check_methods.check(get_method("new")))
        self.assertIn("src/orca.py -> PyORCA", check_methods.describe(get_method("new")))

    def test_learned_method_is_loaded_once_and_uses_the_checkpoint_of_the_yaml(self) -> None:
        self.registry(
            net={
                "label": "Net", "file": "src/nn/rlrvo/method.py", "loader": "load",
                "kinematics": "diff", "checkpoint": "weights.pt", "parameters": {"gain": 2, "bias": 1},
            }
        )  # fmt: skip
        seen = []

        class Policy:
            def act(self, observation):
                return np.zeros((6, 2))

        def load(options):
            seen.append((options["checkpoint"], options["parameters"]))
            return methods.PolicySetup(make_policy=lambda env, options: Policy())

        with tempfile.TemporaryDirectory() as folder, mock.patch("src.nn.rlrvo.method.load", load):
            config = BenchmarkConfig(
                method="net", scenarios=("NH_R6_env0", "NO_NH_R6_env0"), episodes=2, max_steps=2,
                output_path=Path(folder) / "results.json", controller_options={"planner": {"bias": 3}},
            )  # fmt: skip
            summary = BenchmarkRunner(config).run()
        self.assertEqual(seen, [("weights.pt", {"gain": 2, "bias": 3})])
        self.assertEqual(summary.config["planner_parameters"], {"gain": 2, "bias": 1})
        self.assertEqual(summary.config["checkpoint"], "weights.pt")
        self.assertEqual(BenchmarkConfig(method="net", checkpoint="other.pt").checkpoint, "other.pt")

    def test_decision_time_has_the_conversions_but_not_the_lidar(self) -> None:
        # Regression: what HPSTN computes from its LiDAR takes longer than its network, and was
        # left out. The clock only moves here, by the seconds of each part.
        self.registry(
            net={
                "label": "Net", "file": "src/nn/rlrvo/method.py", "loader": "load",
                "kinematics": "diff",
            }
        )  # fmt: skip
        clock = [0.0]

        def spend(seconds, result=None):
            clock[0] += seconds
            return result

        adapter = mock.Mock(
            reset=lambda sim: spend(1000.0),
            sense=lambda sim: spend(100.0),
            observe=lambda sim, observation: spend(10.0, observation),
        )
        policy = mock.Mock(
            act=lambda observation: spend(1.0, np.zeros((6, 2))),
            native_actions=lambda sim, action: spend(0.5, action),
        )
        setup = methods.PolicySetup(lambda env, options: policy, adapter)
        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch("src.nn.rlrvo.method.load", lambda options: setup),
            mock.patch("src.bench.benchmark.perf_counter", lambda: clock[0]),
        ):
            config = BenchmarkConfig(
                method="net", scenarios=("NH_R6_env0",), episodes=2, max_steps=3,
                output_path=Path(folder) / "results.json",
            )  # fmt: skip
            data = BenchmarkRunner(config).run().scenarios["NH_R6_env0"]
        for value in data["decision_time_ms"].values():
            self.assertAlmostEqual(value, 11500.0)

    def test_parameters_of_the_networks_reach_their_configuration(self) -> None:
        for name in ("rlrvo", "hybridrl"):
            env = make_env("NH_R6_env0")
            controller = create_controller(
                name, env, {"arrival_threshold": 0.2, "planner": {"arrival_threshold": 0.4}}
            )
            config = getattr(controller.policy, "cfg", None) or controller.policy.config
            self.assertEqual(config.arrival_threshold, 0.4)
            with self.assertRaisesRegex(TypeError, "missing"):
                create_controller(name, env, {"planner": {"missing": 1}})
            env.close()

    def test_networks_run_on_one_core(self) -> None:
        # As the planners do: otherwise the decision times would compare different hardware.
        import torch

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        load_policy("rlrvo", {})
        self.assertEqual(torch.get_num_threads(), 1)

    def test_template_has_valid_fields(self) -> None:
        template = methods.METHODS_DIR / "_template.yaml"
        data = yaml.safe_load(template.read_text(encoding="utf-8"))
        self.registry(new={**data, "file": "src/orca.py", "class": "PyORCA"})
        self.assertEqual(get_method("new").kinematics, "diff")

    def test_benchmark_code_does_not_name_the_methods(self) -> None:
        # What makes a new method need only its YAML.
        for file in Path(methods.__file__).parent.glob("*.py"):
            code = file.read_text(encoding="utf-8")
            code = code.replace('DEFAULT_METHOD = "hpstn"', "")
            for name in BUILT_IN:
                self.assertNotIn(f'"{name}"', code, file.name)
                self.assertNotIn(f"'{name}'", code, file.name)


class RunnerTests(unittest.TestCase):
    def config(self, folder: str, **options) -> BenchmarkConfig:
        return BenchmarkConfig(
            **{
                "method": "orca",
                "scenarios": ("H_env3", "NO_C_env1"),
                "episodes": 2,
                "max_steps": 15,
                "output_path": Path(folder) / "results.json",
                **options,
            }
        )

    def test_results_are_saved_and_the_partial_file_removed(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            summary = BenchmarkRunner(self.config(folder)).run()
            self.assertEqual(set(summary.scenarios), {"H_env3", "NO_C_env1"})
            self.assertEqual(
                summary.config["planner_calibration"], get_method("orca").calibrated
            )
            files = sorted(p.name for p in Path(folder).iterdir())
            self.assertIn("results_orca.json", files)
            self.assertEqual(sum(name.endswith(".csv") for name in files), 2)
            self.assertFalse(any("incomplete" in name for name in files))

    def test_interrupted_run_keeps_the_finished_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            config = self.config(folder, scenarios=("H_env3", "missing_scenario"))
            with self.assertRaises(FileNotFoundError):
                BenchmarkRunner(config).run()
            partial = Path(folder) / "results_orca.incomplete.json"
            self.assertIn("H_env3", partial.read_text(encoding="utf-8"))
            self.assertFalse((Path(folder) / "results_orca.json").exists())

    def test_episodes_differ_from_each_other(self) -> None:
        # Regression: a deterministic method repeated the same episode N times.
        with tempfile.TemporaryDirectory() as folder:
            config = self.config(folder, method="nhorca", scenarios=("NH_R6_env0",))
            data = BenchmarkRunner(config).run().scenarios["NH_R6_env0"]["episode_results"]
            distances = [episode["min_clearance"] for episode in data]
            self.assertNotEqual(distances[0], distances[1])

    def test_explicit_scenarios_do_not_overwrite_the_full_run(self) -> None:
        self.assertIn("_partial", str(BenchmarkConfig(method="orca", scenarios=("H_env3",)).output_path))
        self.assertNotIn("_partial", str(BenchmarkConfig(method="orca").output_path))
        self.assertIn("_jit0", str(BenchmarkConfig(method="orca", start_jitter=0.0).output_path))
        self.assertNotIn("_jit", str(BenchmarkConfig(method="orca").output_path))
        self.assertIn(
            "_steptime50ms", str(BenchmarkConfig(method="orca", step_time=0.05).output_path)
        )
        self.assertNotIn("_steptime", str(BenchmarkConfig(method="orca").output_path))
        with self.assertRaises(ValueError):
            BenchmarkConfig(method="orca", step_time=-0.1)

    def test_summary_table_formats_mean_and_standard_deviation(self) -> None:
        def stat(mean: float, std: float) -> dict:
            return {"mean": mean, "std": std}

        summary = BenchmarkSummary(
            method="orca",
            config=asdict(BenchmarkConfig(method="orca")),
            scenarios={
                "H_env2": {
                    "episodes": 2,
                    "robot_count": 6,
                    "success_rate": 0.5,
                    "individual_success_rate": 0.75,
                    "collisions_total": stat(1.0, 1.41),
                    "arrival_time": stat(5.0, 1.41),
                    "min_clearance_system": stat(0.25, 0.0),
                    "speed": stat(1.0, 0.1),
                    "episode_results": [],
                }
            },
        )
        table = format_summary_table(summary)
        self.assertIn("Method: ORCA", table)
        self.assertIn("H_env2", table)
        self.assertIn("5.00 ± 1.41", table)
        self.assertIn("75.0", table)

    def test_details_go_to_the_report_and_not_to_the_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = Path(folder) / "results" / "benchmark_data.txt"
            report.parent.mkdir()
            report.write_text("report of the previous run", encoding="utf-8")
            configs = [self.config(folder, method=m, max_steps=5) for m in ("orca", "avocado")]
            shown = io.StringIO()
            with (
                mock.patch.object(command_line, "parse_args", return_value=(configs, report)),
                redirect_stdout(shown),
                redirect_stderr(io.StringIO()),
            ):
                command_line.main()
            saved = report.read_text(encoding="utf-8")
        for name in ("ORCA", "AVOCADO"):
            self.assertIn(f"Method: {name}", shown.getvalue())
            self.assertIn(f"Method: {name}", saved)
        self.assertNotIn("FULL DETAILS", shown.getvalue())
        self.assertEqual(saved.count("FULL DETAILS"), 2)
        self.assertEqual(saved.count("▶ Scenario"), 4)
        self.assertNotIn("previous run", saved)
        self.assertNotIn("\033", saved)

    def test_noise_levels_reach_the_lidar_and_the_perception(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            config = self.config(
                folder,
                scenarios=("H_env5_high",),
                episodes=1,
                max_steps=2,
                lidar_level_std={"high": 0.3},
                perception_level_std={"high": 0.2},
                localization_level_std={"high": 0.15},
            )
            self.assertEqual(config.perception_level_std, {"low": 0.02, "medium": 0.05, "high": 0.2})
            with (
                mock.patch.object(benchmark, "IRSimGymEnv", wraps=IRSimGymEnv) as env_class,
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                summary = BenchmarkRunner(config).run()
        self.assertEqual(env_class.call_args.kwargs["lidar_std"], 0.3)
        self.assertEqual(summary.config["perception_pos_std_by_scenario"], {"H_env5_high": 0.2})
        self.assertEqual(summary.config["localization_std_by_scenario"], {"H_env5_high": 0.15})
        self.assertEqual(summary.config["lidar_level_std"], {"high": 0.3})

    def test_the_noise_is_restarted_once_per_episode(self) -> None:
        # Regression: it was restarted again after the first observation, which used its draws.
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            config = self.config(folder, scenarios=("H_env5_low",), episodes=3, max_steps=2)
            with mock.patch.object(PerceptionNoise, "reset", autospec=True) as reset:
                BenchmarkRunner(config).run()
        seeds = [call.args[1] for call in reset.call_args_list]
        self.assertEqual(seeds, episode_seeds(0, "H_env5_low", 3))

    def test_localization_levels_and_overrides(self) -> None:
        for scenario, std in (("H_env5", 0.0), ("H_env5_low", 0.02), ("NH_env5_high", 0.10)):
            self.assertEqual(PerceptionConfig.for_scenario(scenario).localization_std, std)
        self.assertEqual(
            PerceptionConfig.for_scenario("H_env5", localization_std=0.3).localization_std, 0.3
        )
        config = BenchmarkConfig(method="orca", localization_std=0.3)
        self.assertIn("_locstd0.3", config.output_path.name)

    def test_outputs_show_the_config_file_and_the_main_settings(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            config = self.config(
                folder,
                scenarios=("H_env3",),
                episodes=1,
                max_steps=3,
                step_time=0.05,
                lidar_level_std={"high": 0.3},
                config_file="D:/runs/fast.yaml",
            )
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                summary = BenchmarkRunner(config).run()
            saved = json.loads(config.output_path.read_text(encoding="utf-8"))
            rows = []
            for kind in ("summary", "episodes"):
                (path,) = Path(folder).glob(f"*_{kind}_*.csv")
                with open(path, encoding="utf-8", newline="") as file:
                    rows.append(next(csv.DictReader(file)))
        self.assertEqual(saved["config"]["config_file"], "D:/runs/fast.yaml")
        for row in rows:
            self.assertEqual(row["config_file"], "D:/runs/fast.yaml")
            self.assertEqual(
                (row["config_episodes"], row["config_max_steps"], row["config_steptime"]),
                ("1", "3", "50"),
            )
            self.assertEqual(row["config_perception_pos_std_levels"], "[0.02, 0.05, 0.1]")
            self.assertEqual(row["config_lidar_std_levels"], "[yaml, yaml, 0.3]")
            self.assertEqual(row["config_radius_factor"], str(RADIUS_FACTOR))
        table = format_summary_table(summary)
        self.assertIn("Config file: D:/runs/fast.yaml", table)
        self.assertIn("steptime: 50 |", table)
        self.assertIn("stop_on_collision: false", table)
        self.assertIn("lidar_std_levels: [yaml, yaml, 0.3]", table)

    def test_invalid_noise_levels_and_radius_factor(self) -> None:
        for options in (
            {"perception_level_std": {"extreme": 0.1}},
            {"lidar_level_std": {"high": -0.1}},
            {"localization_level_std": {"high": -0.1}},
            {"localization_std": -0.1},
            {"controller_options": {"radius_factor": 0.0}},
            {"warmup_steps": -1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                BenchmarkConfig(method="orca", **options)


class ConfigFileTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, text: str, name: str = "run.yaml") -> Path:
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path

    def parse(self, *argv: str) -> list[BenchmarkConfig]:
        return self.parse_with_report(*argv)[0]

    def parse_with_report(self, *argv: str) -> tuple[list[BenchmarkConfig], Path]:
        with redirect_stdout(io.StringIO()):
            return command_line.parse_args(list(argv), config_dir=self.folder)

    def test_default_file_has_every_option(self) -> None:
        parser = command_line.build_parser()
        options = config_file.file_options(parser)
        path = config_file.CONFIG_DIR / config_file.DEFAULT_CONFIG
        keys = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(
            {options[key].dest for key in keys}, {action.dest for action in options.values()}
        )
        config_file.read_config(path, parser)  # valid

    def test_the_defaults_are_the_same_in_python_in_the_command_line_and_in_the_file(self) -> None:
        # Regression: BenchmarkConfig had other defaults (30 episodes, a goal tolerance of 0.1 m).
        in_python = asdict(
            BenchmarkConfig(method="orca", controller_options={"radius_factor": RADIUS_FACTOR})
        )
        with redirect_stdout(io.StringIO()):
            in_the_file = command_line.parse_args(["--method", "orca"])[0][0]
        self.assertEqual(asdict(self.parse("--method", "orca")[0]), in_python)
        # The file also writes down the std of the LiDARs of the YAMLs.
        changes = {"config_file": in_the_file.config_file, "lidar_level_std": in_the_file.lidar_level_std}
        self.assertEqual(asdict(in_the_file), {**in_python, **changes})
        self.assertEqual(in_the_file.lidar_level_std, {"low": 0.01, "medium": 0.05, "high": 0.15})

    def test_without_config_the_default_file_of_the_folder_is_read(self) -> None:
        (config,) = self.parse()  # no default.yaml in the folder: built-in defaults
        self.assertEqual((config.method, config.episodes), (methods.DEFAULT_METHOD, 10))
        self.assertIsNone(config.config_file)
        default = self.write("method: orca\nepisodes: 3\n", name=config_file.DEFAULT_CONFIG)
        (config,) = self.parse()
        self.assertEqual((config.method, config.episodes), ("orca", 3))
        self.assertEqual(config.config_file, str(default.resolve()))  # recorded in the outputs
        (config,) = self.parse("--episodes", "4")
        self.assertEqual((config.method, config.episodes), ("orca", 4))
        # --config reads another file in place of the default one, not over it.
        other = self.write("max_steps: 40\n", name="other.yaml")
        (config,) = self.parse("--config", "other")
        self.assertEqual((config.method, config.episodes, config.max_steps), (methods.DEFAULT_METHOD, 10, 40))
        self.assertEqual(self.parse("--config", str(other))[0].max_steps, 40)
        # The report, as --output, starts at the repository root.
        _, report = self.parse_with_report("--report", "runs/report.txt")
        self.assertEqual(report, ROOT_DIR / "runs" / "report.txt")
        self.assertEqual(self.parse_with_report()[1], REPORT_PATH)

    def test_values_of_the_file_and_the_command_line_replacing_them(self) -> None:
        path = self.write(
            "method: orca\n"
            "scenarios: H_R6_env0\n"  # one value of a list option
            "episodes: 3\n"
            "max-steps: 40\n"  # the dash also works
            "steptime: 50\n"
            "start_jitter: 0\n"
            "acceleration_limits: [1, 2]\n"
            "render: true\n"
            "seed: null\n"  # the default of the command line
            "contact_tolerance: 0.001\n"
            "warmup_steps: 0\n"
            "render_interval: 0.2\n"
            "radius_factor: 1.2\n"
            "perception_pos_std_levels: [0.01, 0.02, 0.03]\n"
            "localization_std_levels: [0.04, 0.05, 0.06]\n"
            "lidar_std_levels: [0.1, 0.2, 0.3]\n"
            f"report: {self.folder / 'report.txt'}\n"
        )
        (config,), report = self.parse_with_report(
            "--config", str(path), "--episodes", "2", "--no-render", "--radius-factor", "1.3"
        )
        self.assertEqual(config.method, "orca")
        self.assertEqual(config.scenarios, ("H_R6_env0",))
        self.assertEqual((config.episodes, config.max_steps, config.seed), (2, 40, 0))
        self.assertAlmostEqual(config.step_time, 0.05)
        self.assertEqual(config.start_jitter, 0.0)
        self.assertEqual(config.acceleration_limits, (1.0, 2.0))
        self.assertFalse(config.render)
        self.assertEqual((config.contact_tolerance, config.warmup_steps), (0.001, 0))
        self.assertEqual(config.render_interval, 0.2)
        self.assertEqual(config.controller_options, {"radius_factor": 1.3})
        self.assertEqual(config.perception_level_std, {"low": 0.01, "medium": 0.02, "high": 0.03})
        self.assertEqual(config.localization_level_std, {"low": 0.04, "medium": 0.05, "high": 0.06})
        self.assertEqual(config.lidar_level_std, {"low": 0.1, "medium": 0.2, "high": 0.3})
        self.assertEqual(report, self.folder / "report.txt")

    def test_an_option_of_a_group_on_the_command_line_replaces_the_group_of_the_file(self) -> None:
        path = self.write("many_methods: [orca, dwa]\nenvironment: 1\n")
        configs = self.parse("--config", str(path))
        self.assertEqual([c.method for c in configs], ["orca", "dwa"])
        self.assertEqual({c.environments for c in configs}, {(1,)})
        (config,) = self.parse("--config", str(path), "--method", "avocado", "--scenarios", "H_env2")
        self.assertEqual((config.method, config.scenarios), ("avocado", ("H_env2",)))
        self.assertIsNone(config.environments)

    def test_invalid_files_stop_the_command_line_with_the_reason(self) -> None:
        cases = {
            "episode: 3": "unknown option 'episode'",
            "config: other": "unknown option 'config'",
            "episodes: 2.5": "invalid value '2.5'",
            "method: fast": "invalid choice 'fast'",
            "environment: 7": "invalid choice 7",
            "render: 1": "expected true or false",
            "acceleration_limits: [1]": "list of 2 values",
            "lidar_std_levels: [0.1, 0.2]": "list of 3 values",
            "episodes: [1, 2]": "expected a single value",
            "method: orca\nmany_methods: [dwa]": "method and many_methods cannot be used together",
            "environment: 1\ncenario: 2": "are the same option",
            "- episodes: 3": "one option per line",
            "episodes: [1": "invalid YAML",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                path = self.write(text)
                shown = io.StringIO()
                with self.assertRaises(SystemExit), redirect_stderr(shown):
                    self.parse("--config", str(path))
                self.assertIn(reason, shown.getvalue())
                self.assertIn(path.name, shown.getvalue())

    def test_a_name_without_folder_is_a_file_of_the_config_folder(self) -> None:
        path = self.write("episodes: 1\n", name="smoke.yaml")
        for name in ("smoke", "smoke.yaml", str(path)):
            self.assertEqual(config_file.resolve_config(name, self.folder), path.resolve())
        with self.assertRaisesRegex(config_file.ConfigFileError, "not found.*smoke"):
            config_file.resolve_config("other", self.folder)

    def test_the_paths_may_start_at_the_home_folder(self) -> None:
        # bash replaces the ~ by itself; PowerShell and the YAML give it to the program.
        path = self.write("output: ~/runs/a.json\nreport: ~/runs/a.txt\n")
        home = {"HOME": str(self.folder), "USERPROFILE": str(self.folder)}
        with mock.patch.dict(os.environ, home):
            (config,), report = self.parse_with_report("--method", "orca", "--config", "~/run.yaml")
        self.assertEqual(config.config_file, str(path.resolve()))
        self.assertEqual(Path(config.output_path), self.folder / "runs" / "a_orca.json")
        self.assertEqual(report, self.folder / "runs" / "a.txt")


class RemainingTimeTests(unittest.TestCase):
    def estimator(self, *loads, episodes=2, max_steps=100) -> TimeEstimator:
        return TimeEstimator([ScenarioLoad(*load) for load in loads], episodes, max_steps)

    def test_unknown_before_the_first_episode(self) -> None:
        self.assertIsNone(self.estimator((10,)).remaining())

    def test_costs_of_the_whole_team_scale_with_the_robots(self) -> None:
        estimator = self.estimator((5,), (10,))
        estimator.add(0, steps=50, setup=1.0, reading=0.02, inference=0.03)
        expected, maximum = estimator.remaining()
        # 1 episode of 50 steps at 0.05 s, and 2 of twice as many robots at 0.10 s. Their steps are
        # the mean of the scenario that is known (50) and of one that takes max_steps (100).
        self.assertAlmostEqual(expected, (1 + 50 * 0.05) + 2 * (1 + 75 * 0.10))
        self.assertAlmostEqual(maximum, (1 + 100 * 0.05) + 2 * (1 + 100 * 0.10))

    def test_maximum_takes_the_slowest_reading_and_the_slowest_inference(self) -> None:
        estimator = self.estimator((5,), episodes=3)
        estimator.add(0, steps=40, setup=1.0, reading=0.02, inference=0.06)
        estimator.add(0, steps=60, setup=3.0, reading=0.04, inference=0.02)
        expected, maximum = estimator.remaining()
        self.assertAlmostEqual(expected, 2.0 + 50 * (0.03 + 0.04))
        self.assertAlmostEqual(maximum, 3.0 + 100 * (0.04 + 0.06))

    def test_lidars_are_expected_before_their_scenarios_begin(self) -> None:
        estimator = self.estimator((10, 0.0), (10, 1.8), episodes=1)
        estimator.add(0, steps=50, setup=0.0, reading=0.02, inference=0.03)
        self.assertAlmostEqual(estimator.remaining()[0], 75 * (0.05 + 1.8))
        # And they are not charged to the scenarios that have none.
        estimator = self.estimator((10, 1.8), (10, 0.0), episodes=1)
        estimator.add(0, steps=50, setup=0.0, reading=1.82, inference=0.03)
        self.assertAlmostEqual(estimator.remaining()[0], 75 * 0.05)

    def test_nothing_is_left_at_the_end(self) -> None:
        estimator = self.estimator((5,), episodes=1)
        estimator.add(0, steps=50, setup=1.0, reading=0.02, inference=0.03)
        self.assertEqual(estimator.remaining(), (0.0, 0.0))

    def test_durations(self) -> None:
        for seconds, text in ((0, "0s"), (59.4, "59s"), (59.6, "1m 00s"), (845, "14m 05s"), (7620, "2h 07m")):
            self.assertEqual(format_duration(seconds), text)

    def test_size_of_the_teams(self) -> None:
        for scenario in ("H_R6_env0", "NH_env4", "H_env5_low", "env6"):
            env = make_env(scenario)
            beams = sum(s.number for robot in env.sim.robot_list for s in robot.sensors)
            self.assertEqual(
                team_size(resolve_scenario(scenario)), (len(env.sim.robot_list), beams), scenario
            )
            env.close()

    def test_run_shows_the_remaining_time(self) -> None:
        shown = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(shown):
            BenchmarkRunner(
                BenchmarkConfig(
                    method="orca", scenarios=("H_env3",), episodes=2, max_steps=10,
                    output_path=Path(folder) / "results.json",
                )
            ).run()  # fmt: skip
        self.assertIn("ETA --", shown.getvalue())
        self.assertRegex(shown.getvalue(), r"1/2.*ETA \d+s \(max \d+s\)")
        self.assertIn("ETA 0s (max 0s)", shown.getvalue())

    def test_timing_the_lidars_does_not_change_the_results(self) -> None:
        # Heter-CA draws the noise of its LiDAR from the generator of IR-Sim.
        def run() -> list:
            with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
                config = BenchmarkConfig(
                    method="heterca", scenarios=("NH_env5_low",), episodes=1, max_steps=15,
                    output_path=Path(folder) / "results.json",
                )  # fmt: skip
                data = BenchmarkRunner(config).run().scenarios["NH_env5_low"]
            robots = data["episode_results"][0]["robots"]
            return [(r["distance_travelled"], r["min_clearance"]) for r in robots]

        timed = run()
        with mock.patch.object(
            BenchmarkRunner, "_time_estimator",
            lambda self: TimeEstimator([ScenarioLoad(10)], 1, 15),
        ):  # fmt: skip
            self.assertEqual(run(), timed)


class MetricTests(unittest.TestCase):
    def test_a_line_is_not_a_filled_polygon(self) -> None:
        # Regression: a line of 2 points stopped the run, and an open one of 3 was filled.
        world = """\
world: {width: 10, height: 10, step_time: 0.1, control_mode: manual}
robot:
  - {kinematics: {name: omni}, shape: {name: circle, radius: 0.2}, state: [5, 4, 0], goal: [9, 4, 0]}
obstacle:
  - {shape: {name: linestring, vertices: POINTS}, state: [0, 0, 0]}
"""
        for points, distance in (("[[2, 5], [8, 5]]", 1.0), ("[[2, 2], [5, 8], [8, 2]]", 4 / 5**0.5)):
            with self.subTest(points=points), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "line.yaml"
                path.write_text(world.replace("POINTS", points), encoding="utf-8")
                env = IRSimGymEnv(path)
                metrics = MetricCollector(
                    env.sim, dt=0.1, max_steps=1, goal_tolerance=0.2,
                    velocity_epsilon=0.01, deadlock_time=2.0,
                )  # fmt: skip
                env.close()
                (robot,) = metrics.robots
                self.assertAlmostEqual(robot.min_clearance, distance - 0.2, places=6)
                self.assertEqual(robot.collisions_total, 0)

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


if __name__ == "__main__":
    unittest.main()
