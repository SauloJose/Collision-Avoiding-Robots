"""Tests of the benchmark. From the root: python -m unittest src.bench.test_benchmark"""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import yaml

from src.adapter import RADIUS_FACTOR, IRSimAdapter
from src.bench.benchmark import (
    MIXED_SCENARIOS,
    BenchmarkConfig,
    BenchmarkRunner,
    BenchmarkSummary,
    _command_kinematics,
    default_scenarios_for_method,
    format_summary_table,
    resolve_scenario,
)
from src.bench import check_methods, methods
from src.bench.controllers import create_controller, planner_parameters
from src.bench.methods import all_methods, available_methods, get_method
from src.bench.metrics import MetricCollector
from src.bench.perception import PerceptionConfig, PerceptionNoise
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.scene import is_moving, read_obstacles, update_moving, vertices

BENCHMARK_DIR = Path(__file__).resolve().parents[2] / "environments" / "benchmark"
# Every planner of conf/methods: a new one is tested without changing this file.
PLANNERS = tuple(m.name for m in all_methods().values() if not m.is_learned)
# Kinematics of the methods of the repository.
BUILT_IN = {
    "orca": "omni", "rvo": "omni", "vo": "omni", "avocado": "omni", "sorca": "diff",
    "nhorca": "diff", "ddavocado": "diff", "dwa": "diff", "heterca": "diff",
    "rlrvo": "diff", "hpstn": "diff", "hybridrl": "diff",
}  # fmt: skip
LEARNED = {"rlrvo", "hpstn", "hybridrl"}


def make_env(scenario: str, **options) -> IRSimGymEnv:
    return IRSimGymEnv(resolve_scenario(scenario), **options)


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
                clear = create_controller(method, env, {})
                noisy = create_controller(method, env, {"perception": noise})
                for controller in (clear, noisy):
                    controller.set_episode_seed(5)
                    controller.reset()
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
                        (14, 1.0, 3.0),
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
        self.assertEqual(controller.adapter.radius_factor, 1.0)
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

    def test_shared_runner_steps_and_closes_gym_environment(self) -> None:
        path = (
            BENCHMARK_DIR.parent / "teste" / "homo" / "circular" / "holonomic" / "objects" / "none"
            / "homo_env_2.yaml"
        )  # fmt: skip
        env = IRSimGymEnv(path, max_episode_steps=1)
        result = run_gymnasium_policy(
            env, lambda sim, _: np.zeros((len(sim.robot_list), 2), dtype=np.float32), max_steps=1
        )
        self.assertEqual(result.steps, 1)
        self.assertTrue(result.truncated)
        self.assertIsNone(env.sim)


class ScenarioTests(unittest.TestCase):
    def test_default_scenarios_follow_method_kinematics(self) -> None:
        for method in available_methods():
            scenarios = default_scenarios_for_method(method)
            self.assertEqual(len(scenarios), 24)
            self.assertTrue(set(MIXED_SCENARIOS) <= set(scenarios))
            for scenario in set(scenarios) - set(MIXED_SCENARIOS):
                robots = yaml.safe_load(
                    resolve_scenario(scenario).read_text(encoding="utf-8-sig")
                )["robot"]
                kinds = {robot["kinematics"]["name"] for robot in robots}
                expected = {get_method(method).kinematics}
                self.assertEqual(kinds, expected, (method, scenario))
        self.assertEqual(
            BenchmarkConfig(method="orca", scenarios=("H_env3",)).scenarios, ("H_env3",)
        )

    def test_converter_is_used_only_in_mixed_scenarios(self) -> None:
        for scenario in (*MIXED_SCENARIOS, "env6"):
            path = resolve_scenario(scenario)
            self.assertEqual(_command_kinematics("orca", path), "omni")
            self.assertEqual(_command_kinematics("nhorca", path), "diff")
            self.assertEqual(_command_kinematics("hpstn", path), "diff")
        for scenario in ("H_env1", "NH_env1", "NO_env2", "NO_NH_env2", "NH_env5_high"):
            self.assertIsNone(_command_kinematics("orca", resolve_scenario(scenario)))

    def test_every_benchmark_yaml_is_consistent(self) -> None:
        files = sorted(BENCHMARK_DIR.glob("cenario[0-6]/*.yaml"))
        self.assertGreater(len(files), 40)
        for path in files:
            with self.subTest(yaml=path.name):
                robots = yaml.safe_load(path.read_text(encoding="utf-8-sig"))["robot"]
                for index, robot in enumerate(robots):
                    self.assertEqual(robot["name"], f"r{index}")
                    diff = robot["kinematics"]["name"] == "diff"
                    self.assertEqual(robot["vel_max"], [1.5, 1.5])
                    self.assertEqual(robot["vel_min"], [0, -1.5] if diff else [-1.5, -1.5])
                sizes = [
                    robot["shape"].get("radius")
                    or 0.5 * np.hypot(robot["shape"]["length"], robot["shape"]["width"])
                    for robot in robots
                ]
                for key in ("state", "goal"):
                    points = np.array([robot[key][:2] for robot in robots], dtype=float)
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
        self.assertEqual(len(default_scenarios_for_method("new")), 24)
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

    def test_template_has_valid_fields(self) -> None:
        template = methods.METHODS_DIR / "_template.yaml"
        data = yaml.safe_load(template.read_text(encoding="utf-8"))
        self.registry(new={**data, "file": "src/orca.py", "class": "PyORCA"})
        self.assertEqual(get_method("new").kinematics, "diff")

    def test_benchmark_code_does_not_name_the_methods(self) -> None:
        # What makes a new method need only its YAML.
        folder = Path(methods.__file__).parent
        for file in ("benchmark.py", "controllers.py", "methods.py"):
            code = (folder / file).read_text(encoding="utf-8")
            code = code.replace('DEFAULT_METHOD = "hpstn"', "")
            for name in BUILT_IN:
                self.assertNotIn(f'"{name}"', code, file)
                self.assertNotIn(f"'{name}'", code, file)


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

    def test_summary_table_formats_mean_and_standard_deviation(self) -> None:
        def stat(mean: float, std: float) -> dict:
            return {"mean": mean, "std": std}

        summary = BenchmarkSummary(
            method="orca",
            config={"device": "cpu"},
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


class MetricTests(unittest.TestCase):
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
