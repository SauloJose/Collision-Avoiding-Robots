"""Tests of the onboard converter. From the root: python -m unittest tests.test_onboard_converter"""

from __future__ import annotations

import unittest

import numpy as np
from irsim.lib import differential_kinematics

from src.bench.controllers import create_controller
from src.bench.methods import all_methods, get_method
from src.bench.scenarios import command_kinematics, resolve_scenario, scenario_catalog
from src.gymnasium_env import IRSimGymEnv
from src.onboard_converter import LOOKAHEAD, drive_kinematics, has_converter, tracking_error
from src.scene import world_to_command

DT = 0.1
# Scenarios of conf/scenarios.yaml that mix kinematics: every method runs them.
MIXED = tuple(
    name
    for names in scenario_catalog().values()
    for name in names
    if command_kinematics("orca", resolve_scenario(name)) is not None
)


class OnboardConverterTests(unittest.TestCase):
    def mixed_env(self, command_kinematics: str | None, scenario: str = "NO_C_env1") -> IRSimGymEnv:
        env = IRSimGymEnv(
            resolve_scenario(scenario), command_kinematics=command_kinematics, seed=0
        )
        self.addCleanup(env.close)
        return env

    def test_team_looks_homogeneous_but_keeps_the_yaml_kinematics(self) -> None:
        for command in ("omni", "diff"):
            env = self.mixed_env(command)
            robots = env.sim.robot_list
            self.assertEqual({r.kinematics for r in robots}, {command})
            self.assertEqual({drive_kinematics(r) for r in robots}, {"omni", "diff"})
            for robot in robots:
                self.assertEqual(has_converter(robot), drive_kinematics(robot) != command)

    def test_without_command_kinematics_nothing_changes(self) -> None:
        env = self.mixed_env(None)
        self.assertFalse(any(has_converter(r) for r in env.sim.robot_list))

    def test_omni_commanded_as_diff_moves_exactly_like_a_diff_robot(self) -> None:
        env = self.mixed_env("diff")
        rng = np.random.default_rng(0)
        for _ in range(20):
            before = [r.state.copy() for r in env.sim.robot_list]
            moving = [has_converter(r) and not r.stop_flag for r in env.sim.robot_list]
            command = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            env.step(command)
            for i in np.flatnonzero(moving):
                expected = differential_kinematics(
                    before[i], command[i].astype(np.float64).reshape(2, 1), DT
                )
                np.testing.assert_allclose(env.sim.robot_list[i].state, expected, atol=1e-12)

    def test_converters_are_reinstalled_on_every_reset(self) -> None:
        # Regression: the old adapter kept turning the robots of the 1st episode.
        env = self.mixed_env("diff")
        for seed in (1, 2, 3):
            env.reset(seed=seed)
            i = next(k for k, r in enumerate(env.sim.robot_list) if has_converter(r))
            start = float(env.sim.robot_list[i].state[2, 0])
            for _ in range(5):
                env.step(np.tile([0.5, 1.0], (len(env.sim.robot_list), 1)).astype(np.float32))
            turned = float(env.sim.robot_list[i].state[2, 0]) - start
            self.assertAlmostEqual(turned, 0.5, places=6)

    def test_holonomic_command_is_converted_only_once(self) -> None:
        # Regression: IR-Sim's vel_world2body already returned [v, w] and the adapter converted it again.
        robot = next(r for r in self.mixed_env("omni").sim.robot_list if has_converter(r))
        angle = float(robot.state[2, 0]) + np.radians(10.0)
        body = world_to_command(robot, 1.5 * np.array([np.cos(angle), np.sin(angle)]))
        np.testing.assert_allclose(
            body, 1.5 * np.array([np.cos(np.radians(10)), np.sin(np.radians(10))]), atol=1e-9
        )
        command, reduced = robot.kf.to_drive_command(*body)
        self.assertTrue(reduced)
        np.testing.assert_allclose(command, [1.5 * LOOKAHEAD / np.tan(np.radians(10)), 1.5])

    def test_diff_robot_stays_within_its_limits_and_within_the_lookahead(self) -> None:
        robot = next(r for r in self.mixed_env("omni").sim.robot_list if has_converter(r))
        converter = robot.kf
        for degrees in range(-180, 181, 5):
            phi = np.radians(degrees)
            wanted = 1.5 * np.array([np.cos(phi), np.sin(phi)])
            state = np.zeros((3, 1))
            for _ in range(40):
                theta = state[2, 0]
                to_body = np.array(
                    [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
                )
                velocity = (to_body @ wanted).reshape(2, 1)
                command, _ = converter.to_drive_command(*velocity[:, 0])
                self.assertTrue(np.all(command >= converter.drive_min - 1e-9))
                self.assertTrue(np.all(command <= converter.drive_max + 1e-9))
                state = converter.step(state, velocity, DT)
                lateral = abs(float(-np.sin(phi) * state[0, 0] + np.cos(phi) * state[1, 0]))
                self.assertLessEqual(lateral, LOOKAHEAD + 1e-6, f"{degrees} graus")
            # Including at 180 degrees, where the old version stayed still forever.
            self.assertGreater(float(wanted @ state[:2, 0]), 0.0, f"{degrees} graus")

    def test_planners_see_converted_diff_robots_enlarged_by_the_tracking_error(self) -> None:
        for robot in self.mixed_env("omni").sim.robot_list:
            expected = LOOKAHEAD if has_converter(robot) else 0.0
            self.assertEqual(tracking_error(robot), expected)
        # An omni robot commanded as diff reproduces the command exactly.
        self.assertTrue(
            all(tracking_error(robot) == 0.0 for robot in self.mixed_env("diff").sim.robot_list)
        )

    def test_stopped_robot_does_not_move_and_reports_zero_velocity(self) -> None:
        for command in ("omni", "diff"):
            env = self.mixed_env(command)
            robot = next(r for r in env.sim.robot_list if has_converter(r))
            robot.stop_flag = True  # this is what IR-Sim does with a robot that collides
            before = robot.state.copy()
            env.step(np.ones_like(env.action_space.low))
            np.testing.assert_array_equal(robot.state, before)
            np.testing.assert_array_equal(robot.velocity_xy, np.zeros((2, 1)))

    def test_every_method_accepts_every_mixed_scenario(self) -> None:
        # Regression: DWA and RL-RVO were refused in the mixed scenarios.
        planners = [m.name for m in all_methods().values() if not m.is_learned]
        for method in (*planners, "rlrvo"):
            command = get_method(method).kinematics
            for scenario in MIXED:
                with self.subTest(method=method, scenario=scenario):
                    env = self.mixed_env(command, scenario)
                    observation, _ = env.reset(seed=1)
                    controller = create_controller(method, env, {"arrival_threshold": 0.2})
                    controller.reset()
                    action = np.asarray(controller.act(env.sim, observation))
                    self.assertTrue(np.isfinite(action).all())
                    env.step(
                        np.clip(action, env.action_space.low, env.action_space.high).astype(
                            np.float32
                        )
                    )


if __name__ == "__main__":
    unittest.main()
