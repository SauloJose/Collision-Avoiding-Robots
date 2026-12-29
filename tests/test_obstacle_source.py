"""Source of obstacles of the adapter. From the root: python -m unittest tests.test_obstacle_source"""

from __future__ import annotations

import unittest

import numpy as np

from src.adapter import IRSimAdapter
from src.bench.controllers import create_controller
from src.bench.perception import PerceptionConfig, PerceptionNoise
from src.bench.scenarios import resolve_scenario
from src.gymnasium_env import IRSimGymEnv
from src.scene import goal, is_moving, position


def bring_obstacles(sim) -> None:
    """Puts the moving obstacles 1.2 m ahead of the robots: in the YAML they start 8 m away."""
    moving = [o for o in sim.obstacle_list if is_moving(o)]
    for robot, obstacle in zip(sim.robot_list, moving):
        ahead = goal(robot) - position(robot)
        place = position(robot) + 1.2 * ahead / np.linalg.norm(ahead)
        obstacle.set_state(np.array([[place[0]], [place[1]], [0.0]]))


class Source:
    """Returns the obstacles that it receives, without the ``hidden`` first moving ones."""

    def __init__(self, hidden=lambda step: 0) -> None:
        self.hidden = hidden

    def reset(self) -> None:
        self.step = 0

    def sense(self, sim) -> None:
        self.step += 1

    def observe(self, index, positions, radii, obstacles):
        k = self.hidden(self.step)
        return obstacles._replace(
            moving_pos=obstacles.moving_pos[k:],
            moving_vel=obstacles.moving_vel[k:],
            moving_radii=obstacles.moving_radii[k:],
        )


class ObstacleSourceTests(unittest.TestCase):
    def make_env(self, scenario: str) -> IRSimGymEnv:
        env = IRSimGymEnv(resolve_scenario(scenario), seed=0)
        self.addCleanup(env.close)
        return env

    def commands(self, env, method, source=None, std=0.0, steps=4) -> np.ndarray:
        env.reset(seed=0)
        bring_obstacles(env.sim)
        noise = PerceptionNoise(PerceptionConfig(pos_std=std), 0.1) if std else None
        adapter = create_controller(method, env, {"perception": noise})
        adapter.obstacle_source = source
        adapter.reset(0)
        if noise is not None:
            noise.reset(0)
        result = []
        for _ in range(steps):
            result.append(adapter.act(env.sim))
            env.step(np.clip(result[-1], env.action_space.low, env.action_space.high))
        return np.stack(result)

    def test_the_true_obstacles_give_the_same_commands(self) -> None:
        for scenario, methods in (
            ("H_env2", ("orca", "rvo", "vo")),
            ("NH_env2", ("sorca", "nhorca", "dwa", "heterca")),
        ):
            env = self.make_env(scenario)
            for method in methods:
                for std in (0.0, 0.05):
                    with self.subTest(method=method, std=std):
                        plain = self.commands(env, method, None, std)
                        np.testing.assert_allclose(
                            self.commands(env, method, Source(), std), plain, atol=1e-12
                        )
                        blind = self.commands(env, method, Source(lambda step: 1000), std)
                        change = float(np.abs(plain - blind).max())
                        if method == "heterca":  # it finds the obstacles with its own LiDAR
                            self.assertEqual(change, 0.0)
                        else:
                            self.assertGreater(change, 1e-3)

    def test_avocado_refuses_obstacles_that_disappear(self) -> None:
        with self.assertRaisesRegex(ValueError, "same moving obstacles"):
            self.commands(self.make_env("H_env2"), "avocado", Source(lambda step: int(step > 1)))

    def test_a_planner_that_identifies_obstacles_takes_no_source(self) -> None:
        class Planner:
            identifies_obstacles = True

        with self.assertRaises(ValueError):
            IRSimAdapter(Planner(), obstacle_source=Source())


if __name__ == "__main__":
    unittest.main()
