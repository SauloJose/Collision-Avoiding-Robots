"""The world of an episode, in the objects that the methods and the metrics already read.

The planners, the policies, and ``MetricCollector`` read ``sim.robot_list`` and
``sim.obstacle_list`` of IR-Sim. Instead of rewriting them, the port keeps an IR-Sim world as a
*mirror*: it is created from the same YAML and seed as in the benchmark, but whoever moves the bodies
is CoppeliaSim. IR-Sim 2.11 supports this with ``step_mode = "external"``: the states are written
from outside, and ``sim.step()`` only updates geometry, sensors, and contacts.

There are two mirrors: one in the simulator (true state, for the metrics) and one in the
controller (what arrived by the topics).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
import math
from typing import Any, NamedTuple

from coppelia_ros2_port import benchmark_path  # noqa: F401  (before the imports of src)
import numpy as np

from src.bench.benchmark import DEFAULT_START_JITTER, BenchmarkConfig
from src.bench.scenarios import command_kinematics, episode_seeds, resolve_scenario
from src.gymnasium_env import IRSimGymEnv
from src.onboard_converter import OmniCommandedDiff
from src.scene import advance_goals, heading, is_moving, position, velocity


class BodyState(NamedTuple):
    """Pose in the world, and velocity in the frame of the body (as in ``nav_msgs/Odometry``)."""

    x: float
    y: float
    theta: float
    vx: float = 0.0
    vy: float = 0.0
    w: float = 0.0


@dataclass(frozen=True)
class EpisodeOptions:
    """What defines an episode. The simulator and the controller must receive the same values."""

    method: str = "orca"
    scenario: str = "H_env2"
    episode: int = 1  # 1 = the first episode of the benchmark for this scenario
    seed: int = 0  # base seed (--seed of the benchmark)
    max_steps: int = 500
    goal_tolerance: float = 0.2  # m
    start_jitter: float = DEFAULT_START_JITTER  # m

    def __post_init__(self) -> None:
        if self.episode < 1:
            raise ValueError("episode starts at 1.")

    @cached_property
    def bench(self) -> BenchmarkConfig:
        """The same episode as a run of the benchmark: checks the values, and has its defaults."""
        return BenchmarkConfig(
            method=self.method,
            scenarios=(self.scenario,),
            episodes=self.episode,
            seed=self.seed,
            max_steps=self.max_steps,
            goal_tolerance=self.goal_tolerance,
            start_jitter=self.start_jitter,
        )

    @cached_property
    def episode_seed(self) -> int:
        return episode_seeds(self.seed, self.scenario, self.episode)[-1]


class MirrorWorld:
    """An IR-Sim world whose bodies are moved from outside."""

    def __init__(self, options: EpisodeOptions) -> None:
        bench, path = options.bench, resolve_scenario(options.scenario)
        self.env = IRSimGymEnv(
            path,
            max_episode_steps=bench.max_steps,
            arrival_threshold=bench.goal_tolerance,
            seed=options.episode_seed,
            command_kinematics=command_kinematics(bench.method, path),
            start_jitter=bench.start_jitter,
        )
        self.sim: Any = self.env.sim
        self.sim.world_param.step_mode = "external"
        self.dt = float(self.sim.step_time)
        self.goal_tolerance = float(bench.goal_tolerance)
        self.robots: list[Any] = list(self.sim.robot_list)
        self.moving: list[Any] = [o for o in self.sim.obstacle_list if is_moving(o)]
        self.static: list[Any] = [o for o in self.sim.obstacle_list if not is_moving(o)]
        # Everything that moves, always in this order: robots first. The names are the ones of the
        # topics and of the CoppeliaSim objects.
        self.bodies: list[Any] = [*self.robots, *self.moving]
        self.names: list[str] = [f"r{i}" for i in range(len(self.robots))]
        self.names += [f"obstacle_{i}" for i in range(len(self.moving))]

    def states(self) -> list[BodyState]:
        return [read_state(body) for body in self.bodies]

    def update(self, states: Sequence[BodyState]) -> None:
        """One step: writes the state of every body, then updates sensors, contacts, and goals."""
        for body, state in zip(self.bodies, states, strict=True):
            write_state(body, state)
        self.sim.step()  # external mode: nothing moves here
        for robot in self.robots:  # waypoints, as in IRSimGymEnv.step
            advance_goals(robot, self.goal_tolerance)

    def close(self) -> None:
        self.env.close()


def read_state(body: Any) -> BodyState:
    theta = heading(body)
    vx, vy = velocity(body)
    cosine, sine = math.cos(theta), math.sin(theta)
    if isinstance(body.kf, OmniCommandedDiff):
        turn = float(body.kf._executed[1, 0])
    else:  # an omni body of IR-Sim does not turn
        turn = float(body.velocity[1, 0]) if body.kinematics == "diff" else 0.0
    x, y = position(body)
    return BodyState(
        float(x), float(y), theta, cosine * vx + sine * vy, -sine * vx + cosine * vy, turn
    )


def write_state(body: Any, state: BodyState) -> None:
    """The velocity goes to the two components of the kinematics that the method sees."""
    body.set_state([[state.x], [state.y], [state.theta]])
    second = state.w if body.kinematics == "diff" else state.vy
    body.set_velocity([[state.vx], [second]])
    if isinstance(body.kf, OmniCommandedDiff):
        # Differential robot commanded as omni: what it really executes is [v, w].
        body.kf._executed = np.array([[state.vx], [state.w]])
