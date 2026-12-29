"""The simulator side of an episode: commands in, CoppeliaSim moves the bodies, metrics out.

It has the role of ``IRSimGymEnv.step`` plus ``MetricCollector`` in the benchmark, and does not
know ROS: ``simulator_node.py`` and ``run_local.py`` use the same class.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Protocol

import numpy as np

from coppelia_ros2_port.benchmark_path import ROOT
from coppelia_ros2_port.world import BodyState, EpisodeOptions, MirrorWorld, read_state
from src.bench.metrics import MetricCollector
from src.onboard_converter import OmniCommandedDiff, drive_kinematics
from src.scene import goals_left

DRIVES = ("kinematic", "dynamic")


class Scene(Protocol):
    """What the episode needs from the simulator (``CoppeliaScene``, or a fake one in the tests)."""

    def build(self, world: MirrorWorld, wheeled: set[str]) -> None: ...

    def place(self, name: str, state: BodyState) -> None:
        """Puts a body in a pose."""

    def drive(self, name: str, v: float, w: float) -> None:
        """Commands the wheels of a body of ``wheeled``."""

    def advance(self, dt: float) -> None: ...

    def measure(self, name: str) -> BodyState: ...

    def close(self) -> None: ...


class Episode:
    """``drive`` chooses how the differential robots move:

    * ``kinematic``: the pose is integrated by the equations of IR-Sim and written in
      CoppeliaSim. There is no physics, and the result should be the one of the benchmark;
    * ``dynamic``: they have two motorized wheels, and the physics engine moves them (inertia,
      slip, contact). The omni robots stay kinematic in this version.
    """

    def __init__(
        self,
        options: EpisodeOptions,
        scene: Scene,
        *,
        drive: str = "kinematic",
        real_time: bool = False,
    ) -> None:
        if drive not in DRIVES:
            raise ValueError(f"drive must be one of {DRIVES}.")
        self.options, self.scene, self.drive = options, scene, drive
        self.real_time = real_time
        self.world = MirrorWorld(options)
        world, bench = self.world, options.bench
        self.wheeled = {
            name
            for name, robot in zip(world.names, world.robots)
            if drive == "dynamic" and drive_kinematics(robot) == "diff"
        }
        self.collector = MetricCollector(
            world.sim,
            dt=world.dt,
            max_steps=bench.max_steps,
            goal_tolerance=bench.goal_tolerance,
            velocity_epsilon=bench.velocity_epsilon,
            deadlock_time=bench.deadlock_time,
            contact_tolerance=bench.contact_tolerance,
        )
        self.steps = 0
        self.finished = False
        scene.build(world, self.wheeled)

    @property
    def time(self) -> float:
        return self.steps * self.world.dt

    def states(self) -> list[BodyState]:
        """True state of every body, in the order of ``world.names``."""
        return self.world.states()

    def step(self, commands: np.ndarray) -> None:
        """Commands (N, 2) of the robots, in the kinematics of the method, before any limit."""
        if self.finished:
            raise RuntimeError("The episode is over.")
        started, world = monotonic(), self.world
        self.collector.record_commands(commands)
        space = world.env.action_space
        commands = np.clip(commands, space.low, space.high).astype(np.float32)

        for name, robot, command in zip(world.names, world.robots, commands):
            self._command(name, robot, command.astype(np.float64).reshape(2, 1))
        # The behavior of the moving obstacles is still the one of IR-Sim (RVO). In the dynamic
        # drive they react to the wheeled robots as they were before this step.
        for name, obstacle in zip(world.names[len(world.robots) :], world.moving):
            obstacle.step(sensor_step=False)
            self.scene.place(name, read_state(obstacle))

        self.scene.advance(world.dt)
        world.update([self._measured(n, b) for n, b in zip(world.names, world.bodies)])
        self.steps += 1
        self.collector.record_step(self.time)
        self.finished = self._is_over()
        if self.real_time:
            sleep(max(0.0, world.dt - (monotonic() - started)))

    def _command(self, name: str, robot: Any, command: np.ndarray) -> None:
        stopped = bool(robot.stop_flag)  # it collided: in the benchmark it stays where it is
        if name in self.wheeled:
            v, w = (0.0, 0.0) if stopped else command[:, 0]
            if isinstance(robot.kf, OmniCommandedDiff) and not stopped:
                (v, w), _ = robot.kf.to_drive_command(v, w)  # here (v, w) is [forward, lateral]
            self.scene.drive(name, float(v), float(w))
            return
        if stopped:
            robot.set_velocity([[0.0], [0.0]])
        else:
            pose = robot.kf.step(robot.state, command, self.world.dt)
            robot.set_state(robot.mid_process(pose))
            robot.set_velocity(command)
        self.scene.place(name, read_state(robot))

    def _measured(self, name: str, body: Any) -> BodyState:
        """The pose always comes from CoppeliaSim. The velocity too, if the physics made it."""
        measured = self.scene.measure(name)
        if name in self.wheeled:
            return measured
        return read_state(body)._replace(x=measured.x, y=measured.y, theta=measured.theta)

    def _is_over(self) -> bool:
        """Every robot arrived, every robot stopped (arrival or collision), or time is over."""
        robots, collector = self.world.robots, self.collector
        arrived = all(
            goals_left(robot) <= 1 and collector._at_final_goal(i)
            for i, robot in enumerate(robots)
        )
        return arrived or bool(self.world.sim.done()) or self.steps >= self.options.max_steps

    def result(self) -> dict[str, Any]:
        """The metrics of the benchmark for this episode, and what produced them."""
        metrics = self.collector.finish(self.options.scenario, self.options.episode_seed)
        return {"options": {**asdict(self.options), "drive": self.drive}, **metrics.to_dict()}

    def save_result(self, output: str | Path | None = None) -> Path:
        """Without ``output``: output_dir/COPPELIA/<method>/, which git ignores."""
        o = self.options
        name = f"{Path(o.scenario).stem}_{self.drive}_seed{o.seed}_ep{o.episode}.json"
        path = Path(output) if output else ROOT / "output_dir" / "COPPELIA" / o.method / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.result(), indent=2) + "\n", encoding="utf-8")
        return path

    def close(self) -> None:
        self.scene.close()
        self.world.close()


def summary(result: dict[str, Any]) -> str:
    return (
        f"success={result['success']} "
        f"robots={result['successful_robots']}/{len(result['robots'])} "
        f"collisions={result['collisions_total']} steps={result['steps']} "
        f"time_to_completion={result['time_to_completion']:.1f}s "
        f"min_clearance={result['min_clearance']}"
    )
