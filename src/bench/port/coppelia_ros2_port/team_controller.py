"""Runs a method of the benchmark over states that come from outside (topics, or a direct call)."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter

import numpy as np

from coppelia_ros2_port.world import BodyState, EpisodeOptions, MirrorWorld
from src.bench.controllers import create_controller
from src.bench.methods import get_method
from src.bench.perception import PerceptionNoise

START_TOLERANCE = 0.01  # m; between the starts of the simulator and of the controller


class TeamController:
    """States of the bodies -> commands [N, 2] of the robots, in the kinematics of the method.

    It computes the whole team in one process, as the benchmark does. The method itself is still
    decentralized: each robot decides from its own state and from what it perceives.
    """

    def __init__(self, options: EpisodeOptions) -> None:
        bench, seed = options.bench, options.episode_seed
        self.method = get_method(bench.method)
        self.world = MirrorWorld(options)
        perception = PerceptionNoise(bench.perception_config(options.scenario), dt=self.world.dt)
        self.controller = create_controller(
            bench.method,
            self.world.env,
            {
                "checkpoint": bench.checkpoint,
                "arrival_threshold": bench.goal_tolerance,
                "device": bench.device,
                "perception": perception,
            },
        )
        perception.reset(seed)
        self.controller.reset(seed)
        self.decision_times_ms: list[float] = []
        self._started = False

    def decide(self, states: Sequence[BodyState]) -> np.ndarray:
        """Call it once per step, in order: the planners and the noise have memory."""
        if self._started:
            self.world.update(states)
        else:  # the mirror was created in the initial state
            self._check_start(states)
            self._started = True
        sim, observation = self.world.sim, self.world.env._observation()
        self.controller.sense(sim)  # the sensor is not decision time
        asked = perf_counter()
        commands = np.asarray(self.controller.act(sim, observation), dtype=np.float64)
        self.decision_times_ms.append((perf_counter() - asked) * 1000.0)
        return commands

    def _check_start(self, states: Sequence[BodyState]) -> None:
        for name, here, there in zip(self.world.names, self.world.states(), states, strict=True):
            if np.hypot(here.x - there.x, here.y - there.y) > START_TOLERANCE:
                raise ValueError(
                    f"{name} starts at another place in the simulator. Both sides need the same "
                    "method, scenario, episode, seed, and start_jitter, and the first state."
                )

    def close(self) -> None:
        self.world.close()
