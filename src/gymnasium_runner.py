"""Episode loop shared by the project entrypoints. The one of the benchmark is in ``src/bench``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from src.gymnasium_env import IRSimGymEnv, Observation

ActionFunction = Callable[[Any, Observation], np.ndarray]  # (sim, observation) -> commands (N, 2)
StepCallback = Callable[[Any, int], None]  # (sim, step), after each step


class EpisodeResult(NamedTuple):
    steps: int
    info: dict[str, Any]  # of the last step


def run_gymnasium_policy(
    env: IRSimGymEnv,
    action_function: ActionFunction,
    *,
    max_steps: int,
    seed: int | None = None,
    title: str | None = None,
    after_step: StepCallback | None = None,
) -> EpisodeResult:
    """Runs one episode and closes the environment.

    The commands are clipped to the limits of the robots, as in the benchmark.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    try:
        observation, _ = env.reset(seed=seed)
        if title is not None:
            env.sim.set_title(title)
        low, high = env.action_space.low, env.action_space.high
        for step in range(1, max_steps + 1):
            commands = np.asarray(action_function(env.sim, observation), dtype=np.float64)
            observation, _, terminated, truncated, info = env.step(
                np.clip(commands, low, high).astype(np.float32)
            )
            if after_step is not None:
                after_step(env.sim, step)
            if terminated or truncated:
                break
        return EpisodeResult(step, info)
    finally:
        env.close()
