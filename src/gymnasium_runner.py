"""Shared episode loop for policies that act on an IR-Sim Gym environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.gymnasium_env import IRSimGymEnv, Observation

ActionFunction = Callable[[Any, Observation], np.ndarray | None]
StepCallback = Callable[[Any, int], None]


@dataclass(frozen=True)
class EpisodeResult:
    steps: int
    observation: Observation
    info: dict[str, Any]
    terminated: bool
    truncated: bool
    stopped_by_policy: bool


def run_gymnasium_policy(
    env: IRSimGymEnv,
    action_function: ActionFunction,
    *,
    max_steps: int,
    seed: int | None = None,
    title: str | None = None,
    after_step: StepCallback | None = None,
) -> EpisodeResult:
    """Run a simulator-aware controller while routing every action through Gym."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    if not callable(action_function):
        raise TypeError("action_function must be callable.")

    observation: Observation
    info: dict[str, Any]
    terminated = False
    truncated = False
    stopped_by_policy = False
    steps = 0

    try:
        observation, _ = env.reset(seed=seed)
        if title is not None and hasattr(env.sim, "set_title"):
            env.sim.set_title(title)

        low = np.asarray(env.action_space.low, dtype=np.float64)
        high = np.asarray(env.action_space.high, dtype=np.float64)

        info = {}
        for steps in range(1, max_steps + 1):
            action = action_function(env.sim, observation)
            if action is None:
                stopped_by_policy = True
                steps -= 1
                break

            clipped_action = np.clip(
                np.asarray(action, dtype=np.float64), low, high
            ).astype(np.float32)

            observation, _, terminated, truncated, info = env.step(clipped_action)
            if after_step is not None:
                after_step(env.sim, steps)
            if terminated or truncated:
                break

        return EpisodeResult(
            steps=steps,
            observation=observation,
            info=info,
            terminated=terminated,
            truncated=truncated,
            stopped_by_policy=stopped_by_policy,
        )
    finally:
        env.close()