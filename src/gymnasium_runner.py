"""Small helpers for running existing planners through IRSimGymEnv."""

from __future__ import annotations

import numpy as np

from src.gymnasium_env import IRSimGymEnv


def run_adapter_policy(
    env: IRSimGymEnv,
    adapter,
    *,
    max_steps: int,
    seed: int = 0,
) -> None:
    """Run an existing IR-Sim planner adapter using the Gymnasium step API."""
    try:
        env.reset(seed=seed)
        for _ in range(max_steps):
            commands, all_arrived = adapter.step(env.sim)
            action = np.stack(
                [np.asarray(command, dtype=np.float32).reshape(2) for command in commands]
            )
            _, _, terminated, truncated, _ = env.step(action)
            if all_arrived or terminated or truncated:
                break
    finally:
        env.close()


def run_interface_smoke_test(
    env: IRSimGymEnv,
    *,
    max_steps: int = 1,
    seed: int = 0,
) -> None:
    """Exercise reset/step/close where a project has no implemented planner."""
    try:
        env.reset(seed=seed)
        zero_action = np.zeros(env.action_space.shape, dtype=np.float32)
        for _ in range(max_steps):
            _, _, terminated, truncated, _ = env.step(zero_action)
            if terminated or truncated:
                break
    finally:
        env.close()
