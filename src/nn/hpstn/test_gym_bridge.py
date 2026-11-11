from pathlib import Path

import numpy as np

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter


WORLD = (
    Path(__file__).resolve().parents[3]
    / "environments"
    / "benchmark"
    / "cenario5"
    / "NH_env5.yaml"
)


def test_hpstn_observation_adapter_uses_shared_gym_lifecycle() -> None:
    adapter = HPSTNObservationAdapter()
    env = IRSimGymEnv(
        WORLD,
        observation_adapter=adapter,
        max_episode_steps=1,
    )
    try:
        observation, _ = env.reset(seed=11)
        assert env.observation_space.contains(observation)

        policy_actions = np.zeros(
            (len(env.sim.robot_list), 2),
            dtype=np.float32,
        )
        native_actions = adapter.to_native_actions(
            env.sim,
            policy_actions,
            env.action_space.high,
        )
        assert env.action_space.contains(native_actions)

        next_observation, _, _, _, _ = env.step(native_actions)
        assert env.observation_space.contains(next_observation)
    finally:
        env.close()
