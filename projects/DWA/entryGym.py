"""Run the DWA controller through the Gymnasium interface."""

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.dwa import DWA
from src.gymnasium_env import IRSimGymEnv


ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "linear"
    / "homo"
    / "non_holonomic"
    / "objects"
    / "mixed"
    / "homo_env_1.yaml"
)
MAX_STEPS = 2000
ARRIVAL_THRESHOLD = 0.5


def main() -> None:
    env = IRSimGymEnv(
        ENVIRONMENT_PATH,
        render_mode="human",
        max_episode_steps=MAX_STEPS,
        arrival_threshold=ARRIVAL_THRESHOLD,
    )
    try:
        env.reset(seed=0)
        controller = DWA(
            sampling_interval=env.sim.step_time,
            arrival_threshold=ARRIVAL_THRESHOLD,
        )
        for _ in range(MAX_STEPS):
            action, arrived, predicted_path = controller.step(env.sim)
            if arrived:
                break
            _, _, terminated, truncated, _ = env.step(action.reshape(1, 2))
            if predicted_path is not None:
                env.sim.draw_trajectory(
                    np.vstack((predicted_path.x, predicted_path.y)),
                    traj_type="r--",
                    label="DWA prediction",
                    refresh=True,
                    linewidth=1.5,
                )
            if terminated or truncated:
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
