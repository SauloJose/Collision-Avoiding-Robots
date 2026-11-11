"""IR-Sim runner for the DWA controller."""

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.dwa import DWA
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy


ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "benchmark"
    / "cenario4"
    / "NH_env4.yaml"
)

MAX_STEPS = 2000
RENDER_TIME = 0.05
ARRIVAL_THRESHOLD = 0.5
SHOW_PREDICTED_TRAJECTORY = True


def main() -> None:
    env = IRSimGymEnv(
        ENVIRONMENT_PATH,
        render_mode="human",
        render_interval=RENDER_TIME,
        max_episode_steps=MAX_STEPS,
        arrival_threshold=ARRIVAL_THRESHOLD,
    )
    dwa = DWA(
        sampling_interval=env.sim.step_time,
        arrival_threshold=ARRIVAL_THRESHOLD,
    )

    predicted_path = None
    arrived = False

    def act(sim, observation):
        nonlocal predicted_path, arrived
        del observation
        commands = []
        arrived = True
        predicted_path = None
        for robot_id in range(len(sim.robot_list)):
            action, robot_arrived, path = dwa.step(sim, robot_id=robot_id)
            commands.append(action.reshape(2))
            arrived = arrived and robot_arrived
            if predicted_path is None and path is not None:
                predicted_path = path
        return np.stack(commands)

    def draw_prediction(sim, step):
        del step
        if SHOW_PREDICTED_TRAJECTORY and predicted_path is not None:
            sim.draw_trajectory(
                np.vstack((predicted_path.x, predicted_path.y)),
                traj_type="r--",
                label="DWA prediction",
                refresh=True,
                linewidth=1.5,
            )

    result = run_gymnasium_policy(
        env,
        act,
        max_steps=MAX_STEPS,
        title="DWA Simulation",
        after_step=draw_prediction,
    )
    if arrived or result.info.get("is_success"):
        print(f"Goal reached at step {result.steps}.")
    elif result.info.get("collision"):
        print(f"Simulation ended at step {result.steps}.")
    elif result.truncated:
        print(f"Reached the {MAX_STEPS}-step limit.")


if __name__ == "__main__":
    main()
