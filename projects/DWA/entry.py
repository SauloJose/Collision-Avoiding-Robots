"""IR-Sim runner for the DWA controller."""

import sys
from pathlib import Path

import irsim
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.dwa import DWA


NUM_ROBOTS = 1
ENVIRONMENT_FORMAT = "linear"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "non_holonomic"
OBJECT_TYPE = "mixed"
ENVIRONMENT_FILE = f"{ROBOT_GROUP}_env_{NUM_ROBOTS}.yaml"
ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "teste"
    / ROBOT_GROUP
    / ENVIRONMENT_FORMAT
    / ROBOT_KINEMATICS
    / "objects"
    / OBJECT_TYPE
    / ENVIRONMENT_FILE
)

MAX_STEPS = 2000
RENDER_TIME = 0.05
ARRIVAL_THRESHOLD = 0.5
SHOW_PREDICTED_TRAJECTORY = True


def main() -> None:
    env = irsim.make(str(ENVIRONMENT_PATH))
    env.set_title("DWA Simulation")
    dwa = DWA(
        sampling_interval=env.step_time,
        arrival_threshold=ARRIVAL_THRESHOLD,
    )

    try:
        for step in range(MAX_STEPS):
            action, arrived, predicted_path = dwa.step(env)
            if arrived:
                print(f"Goal reached at step {step}.")
                break

            env.step(action=[action])
            env.render(RENDER_TIME)
            if SHOW_PREDICTED_TRAJECTORY and predicted_path is not None:
                env.draw_trajectory(
                    np.vstack((predicted_path.x, predicted_path.y)),
                    traj_type="r--",
                    label="DWA prediction",
                    refresh=True,
                    linewidth=1.5,
                )
            if env.done():
                print(f"Simulation ended at step {step}.")
                break
        else:
            print(f"Reached the {MAX_STEPS}-step limit.")
    finally:
        env.end()


if __name__ == "__main__":
    main()
