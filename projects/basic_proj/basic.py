from pathlib import Path

import irsim

ROOT_DIR = Path(__file__).resolve().parents[2]
NUM_ROBOTS = 6
ENVIRONMENT_FORMAT = "custom"
ROBOT_GROUP = "homo"
ROBOT_KINEMATICS = "non_holonomic"
OBJECT_TYPE = "static"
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
env = irsim.make(str(ENVIRONMENT_PATH))
env.set_title("Multi-Robot Navigation Simulation")

for i in range(1000):
    env.step()  # Update simulation state
    env.render(0.05)  # Render with 0.05 second interval (20Hz)

    if env.done():  # Check if simulation should end
        break

env.end()  # Clean up resources