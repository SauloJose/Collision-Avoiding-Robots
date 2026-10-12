"""Run the ORCA planner through the Gymnasium interface."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.adapter import IRSimAdapter
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_adapter_policy
from src.orca import PyORCA


NUM_ROBOTS = 400
ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "circular"
    / "homo"
    / "holonomic"
    / "objects"
    / "none"
    / f"homo_env_{NUM_ROBOTS}.yaml"
)
MAX_STEPS = 8000
DT = 0.1
V_MAX = 1.0
A_MAX = 20.5
T_H = 1.5
D_MAX = max(T_H * V_MAX, 16.0)
MAX_NEIGHBORS = 8
BASE_BIAS = 0.25


def main() -> None:
    env = IRSimGymEnv(ENVIRONMENT_PATH, render_mode="human", max_episode_steps=MAX_STEPS)
    planner = PyORCA(
        dt=DT,
        v_max=V_MAX,
        a_max=A_MAX,
        t_h=T_H,
        d_max=D_MAX,
        max_neighbors=MAX_NEIGHBORS,
        base_bias=BASE_BIAS,
    )
    run_adapter_policy(env, IRSimAdapter(planner=planner), max_steps=MAX_STEPS)


if __name__ == "__main__":
    main()
