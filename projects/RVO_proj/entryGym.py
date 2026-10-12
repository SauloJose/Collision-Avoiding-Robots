"""Run the RVO planner through the Gymnasium interface."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.adapter import IRSimAdapter, Mode
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_adapter_policy
from src.rvo import PyRVO


NUM_ROBOTS = 50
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
MAX_STEPS = 1500


def main() -> None:
    env = IRSimGymEnv(ENVIRONMENT_PATH, render_mode="human", max_episode_steps=MAX_STEPS)
    planner = PyRVO(
        dt=0.1,
        a_max=3.0,
        v_max=1.0,
        n_samples=40,
        t_h=4.0,
        d_max=4.0,
    )
    adapter = IRSimAdapter(planner=planner, mode=Mode.RVO)
    run_adapter_policy(env, adapter, max_steps=MAX_STEPS)


if __name__ == "__main__":
    main()
