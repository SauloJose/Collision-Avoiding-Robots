"""Run the S-ORCA planner through the Gymnasium interface."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.adapter import IRSimAdapter, Mode
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_adapter_policy
from src.sorca import PySORCA


NUM_ROBOTS = 100
ENVIRONMENT_VARIANT = "_wide"
ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "circular"
    / "homo"
    / "non_holonomic"
    / "objects"
    / "none"
    / f"homo_env_{NUM_ROBOTS}{ENVIRONMENT_VARIANT}.yaml"
)
MAX_STEPS = 1500


def main() -> None:
    env = IRSimGymEnv(ENVIRONMENT_PATH, render_mode="human", max_episode_steps=MAX_STEPS)
    planner = PySORCA(
        dt=0.1,
        v_max=1.0,
        a_max=20.5,
        t_h=1.5,
        d_max=6.0,
        max_neighbors=10,
        base_bias=0.25,
        D_scale=0.2,
        wheel_base=None,
    )
    adapter = IRSimAdapter(planner=planner, mode=Mode.DIFF)
    run_adapter_policy(env, adapter, max_steps=MAX_STEPS)


if __name__ == "__main__":
    main()
