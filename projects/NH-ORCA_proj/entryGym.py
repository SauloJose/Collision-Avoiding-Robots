"""Run the NH-ORCA planner through the Gymnasium interface."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.adapter import IRSimAdapter, Mode
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_adapter_policy
from src.nhorca import PyNHORCA


NUM_ROBOTS = 2
ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "circular"
    / "homo"
    / "non_holonomic"
    / "objects"
    / "none"
    / f"homo_env_{NUM_ROBOTS}.yaml"
)
MAX_STEPS = 1500


def main() -> None:
    env = IRSimGymEnv(ENVIRONMENT_PATH, render_mode="human", max_episode_steps=MAX_STEPS)
    planner = PyNHORCA(
        dt=0.1,
        v_max=1.0,
        a_max=20.5,
        t_h=1.5,
        d_max=6.0,
        max_neighbors=10,
        base_bias=0.25,
        E=0.01,
        T_maneuver=0.35,
        n_rays=32,
        p_ahv_mode="A",
        w_max=None,
        wheel_base=None,
    )
    adapter = IRSimAdapter(planner=planner, mode=Mode.NH)
    run_adapter_policy(env, adapter, max_steps=MAX_STEPS)


if __name__ == "__main__":
    main()
