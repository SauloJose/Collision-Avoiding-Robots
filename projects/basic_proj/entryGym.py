"""Gymnasium API smoke test for the basic multi-robot environment."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_interface_smoke_test


ENVIRONMENT_PATH = (
    ROOT_DIR
    / "environments"
    / "custom"
    / "homo"
    / "non_holonomic"
    / "objects"
    / "static"
    / "homo_env_6.yaml"
)


def main() -> None:
    print("Basic project has no separate planner; running a zero-action Gymnasium API test.")
    run_interface_smoke_test(IRSimGymEnv(ENVIRONMENT_PATH))


if __name__ == "__main__":
    main()
