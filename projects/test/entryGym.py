"""Gymnasium API smoke test for the ORCA diagnostic environment."""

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
    / "linear"
    / "homo"
    / "holonomic"
    / "objects"
    / "static"
    / "homo_env_2_square.yaml"
)


def main() -> None:
    print("This folder contains diagnostics, not a standalone planner; testing Gymnasium API.")
    run_interface_smoke_test(IRSimGymEnv(ENVIRONMENT_PATH))


if __name__ == "__main__":
    main()
