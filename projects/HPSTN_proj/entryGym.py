"""Gymnasium API smoke test; this project currently has no Python planner."""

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
    / "circular"
    / "homo"
    / "holonomic"
    / "objects"
    / "none"
    / "homo_env_2.yaml"
)


def main() -> None:
    print("HPSTN planner code is not present; running a Gymnasium interface smoke test.")
    run_interface_smoke_test(IRSimGymEnv(ENVIRONMENT_PATH))


if __name__ == "__main__":
    main()
