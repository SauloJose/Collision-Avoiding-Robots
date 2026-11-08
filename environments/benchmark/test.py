import argparse
from pathlib import Path

import irsim

BENCHMARK_DIR = Path(__file__).resolve().parent
DEFAULT_ENVIRONMENT = BENCHMARK_DIR / "cenario6" / "env6.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a benchmark YAML in IR-Sim.")
    parser.add_argument(
        "--environment",
        type=Path,
        default=DEFAULT_ENVIRONMENT,
        help="YAML path (relative paths are resolved from the repository root).",
    )
    args = parser.parse_args()
    environment_path = args.environment.expanduser()
    if not environment_path.is_absolute():
        environment_path = Path(__file__).resolve().parents[2] / environment_path
    environment_path = environment_path.resolve()
    if not environment_path.is_file():
        raise FileNotFoundError(f"Environment file not found: {environment_path}")

    env = irsim.make(str(environment_path))
    try:
        if environment_path.name.lower() == "env6.yaml":
            goal_labels = ["g6", "g7", "g1", "g5", "g3", "g4", "g8", "g2"]
            for index, (robot, goal_label) in enumerate(
                zip(env.robot_list, goal_labels), start=1
            ):
                robot.set_text(f"r{index}")
                robot.set_goal_text(goal_label)

        for _ in range(1000):
            env.step()
            env.render(0.05)
            if env.done():
                break
    finally:
        env.end()


if __name__ == "__main__":
    main()
