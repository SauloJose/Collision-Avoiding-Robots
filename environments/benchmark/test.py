import argparse
from pathlib import Path
import sys

import irsim

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARK_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.labels import label_benchmark_robots

DEFAULT_ENVIRONMENT = BENCHMARK_DIR / "cenario3" / "env3.yaml"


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
        if (
            environment_path.parent.name.startswith("cenario")
            and environment_path.parent.parent == BENCHMARK_DIR
        ):
            label_benchmark_robots(env)

        for _ in range(1000):
            env.step()
            env.render(0.05)
            if env.done():
                break
    finally:
        env.end()


if __name__ == "__main__":
    main()
