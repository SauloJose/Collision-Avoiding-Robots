import argparse
from pathlib import Path
import sys

import irsim
import matplotlib.pyplot as plt

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARK_DIR.parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.labels import label_benchmark_robots

DEFAULT_ENVIRONMENT = BENCHMARK_DIR / "cenario4" / "env4.yaml"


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
        environment_path = ROOT_DIR / environment_path
    environment_path = environment_path.resolve()
    if not environment_path.is_file():
        raise FileNotFoundError(f"Environment file not found: {environment_path}")

    scenario_name = environment_path.stem
    output_dir = ROOT_DIR /"output_dir" / "print_scenearios" / scenario_name
    output_dir.mkdir(parents=True, exist_ok=True)
    screenshot_path = output_dir / f"{scenario_name}.png"

    env = irsim.make(str(environment_path))
    try:
        if (
            environment_path.parent.name.startswith("cenario")
            and environment_path.parent.parent == BENCHMARK_DIR
        ):
            label_benchmark_robots(env)

        env.render(0.05)
        fig = getattr(getattr(env, "_env_plot", None), "fig", None) or plt.gcf()
        fig.savefig(screenshot_path, dpi=300, bbox_inches="tight")
        print(f"Screenshot saved to: {screenshot_path}")

        for _ in range(1000):
            env.step()
            env.render(0.05)
            if env.done():
                break
    finally:
        env.end()


if __name__ == "__main__":
    main()