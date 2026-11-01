"""Open a generated IR-Sim scenario for visual inspection, without a controller."""

import argparse
from pathlib import Path

import irsim

ROOT_DIR = Path(__file__).resolve().parents[2]
ENVIRONMENTS_DIR = ROOT_DIR / "environments" / "benchmark"

SCENARIOS = {
    "world": (
        "worlds/world.yaml",
        "Paper scenario: baseline",
    ),
    "world-r": (
        "worlds/world_r.yaml",
        "Paper scenario: random robot placement",
    ),
    "world-c": (
        "worlds/world_c.yaml",
        "Paper scenario: circular robot placement",
    ),
    "world-ro": (
        "worlds/world_ro.yaml",
        "Paper scenario: random robot placement with obstacles",
    ),
    "world-co": (
        "worlds/world_co.yaml",
        "Paper scenario: circular robot placement with obstacles",
    ),
    "world-do": (
        "worlds/world_do.yaml",
        "Paper scenario: dynamic obstacles",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize a generated IR-Sim environment without a controller."
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="world-ro",
        help="Paper scenario to display (default: world-ro).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="Maximum simulation steps to render (default: 1000).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available scenarios and exit.",
    )
    args = parser.parse_args()

    if args.list:
        for name, (_, description) in SCENARIOS.items():
            print(f"{name}: {description}")
        return
    if args.steps < 1:
        parser.error("--steps must be at least 1.")

    relative_path, description = SCENARIOS[args.scenario]
    environment_path = ENVIRONMENTS_DIR / relative_path
    if not environment_path.is_file():
        parser.error(f"Environment file does not exist: {environment_path}")

    env = irsim.make(str(environment_path))
    env.set_title(f"Environment preview - {description}")
    try:
        for _ in range(args.steps):
            env.step()
            env.render(0.05)
            if env.done():
                break
    finally:
        env.end()


if __name__ == "__main__":
    main()
