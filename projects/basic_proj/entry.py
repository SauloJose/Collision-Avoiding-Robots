"""Open a generated IR-Sim scenario for visual inspection, without a controller."""

import argparse
from pathlib import Path

import irsim

ROOT_DIR = Path(__file__).resolve().parents[2]
ENVIRONMENTS_DIR = ROOT_DIR / "environments"

SCENARIOS = {
    "fig4-a-circle": (
        "paper_figures/fig4/fig4_a_circle.yaml",
        "Figure 4(a): circular scenario",
    ),
    "fig4-b-random": (
        "paper_figures/fig4/fig4_b_random.yaml",
        "Figure 4(b): random scenario",
    ),
    "fig4-c-circle-obstacles": (
        "paper_figures/fig4/fig4_c_circle_obstacles.yaml",
        "Figure 4(c): circle scenario with static obstacles",
    ),
    "fig4-d-random-obstacles": (
        "paper_figures/fig4/fig4_d_random_obstacles.yaml",
        "Figure 4(d): random scenario with static obstacles",
    ),
    "fig10-a-dense-static": (
        "paper_figures/fig10/fig10_a_dense_static.yaml",
        "Figure 10(a): dense static obstacles",
    ),
    "fig10-b-dynamic-obstacles": (
        "paper_figures/fig10/fig10_b_dynamic_obstacles.yaml",
        "Figure 10(b): dynamic obstacles",
    ),
    "fig10-c-heterogeneous": (
        "paper_figures/fig10/fig10_c_heterogeneous.yaml",
        "Figure 10(c): heterogeneous robots",
    ),
    "fig10-d-narrow-passage": (
        "paper_figures/fig10/fig10_d_narrow_passage.yaml",
        "Figure 10(d): narrow passage",
    ),
    "circular-square": (
        "circular/homo/holonomic/objects/static/homo_env_10_square.yaml",
        "Circular layout with square static obstacles",
    ),
    "random-empty": (
        "random/homo/holonomic/objects/none/homo_env_10.yaml",
        "Random layout without obstacles",
    ),
    "random-static": (
        "random/homo/holonomic/objects/static/homo_env_10.yaml",
        "Random layout with static obstacles",
    ),
    "random-dynamic": (
        "random/homo/holonomic/objects/dynamic/homo_env_10.yaml",
        "Random layout with dynamic obstacles",
    ),
    "random-mixed": (
        "random/homo/holonomic/objects/mixed/homo_env_10.yaml",
        "Random layout with static and dynamic obstacles",
    ),
    "dense": (
        "dense/homo/holonomic/objects/static/homo_env_10.yaml",
        "Dense static-obstacle layout",
    ),
    "narrow": (
        "narrow/homo/holonomic/objects/static/homo_env_10.yaml",
        "Narrow-passage layout",
    ),
    "heterogeneous": (
        "random/heter/mixed/objects/static/heter_env_10.yaml",
        "Random layout with heterogeneous robots",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize a generated IR-Sim environment without a controller."
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIOS,
        default="random-static",
        help="Scenario to display (default: random-static).",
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
