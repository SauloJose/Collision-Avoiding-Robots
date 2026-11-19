"""Entrypoint and CLI runner for the AVOCADO navigation simulation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.controllers import AVOCADOController
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.world_utils import add_environment_arguments, selected_world_path


def make_argument_parser(
    description: str = "Run AVOCADO navigation simulation in IR-Sim.",
    *,
    render_default: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    add_environment_arguments(
        parser,
        default_num_robots=100,
        default_kinematics="holonomic",
        default_wide=False,
    )

    # --- Parâmetros de Simulação ---
    sim_group = parser.add_argument_group("Simulation settings")
    sim_group.add_argument("--max-steps", type=int, default=8000)
    sim_group.add_argument("--seed", type=int, default=0)
    render_group = sim_group.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=render_default)
    sim_group.add_argument("--render-interval", type=float, default=0.1)
    sim_group.add_argument("--arrival-threshold", type=float, default=0.1)

    # --- Parâmetros Específicos do AVOCADO ---
    avocado_group = parser.add_argument_group("AVOCADO navigation parameters")
    avocado_group.add_argument("--time-horizon", "--t-h", dest="time_horizon", type=float, default=2.0)
    avocado_group.add_argument("--time-horizon-obst", "--t-h-obst", dest="time_horizon_obst", type=float, default=2.0)
    avocado_group.add_argument("--neighbor-dist", "--d-max", dest="neighbor_dist", type=float, default=10.0)
    avocado_group.add_argument("--max-neighbors", type=int, default=10)
    avocado_group.add_argument("--base-bias", type=float, default=0.25)
    avocado_group.add_argument("--noise-scale", type=float, default=0.02)
    avocado_group.add_argument("--safety-margin", type=float, default=0.1)

    return parser


def run_avocado(args: argparse.Namespace) -> None:
    environment_path = selected_world_path(
        args,
        default_world="env2",
        default_use_teste=False,
        default_num_robots=100,
        default_kinematics="holonomic",
        default_wide=False,
    )
    print(f"Environment: {environment_path}")

    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
    )

    try:
        controller = AVOCADOController(
            env,
            options={
                "neighbor_dist": args.neighbor_dist,
                "max_neighbors": args.max_neighbors,
                "time_horizon": args.time_horizon,
                "time_horizon_obst": args.time_horizon_obst,
                "base_bias": args.base_bias,
                "noise_scale": args.noise_scale,
                "safety_margin": args.safety_margin,
                "arrival_threshold": args.arrival_threshold,
            },
        )

        robot_count = len(env.sim.robot_list)
        result = run_gymnasium_policy(
            env,
            controller.act,
            max_steps=args.max_steps,
            title=f"AVOCADO Simulation - {robot_count} ROBOTS",
        )
        if result.info.get("is_success"):
            print(f"All robots reached their goals in {result.steps} steps!")
        print(
            f"AVOCADO finished on {environment_path.name}: "
            f"steps={result.steps}, success={result.info.get('is_success')}, "
            f"collision={result.info.get('collision')}"
        )
    finally:
        env.close()


def main() -> None:
    parser = make_argument_parser()
    args = parser.parse_args()
    run_avocado(args)


if __name__ == "__main__":
    main()