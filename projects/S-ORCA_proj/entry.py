"""Entrypoint and CLI runner for the S-ORCA (differential-drive) simulation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.adapter import IRSimAdapter, Mode
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import run_gymnasium_policy
from src.sorca import PySORCA
from src.world_utils import add_environment_arguments, selected_world_path


def make_argument_parser(
    description: str = "Run S-ORCA non-holonomic navigation simulation in IR-Sim.",
    *,
    render_default: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    add_environment_arguments(
        parser,
        default_num_robots=100,
        default_kinematics="non_holonomic",
        default_wide=True,
    )

    # --- Parâmetros de Simulação ---
    sim_group = parser.add_argument_group("Simulation settings")
    sim_group.add_argument("--max-steps", type=int, default=1500)
    sim_group.add_argument("--seed", type=int, default=0)
    render_group = sim_group.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=render_default)
    sim_group.add_argument("--render-interval", type=float, default=0.1)
    sim_group.add_argument("--arrival-threshold", type=float, default=0.1)
    sim_group.add_argument("--safety-margin", type=float, default=0.1)
    sim_group.add_argument("--default-radius", type=float, default=0.3)

    # --- Dinâmica e ORCA Core ---
    orca_group = parser.add_argument_group("ORCA core & dynamics parameters")
    orca_group.add_argument("--v-max", type=float, default=1.0)
    orca_group.add_argument("--a-max", type=float, default=20.5)
    orca_group.add_argument("--t-h", type=float, default=1.5)
    orca_group.add_argument("--d-max", type=float, default=6.0)
    orca_group.add_argument("--max-neighbors", type=int, default=10)
    orca_group.add_argument("--base-bias", type=float, default=0.25)

    # --- Parâmetros Específicos do S-ORCA ---
    sorca_group = parser.add_argument_group("S-ORCA specific parameters")
    sorca_group.add_argument("--d-scale", dest="D_scale", type=float, default=0.2)
    sorca_group.add_argument("--wheel-base", type=float, default=None)

    return parser


def run_sorca(args: argparse.Namespace) -> None:
    environment_path = selected_world_path(
        args,
        default_world=None,
        default_use_teste=True,
        default_num_robots=100,
        default_kinematics="non_holonomic",
        default_wide=True,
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
        planner = PySORCA(
            dt=float(env.sim.step_time),
            v_max=args.v_max,
            a_max=args.a_max,
            t_h=args.t_h,
            d_max=args.d_max,
            max_neighbors=args.max_neighbors,
            base_bias=args.base_bias,
            D_scale=args.D_scale,
            wheel_base=args.wheel_base,
        )
        adapter = IRSimAdapter(
            planner=planner,
            safety_margin=args.safety_margin,
            arrival_threshold=args.arrival_threshold,
            default_radius=args.default_radius,
            mode=Mode.DIFF,
        )

        robot_count = len(env.sim.robot_list)
        result = run_gymnasium_policy(
            env,
            adapter.act,
            max_steps=args.max_steps,
            title=f"S-ORCA Simulation - {robot_count} ROBOTS",
        )
        if result.info.get("is_success"):
            print(f"All robots reached their goals in {result.steps} steps!")
        print(
            f"S-ORCA finished on {environment_path.name}: "
            f"steps={result.steps}, success={result.info.get('is_success')}, "
            f"collision={result.info.get('collision')}"
        )
    finally:
        env.close()


def main() -> None:
    parser = make_argument_parser()
    args = parser.parse_args()
    run_sorca(args)


if __name__ == "__main__":
    main()