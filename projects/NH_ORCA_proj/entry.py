"""Entrypoint and CLI runner for the NH-ORCA (differential-drive) simulation."""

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
from src.nhorca import PyNHORCA
from src.world_utils import add_environment_arguments, selected_world_path


def make_argument_parser(
    description: str = "Run NH-ORCA non-holonomic navigation simulation in IR-Sim.",
    *,
    render_default: bool = True,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)

    add_environment_arguments(
        parser,
        default_num_robots=50,
        default_kinematics="non_holonomic",
        default_wide=False,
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
    orca_group.add_argument("--v-max", type=float, default=1.5)
    orca_group.add_argument("--a-max", type=float, default=20.5)
    orca_group.add_argument("--t-h", type=float, default=1.0)
    orca_group.add_argument("--d-max", type=float, default=4.0)
    orca_group.add_argument("--max-neighbors", type=int, default=10)
    orca_group.add_argument("--base-bias", type=float, default=0.05)

    # --- Parâmetros Específicos do NH-ORCA ---
    nhorca_group = parser.add_argument_group("NH-ORCA specific parameters")
    nhorca_group.add_argument("--tracking-error", "--e-track", dest="E", type=float, default=0.01)
    nhorca_group.add_argument("--t-maneuver", type=float, default=0.35)
    nhorca_group.add_argument("--n-rays", type=int, default=64)
    nhorca_group.add_argument("--p-ahv-mode", choices=("A", "B"), default="A")
    nhorca_group.add_argument("--w-max", type=float, default=1.5)
    nhorca_group.add_argument("--wheel-base", type=float, default=None)

    return parser


def run_nhorca(args: argparse.Namespace) -> None:
    environment_path = selected_world_path(
        args,
        default_world="NO_NH_env2",
        default_use_teste=False,
        default_num_robots=50,
        default_kinematics="non_holonomic",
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
        planner = PyNHORCA(
            dt=float(env.sim.step_time),
            v_max=args.v_max,
            a_max=args.a_max,
            t_h=args.t_h,
            d_max=args.d_max,
            max_neighbors=args.max_neighbors,
            base_bias=args.base_bias,
            E=args.E,
            T_maneuver=args.t_maneuver,
            n_rays=args.n_rays,
            p_ahv_mode=args.p_ahv_mode,
            w_max=args.w_max,
            wheel_base=args.wheel_base,
        )
        adapter = IRSimAdapter(
            planner=planner,
            safety_margin=args.safety_margin,
            arrival_threshold=args.arrival_threshold,
            default_radius=args.default_radius,
            mode=Mode.NH,
        )

        robot_count = len(env.sim.robot_list)
        result = run_gymnasium_policy(
            env,
            adapter.act,
            max_steps=args.max_steps,
            title=f"NH-ORCA Simulation - {robot_count} ROBOTS",
        )
        if result.info.get("is_success"):
            print(f"All robots reached their goals in {result.steps} steps!")
        print(
            f"NH-ORCA finished on {environment_path.name}: "
            f"steps={result.steps}, success={result.info.get('is_success')}, "
            f"collision={result.info.get('collision')}"
        )
    finally:
        env.close()


def main() -> None:
    parser = make_argument_parser()
    args = parser.parse_args()
    run_nhorca(args)


if __name__ == "__main__":
    main()