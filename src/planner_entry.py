"""Command line shared by the ``projects/*/entry.py`` of the geometric planners.

The planner is the one of the benchmark (``conf/methods/<name>.yaml``), with the same default
values; the command-line options only replace the parameters that are given.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.adapter import RADIUS_FACTOR
from src.bench.controllers import create_controller, load_policy
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import StepCallback, run_gymnasium_policy
from src.world_utils import add_environment_arguments, selected_world_path

# (option, parameter of the planner constructor, type, help)
Option = tuple[str, str, Callable[[str], Any], str]


def make_argument_parser(
    description: str,
    options: Sequence[Option],
    *,
    num_robots: int,
    kinematics: str,
    wide: bool = False,
    max_steps: int = 2000,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_environment_arguments(
        parser,
        default_num_robots=num_robots,
        default_kinematics=kinematics,
        default_wide=wide,
    )

    sim_group = parser.add_argument_group("Simulation settings")
    sim_group.add_argument("--max-steps", type=int, default=max_steps)
    sim_group.add_argument("--seed", type=int, default=0)
    render_group = sim_group.add_mutually_exclusive_group()
    render_group.add_argument("--render", dest="render", action="store_true")
    render_group.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=True)
    sim_group.add_argument("--render-interval", type=float, default=0.05)
    sim_group.add_argument("--arrival-threshold", type=float, default=0.2)
    sim_group.add_argument(
        "--start-jitter",
        type=float,
        default=0.0,
        help="Maximum random displacement (m) of the starts (default: 0; the benchmark uses 0.05).",
    )

    planner_group = parser.add_argument_group(
        "Planner parameters (default: the values used in the benchmark)"
    )
    planner_group.add_argument(
        "--radius-factor",
        type=float,
        default=RADIUS_FACTOR,
        help=f"Factor applied to the robot radii seen by the planner (default: {RADIUS_FACTOR}).",
    )
    for flag, parameter, kind, text in options:
        planner_group.add_argument(
            flag,
            dest=f"planner_{parameter}",
            metavar=kind.__name__.upper(),
            type=kind,
            default=None,
            help=text,
        )
    return parser


def run_planner(
    method: str,
    args: argparse.Namespace,
    options: Sequence[Option],
    *,
    num_robots: int,
    kinematics: str,
    wide: bool = False,
    default_world: str | None = None,
    after_step: Callable[[np.ndarray], StepCallback] | None = None,
    command_kinematics: str | None = None,
    **_: Any,
) -> None:
    """Runs one episode. ``after_step`` receives the commands and returns the drawing callback.

    ``command_kinematics`` ("omni" or "diff", the one of the method) accepts a team that mixes both,
    through the onboard converter, as the benchmark does.
    """
    environment_path = selected_world_path(
        args,
        default_world=default_world,
        default_use_teste=default_world is None,
        default_num_robots=num_robots,
        default_kinematics=kinematics,
        default_wide=wide,
    )
    print(f"Environment: {environment_path}")
    values = {p: getattr(args, f"planner_{p}") for _, p, _, _ in options}
    controller_options = {
        "arrival_threshold": args.arrival_threshold,
        "radius_factor": args.radius_factor,
        "planner": {p: value for p, value in values.items() if value is not None},
    }
    # Learned methods bring their own observation; None in the planners.
    controller_options["setup"] = setup = load_policy(method, controller_options)
    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
        start_jitter=args.start_jitter,
        command_kinematics=command_kinematics,
        observation_adapter=setup.observation_adapter if setup else None,
    )
    try:
        controller = create_controller(method, env, controller_options)
        controller.set_episode_seed(args.seed)
        controller.reset()
        commands = np.zeros((len(env.sim.robot_list), 2))

        def act(sim: Any, observation: Any) -> np.ndarray:
            commands[:] = controller.act(sim, observation)
            return commands

        robot_count = len(env.sim.robot_list)
        result = run_gymnasium_policy(
            env,
            act,
            max_steps=args.max_steps,
            seed=args.seed,
            title=f"{method.upper()} - {robot_count} robots",
            after_step=None if after_step is None else after_step(commands),
        )
        if result.info.get("is_success"):
            print(f"All robots reached their goals in {result.steps} steps!")
        print(
            f"{method.upper()} finished on {environment_path.name}: steps={result.steps}, "
            f"success={result.info.get('is_success')}, collision={result.info.get('collision')}"
        )
    finally:
        env.close()


def planner_main(method: str, description: str, options: Sequence[Option], **defaults: Any) -> None:
    parser_defaults = {
        k: v for k, v in defaults.items() if k in ("num_robots", "kinematics", "wide", "max_steps")
    }
    args = make_argument_parser(description, options, **parser_defaults).parse_args()
    run_planner(method, args, options, **defaults)
