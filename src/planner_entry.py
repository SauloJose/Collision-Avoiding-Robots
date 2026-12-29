"""Command line shared by the ``projects/*/entry.py``: runs one episode of a method.

The method is the one of the benchmark (``conf/methods/<name>.yaml``), with the same default
values; the command-line options only replace the parameters that are given.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.adapter import RADIUS_FACTOR
from src.bench.controllers import create_controller
from src.bench.methods import get_method
from src.bench.scenarios import command_kinematics
from src.gymnasium_env import IRSimGymEnv
from src.gymnasium_runner import StepCallback, run_gymnasium_policy
from src.world_utils import add_environment_arguments, selected_world_path

# (option, parameter of the method, type, help). The parameter is one of the constructor of the
# planner, or of the configuration of a learned method.
Option = tuple[str, str, Callable[[str], Any], str]


def _argument_parser(
    method: str,
    description: str,
    options: Sequence[Option],
    *,
    max_steps: int,
    show_lidar: bool | None,
    **environment: Any,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_environment_arguments(parser, **environment)

    group = parser.add_argument_group("Simulation")
    group.add_argument("--max-steps", type=int, default=max_steps)
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--render", action=argparse.BooleanOptionalAction, default=True)
    group.add_argument("--render-interval", type=float, default=0.05)
    drawn = "as the YAML says" if show_lidar is None else "on" if show_lidar else "off"
    group.add_argument(
        "--show-lidar",
        action=argparse.BooleanOptionalAction,
        default=show_lidar,
        help=f"Draw the LiDARs in the window (default: {drawn}). Their readings do not change.",
    )
    group.add_argument("--arrival-threshold", type=float, default=0.2)
    group.add_argument(
        "--robot-v-max",
        type=float,
        help="Speed limit (m/s) of every robot, in place of the one of the YAML.",
    )
    group.add_argument(
        "--robot-w-max",
        type=float,
        help="Turning limit (rad/s) of the differential robots, in place of the one of the YAML.",
    )
    group.add_argument(
        "--start-jitter",
        type=float,
        default=0.0,
        help="Maximum random displacement (m) of the starts (default: 0; the benchmark uses 0.05).",
    )

    group = parser.add_argument_group("Method (default: the values used in the benchmark)")
    if get_method(method).is_learned:
        group.add_argument("--checkpoint", help="Name or path of the weights.")
        group.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N (default: cpu).")
    else:
        group.add_argument(
            "--radius-factor",
            type=float,
            default=RADIUS_FACTOR,
            help=f"Factor applied to the robot radii seen by the planner (default: {RADIUS_FACTOR}).",
        )
    for flag, parameter, kind, text in options:
        group.add_argument(
            flag,
            dest=f"method_{parameter}",
            metavar=kind.__name__.upper(),
            type=kind,
            help=text,
        )
    return parser


def _controller_options(args: argparse.Namespace, options: Sequence[Option]) -> dict[str, Any]:
    given = {name: getattr(args, f"method_{name}") for _, name, _, _ in options}
    shared = ("arrival_threshold", "radius_factor", "checkpoint", "device")
    return {
        **{name: getattr(args, name) for name in shared if hasattr(args, name)},
        "planner": {name: value for name, value in given.items() if value is not None},
    }


def planner_main(
    method: str,
    description: str,
    options: Sequence[Option] = (),
    *,
    default_world: str | None = None,
    num_robots: int = 50,
    kinematics: str = "non_holonomic",
    wide: bool = False,
    max_steps: int = 2000,
    show_lidar: bool | None = None,
    after_step: Callable[[np.ndarray], StepCallback] | None = None,
) -> None:
    """Reads the command line and runs one episode.

    ``default_world`` is the scenario of a run without options; when it is ``None``, it is the test
    scenario of ``num_robots``, ``kinematics``, and ``wide``. ``after_step`` receives the commands
    and returns the function called after each step, for drawings. A team that mixes omni and diff
    robots runs through the onboard converter, as in the benchmark.
    """
    parser = _argument_parser(
        method,
        description,
        options,
        max_steps=max_steps,
        show_lidar=show_lidar,
        default_world=default_world,
        num_robots=num_robots,
        kinematics=kinematics,
        wide=wide,
    )
    args = parser.parse_args()
    try:
        environment_path = selected_world_path(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Environment: {environment_path}")

    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
        start_jitter=args.start_jitter,
        command_kinematics=command_kinematics(method, environment_path),
        show_lidar=args.show_lidar,
        robot_v_max=args.robot_v_max,
        robot_w_max=args.robot_w_max,
    )
    try:
        controller = create_controller(method, env, _controller_options(args, options))
        controller.reset(args.seed)
        robot_count = len(env.sim.robot_list)
        commands = np.zeros((robot_count, 2))

        def act(sim: Any, observation: Any) -> np.ndarray:
            commands[:] = controller.act(sim, observation)
            return commands

        result = run_gymnasium_policy(
            env,
            act,
            max_steps=args.max_steps,
            seed=args.seed,
            title=f"{method.upper()} - {robot_count} robots",
            after_step=None if after_step is None else after_step(commands),
        )
    finally:
        env.close()
    if result.info["is_success"]:
        print(f"All robots reached their goals in {result.steps} steps!")
    print(
        f"{method.upper()} finished on {environment_path.name}: steps={result.steps}, "
        f"success={result.info['is_success']}, collision={result.info['collision']}"
    )
