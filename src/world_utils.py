"""Options that choose the scenario YAML, shared by the entrypoints of ``projects/``."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.bench.methods import ROOT_DIR
from src.bench.scenarios import resolve_scenario

TESTE_DIR = ROOT_DIR / "environments" / "teste"
# YAMLs of environments/benchmark/worlds/, based on the scenarios of the HPSTN paper.
WORLD_NAMES = ("world", "world_c", "world_co", "world_do", "world_r", "world_ro")


def add_environment_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_world: str | None = None,
    num_robots: int = 50,
    kinematics: str = "non_holonomic",
    wide: bool = False,
) -> None:
    """Adds the options that ``selected_world_path`` reads.

    Without any of them, the scenario is ``default_world``: a name or a YAML path. When it is
    ``None``, it is the test scenario (``environments/teste``) of the other three arguments, which
    are also the defaults of the options of the test scenarios.
    """
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--world",
        "--environment",
        dest="world",
        choices=WORLD_NAMES,
        help="A YAML of environments/benchmark/worlds/.",
    )
    group.add_argument(
        "--benchmark",
        dest="world",
        metavar="NAME",
        help=(
            "A scenario of the benchmark, by its name: env1, H_env2, NH_env5_high, or any "
            "other YAML of environments/benchmark/."
        ),
    )
    group.add_argument(
        "--path",
        dest="world",
        metavar="YAML",
        help="Any IR-Sim YAML (a relative path starts at the repository root).",
    )
    group.add_argument(
        "--teste",
        dest="use_teste",
        action="store_true",
        help="A test scenario of environments/teste/, chosen by the options below.",
    )
    group.add_argument(
        "--congested",
        action="store_true",
        help="The same, in the compact version of the scenario (forces --no-wide).",
    )

    group = parser.add_argument_group(
        "Test scenario (environments/teste); any of these options selects it"
    )
    group.add_argument(
        "-n", "--num-robots", type=int, help=f"Number of robots (default: {num_robots})."
    )
    group.add_argument(
        "--env-format",
        "--format",
        help="Layout: circular, custom, dense, linear, narrow, or random (default: circular).",
    )
    group.add_argument("--robot-group", "--group", help="Team: homo or heter (default: homo).")
    group.add_argument(
        "--kinematics",
        choices=("holonomic", "non_holonomic", "mixed"),
        help=f"Kinematics of the robots (default: {kinematics}).",
    )
    group.add_argument(
        "--object-type",
        "--objects",
        help="Obstacles: none, static, dynamic, or mixed (default: none).",
    )
    group.add_argument(
        "--wide",
        action=argparse.BooleanOptionalAction,
        help=f"The version with more space, _wide (default: {'on' if wide else 'off'}).",
    )
    parser.set_defaults(default_world=default_world, default_teste=(num_robots, kinematics, wide))


def selected_world_path(args: argparse.Namespace) -> Path:
    """YAML chosen by the options of ``add_environment_arguments``."""
    options = (
        args.num_robots,
        args.env_format,
        args.robot_group,
        args.kinematics,
        args.object_type,
        args.wide,
    )
    teste = args.use_teste or args.congested or any(option is not None for option in options)
    if args.world is not None and teste:
        raise ValueError(
            "Cannot combine --world/--benchmark/--path with the options of the test scenarios."
        )
    world = args.world or args.default_world
    if world is not None and not teste:
        return resolve_scenario(world)

    num_robots, kinematics, wide = args.default_teste
    num_robots = num_robots if args.num_robots is None else args.num_robots
    wide = (wide if args.wide is None else args.wide) and not args.congested
    group = args.robot_group or "homo"
    path = (
        TESTE_DIR
        / group
        / (args.env_format or "circular")
        / (args.kinematics or kinematics)
        / "objects"
        / (args.object_type or "none")
        / f"{group}_env_{num_robots}{'_wide' if wide else ''}.yaml"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Test scenario not found: {path}")
    return path
