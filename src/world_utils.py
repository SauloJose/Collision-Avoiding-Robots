"""Shared scenario/world CLI arguments and YAML path resolution utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

WORLD_NAMES = (
    "world",
    "world_c",
    "world_co",
    "world_do",
    "world_r",
    "world_ro",
)

BENCHMARK_NAMES = (
    "env1",
    *(f"{variant}_env{index}" for index in range(2, 6) for variant in ("H", "NH")),
    "env6",
    *(f"env{index}" for index in range(2, 6)),
    "NO_NH_env2",
)


def world_path(world_name: str) -> Path:
    """Resolve a scenario shortcut or YAML path to an absolute file path."""
    if world_name in WORLD_NAMES:
        path = (
            ROOT_DIR
            / "environments"
            / "benchmark"
            / "worlds"
            / f"{world_name}.yaml"
        )
    elif world_name in BENCHMARK_NAMES:
        scenario_number = (
            world_name.removeprefix("NO_")
            .removeprefix("NH_")
            .removeprefix("H_")
            .removeprefix("env")
        )
        path = (
            ROOT_DIR
            / "environments"
            / "benchmark"
            / f"cenario{scenario_number}"
            / f"{world_name}.yaml"
        )
    else:
        path = Path(world_name).expanduser()
        if not path.is_absolute():
            path = ROOT_DIR / path

    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"IR-Sim environment YAML not found: {path}")
    return path


def teste_world_path(
    *,
    num_robots: int,
    env_format: str,
    robot_group: str,
    kinematics: str,
    object_type: str,
    wide: bool,
) -> Path:
    """Resolve a congested/scalable test YAML under environments/teste/."""
    variant = "_wide" if wide else ""
    filename = f"{robot_group}_env_{num_robots}{variant}.yaml"
    path = (
        ROOT_DIR
        / "environments"
        / "teste"
        / robot_group
        / env_format
        / kinematics
        / "objects"
        / object_type
        / filename
    ).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"IR-Sim test environment YAML not found: {path}")
    return path


def add_environment_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_num_robots: int = 50,
    default_kinematics: str = "non_holonomic",
    default_wide: bool = False,
) -> None:
    """Register scenario selection flags (--world, --benchmark, --teste/--congested, --path)."""
    world_group = parser.add_mutually_exclusive_group()
    world_group.add_argument(
        "--world",
        "--environment",
        dest="world",
        choices=WORLD_NAMES,
        help="Known paper-world shortcut.",
    )
    world_group.add_argument(
        "--benchmark",
        dest="world",
        choices=BENCHMARK_NAMES,
        help="Benchmark shortcut (env1, H_env2..H_env5, NH_env2..NH_env5, NO_NH_env2, env6, etc.).",
    )
    world_group.add_argument(
        "--teste",
        dest="use_teste",
        action="store_true",
        help="Use a test scenario under environments/teste/.",
    )
    world_group.add_argument(
        "--congested",
        dest="congested",
        action="store_true",
        help="Use a compact/congested test scenario under environments/teste/ (forces --no-wide).",
    )
    world_group.add_argument(
        "--path",
        help="Path to an IR-Sim YAML file (relative paths start at repo root).",
    )
    parser.set_defaults(world=None, use_teste=False, congested=False, path=None)

    teste_group = parser.add_argument_group(
        "Congested / scalable test scenario options (environments/teste)"
    )
    teste_group.add_argument(
        "-n",
        "--num-robots",
        type=int,
        default=None,
        help=f"Number of robots in environments/teste (default: {default_num_robots}).",
    )
    teste_group.add_argument(
        "--env-format",
        "--format",
        dest="env_format",
        type=str,
        default=None,
        help="Scenario layout folder, e.g. circular, cross, corridor (default: circular).",
    )
    teste_group.add_argument(
        "--robot-group",
        "--group",
        dest="robot_group",
        type=str,
        default=None,
        help="Robot group folder, e.g. homo, hetero (default: homo).",
    )
    teste_group.add_argument(
        "--kinematics",
        choices=("holonomic", "non_holonomic"),
        default=None,
        help=f"Robot kinematics folder (default: {default_kinematics}).",
    )
    teste_group.add_argument(
        "--object-type",
        "--objects",
        dest="object_type",
        type=str,
        default=None,
        help="Obstacle type folder, e.g. none, static, dynamic (default: none).",
    )
    wide_group = teste_group.add_mutually_exclusive_group()
    wide_group.add_argument(
        "--wide",
        dest="wide",
        action="store_true",
        help=f"Use the _wide arena variant (default: {default_wide}).",
    )
    wide_group.add_argument(
        "--no-wide",
        dest="wide",
        action="store_false",
        help="Use the compact/congested arena without _wide suffix.",
    )
    parser.set_defaults(wide=None)


def selected_world_path(
    args: argparse.Namespace,
    *,
    default_world: str | None = None,
    default_use_teste: bool = False,
    default_num_robots: int = 50,
    default_kinematics: str = "non_holonomic",
    default_wide: bool = False,
) -> Path:
    """Select the YAML path from --world, --benchmark, --path, or --teste/--congested."""
    teste_overrides = (
        args.num_robots,
        args.env_format,
        args.robot_group,
        args.kinematics,
        args.object_type,
        args.wide,
    )
    has_teste_request = (
        args.use_teste
        or args.congested
        or any(value is not None for value in teste_overrides)
    )

    if (args.world is not None or args.path is not None) and has_teste_request:
        raise ValueError(
            "Cannot combine --world/--benchmark/--path with --teste/--congested options."
        )

    if args.path is not None:
        return world_path(str(args.path))
    if args.world is not None:
        return world_path(args.world)

    if has_teste_request or default_use_teste:
        wide = (
            False
            if args.congested
            else (args.wide if args.wide is not None else default_wide)
        )
        return teste_world_path(
            num_robots=args.num_robots if args.num_robots is not None else default_num_robots,
            env_format=args.env_format or "circular",
            robot_group=args.robot_group or "homo",
            kinematics=args.kinematics or default_kinematics,
            object_type=args.object_type or "none",
            wide=wide,
        )

    if default_world is not None:
        return world_path(default_world)
    raise ValueError(
        "Select a known --world/--benchmark, --teste/--congested, or a YAML --path."
    )