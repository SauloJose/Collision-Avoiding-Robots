"""Command line of the benchmark: runs registered methods on its scenarios and reports the metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.adapter import RADIUS_FACTOR
from src.bench.benchmark import BenchmarkConfig, BenchmarkRunner
from src.bench.config_file import CONFIG_DIR, DEFAULT_CONFIG, ConfigFileError
from src.bench.config_file import parse_args as parse_config_args
from src.bench.methods import DEFAULT_METHOD, ROOT_DIR, all_methods, available_methods
from src.bench.perception import DEFAULT_LOCALIZATION_STD, DEFAULT_POS_STD
from src.bench.report import (
    BOLD,
    CYAN,
    REPORT_PATH,
    RESET,
    format_details,
    format_summary_table,
    write_report,
)
from src.bench.scenarios import NOISE_LEVELS, scenario_catalog


def build_parser() -> argparse.ArgumentParser:
    """Options of a run. Each one is also a key of the configuration files (config_file.py)."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Every option can also come from a YAML file: configs/default.yaml, read when "
            "--config is not given, or the file of --config. An option typed on the command "
            "line replaces the value of the file."
        ),
    )
    _add_run_options(parser)
    _add_episode_options(parser)
    _add_noise_options(parser)
    _add_window_and_output_options(parser)
    return parser


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    methods = all_methods().values()
    parser.add_argument(
        "--config",
        metavar="NAME_OR_PATH",
        help=(
            "YAML file with options of this command line (keys without the dashes, e.g. "
            "max_steps: 1000), read in place of configs/default.yaml. A name without a folder "
            "is a file of projects/BENCHMARK/configs/. Options typed on the command line "
            "replace the ones of the file."
        ),
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--method",
        choices=available_methods(),
        help=f"Run the benchmark for a single method (default: {DEFAULT_METHOD}).",
    )
    group.add_argument(
        "--many-methods",
        nargs="+",
        choices=available_methods(),
        help="Run the benchmark for several methods in sequence (e.g. --many-methods rlrvo nhorca dwa).",
    )
    # Two ways of choosing the scenarios: only one of them per run.
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--scenarios",
        nargs="+",
        help=(
            "Scenarios to run, without filtering by the type of the method: names of "
            "conf/scenarios.yaml, names of the other YAMLs of environments/benchmark/ "
            "(e.g. SO_env2), or YAML paths. Default: the ones of conf/scenarios.yaml for the "
            "type of the method."
        ),
    )
    environments = sorted(scenario_catalog())
    group.add_argument(
        "--environment",
        "--cenario",
        dest="environments",
        type=int,
        nargs="+",
        choices=environments,
        metavar="N",
        help=(
            f"Run only the scenarios of environment N ({', '.join(map(str, environments))}) "
            "of conf/scenarios.yaml that suit the type of the method: the ones whose robots "
            "have its kinematics (H_ holonomic, NH_ differential/DRL) and the ones that mix "
            "kinematics, which every method runs. The default run already includes all of them. "
            "--cenario is the former name."
        ),
    )
    parser.add_argument(
        "--radius-factor",
        type=float,
        default=RADIUS_FACTOR,
        help=(
            "Factor of the radii the geometric planners see; the DRL methods see the real ones "
            f"(default: {RADIUS_FACTOR}, RADIUS_FACTOR of src/adapter.py)."
        ),
    )
    parser.add_argument(
        "--checkpoint", help="Checkpoint of the DRL methods (default: the one of the method's YAML)."
    )
    parser.add_argument(
        "--device",
        default=BenchmarkConfig.device,
        help=(
            f"Device of the DRL models ({', '.join(m.name for m in methods if m.is_learned)}): "
            f"cpu, cuda, or cuda:N (default: {BenchmarkConfig.device})."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=BenchmarkConfig.warmup_steps,
        help=(
            "Inferences of a DRL method discarded before the first episode of each scenario, "
            f"outside the decision time (default: {BenchmarkConfig.warmup_steps})."
        ),
    )


def _add_episode_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--episodes",
        type=int,
        default=BenchmarkConfig.episodes,
        help=f"Number of episodes of each scenario (default: {BenchmarkConfig.episodes}).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=BenchmarkConfig.max_steps,
        help=(
            f"Steps per episode (default: {BenchmarkConfig.max_steps}). The horizon is --max-steps "
            "times the step time."
        ),
    )
    parser.add_argument(
        "--steptime",
        type=float,
        metavar="MS",
        help=(
            "Simulation step time (ms) for every scenario, in place of the step_time of the YAMLs "
            "(default: the YAML's, 100 ms = 10 Hz in all the benchmark scenarios). "
            "e.g. --steptime 50 runs at 20 Hz."
        ),
    )
    parser.add_argument(
        "--robot-v-max",
        type=float,
        metavar="M/S",
        help="Speed limit of every robot, in place of the ones of the YAMLs (default: the YAML's).",
    )
    parser.add_argument(
        "--robot-w-max",
        type=float,
        metavar="RAD/S",
        help="Turning limit of the differential robots (default: the YAML's).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=BenchmarkConfig.seed,
        help=f"Base of the seeds of the episodes (default: {BenchmarkConfig.seed}).",
    )
    parser.add_argument(
        "--start-jitter",
        type=float,
        default=BenchmarkConfig.start_jitter,
        help=(
            "Maximum displacement (m) of the start of each robot, drawn from the episode seed and "
            f"equal for every method (default: {BenchmarkConfig.start_jitter}; 0 turns it off)."
        ),
    )
    parser.add_argument(
        "--goal-tolerance",
        type=float,
        default=BenchmarkConfig.goal_tolerance,
        help=(
            "Distance (m) from the goal at which a robot has arrived "
            f"(default: {BenchmarkConfig.goal_tolerance})."
        ),
    )
    parser.add_argument(
        "--velocity-epsilon",
        type=float,
        default=BenchmarkConfig.velocity_epsilon,
        help=(
            "Speed (m/s) below which a robot is stopped "
            f"(default: {BenchmarkConfig.velocity_epsilon})."
        ),
    )
    parser.add_argument(
        "--deadlock-time",
        type=float,
        default=BenchmarkConfig.deadlock_time,
        help=(
            "Time (s) stopped, away from the goal, that counts as a freeze "
            f"(default: {BenchmarkConfig.deadlock_time})."
        ),
    )
    parser.add_argument(
        "--contact-tolerance",
        type=float,
        default=BenchmarkConfig.contact_tolerance,
        help=(
            "Distance (m) between two bodies at or below which they collide "
            f"(default: {BenchmarkConfig.contact_tolerance:g})."
        ),
    )
    parser.add_argument(
        "--acceleration-limits",
        type=float,
        nargs=2,
        metavar=("LINEAR", "ANGULAR_OR_Y"),
        help="Acceleration limits that the kinematic violation also checks (default: none).",
    )
    parser.add_argument(
        "--stop-on-collision",
        action=argparse.BooleanOptionalAction,
        default=BenchmarkConfig.stop_on_collision,
        help=(
            "End the episode at the first collision. If omitted, it runs until completion "
            "or until the maximum number of steps."
        ),
    )


def _add_noise_options(parser: argparse.ArgumentParser) -> None:
    def add_levels(flag: str, defaults: dict[str, float] | None, text: str) -> None:
        parser.add_argument(
            flag,
            type=float,
            nargs=3,
            metavar=tuple(level.upper() for level in NOISE_LEVELS),
            default=None if defaults is None else [defaults[level] for level in NOISE_LEVELS],
            help=text,
        )

    def shown(defaults: dict[str, float]) -> str:
        return " ".join(f"{defaults[level]:g}" for level in NOISE_LEVELS)

    parser.add_argument(
        "--perception",
        choices=("auto", "off"),
        default="auto",
        help=(
            "Noisy position of the other robots and of the robot itself (localization). 'auto' "
            "(default): the deviation comes from the level of the scenario (_low/_medium/_high; "
            "no suffix = no noise). 'off': true state."
        ),
    )
    parser.add_argument(
        "--perception-pos-std",
        type=float,
        help=(
            "Standard deviation (m) of the perceived position; applies to ALL scenarios and "
            "replaces the default of the level."
        ),
    )
    add_levels(
        "--perception-pos-std-levels",
        DEFAULT_POS_STD,
        "Standard deviation (m) of the perceived position in the scenarios _low, _medium, and "
        f"_high (default: {shown(DEFAULT_POS_STD)}).",
    )
    parser.add_argument(
        "--localization-std",
        type=float,
        help=(
            "Standard deviation (m) of the position each robot has of itself; applies to ALL "
            "scenarios and replaces the default of the level."
        ),
    )
    add_levels(
        "--localization-std-levels",
        DEFAULT_LOCALIZATION_STD,
        "Standard deviation (m) of the position each robot has of itself in the scenarios _low, "
        f"_medium, and _high (default: {shown(DEFAULT_LOCALIZATION_STD)}; 0 0 0: exact).",
    )
    add_levels(
        "--lidar-std-levels",
        None,
        "Range noise (m) of the LiDARs in the scenarios _low, _medium, and _high, in place of the "
        "std of their YAMLs (default: the YAMLs', 0.01 0.05 0.15).",
    )
    parser.add_argument(
        "--perception-vel-alpha",
        type=float,
        default=BenchmarkConfig.perception_vel_alpha,
        help=(
            "Exponential filter of the estimated velocity (0<a<=1; 1 = no filter; "
            f"default: {BenchmarkConfig.perception_vel_alpha})."
        ),
    )


def _add_window_and_output_options(parser: argparse.ArgumentParser) -> None:
    hidden = ", ".join(m.name for m in all_methods().values() if not m.draw_lidar)
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=BenchmarkConfig.render,
        help="Open the simulation window (default: off).",
    )
    parser.add_argument(
        "--render-interval",
        type=float,
        default=BenchmarkConfig.render_interval,
        help=(
            "Pause (s) between two frames of --render "
            f"(default: {BenchmarkConfig.render_interval})."
        ),
    )
    parser.add_argument(
        "--show-lidar",
        action=argparse.BooleanOptionalAction,
        help=f"Draw the LiDAR in --render. Default: the draw_lidar of the method (off for {hidden}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Path of the data files, which receive the name of the method; a relative path starts "
            "at the repository root (default: output_dir/BENCHMARK/<method>/)."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        help=(
            "Text file of the full report of the run, replaced at each run; a relative path "
            "starts at the repository root (default: projects/BENCHMARK/results/benchmark_data.txt)."
        ),
    )


def _config(method: str, args: argparse.Namespace, config_path: Path | None) -> BenchmarkConfig:
    def levels(values: list[float] | None) -> dict[str, float] | None:
        return None if values is None else dict(zip(NOISE_LEVELS, values))

    return BenchmarkConfig(
        method=method,
        scenarios=args.scenarios,
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        goal_tolerance=args.goal_tolerance,
        velocity_epsilon=args.velocity_epsilon,
        deadlock_time=args.deadlock_time,
        contact_tolerance=args.contact_tolerance,
        acceleration_limits=args.acceleration_limits and tuple(args.acceleration_limits),
        render=args.render,
        render_interval=args.render_interval,
        checkpoint=args.checkpoint,
        controller_options={"radius_factor": args.radius_factor},
        output_path=args.output,
        stop_on_collision=args.stop_on_collision,
        device=args.device,
        show_lidar=args.show_lidar,
        environments=args.environments and tuple(args.environments),
        perception=args.perception == "auto",
        perception_pos_std=args.perception_pos_std,
        perception_vel_alpha=args.perception_vel_alpha,
        start_jitter=args.start_jitter,
        step_time=None if args.steptime is None else args.steptime / 1000.0,
        robot_v_max=args.robot_v_max,
        robot_w_max=args.robot_w_max,
        warmup_steps=args.warmup_steps,
        perception_level_std=levels(args.perception_pos_std_levels),
        lidar_level_std=levels(args.lidar_std_levels),
        localization_std=args.localization_std,
        localization_level_std=levels(args.localization_std_levels),
        config_file=config_path and str(config_path),
    )


def parse_args(
    argv: list[str] | None = None, config_dir: Path = CONFIG_DIR
) -> tuple[list[BenchmarkConfig], Path]:
    """Configuration of each method of the run, and the path of the report."""
    parser = build_parser()
    try:
        args, config_path = parse_config_args(parser, argv, config_dir)
    except ConfigFileError as exc:
        parser.error(str(exc))
    if config_path is None:
        print(f"Configuration file: none ({config_dir / DEFAULT_CONFIG} not found), defaults")
    else:
        print(f"Configuration file: {config_path} (options typed on the command line replace it)")

    methods = dict.fromkeys(args.many_methods or [args.method or DEFAULT_METHOD])
    try:
        configs = [_config(method, args, config_path) for method in methods]
    except ValueError as exc:
        parser.error(str(exc))
    report = REPORT_PATH if args.report is None else ROOT_DIR / args.report.expanduser()
    return configs, report


def main(argv: list[str] | None = None, config_dir: Path = CONFIG_DIR) -> None:
    """Runs the command line. config_dir: folder of default.yaml and of the names of --config."""
    configs, report_path = parse_args(argv, config_dir)
    for number, config in enumerate(configs, start=1):
        report = []
        if len(configs) > 1:
            report.append(
                f"\n{BOLD}{CYAN}>>> [{number}/{len(configs)}] Starting method: "
                f"{config.method.upper()}{RESET}"
            )
            print(report[0])
        summary = BenchmarkRunner(config).run()
        report.append(format_summary_table(summary))
        print(report[-1])
        report.append(format_details(summary))
        # Written after each method (an interrupted run keeps the finished ones). The first one
        # replaces the report of the previous run.
        write_report("\n".join(report), append=number > 1, path=report_path)
    print(f"Report: {report_path}")
