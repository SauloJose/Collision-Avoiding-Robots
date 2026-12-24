"""Run registered navigation methods across IR-Sim scenarios and report metrics."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict, dataclass, field
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any, TextIO
from datetime import datetime

import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.config_file import CONFIG_DIR, DEFAULT_CONFIG, ConfigFileError
from src.bench.config_file import parse_args as parse_config_args
from src.bench.controllers import create_controller, load_policy
from src.bench.eta import (
    ScenarioLoad,
    TimeEstimator,
    format_duration,
    sensor_time,
    team_size,
)
from src.bench.methods import (
    DEFAULT_METHOD,
    PolicySetup,
    all_methods,
    available_methods,
    get_method,
)
from src.bench.metrics import (
    EpisodeMetrics,
    MetricCollector,
    summarize_episodes,
)
from src.adapter import RADIUS_FACTOR
from src.bench.perception import (
    DEFAULT_LOCALIZATION_STD,
    DEFAULT_POS_STD,
    DEFAULT_VEL_ALPHA,
    PerceptionConfig,
    PerceptionNoise,
    noise_level_of,
)
from src.gymnasium_env import IRSimGymEnv, default_reward_function
from src.onboard_converter import conversion_counts, drive_kinematics

# --- ANSI color codes ---
CLR_RESET = "\033[0m"
CLR_BOLD = "\033[1m"
CLR_CYAN = "\033[96m"
CLR_GREEN = "\033[92m"
CLR_YELLOW = "\033[93m"
CLR_BLUE = "\033[94m"
CLR_LINE_END = "\033[K"  # erases what is left of the previous line
_ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")

BENCHMARK_DIR = ROOT_DIR / "environments" / "benchmark"
# Full report (tables and details) of the last run of the command line.
REPORT_PATH = ROOT_DIR / "projects" / "BENCHMARK" / "results" / "benchmark_data.txt"

# Available LiDAR noise levels (suffix of the scenario name: <base>_<level>).
NOISE_LEVELS = ("low", "medium", "high")
_NOISE_SUFFIX_RE = re.compile(r"_(?:" + "|".join(NOISE_LEVELS) + r")$")

# Scenarios of a run without --scenarios, by environment N. Each name is the YAML
# environments/benchmark/cenario<N>/<name>.yaml; a new scenario is one more line in this file.
SCENARIOS_FILE = ROOT_DIR / "conf" / "scenarios.yaml"

# Inferences discarded before measuring the decision time (warm-up).
WARMUP_STEPS = 5

_SEED_MODULUS = 2**31 - 1  # keeps the compatibility with numpy/IR-Sim
# Maximum displacement (m) of the start of each robot, drawn in each episode. Without it, a
# deterministic method would repeat the same episode N times.
DEFAULT_START_JITTER = 0.05


def _level_values(
    name: str, values: dict[str, float] | None, base: dict[str, float]
) -> dict[str, float]:
    """Deviation of each noise level: base, replaced by the levels given in values."""
    values = dict(values or {})
    unknown = set(values) - set(NOISE_LEVELS)
    if unknown:
        raise ValueError(f"{name}: unknown levels {sorted(unknown)} (use {', '.join(NOISE_LEVELS)}).")
    merged = {**base, **{level: float(std) for level, std in values.items()}}
    if any(not np.isfinite(std) or std < 0 for std in merged.values()):
        raise ValueError(f"{name}: the deviations must be finite and nonnegative.")
    return {level: merged[level] for level in NOISE_LEVELS if level in merged}


@dataclass
class BenchmarkConfig:
    method: str = DEFAULT_METHOD
    scenarios: tuple[str, ...] | None = None
    episodes: int = 50
    max_steps: int = 500
    seed: int = 0
    goal_tolerance: float = 0.5
    velocity_epsilon: float = 0.02
    deadlock_time: float = 10.0
    contact_tolerance: float = 1e-8
    acceleration_limits: tuple[float, float] | None = None
    render: bool = False
    render_interval: float = 0.05
    checkpoint: str | None = None
    controller_options: dict[str, Any] = field(default_factory=dict)
    output_path: Path | None = None
    stop_on_collision: bool = False
    device: str = "cpu"
    show_lidar: bool | None = None 
    # --environment N: uses the scenarios of environment N that suit the type of the method.
    environments: tuple[int, ...] | None = None
    # Noisy perception of the agent-level methods (does not touch the env).
    perception: bool = True
    perception_pos_std: float | None = None  # None -> default of the level of the scenario
    perception_vel_alpha: float = DEFAULT_VEL_ALPHA
    start_jitter: float = DEFAULT_START_JITTER
    # Simulation step time in seconds (--steptime gives it in ms). None -> the step_time of each
    # scenario YAML (0.1 s, 10 Hz, in all of them).
    step_time: float | None = None
    # Inferences discarded before the first episode of each scenario of a DRL method (warm-up).
    warmup_steps: int = WARMUP_STEPS
    # Deviation (m) of each noise level of the scenario suffix (_low/_medium/_high).
    # Perception: None -> DEFAULT_POS_STD of perception.py. LiDAR (range noise of the sensors
    # that have noise in the YAML): None, or a level left out -> the std of the YAML.
    perception_level_std: dict[str, float] | None = None
    lidar_level_std: dict[str, float] | None = None
    # Position each robot has of itself: the same two forms, None -> DEFAULT_LOCALIZATION_STD.
    localization_std: float | None = None
    localization_level_std: dict[str, float] | None = None
    # YAML that set the run (configs/default.yaml or the one of --config); None: none.
    config_file: str | None = None

    def __post_init__(self) -> None:
        method = get_method(self.method)
        self.method = method.name
        if self.show_lidar is None:
            self.show_lidar = method.draw_lidar
        self.checkpoint = self.checkpoint or method.checkpoint
        explicit_scenarios = self.scenarios is not None
        if self.environments is not None:
            if self.scenarios is not None:
                raise ValueError("Use --environment or --scenarios, not both.")
            self.environments = tuple(int(n) for n in self.environments)
            self.scenarios = scenarios_for_environments(self.method, self.environments)
        if self.scenarios is None:
            self.scenarios = default_scenarios_for_method(self.method)
        elif isinstance(self.scenarios, (str, Path)):
            self.scenarios = (str(self.scenarios),)
        else:
            self.scenarios = tuple(str(scenario) for scenario in self.scenarios)
        if self.episodes < 1 or self.max_steps < 1:
            raise ValueError("episodes and max_steps must be positive.")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative.")
        if self.goal_tolerance <= 0 or self.velocity_epsilon < 0:
            raise ValueError("Goal tolerance must be positive and velocity epsilon nonnegative.")
        if self.deadlock_time < 0 or self.contact_tolerance < 0:
            raise ValueError("Deadlock time and contact tolerance must be nonnegative.")
        if not self.scenarios:
            raise ValueError("At least one scenario must be selected.")
        if self.render_interval <= 0:
            raise ValueError("render_interval must be positive.")
        if self.acceleration_limits is not None and (
            len(self.acceleration_limits) != 2
            or any(not np.isfinite(value) or value <= 0 for value in self.acceleration_limits)
        ):
            raise ValueError("acceleration_limits must contain two positive finite values.")

        # Validates the perception parameters early (raises ValueError if invalid).
        PerceptionConfig(
            pos_std=self.perception_pos_std or 0.0,
            vel_alpha=self.perception_vel_alpha,
            localization_std=self.localization_std or 0.0,
        )
        if not np.isfinite(self.start_jitter) or self.start_jitter < 0:
            raise ValueError("start_jitter must be finite and nonnegative.")
        if self.step_time is not None and not (
            np.isfinite(self.step_time) and self.step_time > 0
        ):
            raise ValueError("--steptime (step_time) must be finite and positive.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative.")
        self.perception_level_std = _level_values(
            "perception_level_std", self.perception_level_std, DEFAULT_POS_STD
        )
        self.localization_level_std = _level_values(
            "localization_level_std", self.localization_level_std, DEFAULT_LOCALIZATION_STD
        )
        if self.lidar_level_std is not None:
            self.lidar_level_std = _level_values("lidar_level_std", self.lidar_level_std, {})
        radius_factor = self.controller_options.get("radius_factor")
        if radius_factor is not None and not (
            np.isfinite(radius_factor) and radius_factor > 0
        ):
            raise ValueError("radius_factor must be finite and positive.")

        self._validate_device()
        # Device suffix in the name of the results: CPU and GPU do not overwrite each other.
        device_tag = "" if self.device == "cpu" else f"_{self.device.replace(':', '')}"
        # Partial/changed runs do not overwrite the default full run.
        run_tag = device_tag
        if self.environments:
            run_tag += "_env" + "-".join(str(n) for n in self.environments)
        if self.perception_pos_std is not None:
            run_tag += f"_pstd{self.perception_pos_std:g}"
        if self.localization_std is not None:
            run_tag += f"_locstd{self.localization_std:g}"
        if not self.perception:
            run_tag += "_noperc"
        if self.start_jitter != DEFAULT_START_JITTER:
            run_tag += f"_jit{self.start_jitter:g}"
        if self.step_time is not None:
            run_tag += f"_steptime{self.step_time * 1000:g}ms"
        if self.output_path is None:
            if explicit_scenarios:
                run_tag += "_partial"  # does not overwrite the full run
            self.output_path = Path(
                f"output_dir/BENCHMARK/{self.method}/results_{self.method}{run_tag}.json"
            )
        else:
            output_path = Path(self.output_path)
            suffix = output_path.suffix or ".json"
            stem = output_path.stem
            if f"_{self.method}" not in f"_{stem.lower()}":
                stem = f"{stem}_{self.method}"
            if run_tag and run_tag not in stem.lower():
                stem = f"{stem}{run_tag}"
            self.output_path = output_path.with_name(f"{stem}{suffix}")

    def _validate_device(self) -> None:
        """Normalizes and validates --device (fails early, without a silent fallback)."""
        self.device = str(self.device).strip().lower()
        if self.device != "cpu" and not (
            self.device == "cuda"
            or (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'.")
        if self.device == "cpu":
            return
        if not get_method(self.method).is_learned:
            raise ValueError(
                f"--device {self.device} only applies to the DRL methods "
                f"({', '.join(_learned_methods())}); '{self.method}' always runs on the CPU."
            )
        import torch  # loaded only when the GPU is requested

        if not torch.cuda.is_available():
            raise ValueError(
                f"--device {self.device} was requested, but CUDA is not available."
            )
        if ":" in self.device and int(self.device.split(":")[1]) >= torch.cuda.device_count():
            raise ValueError(
                f"{self.device} does not exist: {torch.cuda.device_count()} GPU(s) visible."
            )


@dataclass
class BenchmarkSummary:
    method: str
    config: dict[str, Any]
    scenarios: dict[str, dict[str, Any]]
    total_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)


class _ProgressBar:
    def __init__(
        self, total: int, stream: TextIO, estimator: TimeEstimator, *, width: int = 24
    ) -> None:
        self.total = total
        self.stream = stream
        self.estimator = estimator
        self.width = width
        self.completed = 0
        self.started = False

    def start(self) -> None:
        self.started = True
        self._render("starting")

    def advance(self, scenario: str, episode: int) -> None:
        self.completed += 1
        self._render(f"{scenario} ep {episode}")

    def _render(self, status: str) -> None:
        ratio = self.completed / self.total
        filled = int(self.width * ratio)
        colored_bar = f"{CLR_GREEN}{'=' * filled}{CLR_RESET}{'-' * (self.width - filled)}"
        remaining = self.estimator.remaining()
        eta = "--"
        if remaining is not None:
            expected, maximum = map(format_duration, remaining)
            eta = f"{expected} (max {maximum})"

        self.stream.write(
            f"\r{CLR_BOLD}Benchmark{CLR_RESET} [{colored_bar}] "
            f"{CLR_CYAN}{self.completed}/{self.total}{CLR_RESET} "
            f"{CLR_YELLOW}{ratio:6.1%}{CLR_RESET} | ETA {eta} | {status}{CLR_LINE_END}"
        )
        self.stream.flush()

    def finish(self) -> None:
        if self.started:
            self.stream.write("\n")
            self.stream.flush()


def _learned_methods() -> list[str]:
    return [m.name for m in all_methods().values() if m.is_learned]


def _scenario_file(environment: int, name: str) -> Path:
    """YAML of a scenario of environment N of conf/scenarios.yaml."""
    return BENCHMARK_DIR / f"cenario{environment}" / f"{name}.yaml"


@cache
def _read_scenarios(path: Path) -> dict[int, tuple[str, ...]]:
    """Environment -> its scenarios, in the order of the file. Every mistake names the file."""

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"{path}: {message}")

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"{path}: cannot be read. {exc}") from None
    require(isinstance(data, dict), "expected the scenarios of each environment (N: [names]).")
    catalog: dict[int, tuple[str, ...]] = {}
    seen: set[str] = set()
    for environment, names in data.items():
        require(
            type(environment) is int and environment >= 0,
            f"{environment!r} is not the number of an environment (0, 1, 2, ...).",
        )
        names = [] if names is None else names  # every line commented out
        require(
            isinstance(names, list) and all(isinstance(name, str) for name in names),
            f"environment {environment}: expected a list of scenario names.",
        )
        for name in names:
            require(name not in seen, f"{name} appears more than once.")
            seen.add(name)
            file = _scenario_file(environment, name)
            require(
                file.is_file(),
                f"environment {environment}: {name} has no YAML ({file} not found; "
                "give the file name without .yaml).",
            )
        catalog[environment] = tuple(names)
    return catalog


def scenario_catalog() -> dict[int, tuple[str, ...]]:
    """The scenarios of conf/scenarios.yaml, by environment, in the order of the file."""
    return _read_scenarios(SCENARIOS_FILE)


@cache
def _robot_kinematics(environment_path: Path) -> frozenset[str]:
    """Kinematics of the robots of a scenario YAML."""
    robots = yaml.safe_load(environment_path.read_text(encoding="utf-8-sig"))["robot"]
    robots = robots if isinstance(robots, list) else [robots]
    return frozenset(str(robot["kinematics"]["name"]) for robot in robots)


def default_scenarios_for_method(method: str) -> tuple[str, ...]:
    """The scenarios of conf/scenarios.yaml that the method runs, in the order of the file.

    The ones whose robots all have the kinematics of the commands of the method, plus the ones
    that mix kinematics (scenario 1 and the warehouse of scenario 6), which run through the
    onboard converter.
    """
    kinematics = get_method(method).kinematics
    return tuple(
        name
        for environment, names in scenario_catalog().items()
        for name in names
        if (kinds := _robot_kinematics(_scenario_file(environment, name))) == {kinematics}
        or len(kinds) > 1
    )


def scenarios_for_environments(method: str, environments: tuple[int, ...]) -> tuple[str, ...]:
    """Scenarios of environment(s) N that are valid for the type of the method.

    The ones of default_scenarios_for_method listed under N in conf/scenarios.yaml, so the type
    of kinematics is respected, the mixed-kinematics ones come along, and --environment N and a
    full run choose exactly the same scenarios of environment N.
    """
    catalog = scenario_catalog()
    pool = set(default_scenarios_for_method(method))
    selected: list[str] = []
    for n in environments:
        matches = [s for s in catalog.get(n, ()) if s in pool]
        if not matches:
            available = [env for env, names in catalog.items() if pool.intersection(names)]
            raise ValueError(
                f"Method '{method}' has no scenarios of environment {n} in its default list "
                f"(available: {available}). Use --scenarios to choose the YAML."
            )
        selected.extend(matches)
    return tuple(dict.fromkeys(selected))


def _command_kinematics(method: str, environment_path: Path) -> str | None:
    """Kinematics of the commands in a YAML that mixes omni and diff robots; None in the others.

    In the mixed ones (scenario 1 and env6), the robots of the other kinematics get an onboard
    converter (src/onboard_converter.py). Outside them nothing changes: a method that does not
    accept the kinematics of the scenario is still refused.
    """
    if len(_robot_kinematics(environment_path)) < 2:
        return None
    return get_method(method).kinematics


def _scenario_first_seed(base_seed: int, scenario: str) -> int:
    """Derives a deterministic seed from the name of the scenario.

    Thus, running `--scenarios env3` or `--scenarios env2 env3` produces the same seeds for
    `env3`: the result of a scenario does not depend on its position in the input list.

    The noise suffix (_low/_medium/_high) is ignored: the three variants of a scenario use the
    same sequence of seeds, which allows a paired comparison of the noise levels. Scenarios
    without a suffix keep the previous seeds. The same for the mixed geometry of scenario 4:
    H_G_env4 uses the seeds of H_env4.
    """
    base_name = _NOISE_SUFFIX_RE.sub("", scenario).replace("_G_env", "_env")
    digest = hashlib.blake2b(base_name.encode("utf-8"), digest_size=4).digest()
    offset = int.from_bytes(digest, "big") % _SEED_MODULUS
    return (base_seed + offset) % _SEED_MODULUS


def _stat(data: dict[str, Any], key: str) -> tuple[float | None, float | None]:
    """(mean, std) of a metric already aggregated by `summarize_episodes`.

    Single source of truth: table, JSON, and CSV use the same numbers.
    """
    stat = data.get(key) or {}
    return stat.get("mean"), stat.get("std")


def _fmt_pm(data: dict[str, Any], key: str, unit: str = "") -> str:
    """'mean ± std [unit]' (std in the same unit as the mean) or 'N/A'."""
    mean, std = _stat(data, key)
    if mean is None:
        return "N/A"
    suffix = f" {unit}" if unit else ""
    return f"{mean:.2f} ± {(std or 0.0):.2f}{suffix}"


def _fmt_pct(fraction: Any) -> str:
    """Rate (fraction 0-1) -> percentage with 1 decimal place, without std. 'N/A' if absent."""
    if fraction is None:
        return "N/A"
    return f"{float(fraction) * 100.0:.1f}"


def _pct(fraction: Any) -> float | None:
    """Fraction 0-1 -> percentage (for the CSV)."""
    return None if fraction is None else float(fraction) * 100.0


def _fmt_optional_ms(value: Any) -> str:
    """Formats an optional value in ms (used for median/p95, which may be None)."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _robot_count(metrics: dict[str, Any], episodes: list[dict[str, Any]]) -> int:
    """Unified fallback of the robot count (table and CSV used to differ)."""
    count = metrics.get("robot_count")
    if count is not None:
        return int(count)
    if episodes:
        return len(episodes[0].get("robots", [])) or 1
    return 1


def _adapted_kind(method: str) -> str:
    """Robots that get a converter: diff in holonomic methods, omni in the others."""
    return "diff" if get_method(method).holonomic else "omni"


def _native_violation_rate(data: dict[str, Any], method: str) -> float | None:
    """VC only of the robots without an onboard converter (commanded in their own kinematics)."""
    kinds = list(data.get("robot_kinematics") or [])
    adapted = _adapted_kind(method)
    native_ids = [i for i, k in enumerate(kinds) if k != adapted]
    violations = decisions = 0
    for ep in data.get("episode_results") or []:
        robots = ep.get("robots") or []
        for i in native_ids:
            if i < len(robots):
                violations += int(robots[i].get("kinematic_violations", 0))
                decisions += int(robots[i].get("decision_count", 0))
    return violations / decisions if decisions else None


def _kinematic_violation_lines(data: dict[str, Any], method: str) -> list[str]:
    """Lines of the report with the kinematic violations (count, rate, and split by kinematics).

    Violation = command outside vel_min/vel_max or above the acceleration limit, measured per
    robot and per decision (see MetricCollector.record_commands). In a scenario with mixed
    kinematics, it details by type of robot and marks which one gets its command through an
    onboard converter.
    """
    episodes = data.get("episode_results") or []
    n_eps = int(data.get("episodes", len(episodes)))
    kin_rate = float(data.get("kinematic_violation_rate") or 0.0)
    total = sum(int(ep.get("kinematic_violations", 0)) for ep in episodes)
    decisions = sum(int(ep.get("decision_count", 0)) for ep in episodes)
    per_episode = total / n_eps if n_eps else 0.0
    lines = [
        f"  • Kinematic Violations:       {total} in {decisions} decisions "
        f"({kin_rate * 100:.2f}%; {per_episode:.1f} per episode)"
    ]

    kinds = list(data.get("robot_kinematics") or [])
    if len(set(kinds)) <= 1:
        return lines

    def robot_totals(ids: list[int]) -> tuple[int, int]:
        violations = decision_total = 0
        for ep in episodes:
            robots = ep.get("robots") or []
            for i in ids:
                if i < len(robots):
                    violations += int(robots[i].get("kinematic_violations", 0))
                    decision_total += int(robots[i].get("decision_count", 0))
        return violations, decision_total

    adapted_kind = _adapted_kind(method)
    for kind in sorted(set(kinds)):
        ids = [i for i, k in enumerate(kinds) if k == kind]
        violations, decision_total = robot_totals(ids)
        rate = 100.0 * violations / decision_total if decision_total else 0.0
        tag = "converted" if data.get("kinematic_adapter") and kind == adapted_kind else "native"
        lines.append(
            f"      - {kind} robots ({tag}): {violations} in {decision_total} decisions ({rate:.2f}%)"
        )
    per_robot = " ".join(
        f"r{i}[{kinds[i]}]={robot_totals([i])[0]}" for i in range(len(kinds))
    )
    lines.append(f"      - per robot (sum of the {n_eps} episodes): {per_robot}")
    if data.get("kinematic_adapter"):
        native = data.get("kinematic_violation_rate_native")
        native_txt = "N/A" if native is None else f"{native * 100:.2f}%"
        lines.append(
            f"      - onboard converter: VC of the native robots only = {native_txt} | "
            f"converted commands that had to be reduced = "
            f"{float(data.get('adapter_saturation_rate') or 0.0) * 100:.2f}%"
        )
    return lines


def run_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Main settings of a run (summary.config), with the names of the keys of the YAML.

    The terminal, the report, and the CSVs show them; the JSON has the whole configuration.
    "yaml": the value of the scenario YAMLs. The noise levels are [low, medium, high].
    """

    def levels(values: dict[str, float] | None) -> str:
        if values is None:
            return "yaml"
        return "[" + ", ".join(f"{values[l]:g}" if l in values else "yaml" for l in NOISE_LEVELS) + "]"

    step_time = config.get("step_time")
    step_ms = None if step_time is None else round(float(step_time) * 1000.0, 6)
    return {
        "config_file": config.get("config_file"),
        "episodes": config.get("episodes"),
        "max_steps": config.get("max_steps"),
        "steptime": "yaml" if step_ms is None else int(step_ms) if step_ms.is_integer() else step_ms,
        "seed": config.get("seed"),
        "start_jitter": config.get("start_jitter"),
        "goal_tolerance": config.get("goal_tolerance"),
        "velocity_epsilon": config.get("velocity_epsilon"),
        "deadlock_time": config.get("deadlock_time"),
        "stop_on_collision": config.get("stop_on_collision"),
        "perception": "auto" if config.get("perception", True) else "off",
        "perception_pos_std": config.get("perception_pos_std"),
        "perception_pos_std_levels": levels(config.get("perception_level_std") or DEFAULT_POS_STD),
        "localization_std": config.get("localization_std"),
        # The runs from before this error existed do not have the key: their localization was exact.
        "localization_std_levels": levels(
            config.get("localization_level_std") or dict.fromkeys(NOISE_LEVELS, 0.0)
        ),
        "lidar_std_levels": levels(config.get("lidar_level_std")),
        "radius_factor": (config.get("controller_options") or {}).get(
            "radius_factor", RADIUS_FACTOR
        ),
    }


def _format_settings(config: dict[str, Any], width: int = 110) -> list[str]:
    """Lines "Config file: ..." and "Settings: key: value | ..." of the summary table."""
    def text(value: Any) -> str:  # as in the YAML
        if value is None:
            return "null"
        return str(value).lower() if isinstance(value, bool) else str(value)

    settings = run_settings(config)
    config_file = settings.pop("config_file") or "none"
    groups: list[list[str]] = [[]]
    for key, value in settings.items():
        item = f"{key}: {text(value)}"
        if groups[-1] and len(" | ".join([*groups[-1], item])) > width:
            groups.append([])
        groups[-1].append(item)
    return [
        f"Config file: {config_file}",
        *(("Settings: " if i == 0 else " " * 10) + " | ".join(g) for i, g in enumerate(groups)),
    ]


def _settings_columns(config: dict[str, Any]) -> dict[str, Any]:
    """Columns of the CSVs with the main settings: config_file and config_<key>."""
    return {
        (key if key == "config_file" else f"config_{key}"): value
        for key, value in run_settings(config).items()
    }


def format_summary_table(summary: BenchmarkSummary) -> str:
    """Summary table, one row per scenario.

    * Rates (success): in %, without standard deviation.
    * Other metrics: mean ± standard deviation between episodes.
    * Collisions: per episode (unique contact events).
    """
    columns = (
        ("Ep. Success (%)", lambda d: _fmt_pct(d.get("success_rate"))),
        ("Ind. Success (%)", lambda d: _fmt_pct(d.get("individual_success_rate"))),
        ("Col./Episode", lambda d: _fmt_pm(d, "collisions_total")),
        ("Mean Time (s)", lambda d: _fmt_pm(d, "arrival_time")),
        ("Min. Clearance (m)", lambda d: _fmt_pm(d, "min_clearance_system")),
        ("Robot Speed (m/s)", lambda d: _fmt_pm(d, "speed")),
    )
    headers = ("Scenario", "Robots", "Episodes", *(col[0] for col in columns))
    rows = []
    device_label = str(summary.config.get("device", "cpu")).upper()

    for scenario, data in summary.scenarios.items():
        episodes = data.get("episode_results", [])
        robot_count = str(_robot_count(data, episodes))
        n_count = str(data.get("episodes", len(episodes)))
        rows.append(
            (scenario, robot_count, n_count, *(fn(data) for _, fn in columns))
        )

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    separator = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def format_row(vals: tuple[str, ...]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    minutes = int(summary.total_time // 60)
    seconds = summary.total_time % 60
    time_str = f"{minutes}m {seconds:.2f}s" if minutes > 0 else f"{seconds:.2f}s"

    output_lines = [
        f"\n{CLR_BOLD}{CLR_BLUE}=== BENCHMARK SUMMARY — Method: {summary.method.upper()} | Device: {device_label} | Total Time: {time_str} ==={CLR_RESET}",
        *_format_settings(summary.config),
        separator,
        format_row(headers),
        separator,
        *(format_row(row) for row in rows),
        separator,
    ]
    return "\n".join(output_lines)


def format_details(summary: BenchmarkSummary) -> str:
    """Details per scenario: all the metrics, including the ones that the table does not show.

    * Rates (success, freeze, kinematic violation): in %, without standard deviation.
    * Other metrics: mean ± standard deviation between episodes.
    * Collisions: per episode (unique contact events).
    """
    device_label = str(summary.config.get("device", "cpu")).upper()
    output_lines = [
        f"\n{CLR_BOLD}{CLR_YELLOW}=== FULL DETAILS PER SCENARIO "
        f"(rates in %; others: mean ± standard deviation between episodes) ==={CLR_RESET}"
    ]

    for scenario, data in summary.scenarios.items():
        episodes = data.get("episode_results", [])
        robot_count = _robot_count(data, episodes)
        n_eps = int(data.get("episodes", len(episodes)))

        success_rate = float(data.get("success_rate") or 0.0)
        ind_rate = float(data.get("individual_success_rate") or 0.0)
        mean_succ_robots = float(data.get("mean_successful_robots") or 0.0)
        freeze_rate = float(data.get("freeze_incident_rate") or 0.0)
        kin_rate = float(data.get("kinematic_violation_rate") or 0.0)

        decision = data.get("decision_time_ms") or {}
        median_ms = _fmt_optional_ms(decision.get("median"))
        p95_ms = _fmt_optional_ms(decision.get("p95"))

        output_lines.append(
            f"\n{CLR_BOLD}{CLR_CYAN}▶ Scenario: {scenario}{CLR_RESET} "
            f"(Robots: {robot_count} | Repetitions N: {n_eps})"
        )
        output_lines.append(
            f"  • Episode Success:            {success_rate * 100:.1f}% "
            f"({round(success_rate * n_eps)}/{n_eps} episodes)"
        )
        output_lines.append(
            f"  • Individual Success:         {ind_rate * 100:.1f}% "
            f"(on average {mean_succ_robots:.2f} of {robot_count} robots per episode)"
        )
        output_lines.append(
            f"  • Episodes with Freezing:     {freeze_rate * 100:.1f}%"
        )
        output_lines.append(
            f"  • Collisions per Episode:     {_fmt_pm(data, 'collisions_total')} "
            f"(Between Robots: {float(data.get('mean_collisions_robot') or 0.0):.2f} | "
            f"Static: {float(data.get('mean_collisions_static') or 0.0):.2f} | "
            f"Dynamic: {float(data.get('mean_collisions_dynamic') or 0.0):.2f})"
        )
        output_lines.append(
            f"  • Mean Arrival Time:          {_fmt_pm(data, 'arrival_time', 's')}"
        )
        output_lines.append(
            f"  • Completion Time (Makespan): {_fmt_pm(data, 'time_to_completion', 's')}"
        )
        output_lines.append(
            f"  • Mean Distance per Robot:    {_fmt_pm(data, 'distance_per_robot', 'm')}"
        )
        output_lines.append(
            f"  • Mean Robot Speed:           {_fmt_pm(data, 'speed', 'm/s')}"
        )
        output_lines.append(
            f"  • Minimum System Clearance:   {_fmt_pm(data, 'min_clearance_system', 'm')}"
        )
        output_lines.append(
            f"  • Freeze Time per Robot:      {_fmt_pm(data, 'freeze_time_per_robot', 's')}"
        )
        output_lines.extend(_kinematic_violation_lines(data, summary.method))
        output_lines.append(
            f"  • Decision Time ({device_label}):        Median = {median_ms} ms | "
            f"P95 = {p95_ms} ms"
        )

    return "\n".join(output_lines)


def write_report(text: str, *, append: bool, path: Path | None = None) -> None:
    """Saves a text in path (default: REPORT_PATH), without the colors of the terminal."""
    path = Path(path or REPORT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as report:
        report.write(_ANSI_RE.sub("", text) + "\n")


def export_to_csv(summary: BenchmarkSummary, output_json_path: Path) -> None:
    """Generates the CSVs (summary per scenario and full per episode).

    Rates are in % (*_pct columns); continuous metrics have *_mean and *_std. The last columns of
    both repeat the main settings of the run (config_file and config_<key>, see run_settings).
    """
    settings = _settings_columns(summary.config)
    stem = output_json_path.stem
    if f"_{summary.method}" not in f"_{stem.lower()}":
        stem = f"{stem}_{summary.method}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = output_json_path.parent / stem

    scenario_csv = base_path.with_name(f"{base_path.name}_summary_{timestamp}.csv")
    scen_fields = [
        "scenario", "episodes", "robot_count",
        "success_rate_pct", "individual_success_rate_pct", "successful_robots_mean",
        "freeze_incident_rate_pct",
        "collisions_per_episode_mean", "collisions_per_episode_std",
        "collisions_robot_mean", "collisions_static_mean", "collisions_dynamic_mean",
        "arrival_time_mean", "arrival_time_std",
        "time_to_completion_mean", "time_to_completion_std",
        "min_clearance_system_mean", "min_clearance_system_std",
        "distance_per_robot_mean", "distance_per_robot_std",
        "speed_mean", "speed_std",
        "freeze_time_per_robot_mean", "freeze_time_per_robot_std",
        "kinematic_violation_rate_pct", "kinematic_violation_rate_native_pct",
        "adapter_saturation_rate_pct", "decision_median_ms", "decision_p95_ms",
        "total_time",
        *settings,
    ]
    with open(scenario_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scen_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            episodes = data.get("episode_results", [])
            col_m, col_s = _stat(data, "collisions_total")
            arr_m, arr_s = _stat(data, "arrival_time")
            ttc_m, ttc_s = _stat(data, "time_to_completion")
            clr_m, clr_s = _stat(data, "min_clearance_system")
            dst_m, dst_s = _stat(data, "distance_per_robot")
            spd_m, spd_s = _stat(data, "speed")
            frz_m, frz_s = _stat(data, "freeze_time_per_robot")

            decision = data.get("decision_time_ms") or {}
            writer.writerow({
                "scenario": scenario_name,
                "episodes": data.get("episodes", 0),
                "robot_count": _robot_count(data, episodes),
                "success_rate_pct": _pct(data.get("success_rate")),
                "individual_success_rate_pct": _pct(data.get("individual_success_rate")),
                "successful_robots_mean": data.get("mean_successful_robots"),
                "freeze_incident_rate_pct": _pct(data.get("freeze_incident_rate")),
                "collisions_per_episode_mean": col_m,
                "collisions_per_episode_std": col_s,
                "collisions_robot_mean": data.get("mean_collisions_robot"),
                "collisions_static_mean": data.get("mean_collisions_static"),
                "collisions_dynamic_mean": data.get("mean_collisions_dynamic"),
                "arrival_time_mean": arr_m,
                "arrival_time_std": arr_s,
                "time_to_completion_mean": ttc_m,
                "time_to_completion_std": ttc_s,
                "min_clearance_system_mean": clr_m,
                "min_clearance_system_std": clr_s,
                "distance_per_robot_mean": dst_m,
                "distance_per_robot_std": dst_s,
                "speed_mean": spd_m,
                "speed_std": spd_s,
                "freeze_time_per_robot_mean": frz_m,
                "freeze_time_per_robot_std": frz_s,
                "kinematic_violation_rate_pct": _pct(data.get("kinematic_violation_rate")),
                "kinematic_violation_rate_native_pct": _pct(data.get("kinematic_violation_rate_native")),
                "adapter_saturation_rate_pct": _pct(data.get("adapter_saturation_rate")),
                "decision_median_ms": decision.get("median"),
                "decision_p95_ms": decision.get("p95"),
                "total_time": summary.total_time,
                **settings,
            })

    episodes_csv = base_path.with_name(f"{base_path.name}_episodes_{timestamp}.csv")
    ep_fields = [
        "scenario", "seed", "steps", "duration", "success",
        "successful_robots", "individual_success_rate_pct", "freeze_incident",
        "collisions_total", "collisions_robot", "collisions_static", "collisions_dynamic",
        "kinematic_violations", "min_clearance", "mean_arrival_time",
        "time_to_completion", "mean_distance_travelled", "mean_speed",
        "mean_freeze_time_per_robot", "decision_median_ms", "decision_p95_ms",
        *settings,
    ]
    with open(episodes_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ep_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            for ep in data.get("episode_results", []):
                decision = ep.get("decision_times_ms") or {}
                writer.writerow({
                    "scenario": scenario_name,
                    "seed": ep.get("seed", 0),
                    "steps": ep.get("steps", 0),
                    "duration": ep.get("duration", 0.0),
                    "success": ep.get("success", False),
                    "successful_robots": ep.get("successful_robots", 0),
                    "individual_success_rate_pct": _pct(ep.get("individual_success_rate", 0.0)),
                    "freeze_incident": ep.get("freeze_incident", False),
                    "collisions_total": ep.get("collisions_total", 0),
                    "collisions_robot": ep.get("collisions_robot", 0),
                    "collisions_static": ep.get("collisions_static", 0),
                    "collisions_dynamic": ep.get("collisions_dynamic", 0),
                    "kinematic_violations": ep.get("kinematic_violations", 0),
                    "min_clearance": ep.get("min_clearance"),
                    "mean_arrival_time": ep.get("mean_arrival_time", 0.0),
                    "time_to_completion": ep.get("time_to_completion", 0.0),
                    "mean_distance_travelled": ep.get("mean_distance_travelled", 0.0),
                    "mean_speed": ep.get("mean_speed", 0.0),
                    "mean_freeze_time_per_robot": ep.get("mean_freeze_time_per_robot", 0.0),
                    "decision_median_ms": decision.get("median"),
                    "decision_p95_ms": decision.get("p95"),
                    **settings,
                })


def _sync_device(device: str) -> None:
    """Waits for the GPU to finish (CUDA calls are asynchronous); no-op on CPU."""
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(torch.device(device))

def _set_lidar_visibility(env: IRSimGymEnv, show: bool) -> None:
    """Turns only the DRAWING of the LiDAR on/off; the sensor reading stays active."""
    for robot in getattr(env.sim, "robot_list", []):
        if hasattr(robot, "show_sensor"):
            robot.show_sensor = show
        if isinstance(getattr(robot, "plot_kwargs", None), dict):
            robot.plot_kwargs["show_sensor"] = show

        sensors = list(getattr(robot, "sensors", []) or [])
        lidar = getattr(robot, "lidar", None)
        if lidar is not None and lidar not in sensors:
            sensors.append(lidar)

        for sensor in sensors:
            if hasattr(sensor, "show"):
                sensor.show = show
            for name in ("plot_patch_list", "plot_line_list", "plot_text_list"):
                for artist in getattr(sensor, name, []) or []:
                    if hasattr(artist, "set_visible"):
                        artist.set_visible(show)
            for name in ("laser_LineCollection", "lidar_line", "lidar_patch"):
                artist = getattr(sensor, name, None)
                if hasattr(artist, "set_visible"):
                    artist.set_visible(show)


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.episodes: list[EpisodeMetrics] = []
        # Network and observation of a learned method: loaded once per execution.
        self._setup: PolicySetup | None = None
        # Mixed scenarios: (converted commands, reduced ones) summed over the episodes.
        self._conversions: dict[str, tuple[int, int]] = {}
        # Real kinematics (the one of the YAML) of each robot, per scenario.
        self._scenario_kinematics: dict[str, list[str]] = {}

    def run(self) -> BenchmarkSummary:
        self.episodes.clear()
        self._conversions.clear()
        grouped: dict[str, list[EpisodeMetrics]] = {}
        scenarios = self.config.scenarios
        if scenarios is None:
            raise RuntimeError("Benchmark scenarios were not initialized.")
        start_benchmark_time = perf_counter()
        progress = _ProgressBar(
            len(scenarios) * self.config.episodes, sys.stderr, self._time_estimator(scenarios)
        )

        try:
            progress.start()
            with open(os.devnull, "w", encoding="utf-8") as quiet_output:
                with redirect_stdout(quiet_output), redirect_stderr(quiet_output):
                    for position, scenario in enumerate(scenarios):
                        environment_path = resolve_scenario(scenario)
                        scenario_episodes = self._run_scenario(
                            scenario, environment_path, progress, position
                        )
                        self.episodes.extend(scenario_episodes)
                        grouped.setdefault(scenario, []).extend(scenario_episodes)

                        summary = self._summarize(grouped, perf_counter() - start_benchmark_time)
                        self._save_partial(summary)

                    summary = self._summarize(grouped, perf_counter() - start_benchmark_time)
                    output_path = self._output_path()
                    if output_path is not None:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        output_path.write_text(summary.to_json() + "\n", encoding="utf-8")
                        export_to_csv(summary, output_path)
                        self._partial_path(output_path).unlink(missing_ok=True)

            return summary
        finally:
            progress.finish()

    # ---------- remaining time ----------
    def _time_estimator(self, scenarios: tuple[str, ...]) -> TimeEstimator:
        """Reads the size of every team, and times the LiDARs of the scenarios that have them."""
        loads: list[ScenarioLoad] = []
        for scenario in scenarios:
            try:
                path = resolve_scenario(scenario)
            except FileNotFoundError:  # reported when its turn comes
                loads.append(ScenarioLoad(0))
                continue
            robots, beams = team_size(path)
            loads.append(ScenarioLoad(robots, self._sensor_time(path) if beams else 0.0))
        return TimeEstimator(loads, self.config.episodes, self.config.max_steps)

    @staticmethod
    def _sensor_time(path: Path) -> float:
        with open(os.devnull, "w", encoding="utf-8") as quiet:
            with redirect_stdout(quiet), redirect_stderr(quiet):
                env = IRSimGymEnv(path)
                try:
                    return sensor_time(env.sim)
                finally:
                    env.close()

    # ---------- results ----------
    def _output_path(self) -> Path | None:
        if self.config.output_path is None:
            return None
        output_path = Path(self.config.output_path).expanduser()
        return output_path if output_path.is_absolute() else ROOT_DIR / output_path

    @staticmethod
    def _partial_path(output_path: Path) -> Path:
        return output_path.with_name(f"{output_path.stem}.incomplete.json")

    def _save_partial(self, summary: BenchmarkSummary) -> None:
        """Saves what is finished: an interrupted run does not lose the scenarios that are ready.

        The final file is only written (and the incomplete one deleted) when the run ends.
        """
        output_path = self._output_path()
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self._partial_path(output_path).write_text(
                summary.to_json() + "\n", encoding="utf-8"
            )

    def _perception_config(self, scenario: str) -> PerceptionConfig:
        config = self.config
        if not config.perception:
            return PerceptionConfig()
        return PerceptionConfig.for_scenario(
            scenario,
            pos_std=config.perception_pos_std,
            vel_alpha=config.perception_vel_alpha,
            level_std=config.perception_level_std,
            localization_std=config.localization_std,
            localization_level_std=config.localization_level_std,
        )

    def _summarize(
        self, grouped: dict[str, list[EpisodeMetrics]], total_time: float
    ) -> BenchmarkSummary:
        method = get_method(self.config.method)
        summary = BenchmarkSummary(
            method=self.config.method,
            config={
                **asdict(self.config),
                "output_path": (
                    str(self.config.output_path)
                    if self.config.output_path is not None
                    else None
                ),
                "acceleration_limits": self.config.acceleration_limits,
                "planner_parameters": dict(method.parameters),
                "planner_calibration": dict(method.calibrated),
                "perception_pos_std_by_scenario": {
                    s: self._perception_config(s).pos_std for s in self.config.scenarios or ()
                },
                "localization_std_by_scenario": {
                    s: self._perception_config(s).localization_std
                    for s in self.config.scenarios or ()
                },
            },
            scenarios={
                scenario: summarize_episodes(episodes) for scenario, episodes in grouped.items()
            },
            total_time=total_time,
        )

        for scenario_name, kinds in self._scenario_kinematics.items():
            if isinstance(summary.scenarios.get(scenario_name), dict):
                summary.scenarios[scenario_name]["robot_kinematics"] = list(kinds)

        for mixed, (conversions, saturated) in self._conversions.items():
            data = summary.scenarios.get(mixed)
            if not isinstance(data, dict):
                continue
            data["kinematic_adapter"] = True
            data["adapter_saturation_rate"] = saturated / conversions if conversions else 0.0
            data["kinematic_violation_rate_native"] = _native_violation_rate(
                data, self.config.method
            )
        return summary

    def _run_scenario(
        self,
        scenario: str,
        environment_path: Path,
        progress: _ProgressBar,
        position: int,
    ) -> list[EpisodeMetrics]:
        # Deterministic seed per scenario (does not depend on its position).
        first_seed = _scenario_first_seed(self.config.seed, scenario)

        options = {
            **self.config.controller_options,
            "checkpoint": self.config.checkpoint,
            "arrival_threshold": self.config.goal_tolerance,
            "device": self.config.device,
        }
        if self._setup is None:
            self._setup = load_policy(self.config.method, options)
        observation_adapter = self._setup.observation_adapter if self._setup else None
        reward_function = self._setup.reward_function if self._setup else None

        command_kinematics = _command_kinematics(self.config.method, environment_path)
        level = noise_level_of(scenario)
        env = IRSimGymEnv(
            environment_path,
            render_mode="human" if self.config.render else None,
            render_interval=self.config.render_interval,
            max_episode_steps=self.config.max_steps,
            arrival_threshold=self.config.goal_tolerance,
            seed=first_seed,
            reward_function=reward_function or default_reward_function,
            observation_adapter=observation_adapter,
            stop_on_collision=self.config.stop_on_collision,
            command_kinematics=command_kinematics,
            start_jitter=self.config.start_jitter,
            step_time=self.config.step_time,
            lidar_std=(self.config.lidar_level_std or {}).get(level),
        )
        perception = None
        if self.config.perception:
            perception = PerceptionNoise(
                self._perception_config(scenario), dt=float(env.sim.step_time)
            )
        if hasattr(observation_adapter, "perception"):
            observation_adapter.perception = perception
        options.update(perception=perception, setup=self._setup)
        controller = None
        try:
            episodes = []
            for episode_index in range(self.config.episodes):
                episode_started = perf_counter()
                seed = (first_seed + episode_index) % _SEED_MODULUS
                if perception is not None:
                    perception.reset(seed)
                observation, _ = env.reset(seed=seed)
                self._scenario_kinematics.setdefault(
                    scenario, [drive_kinematics(robot) for robot in env.sim.robot_list]
                )
                if self.config.render:
                    _set_lidar_visibility(env, bool(self.config.show_lidar))
                if controller is None:
                    controller = create_controller(self.config.method, env, options)
                set_episode_seed = getattr(controller, "set_episode_seed", None)
                if callable(set_episode_seed):
                    set_episode_seed(seed)
                controller.reset()
                if episode_index == 0 and self._setup is not None:
                    # Warm-up (CPU and GPU): discarded inferences, outside the
                    # measurement. It does not call env.step, so it does not change the simulation.
                    for _ in range(self.config.warmup_steps):
                        controller.act(env.sim, observation)
                    _sync_device(self.config.device)
                    controller.reset()
                collector = MetricCollector(
                    env.sim,
                    dt=float(env.sim.step_time),
                    max_steps=self.config.max_steps,
                    goal_tolerance=self.config.goal_tolerance,
                    velocity_epsilon=self.config.velocity_epsilon,
                    deadlock_time=self.config.deadlock_time,
                    contact_tolerance=self.config.contact_tolerance,
                    acceleration_limits=self.config.acceleration_limits,
                )
                sense = getattr(controller, "sense", None)
                steps_started = perf_counter()
                for step in range(self.config.max_steps):
                    if callable(sense):
                        sense(env.sim)  # the simulation of the sensor is not decision time
                    _sync_device(self.config.device)
                    started = perf_counter()
                    commands = np.asarray(
                        controller.act(env.sim, observation), dtype=np.float64,
                    )
                    _sync_device(self.config.device)
                    collector.decision_times_ms.append(
                        (perf_counter() - started) * 1000.0
                    )
                    collector.record_commands(commands)

                    command_space = env.action_space
                    low = np.asarray(command_space.low, dtype=np.float64)
                    high = np.asarray(command_space.high, dtype=np.float64)
                    applied_commands = np.clip(commands, low, high).astype(np.float32)

                    observation, _, terminated, truncated, _ = env.step(applied_commands)
                    collector.record_step((step + 1) * float(env.sim.step_time))

                    if terminated or truncated:
                        break
                steps_time = perf_counter() - steps_started

                if command_kinematics is not None:
                    total, reduced = self._conversions.get(scenario, (0, 0))
                    conversions, saturated = conversion_counts(env.sim)
                    self._conversions[scenario] = (total + conversions, reduced + saturated)
                episodes.append(collector.finish(scenario, seed))

                # Remaining time. The first decisions of a scenario may include a compilation.
                decisions = np.asarray(collector.decision_times_ms) / 1000.0
                usual = decisions if episode_index else decisions[self.config.warmup_steps :]
                progress.estimator.add(
                    position,
                    steps=len(decisions),
                    setup=steps_started - episode_started,
                    reading=(steps_time - float(decisions.sum())) / len(decisions),
                    inference=float((usual if len(usual) else decisions).mean()),
                )
                progress.advance(scenario, episode_index + 1)
            return episodes
        finally:
            env.close()


def resolve_scenario(scenario: str | Path) -> Path:
    """YAML of a scenario: a YAML path (a relative one starts at the repository root) or a name.

    A name is one of conf/scenarios.yaml, or the file name of any other YAML of a folder of
    environments/benchmark/ (SO_env2 -> cenario2/SO_env2.yaml), without the extension.
    """
    candidate = Path(scenario).expanduser()
    if candidate.suffix.lower() not in (".yaml", ".yml"):
        name = str(scenario)
        found = [
            _scenario_file(environment, name)
            for environment, names in scenario_catalog().items()
            if name in names
        ] or sorted(BENCHMARK_DIR.glob(f"*/{name}.yaml"))
        candidate = found[0] if len(found) == 1 else BENCHMARK_DIR / f"{name}.yaml"
    elif not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Benchmark environment not found: {candidate}")
    return candidate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Every option can also come from a YAML file: configs/default.yaml, read when "
            "--config is not given, or the file of --config. An option typed on the command "
            "line replaces the value of the file."
        ),
    )
    parser.add_argument(
        "--config",
        metavar="NAME_OR_PATH",
        default=None,
        help=(
            "YAML file with options of this command line (keys without the dashes, e.g. "
            "max_steps: 1000), read in place of configs/default.yaml. A name without a folder "
            "is a file of projects/BENCHMARK/configs/. Options typed on the command line "
            "replace the ones of the file."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Text file of the full report of the run, replaced at each run; a relative path "
            "starts at the repository root (default: projects/BENCHMARK/results/benchmark_data.txt)."
        ),
    )
    method_group = parser.add_mutually_exclusive_group()
    method_group.add_argument(
        "--method",
        choices=available_methods(),
        default=None,
        help=f"Run the benchmark for a single method (default: {DEFAULT_METHOD}).",
    )
    method_group.add_argument(
        "--many-methods",
        nargs="+",
        choices=available_methods(),
        default=None,
        help="Run the benchmark for several methods in sequence (e.g. --many-methods rlrvo nhorca dwa).",
    )
    # --environment and --scenarios choose the scenarios in two ways: only one of them per run.
    scenario_group = parser.add_mutually_exclusive_group()
    scenario_group.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help=(
            "Scenarios to run, without filtering by the type of the method: names of "
            "conf/scenarios.yaml, names of the other YAMLs of environments/benchmark/ "
            "(e.g. SO_env2), or YAML paths. Default: the ones of conf/scenarios.yaml for the "
            "type of the method."
        ),
    )
    parser.add_argument(
        "--show-lidar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Draw the LiDAR in --render. Default: the draw_lidar of the method (off for "
            f"{', '.join(m.name for m in all_methods().values() if not m.draw_lidar)})."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run for each selected scenario (default: 10).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Steps per episode (default: 500). The horizon is --max-steps times the step time.",
    )
    parser.add_argument(
        "--steptime",
        type=float,
        default=None,
        metavar="MS",
        help=(
            "Simulation step time (ms) for every scenario, in place of the step_time of the YAMLs "
            "(default: the YAML's, 100 ms = 10 Hz in all the benchmark scenarios). "
            "e.g. --steptime 50 runs at 20 Hz."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-tolerance", type=float, default=0.2)
    parser.add_argument("--velocity-epsilon", type=float, default=0.01)
    parser.add_argument("--deadlock-time", type=float, default=2.0)
    parser.add_argument(
        "--contact-tolerance",
        type=float,
        default=1e-8,
        help="Distance (m) between two bodies at or below which they collide (default: 1e-8).",
    )
    parser.add_argument(
        "--acceleration-limits",
        type=float,
        nargs=2,
        metavar=("LINEAR", "ANGULAR_OR_Y"),
        help="Optional per-component acceleration limits for VC.",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=WARMUP_STEPS,
        help=(
            "Inferences of a DRL method discarded before the first episode of each scenario, "
            f"outside the decision time (default: {WARMUP_STEPS})."
        ),
    )
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Open the simulation window (default: off).",
    )
    parser.add_argument(
        "--render-interval",
        type=float,
        default=0.05,
        help="Pause (s) between two frames of --render (default: 0.05).",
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
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            f"Device of the DRL models ({', '.join(_learned_methods())}): cpu, cuda, or cuda:N "
            "(default: cpu)."
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help=(
            "Custom path for the output files; a relative path starts at the repository root "
            "(default: output_dir/BENCHMARK/<method>/)."
        ),
    )
    parser.add_argument(
        "--stop-on-collision",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "End the episode at the first collision. If omitted, it runs until completion "
            "or until the maximum number of steps."
        ),
    )
    environments = sorted(scenario_catalog())
    scenario_group.add_argument(
        "--environment",
        "--cenario",
        dest="environments",
        type=int,
        nargs="+",
        choices=environments,
        metavar="N",
        default=None,
        help=(
            f"Run only the scenarios of environment N ({', '.join(map(str, environments))}) "
            "of conf/scenarios.yaml that suit the type of the method: the ones whose robots "
            "have its kinematics (H_ holonomic, NH_ differential/DRL) and the ones that mix "
            "kinematics, which every method runs. The default run (without "
            "--environment/--scenarios, also with --many-methods) already includes all of "
            "them. Cannot be used with --scenarios. --cenario is the former name."
        ),
    )
    parser.add_argument(
        "--perception",
        choices=("auto", "off"),
        default="auto",
        help=(
            "Noisy position of the other robots and of the robot itself (localization). 'auto' "
            "(default): the deviation comes from the level of the scenario (_low/_medium/_high; no suffix = no noise). "
            "'off': true state."
        ),
    )
    parser.add_argument(
        "--perception-pos-std",
        type=float,
        default=None,
        help="Standard deviation (m) of the perceived position; applies to ALL scenarios and "
        "replaces the default of the level.",
    )
    parser.add_argument(
        "--perception-pos-std-levels",
        type=float,
        nargs=3,
        metavar=("LOW", "MEDIUM", "HIGH"),
        default=[DEFAULT_POS_STD[level] for level in NOISE_LEVELS],
        help=(
            "Standard deviation (m) of the perceived position in the scenarios _low, _medium, "
            "and _high (default: "
            + " ".join(f"{DEFAULT_POS_STD[level]:g}" for level in NOISE_LEVELS)
            + ")."
        ),
    )
    parser.add_argument(
        "--localization-std",
        type=float,
        default=None,
        help="Standard deviation (m) of the position each robot has of itself; applies to ALL "
        "scenarios and replaces the default of the level.",
    )
    parser.add_argument(
        "--localization-std-levels",
        type=float,
        nargs=3,
        metavar=("LOW", "MEDIUM", "HIGH"),
        default=[DEFAULT_LOCALIZATION_STD[level] for level in NOISE_LEVELS],
        help=(
            "Standard deviation (m) of the position each robot has of itself in the scenarios "
            "_low, _medium, and _high (default: "
            + " ".join(f"{DEFAULT_LOCALIZATION_STD[level]:g}" for level in NOISE_LEVELS)
            + "; 0 0 0: exact)."
        ),
    )
    parser.add_argument(
        "--lidar-std-levels",
        type=float,
        nargs=3,
        metavar=("LOW", "MEDIUM", "HIGH"),
        default=None,
        help=(
            "Range noise (m) of the LiDARs in the scenarios _low, _medium, and _high, in place "
            "of the std of their YAMLs (default: the YAMLs', 0.01 0.05 0.15)."
        ),
    )
    parser.add_argument(
        "--perception-vel-alpha",
        type=float,
        default=DEFAULT_VEL_ALPHA,
        help="Exponential filter of the estimated velocity (0<a<=1; 1 = no filter).",
    )
    parser.add_argument(
        "--start-jitter",
        type=float,
        default=DEFAULT_START_JITTER,
        help=(
            "Maximum displacement (m) of the start of each robot, drawn from the episode seed and "
            f"equal for every method (default: {DEFAULT_START_JITTER}; 0 turns it off)."
        ),
    )
    return parser


def _parse_args(
    argv: list[str] | None = None, config_dir: Path = CONFIG_DIR
) -> tuple[list[BenchmarkConfig], Path | None]:
    """Configuration of each method of the run, and the path of the report (None: REPORT_PATH)."""
    parser = _build_parser()
    try:
        args, config_path = parse_config_args(parser, argv, config_dir)
    except ConfigFileError as exc:
        parser.error(str(exc))
    if config_path is None:
        print(f"Configuration file: none ({config_dir / DEFAULT_CONFIG} not found), defaults")
    else:
        print(f"Configuration file: {config_path} (options typed on the command line replace it)")

    raw_methods = args.many_methods if args.many_methods else [args.method or DEFAULT_METHOD]
    # Removes duplicates, keeping the order given on the command line
    methods = list(dict.fromkeys(raw_methods))

    configs: list[BenchmarkConfig] = []
    try:
        for method in methods:
            configs.append(
                BenchmarkConfig(
                    method=method,
                    scenarios=args.scenarios,
                    episodes=args.episodes,
                    max_steps=args.max_steps,
                    seed=args.seed,
                    goal_tolerance=args.goal_tolerance,
                    velocity_epsilon=args.velocity_epsilon,
                    deadlock_time=args.deadlock_time,
                    contact_tolerance=args.contact_tolerance,
                    warmup_steps=args.warmup_steps,
                    acceleration_limits=(
                        tuple(args.acceleration_limits)
                        if args.acceleration_limits is not None
                        else None
                    ),
                    render=args.render,
                    render_interval=args.render_interval,
                    controller_options={"radius_factor": args.radius_factor},
                    checkpoint=args.checkpoint,
                    device=args.device,
                    output_path=args.output,
                    stop_on_collision=args.stop_on_collision,
                    environments=tuple(args.environments) if args.environments else None,
                    perception=args.perception == "auto",
                    perception_pos_std=args.perception_pos_std,
                    perception_vel_alpha=args.perception_vel_alpha,
                    perception_level_std=dict(zip(NOISE_LEVELS, args.perception_pos_std_levels)),
                    localization_std=args.localization_std,
                    localization_level_std=dict(zip(NOISE_LEVELS, args.localization_std_levels)),
                    lidar_level_std=(
                        None
                        if args.lidar_std_levels is None
                        else dict(zip(NOISE_LEVELS, args.lidar_std_levels))
                    ),
                    start_jitter=args.start_jitter,
                    step_time=None if args.steptime is None else args.steptime / 1000.0,
                    show_lidar=args.show_lidar,
                    config_file=None if config_path is None else str(config_path),
                )
            )
    except ValueError as exc:
        parser.error(str(exc))

    report = args.report
    if report is not None and not report.expanduser().is_absolute():
        report = ROOT_DIR / report  # as --output: relative to the repository root
    return configs, report


def main(argv: list[str] | None = None, config_dir: Path = CONFIG_DIR) -> None:
    """Command line. config_dir: folder of configs/default.yaml and of the names of --config."""
    configs, report_path = _parse_args(argv, config_dir)
    total_methods = len(configs)
    for idx, config in enumerate(configs, start=1):
        report = []
        if total_methods > 1:
            header = (
                f"\n{CLR_BOLD}{CLR_CYAN}>>> [{idx}/{total_methods}] Starting method: "
                f"{config.method.upper()}{CLR_RESET}"
            )
            print(header)
            report.append(header)
        summary = BenchmarkRunner(config).run()
        table = format_summary_table(summary)
        print(table)
        # Written after each method (an interrupted run keeps the finished ones). The first one
        # replaces the report of the previous run.
        report += [table, format_details(summary)]
        write_report("\n".join(report), append=idx > 1, path=report_path)
    print(f"Report: {report_path or REPORT_PATH}")


if __name__ == "__main__":
    main()