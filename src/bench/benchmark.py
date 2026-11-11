"""Run registered navigation methods across IR-Sim scenarios and report metrics."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any, TextIO

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.controllers import (
    available_methods,
    create_controller,
)
from src.bench.metrics import (
    EpisodeMetrics,
    MetricCollector,
    summarize_episodes,
)
from src.gymnasium_env import IRSimGymEnv, default_reward_function

BENCHMARK_DIR = ROOT_DIR / "environments" / "benchmark"
SCENARIO_PATTERN = re.compile(r"^(?:H_|NH_)?env([1-6])$")
DEFAULT_SCENARIOS = (
    "env1",
    "H_env2",
    "NH_env2",
    "H_env3",
    "NH_env3",
    "H_env4",
    "NH_env4",
    "H_env5",
    "NH_env5",
    "env6",
)
HOLONOMIC_METHODS = {"orca", "rvo", "vo"}
NON_HOLONOMIC_METHODS = {"sorca", "nhorca", "dwa"}


@dataclass
class BenchmarkConfig:
    method: str = "hpstn"
    scenarios: tuple[str, ...] | None = None
    episodes: int = 10
    max_steps: int = 1000
    seed: int = 0
    goal_tolerance: float = 0.2
    velocity_epsilon: float = 0.02
    deadlock_time: float = 2.0
    contact_tolerance: float = 1e-8
    acceleration_limits: tuple[float, float] | None = None
    render: bool = False
    render_interval: float = 0.05
    checkpoint: str | None = None
    controller_options: dict[str, Any] = field(default_factory=dict)
    output_path: Path | None = None

    def __post_init__(self) -> None:
        self.method = self.method.strip().lower()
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


@dataclass
class BenchmarkSummary:
    method: str
    config: dict[str, Any]
    scenarios: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)


class _ProgressBar:
    def __init__(self, total: int, stream: TextIO, *, width: int = 24) -> None:
        self.total = total
        self.stream = stream
        self.width = width
        self.completed = 0
        self.started = False

    def start(self) -> None:
        self.started = True
        self._render("iniciando")

    def advance(self, scenario: str, episode: int) -> None:
        self.completed += 1
        self._render(f"{scenario} ep {episode}")

    def _render(self, status: str) -> None:
        ratio = self.completed / self.total
        filled = int(self.width * ratio)
        bar = "=" * filled + "-" * (self.width - filled)
        self.stream.write(
            f"\rBenchmark [{bar}] {self.completed}/{self.total} "
            f"{ratio:6.1%} | {status}"
        )
        self.stream.flush()

    def finish(self) -> None:
        if self.started:
            self.stream.write("\n")
            self.stream.flush()


def default_scenarios_for_method(method: str) -> tuple[str, ...]:
    normalized = method.strip().lower()
    if normalized in HOLONOMIC_METHODS:
        return ("env1", "H_env2", "H_env3", "H_env4", "H_env5", "env6")
    if normalized == "hpstn":
        return ("NH_env2", "NH_env3", "NH_env4", "NH_env5")
    if normalized == "dwa":
        return ("NH_env2", "NH_env3", "NH_env4", "NH_env5")
    if normalized in NON_HOLONOMIC_METHODS:
        return ("env1", "NH_env2", "NH_env3", "NH_env4", "NH_env5", "env6")
    return DEFAULT_SCENARIOS


def format_summary_table(summary: BenchmarkSummary) -> str:
    columns = (
        ("Sucesso (%)", lambda episode: float(episode["success"]) * 100.0),
        ("Colisões", lambda episode: episode["collisions_total"]),
        (
            "Col. robôs",
            lambda episode: sum(robot["collisions_robot"] for robot in episode["robots"]),
        ),
        (
            "Col. estáticos",
            lambda episode: sum(robot["collisions_static"] for robot in episode["robots"]),
        ),
        ("Col. dinâmicos", lambda episode: episode["collisions_dynamic"]),
        (
            "Viol. cinem. (%)",
            lambda episode: (
                100.0 * episode["kinematic_violations"] / episode["decision_count"]
                if episode["decision_count"]
                else 0.0
            ),
        ),
        ("Congel. (s/robô)", lambda episode: episode["mean_freeze_time_per_robot"]),
        ("Inc. congel. (%)", lambda episode: float(episode["freeze_incident"]) * 100.0),
        ("Clearance mín. (m)", lambda episode: episode["min_clearance"]),
        ("Chegada média (s)", lambda episode: episode["mean_arrival_time"]),
        ("Conclusão (s)", lambda episode: episode["time_to_completion"]),
        ("Distância (m/robô)", lambda episode: episode["mean_distance_travelled"]),
        ("Decisão mediana (ms)", lambda episode: episode["decision_times_ms"]["median"]),
        ("Decisão p95 (ms)", lambda episode: episode["decision_times_ms"]["p95"]),
    )
    headers = ("Cenário", *(column[0] for column in columns))
    rows = []
    for scenario, metrics in summary.scenarios.items():
        episodes = metrics["episode_results"]
        values = []
        for _, value_for_episode in columns:
            values_for_column = [
                float(value)
                for episode in episodes
                if (value := value_for_episode(episode)) is not None
            ]
            if not values_for_column:
                values.append("N/D")
                continue
            mean = float(np.mean(values_for_column))
            std = (
                float(np.std(values_for_column, ddof=1))
                if len(values_for_column) > 1
                else 0.0
            )
            values.append(f"{mean:.2f} ± {std:.2f}")
        rows.append((scenario, *values))

    widths = [
        max(len(header), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def format_row(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        ) + " |"

    lines = [
        f"Método: {summary.method.upper()} | Episódios por cenário: "
        f"{summary.config['episodes']} | Valores: média ± desvio-padrão",
        separator,
        format_row(headers),
        separator,
        *(format_row(row) for row in rows),
        separator,
    ]
    return "\n".join(lines)


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.episodes: list[EpisodeMetrics] = []

    def run(self) -> BenchmarkSummary:
        self.episodes.clear()
        grouped: dict[str, list[EpisodeMetrics]] = {}
        scenarios = self.config.scenarios
        if scenarios is None:
            raise RuntimeError("Benchmark scenarios were not initialized.")
        progress = _ProgressBar(
            len(scenarios) * self.config.episodes,
            sys.stderr,
        )
        try:
            progress.start()
            with open(os.devnull, "w", encoding="utf-8") as quiet_output:
                with redirect_stdout(quiet_output), redirect_stderr(quiet_output):
                    for scenario_index, scenario in enumerate(scenarios):
                        environment_path = resolve_scenario(scenario)
                        scenario_episodes = self._run_scenario(
                            scenario,
                            environment_path,
                            scenario_index,
                            progress,
                        )
                        self.episodes.extend(scenario_episodes)
                        grouped.setdefault(scenario, []).extend(scenario_episodes)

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
                        },
                        scenarios={
                            scenario: summarize_episodes(episodes)
                            for scenario, episodes in grouped.items()
                        },
                    )
                    if self.config.output_path is not None:
                        output_path = Path(self.config.output_path).expanduser()
                        if not output_path.is_absolute():
                            output_path = ROOT_DIR / output_path
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        output_path.write_text(summary.to_json() + "\n", encoding="utf-8")
            return summary
        finally:
            progress.finish()

    def _run_scenario(
        self,
        scenario: str,
        environment_path: Path,
        scenario_index: int,
        progress: _ProgressBar,
    ) -> list[EpisodeMetrics]:
        first_seed = self.config.seed + scenario_index * self.config.episodes
        hpstn_policy = None
        hpstn_observation_adapter = None
        if self.config.method == "hpstn":
            from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
            from src.nn.hpstn.hpstn_reward import hpstn_reward_function
            from src.nn.hpstn.hpstn_runner import HPSTNPolicy

            hpstn_policy = HPSTNPolicy(self.config.checkpoint or "O_HPSTN")
            hpstn_observation_adapter = HPSTNObservationAdapter(
                observation_radius=float(hpstn_policy.config["observation_radius"]),
                max_obstacles=int(hpstn_policy.config["max_obstacles"]),
                max_neighbors=int(hpstn_policy.config["max_neighbors"]),
            )
            reward_function = hpstn_reward_function
        else:
            reward_function = None

        env = IRSimGymEnv(
            environment_path,
            render_mode="human" if self.config.render else None,
            render_interval=self.config.render_interval,
            max_episode_steps=self.config.max_steps,
            arrival_threshold=self.config.goal_tolerance,
            seed=first_seed,
            reward_function=reward_function or default_reward_function,
            observation_adapter=hpstn_observation_adapter,
        )
        controller = None
        try:
            options = {
                **self.config.controller_options,
                "checkpoint": self.config.checkpoint,
                "arrival_threshold": self.config.goal_tolerance,
            }
            if hpstn_policy is not None:
                options["policy"] = hpstn_policy
            episodes = []
            for episode_index in range(self.config.episodes):
                seed = first_seed + episode_index
                observation, _ = env.reset(seed=seed)
                if controller is None:
                    controller = create_controller(self.config.method, env, options)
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
                for step in range(self.config.max_steps):
                    started = perf_counter()
                    commands = np.asarray(
                        controller.act(env.sim, observation),
                        dtype=np.float64,
                    )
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
                episodes.append(collector.finish(scenario, seed))
                progress.advance(scenario, episode_index + 1)
            return episodes
        finally:
            env.close()


def resolve_scenario(scenario: str | Path) -> Path:
    candidate = Path(scenario).expanduser()
    if candidate.suffix.lower() not in (".yaml", ".yml"):
        match = SCENARIO_PATTERN.fullmatch(str(candidate))
        if match:
            candidate = (
                BENCHMARK_DIR
                / f"cenario{match.group(1)}"
                / f"{candidate.name}.yaml"
            )
        else:
            candidate = BENCHMARK_DIR / f"{candidate}.yaml"
    elif not candidate.is_absolute():
        candidate = ROOT_DIR / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"Benchmark environment not found: {candidate}")
    return candidate


def _parse_args() -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=available_methods(), default="hpstn")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scenario shortcuts (env1, H_env2..H_env5, NH_env2..NH_env5, env6) or YAML paths.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run for each selected scenario (default: 10).",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-tolerance", type=float, default=0.2)
    parser.add_argument("--velocity-epsilon", type=float, default=0.02)
    parser.add_argument("--deadlock-time", type=float, default=2.0)
    parser.add_argument(
        "--acceleration-limits",
        type=float,
        nargs=2,
        metavar=("LINEAR", "ANGULAR_OR_Y"),
        help="Optional per-component acceleration limits for VC.",
    )
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, default=Path("output_dir/BENCHMARK/results.json"))
    args = parser.parse_args()
    try:
        return BenchmarkConfig(
            method=args.method,
            scenarios=args.scenarios,
            episodes=args.episodes,
            max_steps=args.max_steps,
            seed=args.seed,
            goal_tolerance=args.goal_tolerance,
            velocity_epsilon=args.velocity_epsilon,
            deadlock_time=args.deadlock_time,
            acceleration_limits=(
                tuple(args.acceleration_limits)
                if args.acceleration_limits is not None
                else None
            ),
            render=args.render,
            checkpoint=args.checkpoint,
            output_path=args.output,
        )
    except ValueError as exc:
        parser.error(str(exc))


def main() -> None:
    config = _parse_args()
    summary = BenchmarkRunner(config).run()
    print(format_summary_table(summary))


if __name__ == "__main__":
    main()
