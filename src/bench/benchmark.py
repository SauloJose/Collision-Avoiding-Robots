"""Run registered navigation methods across IR-Sim scenarios and report metrics."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from typing import Any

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
from src.gymnasium_env import IRSimGymEnv

BENCHMARK_DIR = ROOT_DIR / "environments" / "benchmark"
SCENARIO_PATTERN = re.compile(r"^(?:H_|NH_)?env([1-6])$")


@dataclass
class BenchmarkConfig:
    method: str = "rlrvo"
    scenarios: tuple[str, ...] = (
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
        if isinstance(self.scenarios, (str, Path)):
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


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.episodes: list[EpisodeMetrics] = []

    def run(self) -> BenchmarkSummary:
        self.episodes.clear()
        grouped: dict[str, list[EpisodeMetrics]] = {}
        for scenario_index, scenario in enumerate(self.config.scenarios):
            environment_path = resolve_scenario(scenario)
            scenario_episodes = self._run_scenario(
                scenario,
                environment_path,
                scenario_index,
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

    def _run_scenario(
        self,
        scenario: str,
        environment_path: Path,
        scenario_index: int,
    ) -> list[EpisodeMetrics]:
        first_seed = self.config.seed + scenario_index * self.config.episodes
        env = IRSimGymEnv(
            environment_path,
            render_mode="human" if self.config.render else None,
            render_interval=self.config.render_interval,
            max_episode_steps=self.config.max_steps,
            arrival_threshold=self.config.goal_tolerance,
            seed=first_seed,
        )
        controller = None
        try:
            options = {
                **self.config.controller_options,
                "checkpoint": self.config.checkpoint,
                "arrival_threshold": self.config.goal_tolerance,
            }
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

                    low = np.asarray(env.action_space.low, dtype=np.float64)
                    high = np.asarray(env.action_space.high, dtype=np.float64)
                    applied_commands = np.clip(commands, low, high).astype(np.float32)
                    observation, _, terminated, truncated, _ = env.step(applied_commands)
                    collector.record_step((step + 1) * float(env.sim.step_time))
                    if terminated or truncated:
                        break
                episodes.append(collector.finish(scenario, seed))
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
    parser.add_argument("--method", choices=available_methods(), default="rlrvo")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(BenchmarkConfig().scenarios),
        help="Scenario shortcuts (env1, H_env2..H_env5, NH_env2..NH_env5, env6) or YAML paths.",
    )
    parser.add_argument("--episodes", type=int, default=10)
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
            scenarios=tuple(args.scenarios),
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
    print(summary.to_json())
    if config.output_path is not None:
        output_path = Path(config.output_path).expanduser()
        if not output_path.is_absolute():
            output_path = ROOT_DIR / output_path
        print(f"Results saved to {output_path.resolve()}")


if __name__ == "__main__":
    main()
