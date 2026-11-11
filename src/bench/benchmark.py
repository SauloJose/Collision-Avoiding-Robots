"""Run registered navigation methods across IR-Sim scenarios and report metrics."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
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

# --- Códigos de Cores ANSI ---
CLR_RESET = "\033[0m"
CLR_BOLD = "\033[1m"
CLR_CYAN = "\033[96m"
CLR_GREEN = "\033[92m"
CLR_YELLOW = "\033[93m"
CLR_BLUE = "\033[94m"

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
    stop_on_collision: bool = False 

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
        
        if self.output_path is None:
            self.output_path = Path(f"output_dir/BENCHMARK/{self.method}/results.json")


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
        
        # Barra Colorida
        colored_bar = f"{CLR_GREEN}{'=' * filled}{CLR_RESET}{'-' * (self.width - filled)}"
        
        self.stream.write(
            f"\r{CLR_BOLD}Benchmark{CLR_RESET} [{colored_bar}] "
            f"{CLR_CYAN}{self.completed}/{self.total}{CLR_RESET} "
            f"{CLR_YELLOW}{ratio:6.1%}{CLR_RESET} | {status}"
        )
        self.stream.flush()

    def finish(self) -> None:
        if self.started:
            self.stream.write("\n")
            self.stream.flush()


def default_scenarios_for_method(method: str) -> tuple[str, ...]:
    normalized = method.strip().lower()
    if normalized in HOLONOMIC_METHODS:
        return ( "H_env2", "H_env3", "H_env4", "H_env5")
    if normalized == "hpstn":
        return ("NH_env2", "NH_env3", "NH_env4", "NH_env5")
    if normalized == "dwa":
        return ("NH_env2", "NH_env3", "NH_env4", "NH_env5")
    if normalized in NON_HOLONOMIC_METHODS:
        return ("env1", "NH_env2", "NH_env3", "NH_env4", "NH_env5", "env6")
    return DEFAULT_SCENARIOS


def format_summary_table(summary: BenchmarkSummary) -> str:
    """Gera o resumo em tabela e o detalhamento completo com média ± desvio-padrão."""
    
    # ---------------------------------------------------------
    # 1. TABELA COMPACTA DE RESUMO
    # ---------------------------------------------------------
    columns = (
        ("Sucesso (%)", lambda ep: float(ep["success"]) * 100.0, False),
        ("Col./Robô", lambda ep: sum(r["collisions_total"] for r in ep["robots"]) / len(ep["robots"]), True),
        ("Tempo Médio (s)", lambda ep: ep["mean_arrival_time"], True),
        ("Dist. Robôs (m)", lambda ep: ep["min_clearance"], True),
        ("Vel. Robô (m/s)", lambda ep: ep["mean_speed"], True),
    )
    headers = ("Cenário", "N", *(col[0] for col in columns))
    rows = []

    for scenario, metrics in summary.scenarios.items():
        episodes = metrics["episode_results"]
        n_count = str(metrics.get("episodes", len(episodes)))
        values = [n_count]

        for _, value_fn, show_std in columns:
            vals = [float(v) for ep in episodes if (v := value_fn(ep)) is not None]
            if not vals:
                values.append("N/D")
                continue
            mean = float(np.mean(vals))
            if show_std:
                std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                values.append(f"{mean:.2f} ± {std:.2f}")
            else:
                values.append(f"{mean:.2f}")
        rows.append((scenario, *values))

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    separator = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def format_row(vals: tuple[str, ...]) -> str:
        return "| " + " | ".join(v.ljust(widths[i]) for i, v in enumerate(vals)) + " |"

    minutes = int(summary.total_time // 60)
    seconds = summary.total_time % 60
    time_str = f"{minutes}m {seconds:.2f}s" if minutes > 0 else f"{seconds:.2f}s"

    output_lines = [
        f"\n{CLR_BOLD}{CLR_BLUE}=== RESUMO DO BENCHMARK — Método: {summary.method.upper()} | Tempo Total: {time_str} ==={CLR_RESET}",
        separator,
        format_row(headers),
        separator,
        *(format_row(row) for row in rows),
        separator,
    ]

    # ---------------------------------------------------------
    # 2. LISTA DETALHADA COM MÉDIA ± DESVIO-PADRÃO POR CENÁRIO
    # ---------------------------------------------------------
    output_lines.append(f"\n{CLR_BOLD}{CLR_YELLOW}=== DETALHAMENTO COMPLETO POR CENÁRIO (média ± desvio-padrão) ==={CLR_RESET}")

    def _fmt(stat_data: Any, unit: str = "") -> str:
        if isinstance(stat_data, dict):
            m = stat_data.get("mean", 0.0)
            s = stat_data.get("std", 0.0)
            u = f" {unit}" if unit else ""
            return f"{m:.2f} ± {s:.2f}{u}"
        val = float(stat_data) if stat_data is not None else 0.0
        u = f" {unit}" if unit else ""
        return f"{val:.2f}{u}"

    for scenario, data in summary.scenarios.items():
        output_lines.append(
            f"\n{CLR_BOLD}{CLR_CYAN}▶ Cenário: {scenario}{CLR_RESET} "
            f"(Robôs: {data['robot_count']} | Repetições N: {data['episodes']})"
        )
        
        # Sucesso e Falhas (Taxas em %)
        output_lines.append(f"  • Taxa de Sucesso:            {data['success_rate']*100:.2f}%")
        output_lines.append(f"  • Incidentes de Congelamento: {data['freeze_incident_rate']*100:.2f}%")
        
        # Colisões
        output_lines.append(f"  • Colisões por Robô:          {_fmt(data.get('collisions_per_robot'))}")
        output_lines.append(
            f"  • Colisões Totais (Episódio):  {_fmt(data.get('collisions_total'))} "
            f"(Entre Robôs: {data['mean_collisions_robot']:.2f} | Estáticas: {data['mean_collisions_static']:.2f} | Dinâmicas: {data['mean_collisions_dynamic']:.2f})"
        )
        
        # Desempenho Espaço-Temporal (Com Média ± Desvio-Padrão)
        output_lines.append(f"  • Tempo Médio de Chegada:     {_fmt(data.get('arrival_time'), 's')}")
        output_lines.append(f"  • Tempo de Conclusão (Make):  {_fmt(data.get('time_to_completion'), 's')}")
        output_lines.append(f"  • Distância Média por Robô:   {_fmt(data.get('distance_per_robot'), 'm')}")
        output_lines.append(f"  • Velocidade Média do Robô:   {_fmt(data.get('speed'), 'm/s')}")
        output_lines.append(f"  • Clearance Mínimo Sistema:   {_fmt(data.get('min_clearance_system'), 'm')}")
        
        # Métricas Computacionais e Cinemáticas
        output_lines.append(f"  • Tempo Congelamento/Robô:    {_fmt(data.get('freeze_time_per_robot'), 's')}")
        output_lines.append(f"  • Taxa Violação Cinemática:   {data['kinematic_violation_rate']*100:.2f}%")
        output_lines.append(
            f"  • Tempo de Decisão (CPU):     Mediana = {data['decision_time_ms']['median']:.2f} ms | "
            f"P95 = {data['decision_time_ms']['p95']:.2f} ms"
        )

    return "\n".join(output_lines)


def export_to_csv(summary: BenchmarkSummary, output_json_path: Path) -> None:
    """Gera arquivos CSV detalhados incluindo as colunas de Média e Desvio-Padrão."""
    base_path = output_json_path.parent / output_json_path.stem

    def _get_stat(data_dict: dict[str, Any], key: str) -> tuple[float, float]:
        val = data_dict.get(key, {})
        if isinstance(val, dict):
            return float(val.get("mean", 0.0)), float(val.get("std", 0.0))
        return float(val) if val is not None else 0.0, 0.0

    # 1. CSV Agregado por Cenário
    scenario_csv = base_path.with_name(f"{base_path.name}_scenarios.csv")
    scen_fields = [
        "scenario", "episodes", "robot_count", "success_rate",
        "collisions_per_robot_mean", "collisions_per_robot_std",
        "collisions_total_mean", "collisions_total_std",
        "mean_collisions_robot", "mean_collisions_static", "mean_collisions_dynamic",
        "arrival_time_mean", "arrival_time_std",
        "time_to_completion_mean", "time_to_completion_std",
        "min_clearance_system_mean", "min_clearance_system_std",
        "distance_per_robot_mean", "distance_per_robot_std",
        "speed_mean", "speed_std",
        "kinematic_violation_rate", "decision_median_ms", "decision_p95_ms"
    ]
    with open(scenario_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scen_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            c_p_r_m, c_p_r_s = _get_stat(data, "collisions_per_robot")
            c_t_m, c_t_s = _get_stat(data, "collisions_total")
            arr_m, arr_s = _get_stat(data, "arrival_time")
            ttc_m, ttc_s = _get_stat(data, "time_to_completion")
            clr_m, clr_s = _get_stat(data, "min_clearance_system")
            dst_m, dst_s = _get_stat(data, "distance_per_robot")
            spd_m, spd_s = _get_stat(data, "speed")

            writer.writerow({
                "scenario": scenario_name,
                "episodes": data["episodes"],
                "robot_count": data["robot_count"],
                "success_rate": data["success_rate"],
                "collisions_per_robot_mean": c_p_r_m,
                "collisions_per_robot_std": c_p_r_s,
                "collisions_total_mean": c_t_m,
                "collisions_total_std": c_t_s,
                "mean_collisions_robot": data["mean_collisions_robot"],
                "mean_collisions_static": data["mean_collisions_static"],
                "mean_collisions_dynamic": data["mean_collisions_dynamic"],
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
                "kinematic_violation_rate": data["kinematic_violation_rate"],
                "decision_median_ms": data["decision_time_ms"]["median"],
                "decision_p95_ms": data["decision_time_ms"]["p95"],
            })

    # 2. CSV Detalhado por Episódio
    episodes_csv = base_path.with_name(f"{base_path.name}_episodes.csv")
    ep_fields = [
        "scenario", "seed", "steps", "duration", "success", "freeze_incident",
        "collisions_total", "collisions_robot", "collisions_static", "collisions_dynamic",
        "kinematic_violations", "min_clearance", "mean_arrival_time",
        "time_to_completion", "mean_distance_travelled", "mean_speed",
        "decision_median_ms", "decision_p95_ms"
    ]
    with open(episodes_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ep_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            for ep in data["episode_results"]:
                writer.writerow({
                    "scenario": scenario_name,
                    "seed": ep["seed"],
                    "steps": ep["steps"],
                    "duration": ep["duration"],
                    "success": ep["success"],
                    "freeze_incident": ep["freeze_incident"],
                    "collisions_total": ep["collisions_total"],
                    "collisions_robot": sum(r["collisions_robot"] for r in ep["robots"]),
                    "collisions_static": sum(r["collisions_static"] for r in ep["robots"]),
                    "collisions_dynamic": ep["collisions_dynamic"],
                    "kinematic_violations": ep["kinematic_violations"],
                    "min_clearance": ep["min_clearance"],
                    "mean_arrival_time": ep["mean_arrival_time"],
                    "time_to_completion": ep["time_to_completion"],
                    "mean_distance_travelled": ep["mean_distance_travelled"],
                    "mean_speed": ep.get("mean_speed", 0.0),
                    "decision_median_ms": ep["decision_times_ms"]["median"],
                    "decision_p95_ms": ep["decision_times_ms"]["p95"],
                })

def export_to_csv(summary: BenchmarkSummary, output_json_path: Path) -> None:
    """Gera arquivos CSV detalhados a partir da estrutura de sumário."""
    base_path = output_json_path.parent / output_json_path.stem

    # 1. CSV Agregado por Cenário
    scenario_csv = base_path.with_name(f"{base_path.name}_scenarios.csv")
    scen_fields = [
        "scenario", "episodes", "robot_count", "success_rate",
        "mean_collisions_total", "collisions_per_robot_mean", "collisions_per_robot_std",
        "mean_collisions_robot", "mean_collisions_static", "mean_collisions_dynamic",
        "mean_arrival_time", "mean_time_to_completion", "mean_min_clearance_system",
        "mean_distance_per_robot", "mean_speed", "kinematic_violation_rate",
        "decision_median_ms", "decision_p95_ms"
    ]
    with open(scenario_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scen_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            col_p_robot = data.get("collisions_per_robot", {})
            writer.writerow({
                "scenario": scenario_name,
                "episodes": data["episodes"],
                "robot_count": data["robot_count"],
                "success_rate": data["success_rate"],
                "mean_collisions_total": data["mean_collisions_total"],
                "collisions_per_robot_mean": col_p_robot.get("mean", 0.0),
                "collisions_per_robot_std": col_p_robot.get("std", 0.0),
                "mean_collisions_robot": data["mean_collisions_robot"],
                "mean_collisions_static": data["mean_collisions_static"],
                "mean_collisions_dynamic": data["mean_collisions_dynamic"],
                "mean_arrival_time": data["mean_arrival_time"],
                "mean_time_to_completion": data["mean_time_to_completion"],
                "mean_min_clearance_system": data["mean_min_clearance_system"],
                "mean_distance_per_robot": data["mean_distance_per_robot"],
                "mean_speed": data.get("mean_speed", 0.0),
                "kinematic_violation_rate": data["kinematic_violation_rate"],
                "decision_median_ms": data["decision_time_ms"]["median"],
                "decision_p95_ms": data["decision_time_ms"]["p95"],
            })

    # 2. CSV Detalhado por Episódio
    episodes_csv = base_path.with_name(f"{base_path.name}_episodes.csv")
    ep_fields = [
        "scenario", "seed", "steps", "duration", "success", "freeze_incident",
        "collisions_total", "collisions_robot", "collisions_static", "collisions_dynamic",
        "kinematic_violations", "min_clearance", "mean_arrival_time",
        "time_to_completion", "mean_distance_travelled", "mean_speed",
        "decision_median_ms", "decision_p95_ms"
    ]
    with open(episodes_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ep_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            for ep in data["episode_results"]:
                writer.writerow({
                    "scenario": scenario_name,
                    "seed": ep["seed"],
                    "steps": ep["steps"],
                    "duration": ep["duration"],
                    "success": ep["success"],
                    "freeze_incident": ep["freeze_incident"],
                    "collisions_total": ep["collisions_total"],
                    "collisions_robot": sum(r["collisions_robot"] for r in ep["robots"]),
                    "collisions_static": sum(r["collisions_static"] for r in ep["robots"]),
                    "collisions_dynamic": ep["collisions_dynamic"],
                    "kinematic_violations": ep["kinematic_violations"],
                    "min_clearance": ep["min_clearance"],
                    "mean_arrival_time": ep["mean_arrival_time"],
                    "time_to_completion": ep["time_to_completion"],
                    "mean_distance_travelled": ep["mean_distance_travelled"],
                    "mean_speed": ep.get("mean_speed", 0.0),
                    "decision_median_ms": ep["decision_times_ms"]["median"],
                    "decision_p95_ms": ep["decision_times_ms"]["p95"],
                })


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

        start_benchmark_time = perf_counter()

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

                    total_time = perf_counter() - start_benchmark_time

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
                        total_time=total_time,
                    )

                    if self.config.output_path is not None:
                        output_path = Path(self.config.output_path).expanduser()
                        if not output_path.is_absolute():
                            output_path = ROOT_DIR / output_path
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        
                        output_path.write_text(summary.to_json() + "\n", encoding="utf-8")
                        export_to_csv(summary, output_path)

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
            stop_on_collision=self.config.stop_on_collision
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
    parser.add_argument("--output", type=Path, default=None, help="Caminho personalizado para os arquivos de saída.")
    parser.add_argument("--stop-on-collision",
                        action="store_true",
                        help="Encerra o episódio na primeira colisão. Se omitido roda até a conclusão ou steps>maximo")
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
            stop_on_collision=args.stop_on_collision
        )
    except ValueError as exc:
        parser.error(str(exc))


def main() -> None:
    config = _parse_args()
    summary = BenchmarkRunner(config).run()
    print(format_summary_table(summary))


if __name__ == "__main__":
    main()