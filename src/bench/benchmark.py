"""Run registered navigation methods across IR-Sim scenarios and report metrics."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import asdict, dataclass, field
import hashlib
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
# Aceita "envN", "H_envN", "NH_envN", "NO_envN", "NO_NH_envN" (N em 1..6)
SCENARIO_PATTERN = re.compile(r"^(?:NO_)?(?:H_|NH_)?env([1-6])$")
DEFAULT_SCENARIOS = (
    "env1",
    "H_env2",
    "NH_env2",
    "NO_NH_env2",
    "NO_env2",
    "H_env3",
    "NH_env3",
    "H_env4",
    "NH_env4",
    "H_env5",
    "NH_env5",
    "env6",
)
HOLONOMIC_METHODS = {"orca", "rvo", "vo", "avocado"}
NON_HOLONOMIC_METHODS = {"sorca", "nhorca", "dwa"}
# Métodos baseados em redes neurais: só estes usam --device (CPU/GPU).
DRL_METHODS = {"hpstn", "rlrvo", "rlraw"}
# Inferências descartadas antes de medir o tempo de decisão (aquecimento).
WARMUP_STEPS = 5

_SEED_MODULUS = 2**31 - 1  # mantém compatibilidade com numpy/IR-Sim


@dataclass
class BenchmarkConfig:
    method: str = "hpstn"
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

        self._validate_device()
        # Sufixo do dispositivo no nome dos resultados: CPU e GPU não se sobrescrevem.
        device_tag = "" if self.device == "cpu" else f"_{self.device.replace(':', '')}"
        if self.output_path is None:
            self.output_path = Path(
                f"output_dir/BENCHMARK/{self.method}/results_{self.method}{device_tag}.json"
            )
        else:
            output_path = Path(self.output_path)
            suffix = output_path.suffix or ".json"
            stem = output_path.stem
            if f"_{self.method}" not in f"_{stem.lower()}":
                stem = f"{stem}_{self.method}"
            if device_tag and device_tag not in stem.lower():
                stem = f"{stem}{device_tag}"
            self.output_path = output_path.with_name(f"{stem}{suffix}")

    def _validate_device(self) -> None:
        """Normaliza e valida --device (falha cedo, sem fallback silencioso)."""
        self.device = str(self.device).strip().lower()
        if self.device != "cpu" and not (
            self.device == "cuda"
            or (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'.")
        if self.device == "cpu":
            return
        if self.method not in DRL_METHODS:
            raise ValueError(
                f"--device {self.device} só se aplica aos métodos DRL "
                f"({', '.join(sorted(DRL_METHODS))}); '{self.method}' roda sempre em CPU."
            )
        import torch  # carregado só quando GPU é pedida

        if not torch.cuda.is_available():
            raise ValueError(
                f"--device {self.device} solicitado, mas CUDA não está disponível."
            )
        if ":" in self.device and int(self.device.split(":")[1]) >= torch.cuda.device_count():
            raise ValueError(
                f"{self.device} inexistente: há {torch.cuda.device_count()} GPU(s) visível(is)."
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
        return ("NO_env2", "H_env2", "H_env3", "H_env4", "H_env5")
    if normalized == "hpstn" or normalized == "dwa" or normalized == "nhorca" or normalized == "rlrvo" or normalized == "rlraw":
        return ("NO_NH_env2", "NH_env2", "NH_env3", "NH_env4", "NH_env5")
    if normalized in NON_HOLONOMIC_METHODS:
        return ("NO_NH_env2", "NH_env2", "NH_env3", "NH_env4", "NH_env5")
    return DEFAULT_SCENARIOS


def _scenario_first_seed(base_seed: int, scenario: str) -> int:
    """Deriva uma seed determinística a partir do nome do cenário.

    Assim, rodar `--scenarios env3` ou `--scenarios env2 env3` produz as
    mesmas seeds para o `env3` — o resultado de um cenário não depende
    da posição dele na lista de entrada.
    """
    digest = hashlib.blake2b(scenario.encode("utf-8"), digest_size=4).digest()
    offset = int.from_bytes(digest, "big") % _SEED_MODULUS
    return (base_seed + offset) % _SEED_MODULUS


def _calc_stats(episodes: list[dict[str, Any]], fn: Any) -> tuple[float, float]:
    """Calcula média e desvio-padrão amostral de forma segura a partir dos episódios."""
    vals = [float(v) for ep in episodes if (v := fn(ep)) is not None and np.isfinite(v)]
    if not vals:
        return 0.0, 0.0
    m = float(np.mean(vals))
    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return m, s


def _fmt_optional_ms(value: Any) -> str:
    """Formata um valor opcional em ms (usado para mediana/p95, que podem ser None)."""
    if value is None:
        return "N/D"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "N/D"


def _robot_count(metrics: dict[str, Any], episodes: list[dict[str, Any]]) -> int:
    """Fallback unificado de contagem de robôs (antes divergia entre tabela e CSV)."""
    count = metrics.get("robot_count")
    if count is not None:
        return int(count)
    if episodes:
        return len(episodes[0].get("robots", [])) or 1
    return 1


def format_summary_table(summary: BenchmarkSummary) -> str:
    """Gera a tabela resumida e o detalhamento completo com média ± desvio-padrão."""

    columns = (
        ("Sucesso Ep. (%)", lambda ep: float(ep["success"]) * 100.0, False),
        (
            "Sucesso Ind. (%)",
            lambda ep: float(ep.get("individual_success_rate", 0.0)) * 100.0,
            True,
        ),
        (
            "Col./Robô",
            lambda ep: sum(r["collisions_total"] for r in ep["robots"]) / len(ep["robots"])
            if ep["robots"]
            else 0.0,
            True,
        ),
        ("Tempo Médio (s)", lambda ep: ep["mean_arrival_time"], True),
        ("Clearance Mín. (m)", lambda ep: ep["min_clearance"], True),
        ("Vel. Robô (m/s)", lambda ep: ep["mean_speed"], True),
    )
    headers = ("Cenário", "Robôs", "Episódios", *(col[0] for col in columns))
    rows = []
    device_label = str(summary.config.get("device", "cpu")).upper()

    for scenario, metrics in summary.scenarios.items():
        episodes = metrics.get("episode_results", [])
        robot_count = str(_robot_count(metrics, episodes))
        n_count = str(metrics.get("episodes", len(episodes)))
        values = [robot_count, n_count]

        for _, value_fn, show_std in columns:
            vals = [float(v) for ep in episodes if (v := value_fn(ep)) is not None and np.isfinite(v)]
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
        f"\n{CLR_BOLD}{CLR_BLUE}=== RESUMO DO BENCHMARK — Método: {summary.method.upper()} | Dispositivo: {device_label} | Tempo Total: {time_str} ==={CLR_RESET}",
        separator,
        format_row(headers),
        separator,
        *(format_row(row) for row in rows),
        separator,
    ]

    output_lines.append(
        f"\n{CLR_BOLD}{CLR_YELLOW}=== DETALHAMENTO COMPLETO POR CENÁRIO (média ± desvio-padrão) ==={CLR_RESET}"
    )

    def _fmt(m: float, s: float, unit: str = "") -> str:
        u = f" {unit}" if unit else ""
        return f"{m:.2f} ± {s:.2f}{u}"

    for scenario, data in summary.scenarios.items():
        episodes = data.get("episode_results", [])
        robot_count = _robot_count(data, episodes)

        ind_succ_m, ind_succ_s = _calc_stats(
            episodes, lambda ep: float(ep.get("individual_success_rate", 0.0)) * 100.0
        )
        succ_rob_m, succ_rob_s = _calc_stats(
            episodes, lambda ep: float(ep.get("successful_robots", 0))
        )
        col_p_r_m, col_p_r_s = _calc_stats(
            episodes,
            lambda ep: sum(r["collisions_total"] for r in ep["robots"]) / robot_count
            if robot_count
            else 0.0,
        )
        col_tot_m, col_tot_s = _calc_stats(episodes, lambda ep: ep["collisions_total"])
        arr_m, arr_s = _calc_stats(episodes, lambda ep: ep["mean_arrival_time"])
        ttc_m, ttc_s = _calc_stats(episodes, lambda ep: ep["time_to_completion"])
        dst_m, dst_s = _calc_stats(episodes, lambda ep: ep["mean_distance_travelled"])
        spd_m, spd_s = _calc_stats(episodes, lambda ep: ep["mean_speed"])
        clr_m, clr_s = _calc_stats(episodes, lambda ep: ep["min_clearance"])
        frz_m, frz_s = _calc_stats(episodes, lambda ep: ep["mean_freeze_time_per_robot"])

        decision = data.get("decision_time_ms") or {}
        median_ms = _fmt_optional_ms(decision.get("median"))
        p95_ms = _fmt_optional_ms(decision.get("p95"))
        success_rate = float(data.get("success_rate") or 0.0) * 100.0
        freeze_rate = float(data.get("freeze_incident_rate") or 0.0) * 100.0
        kin_rate = float(data.get("kinematic_violation_rate") or 0.0) * 100.0

        output_lines.append(
            f"\n{CLR_BOLD}{CLR_CYAN}▶ Cenário: {scenario}{CLR_RESET} "
            f"(Robôs: {robot_count} | Repetições N: {data.get('episodes', len(episodes))})"
        )
        output_lines.append(f"  • Taxa de Sucesso (Episódio): {success_rate:.2f}%")
        output_lines.append(
            f"  • Taxa de Sucesso Individual: {_fmt(ind_succ_m, ind_succ_s, '%')} "
            f"({succ_rob_m:.2f} ± {succ_rob_s:.2f} de {robot_count} robôs)"
        )
        output_lines.append(f"  • Incidentes de Congelamento: {freeze_rate:.2f}%")
        output_lines.append(f"  • Colisões por Robô:          {_fmt(col_p_r_m, col_p_r_s)}")
        output_lines.append(
            f"  • Colisões Totais (Episódio):  {_fmt(col_tot_m, col_tot_s)} "
            f"(Entre Robôs: {data.get('mean_collisions_robot', 0.0):.2f} | "
            f"Estáticas: {data.get('mean_collisions_static', 0.0):.2f} | "
            f"Dinâmicas: {data.get('mean_collisions_dynamic', 0.0):.2f})"
        )
        output_lines.append(f"  • Tempo Médio de Chegada:     {_fmt(arr_m, arr_s, 's')}")
        output_lines.append(f"  • Tempo de Conclusão (Make):  {_fmt(ttc_m, ttc_s, 's')}")
        output_lines.append(f"  • Distância Média por Robô:   {_fmt(dst_m, dst_s, 'm')}")
        output_lines.append(f"  • Velocidade Média do Robô:   {_fmt(spd_m, spd_s, 'm/s')}")
        output_lines.append(f"  • Clearance Mínimo Sistema:   {_fmt(clr_m, clr_s, 'm')}")
        output_lines.append(f"  • Tempo Congelamento/Robô:    {_fmt(frz_m, frz_s, 's')}")
        output_lines.append(f"  • Taxa Violação Cinemática:   {kin_rate:.2f}%")
        output_lines.append(
            f"  • Tempo de Decisão ({device_label}):  Mediana = {median_ms} ms | "
            f"P95 = {p95_ms} ms"
        )

    return "\n".join(output_lines)


def export_to_csv(summary: BenchmarkSummary, output_json_path: Path) -> None:
    """Gera arquivos CSV detalhados de forma segura a partir dos dados do sumário."""
    stem = output_json_path.stem
    if f"_{summary.method}" not in f"_{stem.lower()}":
        stem = f"{stem}_{summary.method}"
    base_path = output_json_path.parent / stem

    scenario_csv = base_path.with_name(f"{base_path.name}_resumo.csv")
    scen_fields = [
        "scenario", "episodes", "robot_count", "success_rate",
        "individual_success_rate_mean", "individual_success_rate_std",
        "successful_robots_mean", "successful_robots_std",
        "collisions_per_robot_mean", "collisions_per_robot_std",
        "collisions_total_mean", "collisions_total_std",
        "mean_collisions_robot", "mean_collisions_static", "mean_collisions_dynamic",
        "arrival_time_mean", "arrival_time_std",
        "time_to_completion_mean", "time_to_completion_std",
        "min_clearance_system_mean", "min_clearance_system_std",
        "distance_per_robot_mean", "distance_per_robot_std",
        "speed_mean", "speed_std",
        "kinematic_violation_rate", "decision_median_ms", "decision_p95_ms",
    ]
    with open(scenario_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scen_fields)
        writer.writeheader()
        for scenario_name, data in summary.scenarios.items():
            episodes = data.get("episode_results", [])
            robot_count = _robot_count(data, episodes)

            ind_m, ind_s = _calc_stats(
                episodes, lambda ep: float(ep.get("individual_success_rate", 0.0))
            )
            srob_m, srob_s = _calc_stats(
                episodes, lambda ep: float(ep.get("successful_robots", 0))
            )
            c_p_r_m, c_p_r_s = _calc_stats(
                episodes,
                lambda ep: sum(r["collisions_total"] for r in ep["robots"]) / robot_count
                if robot_count
                else 0.0,
            )
            c_t_m, c_t_s = _calc_stats(episodes, lambda ep: ep["collisions_total"])
            arr_m, arr_s = _calc_stats(episodes, lambda ep: ep["mean_arrival_time"])
            ttc_m, ttc_s = _calc_stats(episodes, lambda ep: ep["time_to_completion"])
            clr_m, clr_s = _calc_stats(episodes, lambda ep: ep["min_clearance"])
            dst_m, dst_s = _calc_stats(episodes, lambda ep: ep["mean_distance_travelled"])
            spd_m, spd_s = _calc_stats(episodes, lambda ep: ep["mean_speed"])

            decision = data.get("decision_time_ms") or {}
            writer.writerow({
                "scenario": scenario_name,
                "episodes": data.get("episodes", 0),
                "robot_count": robot_count,
                "success_rate": data.get("success_rate", 0.0),
                "individual_success_rate_mean": ind_m,
                "individual_success_rate_std": ind_s,
                "successful_robots_mean": srob_m,
                "successful_robots_std": srob_s,
                "collisions_per_robot_mean": c_p_r_m,
                "collisions_per_robot_std": c_p_r_s,
                "collisions_total_mean": c_t_m,
                "collisions_total_std": c_t_s,
                "mean_collisions_robot": data.get("mean_collisions_robot", 0.0),
                "mean_collisions_static": data.get("mean_collisions_static", 0.0),
                "mean_collisions_dynamic": data.get("mean_collisions_dynamic", 0.0),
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
                "kinematic_violation_rate": data.get("kinematic_violation_rate", 0.0),
                "decision_median_ms": decision.get("median"),
                "decision_p95_ms": decision.get("p95"),
            })

    episodes_csv = base_path.with_name(f"{base_path.name}_completo.csv")
    ep_fields = [
        "scenario", "seed", "steps", "duration", "success",
        "successful_robots", "individual_success_rate", "freeze_incident",
        "collisions_total", "collisions_robot", "collisions_static", "collisions_dynamic",
        "kinematic_violations", "min_clearance", "mean_arrival_time",
        "time_to_completion", "mean_distance_travelled", "mean_speed",
        "decision_median_ms", "decision_p95_ms",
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
                    "individual_success_rate": ep.get("individual_success_rate", 0.0),
                    "freeze_incident": ep.get("freeze_incident", False),
                    "collisions_total": ep.get("collisions_total", 0),
                    "collisions_robot": sum(
                        r.get("collisions_robot", 0) for r in ep.get("robots", [])
                    ),
                    "collisions_static": sum(
                        r.get("collisions_static", 0) for r in ep.get("robots", [])
                    ),
                    "collisions_dynamic": ep.get("collisions_dynamic", 0),
                    "kinematic_violations": ep.get("kinematic_violations", 0),
                    "min_clearance": ep.get("min_clearance"),
                    "mean_arrival_time": ep.get("mean_arrival_time", 0.0),
                    "time_to_completion": ep.get("time_to_completion", 0.0),
                    "mean_distance_travelled": ep.get("mean_distance_travelled", 0.0),
                    "mean_speed": ep.get("mean_speed", 0.0),
                    "decision_median_ms": decision.get("median"),
                    "decision_p95_ms": decision.get("p95"),
                })


def _sync_device(device: str) -> None:
    """Espera a GPU terminar (chamadas CUDA são assíncronas); no-op em CPU."""
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(torch.device(device))


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.episodes: list[EpisodeMetrics] = []
        # Cache do HPSTN: carregado uma única vez por execução (antes era por cenário).
        self._hpstn_policy = None
        self._hpstn_observation_adapter = None
        self._hpstn_reward_function = None
        # Cache do RL-RAW: política + adaptador de observação (uma vez por execução).
        self._rlraw_policy = None
        self._rlraw_observation_adapter = None

    # ---------- HPSTN caching ----------
    def _load_hpstn(self) -> tuple[Any, Any, Any]:
        if self._hpstn_policy is None:
            from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
            from src.nn.hpstn.hpstn_reward import hpstn_reward_function
            from src.nn.hpstn.hpstn_runner import HPSTNPolicy

            self._hpstn_policy = HPSTNPolicy(
                self.config.checkpoint or "O_HPSTN",
                device=self.config.device,
            )
            self._hpstn_observation_adapter = HPSTNObservationAdapter(
                observation_radius=float(self._hpstn_policy.config["observation_radius"]),
                max_obstacles=int(self._hpstn_policy.config["max_obstacles"]),
                max_neighbors=int(self._hpstn_policy.config["max_neighbors"]),
            )
            self._hpstn_reward_function = hpstn_reward_function
        return (
            self._hpstn_policy,
            self._hpstn_observation_adapter,
            self._hpstn_reward_function,
        )

    # ---------- RL-RAW caching ----------
    def _load_rlraw(self) -> tuple[Any, Any]:
        if self._rlraw_policy is None:
            from src.nn.rlraw.rl_raw_observation import RLRAWObservationAdapter
            from src.nn.rlraw.rl_raw_policy import RLRAWConfig, RLRAWPolicy

            config = RLRAWConfig(arrival_threshold=self.config.goal_tolerance)
            self._rlraw_policy = RLRAWPolicy(
                self.config.checkpoint or "stage2",
                config=config,
                device=self.config.device,
            )
            self._rlraw_observation_adapter = RLRAWObservationAdapter(
                num_beams=config.num_beams,
                history=config.laser_hist,
                fov=config.fov,
                max_range=config.max_range,
            )
        return self._rlraw_policy, self._rlraw_observation_adapter

    def run(self) -> BenchmarkSummary:
        self.episodes.clear()
        grouped: dict[str, list[EpisodeMetrics]] = {}
        scenarios = self.config.scenarios
        if scenarios is None:
            raise RuntimeError("Benchmark scenarios were not initialized.")
        progress = _ProgressBar(len(scenarios) * self.config.episodes, sys.stderr)

        start_benchmark_time = perf_counter()

        try:
            progress.start()
            with open(os.devnull, "w", encoding="utf-8") as quiet_output:
                with redirect_stdout(quiet_output), redirect_stderr(quiet_output):
                    for scenario in scenarios:
                        environment_path = resolve_scenario(scenario)
                        scenario_episodes = self._run_scenario(
                            scenario, environment_path, progress,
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
                        output_path.write_text(
                            summary.to_json() + "\n", encoding="utf-8"
                        )
                        export_to_csv(summary, output_path)

            return summary
        finally:
            progress.finish()

    def _run_scenario(
        self,
        scenario: str,
        environment_path: Path,
        progress: _ProgressBar,
    ) -> list[EpisodeMetrics]:
        # Seed determinística por cenário (não depende de posição).
        first_seed = _scenario_first_seed(self.config.seed, scenario)

        nn_policy = None
        nn_observation_adapter = None
        reward_function = None
        if self.config.method == "hpstn":
            nn_policy, nn_observation_adapter, reward_function = self._load_hpstn()
        elif self.config.method == "rlraw":
            nn_policy, nn_observation_adapter = self._load_rlraw()

        env = IRSimGymEnv(
            environment_path,
            render_mode="human" if self.config.render else None,
            render_interval=self.config.render_interval,
            max_episode_steps=self.config.max_steps,
            arrival_threshold=self.config.goal_tolerance,
            seed=first_seed,
            reward_function=reward_function or default_reward_function,
            observation_adapter=nn_observation_adapter,
            stop_on_collision=self.config.stop_on_collision,
        )
        controller = None
        try:
            options = {
                **self.config.controller_options,
                "checkpoint": self.config.checkpoint,
                "arrival_threshold": self.config.goal_tolerance,
                "device": self.config.device,
            }
            if nn_policy is not None:
                options["policy"] = nn_policy
            episodes = []
            for episode_index in range(self.config.episodes):
                seed = (first_seed + episode_index) % _SEED_MODULUS
                observation, _ = env.reset(seed=seed)
                if controller is None:
                    controller = create_controller(self.config.method, env, options)
                controller.reset()
                if episode_index == 0 and self.config.method in DRL_METHODS:
                    # Aquecimento (CPU e GPU): inferências descartadas, fora da
                    # medição. Não chama env.step, então não altera a simulação.
                    for _ in range(WARMUP_STEPS):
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
                for step in range(self.config.max_steps):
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
            # envN / H_envN / NH_envN / NO_envN / NO_NH_envN -> cenarioN/<nome>.yaml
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


def _parse_args() -> list[BenchmarkConfig]:
    parser = argparse.ArgumentParser(description=__doc__)
    method_group = parser.add_mutually_exclusive_group()
    method_group.add_argument(
        "--method",
        choices=available_methods(),
        default=None,
        help="Executa o benchmark para um único método (default: hpstn).",
    )
    method_group.add_argument(
        "--many-methods",
        nargs="+",
        choices=available_methods(),
        default=None,
        help="Executa o benchmark em sequência para múltiplos métodos (ex.: --many-methods rlrvo nhorca dwa).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help=(
            "Scenario shortcuts (env1, H_env2..H_env5, NH_env2..NH_env5, "
            "NO_env2, NO_NH_env2, env6) or YAML paths."
        ),
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run for each selected scenario (default: 10).",
    )
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-tolerance", type=float, default=0.2)
    parser.add_argument("--velocity-epsilon", type=float, default=0.01)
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
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "Dispositivo dos modelos DRL (hpstn, rlrvo): cpu, cuda ou cuda:N \n"
            "(default: cpu)."
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Caminho personalizado para os arquivos de saída.",
    )
    parser.add_argument(
        "--stop-on-collision",
        action="store_true",
        help=(
            "Encerra o episódio na primeira colisão. Se omitido, roda até "
            "a conclusão ou steps>maximo."
        ),
    )
    args = parser.parse_args()

    raw_methods = args.many_methods if args.many_methods else [args.method or "hpstn"]
    # Remove duplicatas preservando a ordem informada na CLI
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
                    acceleration_limits=(
                        tuple(args.acceleration_limits)
                        if args.acceleration_limits is not None
                        else None
                    ),
                    render=args.render,
                    checkpoint=args.checkpoint,
                    device=args.device,
                    output_path=args.output,
                    stop_on_collision=args.stop_on_collision,
                )
            )
    except ValueError as exc:
        parser.error(str(exc))

    return configs


def main() -> None:
    configs = _parse_args()
    total_methods = len(configs)
    for idx, config in enumerate(configs, start=1):
        if total_methods > 1:
            print(
                f"\n{CLR_BOLD}{CLR_CYAN}>>> [{idx}/{total_methods}] Iniciando método: "
                f"{config.method.upper()}{CLR_RESET}"
            )
        summary = BenchmarkRunner(config).run()
        print(format_summary_table(summary))


if __name__ == "__main__":
    main()