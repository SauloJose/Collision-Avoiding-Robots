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
import warnings
from typing import Any, TextIO
from datetime import datetime

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.controllers import (
    PERCEPTION_WIRED,
    available_methods,
    create_controller,
)
from src.bench.metrics import (
    EpisodeMetrics,
    MetricCollector,
    summarize_episodes,
)
from src.bench.perception import (
    DEFAULT_VEL_ALPHA,
    PerceptionConfig,
    PerceptionNoise,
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

# Níveis de ruído do lidar disponíveis (sufixo do nome do cenário: <base>_<nível>).
NOISE_LEVELS = ("low", "medium", "high")
_NOISE_SUFFIX_RE = re.compile(r"_(?:" + "|".join(NOISE_LEVELS) + r")$")

# Aceita "envN", "H_envN", "NH_envN", "NO_envN", "NO_H_envN", "NO_NH_envN" (N em 1..6);
# "C_env1" / "NO_C_env1" (cenário 1: todos círculos, cinemática mista, com / sem objetos);
# "COR_env1" / "NO_COR_env1" (cenário 1: corredor do env3, cinemática e geometria mistas,
# com / sem paredes);
# "H_R<n>_env0" / "NH_R<n>_env0" (circular com objetos, n robôs, só omni / só diferencial) e
# "NO_H_R<n>_env0" / "NO_NH_R<n>_env0" (o mesmo, sem objetos).
# Todos opcionalmente seguidos de "_low", "_medium" ou "_high" (ex.: "NH_env5_high").
SCENARIO_PATTERN = re.compile(
    r"^(?:"
    r"(?:NO_)?(?:H_|NH_)?env([1-6])"  # grupo 1: família envN clássica
    r"|(?:NO_)?(?:C|COR)_env(1)"  # grupo 2: cenário 1 (círculos mistos / corredor misto)
    r"|(?:NO_)?(?:H_|NH_)R\d+_env(0)"  # grupo 3: circulares do cenário 0
    r")(?:_(?:" + "|".join(NOISE_LEVELS) + r"))?$"
)


def _env_number(match: re.Match[str]) -> int:
    """Número do ambiente (0-6) de um nome que casou com SCENARIO_PATTERN."""
    return int(next(g for g in match.groups() if g))


def _noisy(base: str) -> tuple[str, ...]:
    """Variantes com ruído de um cenário base: H_env5 -> H_env5_low/medium/high."""
    return tuple(f"{base}_{level}" for level in NOISE_LEVELS)


# Cenário 0: circular, robôs homogêneos, variando o nº de robôs (6, 8, 10, 14),
# sem objetos (prefixo NO_) e com objetos.
# Cenário 1: 14 robôs fixos em círculo (mesmos estados e metas); 3 tipos de heterogeneidade,
# cada um com objetos e sem objetos (prefixo NO_). Os objetos são os mesmos do env1.
#   (a) mesma cinemática, geometrias diferentes: H_env1 (só omni), NH_env1 (só diferencial);
#   (b) mesma geometria (só círculos), cinemáticas diferentes: C_env1;
#   (c) cinemáticas e geometrias diferentes: env1.
# Sem objetos: NO_H_env1, NO_NH_env1, NO_C_env1, NO_env1.
# Corredor (layout do env3, 8 robôs em 4 faixas frente a frente, cinemática e geometria
# mistas; em cada faixa o par difere nas duas): COR_env1 (com paredes), NO_COR_env1 (sem).
ENV0_ROBOT_COUNTS = (6, 8, 10, 14)


def _circular_env0(prefix: str) -> tuple[str, ...]:
    """Cenário 0 de um tipo de cinemática ('H' ou 'NH'): sem objetos e com objetos."""
    return (
        *(f"NO_{prefix}_R{n}_env0" for n in ENV0_ROBOT_COUNTS),
        *(f"{prefix}_R{n}_env0" for n in ENV0_ROBOT_COUNTS),
    )


# Cenários de cinemática mista (variações (b) C_env1, (c) env1 e o corredor COR_env1, com e
# sem objetos): valem para qualquer método e entram na lista padrão de todos eles, logo
# são rodados tanto com --cenario 1 quanto numa rodada completa / --many-methods.
MIXED_SCENARIOS = ("NO_env1", "env1", "NO_C_env1", "C_env1", "NO_COR_env1", "COR_env1")

DEFAULT_SCENARIOS = (
    *_circular_env0("H"),
    *_circular_env0("NH"),
    *MIXED_SCENARIOS,
    "NO_H_env1",
    "H_env1",
    "NO_NH_env1",
    "NH_env1",
    "H_env2",
    "NH_env2",
    "NO_NH_env2",
    "NO_env2",
    "H_env3",
    "NH_env3",
    "H_env4",
    "NH_env4",
    "H_env5",
    *_noisy("H_env5"),
    "NH_env5",
    *_noisy("NH_env5"),
    "env6",
)
HOLONOMIC_METHODS = {"orca", "rvo", "vo", "avocado"}
NON_HOLONOMIC_METHODS = {"sorca", "nhorca", "dwa"}
# Métodos baseados em redes neurais: só estes usam --device (CPU/GPU).
DRL_METHODS = {"hpstn", "rlrvo", "rlraw"}
# Métodos que não usam LiDAR: o LiDAR não é desenhado no --render por padrão.
NO_LIDAR_METHODS = {"orca", "nhorca", "avocado", "rlrvo"}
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
    show_lidar: bool | None = None 
    # --cenario N: usa os cenários do ambiente N adequados ao tipo do método.
    cenarios: tuple[int, ...] | None = None
    # Percepção ruidosa dos métodos de nível agente (não toca no env).
    perception: bool = True
    perception_pos_std: float | None = None  # None -> padrão do nível do cenário
    perception_vel_alpha: float = DEFAULT_VEL_ALPHA
    # Adaptador de comando holonômico<->diferencial (só no cenário 1 de cinemática mista).
    mixed_adapter: bool = True

    def __post_init__(self) -> None:
        self.method = self.method.strip().lower()  
        if self.show_lidar is None:
            self.show_lidar = self.method not in NO_LIDAR_METHODS
        if self.cenarios is not None:
            if self.scenarios is not None:
                raise ValueError("Use --cenario ou --scenarios, não os dois.")
            self.cenarios = tuple(int(n) for n in self.cenarios)
            self.scenarios = scenarios_for_cenarios(self.method, self.cenarios)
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

        # Valida cedo os parâmetros de percepção (levanta ValueError se inválidos).
        PerceptionConfig(
            pos_std=self.perception_pos_std or 0.0, vel_alpha=self.perception_vel_alpha
        )
        if (
            self.perception
            and self.method not in PERCEPTION_WIRED
            and self.method != "rlraw"  # único método puramente sensorial (só LiDAR)
            and any(
                PerceptionConfig.for_scenario(s, pos_std=self.perception_pos_std).enabled
                for s in self.scenarios
            )
        ):
            warnings.warn(
                f"Percepção ruidosa ainda NÃO é aplicada ao método '{self.method}': "
                "os resultados com ruído dele usam o estado verdadeiro.",
                stacklevel=2,
            )

        self._validate_device()
        # Sufixo do dispositivo no nome dos resultados: CPU e GPU não se sobrescrevem.
        device_tag = "" if self.device == "cpu" else f"_{self.device.replace(':', '')}"
        # Rodadas parciais/alteradas não sobrescrevem a rodada completa padrão.
        run_tag = device_tag
        if self.cenarios:
            run_tag += "_cenario" + "-".join(str(n) for n in self.cenarios)
        if self.perception_pos_std is not None:
            run_tag += f"_pstd{self.perception_pos_std:g}"
        if not self.perception:
            run_tag += "_semperc"
        if not self.mixed_adapter:
            run_tag += "_semadapt"
        if self.output_path is None:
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
        return (
            *_circular_env0("H"),
            "NO_H_env1",
            "H_env1",
            *MIXED_SCENARIOS,
            "NO_env2",
            "H_env2",
            "H_env3",
            "H_env4",
            "H_env5",
            *_noisy("H_env5"),
        )
    if normalized in NON_HOLONOMIC_METHODS or normalized in DRL_METHODS:
        return (
            *_circular_env0("NH"),
            "NO_NH_env1",
            "NH_env1",
            *MIXED_SCENARIOS,
            "NO_NH_env2",
            "NH_env2",
            "NH_env3",
            "NH_env4",
            "NH_env5",
            *_noisy("NH_env5"),
        )
    return DEFAULT_SCENARIOS


def scenarios_for_cenarios(method: str, cenarios: tuple[int, ...]) -> tuple[str, ...]:
    """Cenários do(s) ambiente(s) N que valem para o tipo do método.

    Parte da lista padrão do método (holonômico: NO_env2/H_envN...; diferencial e
    DRL: NO_NH_env2/NH_envN...), então o tipo de cinemática é respeitado e as
    variantes _low/_medium/_high entram juntas. Os cenários de cinemática mista do
    cenário 1 (env1, C_env1, COR_env1 e os NO_) já fazem parte dessa lista, então
    --cenario 1 e uma rodada completa escolhem exatamente os mesmos cenários do env1.
    """
    pool = default_scenarios_for_method(method)
    selected: list[str] = []
    for n in cenarios:
        matches = [
            s
            for s in pool
            if (m := SCENARIO_PATTERN.fullmatch(s)) is not None and _env_number(m) == n
        ]
        if not matches:
            available = sorted({_env_number(m) for s in pool if (m := SCENARIO_PATTERN.fullmatch(s))})
            raise ValueError(
                f"O método '{method}' não tem cenários do ambiente {n} na lista padrão "
                f"(disponíveis: {available}). Use --scenarios para escolher o YAML."
            )
        selected.extend(matches)
    return tuple(dict.fromkeys(selected))


def _scenario_first_seed(base_seed: int, scenario: str) -> int:
    """Deriva uma seed determinística a partir do nome do cenário.

    Assim, rodar `--scenarios env3` ou `--scenarios env2 env3` produz as
    mesmas seeds para o `env3` — o resultado de um cenário não depende
    da posição dele na lista de entrada.

    O sufixo de ruído (_low/_medium/_high) é ignorado: as três variantes de um
    mesmo cenário usam a mesma sequência de seeds, o que permite comparar os
    níveis de ruído de forma pareada. Cenários sem sufixo mantêm as seeds de antes.
    """
    base_name = _NOISE_SUFFIX_RE.sub("", scenario)
    digest = hashlib.blake2b(base_name.encode("utf-8"), digest_size=4).digest()
    offset = int.from_bytes(digest, "big") % _SEED_MODULUS
    return (base_seed + offset) % _SEED_MODULUS


def _stat(data: dict[str, Any], key: str) -> tuple[float | None, float | None]:
    """(média, dp) de uma métrica já agregada por `summarize_episodes`.

    Fonte única de verdade: tabela, JSON e CSV usam os mesmos números.
    """
    stat = data.get(key) or {}
    return stat.get("mean"), stat.get("std")


def _fmt_pm(data: dict[str, Any], key: str, unit: str = "") -> str:
    """'média ± dp [unidade]' (dp na mesma unidade da média) ou 'N/D'."""
    mean, std = _stat(data, key)
    if mean is None:
        return "N/D"
    suffix = f" {unit}" if unit else ""
    return f"{mean:.2f} ± {(std or 0.0):.2f}{suffix}"


def _fmt_pct(fraction: Any) -> str:
    """Taxa (fração 0-1) -> percentual com 1 casa, sem dp. 'N/D' se ausente."""
    if fraction is None:
        return "N/D"
    return f"{float(fraction) * 100.0:.1f}"


def _pct(fraction: Any) -> float | None:
    """Fração 0-1 -> percentual (para o CSV)."""
    return None if fraction is None else float(fraction) * 100.0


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


def _kinematic_violation_lines(data: dict[str, Any], method: str) -> list[str]:
    """Linhas do relatório com as violações cinemáticas (contagem, taxa e quebra por cinemática).

    Violação = comando fora de vel_min/vel_max ou acima do limite de aceleração, medido por
    robô e por decisão (ver MetricCollector.record_commands). Em cenário de cinemática mista,
    detalha por tipo de robô e marca qual deles recebe comando adaptado.
    """
    episodes = data.get("episode_results") or []
    n_eps = int(data.get("episodes", len(episodes)))
    kin_rate = float(data.get("kinematic_violation_rate") or 0.0)
    total = sum(int(ep.get("kinematic_violations", 0)) for ep in episodes)
    decisions = sum(int(ep.get("decision_count", 0)) for ep in episodes)
    per_episode = total / n_eps if n_eps else 0.0
    lines = [
        f"  • Violações Cinemáticas:      {total} em {decisions} decisões "
        f"({kin_rate * 100:.2f}%; {per_episode:.1f} por episódio)"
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

    adapted_kind = "diff" if str(method).lower() in HOLONOMIC_METHODS else "omni"
    for kind in sorted(set(kinds)):
        ids = [i for i, k in enumerate(kinds) if k == kind]
        violations, decision_total = robot_totals(ids)
        rate = 100.0 * violations / decision_total if decision_total else 0.0
        tag = "adaptado" if data.get("kinematic_adapter") and kind == adapted_kind else "nativo"
        lines.append(
            f"      - robôs {kind} ({tag}): {violations} em {decision_total} decisões ({rate:.2f}%)"
        )
    per_robot = " ".join(
        f"r{i}[{kinds[i]}]={robot_totals([i])[0]}" for i in range(len(kinds))
    )
    lines.append(f"      - por robô (soma dos {n_eps} episódios): {per_robot}")
    return lines


def format_summary_table(summary: BenchmarkSummary) -> str:
    """Tabela resumida + detalhamento por cenário.

    * Taxas (sucesso, congelamento, violação cinemática): em %, sem desvio-padrão.
    * Demais métricas: média ± desvio-padrão entre episódios.
    * Colisões: por episódio (eventos de contato únicos).
    """
    columns = (
        ("Sucesso Ep. (%)", lambda d: _fmt_pct(d.get("success_rate"))),
        ("Sucesso Ind. (%)", lambda d: _fmt_pct(d.get("individual_success_rate"))),
        ("Col./Episódio", lambda d: _fmt_pm(d, "collisions_total")),
        ("Tempo Médio (s)", lambda d: _fmt_pm(d, "arrival_time")),
        ("Clearance Mín. (m)", lambda d: _fmt_pm(d, "min_clearance_system")),
        ("Vel. Robô (m/s)", lambda d: _fmt_pm(d, "speed")),
    )
    headers = ("Cenário", "Robôs", "Episódios", *(col[0] for col in columns))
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
        f"\n{CLR_BOLD}{CLR_BLUE}=== RESUMO DO BENCHMARK — Método: {summary.method.upper()} | Dispositivo: {device_label} | Tempo Total: {time_str} ==={CLR_RESET}",
        separator,
        format_row(headers),
        separator,
        *(format_row(row) for row in rows),
        separator,
    ]

    output_lines.append(
        f"\n{CLR_BOLD}{CLR_YELLOW}=== DETALHAMENTO COMPLETO POR CENÁRIO "
        f"(taxas em %; demais: média ± desvio-padrão entre episódios) ==={CLR_RESET}"
    )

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
            f"\n{CLR_BOLD}{CLR_CYAN}▶ Cenário: {scenario}{CLR_RESET} "
            f"(Robôs: {robot_count} | Repetições N: {n_eps})"
        )
        output_lines.append(
            f"  • Sucesso do Episódio:        {success_rate * 100:.1f}% "
            f"({round(success_rate * n_eps)}/{n_eps} episódios)"
        )
        output_lines.append(
            f"  • Sucesso Individual:         {ind_rate * 100:.1f}% "
            f"(em média {mean_succ_robots:.2f} de {robot_count} robôs por episódio)"
        )
        output_lines.append(
            f"  • Episódios com Congelamento: {freeze_rate * 100:.1f}%"
        )
        output_lines.append(
            f"  • Colisões por Episódio:      {_fmt_pm(data, 'collisions_total')} "
            f"(Entre Robôs: {float(data.get('mean_collisions_robot') or 0.0):.2f} | "
            f"Estáticas: {float(data.get('mean_collisions_static') or 0.0):.2f} | "
            f"Dinâmicas: {float(data.get('mean_collisions_dynamic') or 0.0):.2f})"
        )
        output_lines.append(
            f"  • Tempo Médio de Chegada:     {_fmt_pm(data, 'arrival_time', 's')}"
        )
        output_lines.append(
            f"  • Tempo de Conclusão (Make):  {_fmt_pm(data, 'time_to_completion', 's')}"
        )
        output_lines.append(
            f"  • Distância Média por Robô:   {_fmt_pm(data, 'distance_per_robot', 'm')}"
        )
        output_lines.append(
            f"  • Velocidade Média do Robô:   {_fmt_pm(data, 'speed', 'm/s')}"
        )
        output_lines.append(
            f"  • Clearance Mínimo Sistema:   {_fmt_pm(data, 'min_clearance_system', 'm')}"
        )
        output_lines.append(
            f"  • Tempo Congelamento/Robô:    {_fmt_pm(data, 'freeze_time_per_robot', 's')}"
        )
        output_lines.extend(_kinematic_violation_lines(data, summary.method))
        output_lines.append(
            f"  • Tempo de Decisão ({device_label}):  Mediana = {median_ms} ms | "
            f"P95 = {p95_ms} ms"
        )

    return "\n".join(output_lines)


def export_to_csv(summary: BenchmarkSummary, output_json_path: Path) -> None:
    """Gera os CSVs (resumo por cenário e completo por episódio).

    Taxas saem em % (colunas *_pct); métricas contínuas saem com *_mean e *_std.
    """
    stem = output_json_path.stem
    if f"_{summary.method}" not in f"_{stem.lower()}":
        stem = f"{stem}_{summary.method}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_path = output_json_path.parent / stem

    scenario_csv = base_path.with_name(f"{base_path.name}_resumo_{timestamp}.csv")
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
        "kinematic_violation_rate_pct", "decision_median_ms", "decision_p95_ms",
        "total_time",                      # <-- novo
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
                "decision_median_ms": decision.get("median"),
                "decision_p95_ms": decision.get("p95"),
                "total_time": summary.total_time,   # <-- novo
            })

    episodes_csv = base_path.with_name(f"{base_path.name}_completo_{timestamp}.csv")
    ep_fields = [
        "scenario", "seed", "steps", "duration", "success",
        "successful_robots", "individual_success_rate_pct", "freeze_incident",
        "collisions_total", "collisions_robot", "collisions_static", "collisions_dynamic",
        "kinematic_violations", "min_clearance", "mean_arrival_time",
        "time_to_completion", "mean_distance_travelled", "mean_speed",
        "mean_freeze_time_per_robot", "decision_median_ms", "decision_p95_ms",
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
                })


def _sync_device(device: str) -> None:
    """Espera a GPU terminar (chamadas CUDA são assíncronas); no-op em CPU."""
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(torch.device(device))

def _set_lidar_visibility(env: IRSimGymEnv, show: bool) -> None:
    """Liga/desliga só o DESENHO do LiDAR; a leitura do sensor continua ativa."""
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

def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _omni_uses_body_frame() -> bool:
    """Detecta se o `omni` do IR-Sim instalado usa velocidade no referencial do corpo.

    Versões antigas: [vx, vy] no mundo. Versões novas: [frente, lateral] relativo a theta.
    Em vez de assumir a versão, aplica a própria cinemática do IR-Sim a um caso de teste.
    """
    try:
        from irsim.lib.algorithm.kinematics import omni_kinematics

        probe = omni_kinematics(
            np.array([[0.0], [0.0], [np.pi / 2]]), np.array([[1.0], [0.0]]), 1.0
        )
        return bool(abs(float(probe[0, 0])) < 0.5)  # x não andou -> corpo
    except Exception:  # noqa: BLE001
        warnings.warn(
            "Não foi possível detectar o referencial do omni; assumindo referencial do mundo.",
            stacklevel=2,
        )
        return False


class MixedKinematicsAdapter:
    """Adapta o comando do método à cinemática de cada robô (só cenário 1, YAML misto).

    * Método holonômico (orca, rvo, vo, avocado) -> robô diferencial:
      o vetor de velocidade desejado u vira [v, w]:
      w = erro_de_rumo / dt (limitado por vel_max) e v = |u| * max(0, cos(erro)).
    * Método diferencial/DRL ([v, w]) -> robô omni:
      o omni não tem guinada no simulador (theta fixo), então o rumo é emulado: theta
      é integrado com w (e gravado no estado do robô, para o método enxergar o rumo
      que ele próprio comandou) e a velocidade v é aplicada ao longo desse rumo.
    * Robôs cuja cinemática já é a nativa do método passam sem alteração.
    """

    def __init__(self, sim: Any, method: str) -> None:
        self.sim = sim
        self.dt = float(sim.step_time)
        self.holonomic_method = method in HOLONOMIC_METHODS
        self.body_frame = _omni_uses_body_frame()

    @staticmethod
    def kinematics_of(sim: Any) -> list[str]:
        return [str(getattr(r, "kinematics", "")).lower() for r in sim.robot_list]

    @classmethod
    def for_scenario(cls, sim: Any, method: str, scenario: str) -> "MixedKinematicsAdapter | None":
        """Cria o adaptador só se: cenário 1, YAML com omni E diff, método de tipo conhecido."""
        match = SCENARIO_PATTERN.fullmatch(scenario)
        if match is None or _env_number(match) != 1:
            return None
        if method not in HOLONOMIC_METHODS | NON_HOLONOMIC_METHODS | DRL_METHODS:
            return None
        kinds = set(cls.kinematics_of(sim))
        if not {"omni", "diff"} <= kinds:
            return None
        return cls(sim, method)

    @staticmethod
    def _limits(robot: Any) -> tuple[np.ndarray, np.ndarray]:
        vmax = np.asarray(robot.vel_max, dtype=np.float64).reshape(-1)[:2]
        vmin = np.asarray(robot.vel_min, dtype=np.float64).reshape(-1)[:2]
        return vmin, vmax

    def adapt(self, commands: np.ndarray) -> np.ndarray:
        robots = list(self.sim.robot_list)
        if commands.ndim != 2 or commands.shape[0] != len(robots) or commands.shape[1] < 2:
            return commands
        out = commands.copy()
        for i, robot in enumerate(robots):
            kind = str(getattr(robot, "kinematics", "")).lower()
            theta = float(robot.state[2, 0])
            if self.holonomic_method and kind == "diff":
                out[i, :2] = self._omni_to_diff(commands[i, :2], theta, robot)
            elif not self.holonomic_method and kind == "omni":
                out[i, :2] = self._diff_to_omni(commands[i, :2], theta, robot)
        return out

    def _omni_to_diff(self, cmd: np.ndarray, theta: float, robot: Any) -> np.ndarray:
        a, b = float(cmd[0]), float(cmd[1])
        if self.body_frame:  # comando do método no corpo -> mundo
            a, b = a * np.cos(theta) - b * np.sin(theta), a * np.sin(theta) + b * np.cos(theta)
        speed = float(np.hypot(a, b))
        if speed < 1e-6:
            return np.zeros(2)
        error = _wrap_angle(float(np.arctan2(b, a)) - theta)
        # Comando que realiza a velocidade desejada em um passo (alinha o rumo em dt), SEM
        # saturar: o record_commands mede a violação cinemática sobre este comando cru
        # (u fora de U_i), e só o env.step satura. Se o robô não consegue girar tanto em
        # dt (|w| > w_max), isso conta como violação e o robô executa o comando saturado.
        w = float(error / self.dt)
        v = float(speed * max(0.0, np.cos(error)))
        return np.array([v, w])

    def _diff_to_omni(self, cmd: np.ndarray, theta: float, robot: Any) -> np.ndarray:
        v, w = float(cmd[0]), float(cmd[1])
        new_theta = _wrap_angle(theta + w * self.dt)
        x, y = float(robot.state[0, 0]), float(robot.state[1, 0])
        robot.set_state([x, y, new_theta])  # o método passa a ver o rumo que comandou
        if self.body_frame:  # theta já é new_theta no passo: frente = v, lateral = 0
            return np.array([v, 0.0])
        return np.array([v * np.cos(new_theta), v * np.sin(new_theta)])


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
        # Cenários em que o adaptador de cinemática mista foi aplicado.
        self._adapted_scenarios: set[str] = set()
        self._scenario_kinematics: dict[str, list[str]] = {}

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
                            "perception_pos_std_by_scenario": {
                                s: (
                                    PerceptionConfig.for_scenario(
                                        s, pos_std=self.config.perception_pos_std
                                    ).pos_std
                                    if self.config.perception
                                    else 0.0
                                )
                                for s in scenarios
                            },
                        },
                        scenarios={
                            scenario: summarize_episodes(episodes)
                            for scenario, episodes in grouped.items()
                        },
                        total_time=total_time,
                    )

                    for scenario_name, kinds in self._scenario_kinematics.items():
                        if isinstance(summary.scenarios.get(scenario_name), dict):
                            summary.scenarios[scenario_name]["robot_kinematics"] = list(kinds)

                    for adapted in self._adapted_scenarios:
                        if isinstance(summary.scenarios.get(adapted), dict):
                            summary.scenarios[adapted]["kinematic_adapter"] = True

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

        # A trava "só diferencial" do adaptador de observação (HPSTN) só é liberada no
        # cenário 1; precisa ser definida antes do IRSimGymEnv, que chama reset(sim).
        if nn_observation_adapter is not None and hasattr(
            nn_observation_adapter, "allow_mixed_kinematics"
        ):
            _match = SCENARIO_PATTERN.fullmatch(scenario)
            nn_observation_adapter.allow_mixed_kinematics = bool(
                self.config.mixed_adapter
                and _match is not None
                and _env_number(_match) == 1
            )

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
        perception = None
        if self.config.perception:
            perception = PerceptionNoise(
                PerceptionConfig.for_scenario(
                    scenario,
                    pos_std=self.config.perception_pos_std,
                    vel_alpha=self.config.perception_vel_alpha,
                ),
                dt=float(env.sim.step_time),
            )
        if nn_observation_adapter is not None and hasattr(nn_observation_adapter, "perception"):
            nn_observation_adapter.perception = perception
        controller = None
        adapter: MixedKinematicsAdapter | None = None
        try:
            options = {
                **self.config.controller_options,
                "checkpoint": self.config.checkpoint,
                "arrival_threshold": self.config.goal_tolerance,
                "device": self.config.device,
                "perception": perception,
            }
            if nn_policy is not None:
                options["policy"] = nn_policy
            episodes = []
            for episode_index in range(self.config.episodes):
                seed = (first_seed + episode_index) % _SEED_MODULUS
                if perception is not None:
                    perception.reset(seed)
                observation, _ = env.reset(seed=seed)
                self._scenario_kinematics.setdefault(
                    scenario, MixedKinematicsAdapter.kinematics_of(env.sim)
                )
                if self.config.render:
                    _set_lidar_visibility(env, bool(self.config.show_lidar))
                if controller is None:
                    # O adaptador é criado antes do controlador: só no cenário 1 misto ele
                    # existe, e é ele que dispensa as travas de cinemática dos métodos.
                    if self.config.mixed_adapter:
                        adapter = MixedKinematicsAdapter.for_scenario(
                            env.sim, self.config.method, scenario
                        )
                        if adapter is not None:
                            self._adapted_scenarios.add(scenario)
                    controller = create_controller(
                        self.config.method,
                        env,
                        {**options, "mixed_kinematics": adapter is not None},
                    )
                set_episode_seed = getattr(controller, "set_episode_seed", None)
                if callable(set_episode_seed):
                    set_episode_seed(seed)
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
                    if adapter is not None:
                        commands = adapter.adapt(commands)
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
            # [NO_]envN / [NO_]H_envN / [NO_]NH_envN / [NO_]C_env1 / [NO_]COR_env1 / [NO_]H_R<n>_env0 / [NO_]NH_R<n>_env0 (+ _low/_medium/_high)
            # -> cenario<N>/<nome>.yaml  (os R<n>_env0 ficam em cenario0)
            candidate = (
                BENCHMARK_DIR
                / f"cenario{_env_number(match)}"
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
            "Scenario shortcuts (env1, C_env1, COR_env1, H_env1, NH_env1, NO_env1, NO_C_env1, NO_COR_env1, "
            "NO_H_env1, NO_NH_env1, "
            "H_R6/8/10/14_env0, NH_R6/8/10/14_env0, NO_H_R6/8/10/14_env0, "
            "NO_NH_R6/8/10/14_env0, H_env2..H_env5, NH_env2..NH_env5, "
            "NO_env2, NO_NH_env2, env6; variantes com ruído de lidar: "
            "H_env5_low/_medium/_high, NH_env5_low/_medium/_high) or YAML paths."
        ),
    )
    parser.add_argument(
        "--show-lidar",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Desenha o LiDAR no --render. Padrão: desligado para orca, nhorca, "
            "avocado e rlrvo; ligado para os demais métodos."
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
            "Dispositivo dos modelos DRL (hpstn, rlrvo, rlraw): cpu, cuda ou cuda:N \n"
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
    parser.add_argument(
        "--cenario",
        type=int,
        nargs="+",
        choices=range(0, 7),
        metavar="N",
        default=None,
        help=(
            "Roda só os cenários do ambiente N (0-6), escolhendo as variantes certas "
            "para o tipo do método (holonômico/diferencial), incluindo _low/_medium/_high. "
            "No ambiente 1: H_env1 (holonômicos) ou NH_env1 (diferencial/DRL), mais C_env1, "
            "env1 e COR_env1, cada um com e sem objetos (NO_). A rodada padrão (sem "
            "--cenario/--scenarios, inclusive com --many-methods) já inclui todos eles. "
            "Exclusivo com --scenarios."
        ),
    )
    parser.add_argument(
        "--perception",
        choices=("auto", "off"),
        default="auto",
        help=(
            "Percepção ruidosa dos métodos de nível agente. 'auto' (default): o desvio "
            "vem do nível do cenário (_low/_medium/_high; sem sufixo = sem ruído). "
            "'off': estado verdadeiro."
        ),
    )
    parser.add_argument(
        "--perception-pos-std",
        type=float,
        default=None,
        help="Desvio-padrão (m) da posição percebida; vale para TODOS os cenários e "
        "substitui o padrão do nível.",
    )
    parser.add_argument(
        "--perception-vel-alpha",
        type=float,
        default=DEFAULT_VEL_ALPHA,
        help="Filtro exponencial da velocidade estimada (0<a<=1; 1 = sem filtro).",
    )
    parser.add_argument(
        "--mixed-adapter",
        choices=("auto", "off"),
        default="auto",
        help=(
            "Cenário 1 com robôs omni e diff no mesmo YAML. 'auto' (default): adapta o "
            "comando do método à cinemática de cada robô (holonômico->diferencial e "
            "diferencial->omni). 'off': envia o comando sem adaptar."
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
                    cenarios=tuple(args.cenario) if args.cenario else None,
                    perception=args.perception == "auto",
                    perception_pos_std=args.perception_pos_std,
                    perception_vel_alpha=args.perception_vel_alpha,
                    show_lidar=args.show_lidar,
                    mixed_adapter=args.mixed_adapter == "auto",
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