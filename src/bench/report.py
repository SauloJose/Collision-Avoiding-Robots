"""What a run leaves to be read: the summary table, the details of each scenario, and the CSVs.

They all come from the data of ``metrics.summarize_episodes``, the same that the JSON stores.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any

from src.adapter import RADIUS_FACTOR
from src.bench.methods import ROOT_DIR, get_method
from src.bench.metrics import count_violations
from src.bench.scenarios import NOISE_LEVELS

# Full report (tables and details) of the last run of the command line.
REPORT_PATH = ROOT_DIR / "projects" / "BENCHMARK" / "results" / "benchmark_data.txt"

# ANSI codes of the terminal; write_report removes them.
RESET, BOLD = "\033[0m", "\033[1m"
GREEN, YELLOW, BLUE, CYAN = "\033[92m", "\033[93m", "\033[94m", "\033[96m"
CLEAR_LINE = "\033[K"  # erases what is left of the previous line
_ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


@dataclass
class BenchmarkSummary:
    """Result of a run: its configuration, and the data of each scenario."""

    method: str
    config: dict[str, Any]
    scenarios: dict[str, dict[str, Any]]
    total_time: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False, default=str)


# ---------- settings of the run ----------
def run_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Main settings of a run (summary.config), with the names of the keys of the YAML.

    The terminal, the report, and the CSVs show them; the JSON has the whole configuration.
    "yaml": the value of the scenario YAMLs. The noise levels are [low, medium, high].
    """

    def levels(values: dict[str, float] | None) -> str:
        if values is None:
            return "yaml"
        return "[" + ", ".join(f"{values[l]:g}" if l in values else "yaml" for l in NOISE_LEVELS) + "]"

    step_time = config["step_time"]
    steptime = "yaml" if step_time is None else f"{round(step_time * 1000.0, 6):.15g}"
    return {
        "config_file": config["config_file"],
        "episodes": config["episodes"],
        "max_steps": config["max_steps"],
        "steptime": steptime,
        "robot_v_max": config["robot_v_max"] or "yaml",
        "robot_w_max": config["robot_w_max"] or "yaml",
        "seed": config["seed"],
        "start_jitter": config["start_jitter"],
        "goal_tolerance": config["goal_tolerance"],
        "velocity_epsilon": config["velocity_epsilon"],
        "deadlock_time": config["deadlock_time"],
        "stop_on_collision": config["stop_on_collision"],
        "perception": "auto" if config["perception"] else "off",
        "perception_pos_std": config["perception_pos_std"],
        "perception_pos_std_levels": levels(config["perception_level_std"]),
        "localization_std": config["localization_std"],
        "localization_std_levels": levels(config["localization_level_std"]),
        "lidar_std_levels": levels(config["lidar_level_std"]),
        "radius_factor": config["controller_options"].get("radius_factor", RADIUS_FACTOR),
    }


def _settings_lines(config: dict[str, Any], width: int = 110) -> list[str]:
    """Lines "Config file: ..." and "Settings: key: value | ..." of the summary table."""

    def text(value: Any) -> str:  # as in the YAML
        if value is None:
            return "null"
        return str(value).lower() if isinstance(value, bool) else str(value)

    settings = run_settings(config)
    config_file = settings.pop("config_file") or "none"
    items = [f"{key}: {text(value)}" for key, value in settings.items()]
    lines = [items[0]]
    for item in items[1:]:
        if len(f"{lines[-1]} | {item}") > width:
            lines.append(item)
        else:
            lines[-1] += f" | {item}"
    return [f"Config file: {config_file}", "Settings: " + ("\n" + " " * 10).join(lines)]


# ---------- tables ----------
def _percent(fraction: float) -> str:
    return f"{fraction * 100.0:.1f}"


def _spread(stat: dict[str, float | None], unit: str = "") -> str:
    """'mean ± standard deviation [unit]', or 'N/A' without values."""
    if stat["mean"] is None:
        return "N/A"
    return f"{stat['mean']:.2f} ± {stat['std']:.2f} {unit}".rstrip()


def format_summary_table(summary: BenchmarkSummary) -> str:
    """Summary table, one row per scenario.

    * Rates (success): in %, without standard deviation.
    * Other metrics: mean ± standard deviation between episodes.
    * Collisions: per episode (unique contact events).
    """
    headers = (
        "Scenario", "Robots", "Episodes", "Ep. Success (%)", "Ind. Success (%)", "Col./Episode",
        "Mean Time (s)", "Min. Clearance (m)", "Robot Speed (m/s)",
    )  # fmt: skip
    rows = [
        (
            scenario,
            str(data["robot_count"]),
            str(data["episodes"]),
            _percent(data["success_rate"]),
            _percent(data["individual_success_rate"]),
            _spread(data["collisions_total"]),
            _spread(data["arrival_time"]),
            _spread(data["min_clearance_system"]),
            _spread(data["speed"]),
        )
        for scenario, data in summary.scenarios.items()
    ]
    widths = [max(map(len, column)) for column in zip(headers, *rows)]
    separator = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def line(cells: tuple[str, ...]) -> str:
        return "| " + " | ".join(cell.ljust(width) for cell, width in zip(cells, widths)) + " |"

    minutes, seconds = divmod(summary.total_time, 60)
    total_time = f"{minutes:.0f}m {seconds:.2f}s" if minutes else f"{seconds:.2f}s"
    return "\n".join(
        [
            f"\n{BOLD}{BLUE}=== BENCHMARK SUMMARY — Method: {summary.method.upper()} | "
            f"Device: {summary.config['device'].upper()} | Total Time: {total_time} ==={RESET}",
            *_settings_lines(summary.config),
            separator,
            line(headers),
            separator,
            *map(line, rows),
            separator,
        ]
    )


def format_details(summary: BenchmarkSummary) -> str:
    """Details per scenario: all the metrics, including the ones that the table does not show.

    * Rates (success, freeze, kinematic violation): in %, without standard deviation.
    * Other metrics: mean ± standard deviation between episodes.
    * Collisions: per episode (unique contact events).
    """
    lines = [
        f"\n{BOLD}{YELLOW}=== FULL DETAILS PER SCENARIO "
        f"(rates in %; others: mean ± standard deviation between episodes) ==={RESET}"
    ]
    for scenario, data in summary.scenarios.items():
        robots, episodes = data["robot_count"], data["episodes"]
        times = {k: "N/A" if v is None else f"{v:.2f}" for k, v in data["decision_time_ms"].items()}
        details = {
            "Episode Success": f"{_percent(data['success_rate'])}% "
            f"({round(data['success_rate'] * episodes)}/{episodes} episodes)",
            "Individual Success": f"{_percent(data['individual_success_rate'])}% "
            f"(on average {data['mean_successful_robots']:.2f} of {robots} robots per episode)",
            "Episodes with Freezing": f"{_percent(data['freeze_incident_rate'])}%",
            "Collisions per Episode": f"{_spread(data['collisions_total'])} "
            f"(Between Robots: {data['mean_collisions_robot']:.2f} | "
            f"Static: {data['mean_collisions_static']:.2f} | "
            f"Dynamic: {data['mean_collisions_dynamic']:.2f})",
            "Mean Arrival Time": _spread(data["arrival_time"], "s"),
            "Completion Time (Makespan)": _spread(data["time_to_completion"], "s"),
            "Mean Distance per Robot": _spread(data["distance_per_robot"], "m"),
            "Mean Robot Speed": _spread(data["speed"], "m/s"),
            "Minimum System Clearance": _spread(data["min_clearance_system"], "m"),
            "Freeze Time per Robot": _spread(data["freeze_time_per_robot"], "s"),
            "Kinematic Violations": _violations(data, summary.method),
            f"Decision Time ({summary.config['device'].upper()})": f"Median = {times['median']} ms | "
            f"P95 = {times['p95']} ms",
        }
        lines.append(
            f"\n{BOLD}{CYAN}▶ Scenario: {scenario}{RESET} "
            f"(Robots: {robots} | Repetitions N: {episodes})"
        )
        lines += [f"  • {name + ':':<28}{text}" for name, text in details.items()]
    return "\n".join(lines)


def _violations(data: dict[str, Any], method: str) -> str:
    """Kinematic violations: count, rate, and, in a mixed team, the split by kinematics.

    Violation = command outside vel_min/vel_max or above the acceleration limit, measured per robot
    and per decision (see MetricCollector.record_commands). In a mixed team, the robots of the other
    kinematics get their commands through an onboard converter.
    """

    def count(robots: list[int], more: str = "") -> str:
        violations, decisions = count_violations(data, robots)
        rate = violations / decisions if decisions else 0.0
        return f"{violations} in {decisions} decisions ({rate * 100:.2f}%{more})"

    kinds, episodes = data["robot_kinematics"], data["episodes"]
    everyone = list(range(len(kinds)))
    total, _ = count_violations(data, everyone)
    lines = [count(everyone, f"; {total / episodes:.1f} per episode")]
    if not data.get("kinematic_adapter"):
        return lines[0]

    for kind in sorted(set(kinds)):
        tag = "native" if kind == get_method(method).kinematics else "converted"
        lines.append(f"{kind} robots ({tag}): {count([i for i in everyone if kinds[i] == kind])}")
    per_robot = " ".join(f"r{i}[{kinds[i]}]={count_violations(data, [i])[0]}" for i in everyone)
    lines.append(f"per robot (sum of the {episodes} episodes): {per_robot}")
    native = data["kinematic_violation_rate_native"]
    lines.append(
        "onboard converter: VC of the native robots only = "
        + ("N/A" if native is None else f"{native * 100:.2f}%")
        + " | converted commands that had to be reduced = "
        + f"{data['adapter_saturation_rate'] * 100:.2f}%"
    )
    return "\n      - ".join(lines)


def write_report(text: str, *, append: bool, path: Path = REPORT_PATH) -> None:
    """Saves a text without the colors of the terminal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as report:
        report.write(_ANSI_RE.sub("", text) + "\n")


# ---------- CSVs ----------
def _mean_and_std(name: str, stat: dict[str, float | None]) -> dict[str, float | None]:
    return {f"{name}_mean": stat["mean"], f"{name}_std": stat["std"]}


def _scenario_row(scenario: str, data: dict[str, Any], total_time: float) -> dict[str, Any]:
    def percent(key: str) -> float | None:
        """Empty in the scenarios that do not have the rate (the ones of the converter)."""
        rate = data.get(key)
        return None if rate is None else rate * 100.0

    return {
        "scenario": scenario,
        "episodes": data["episodes"],
        "robot_count": data["robot_count"],
        "success_rate_pct": percent("success_rate"),
        "individual_success_rate_pct": percent("individual_success_rate"),
        "successful_robots_mean": data["mean_successful_robots"],
        "freeze_incident_rate_pct": percent("freeze_incident_rate"),
        **_mean_and_std("collisions_per_episode", data["collisions_total"]),
        "collisions_robot_mean": data["mean_collisions_robot"],
        "collisions_static_mean": data["mean_collisions_static"],
        "collisions_dynamic_mean": data["mean_collisions_dynamic"],
        **_mean_and_std("arrival_time", data["arrival_time"]),
        **_mean_and_std("time_to_completion", data["time_to_completion"]),
        **_mean_and_std("min_clearance_system", data["min_clearance_system"]),
        **_mean_and_std("distance_per_robot", data["distance_per_robot"]),
        **_mean_and_std("speed", data["speed"]),
        **_mean_and_std("freeze_time_per_robot", data["freeze_time_per_robot"]),
        "kinematic_violation_rate_pct": percent("kinematic_violation_rate"),
        "kinematic_violation_rate_native_pct": percent("kinematic_violation_rate_native"),
        "adapter_saturation_rate_pct": percent("adapter_saturation_rate"),
        "decision_median_ms": data["decision_time_ms"]["median"],
        "decision_p95_ms": data["decision_time_ms"]["p95"],
        "total_time": total_time,
    }


def _episode_row(scenario: str, episode: dict[str, Any]) -> dict[str, Any]:
    def columns(*names: str) -> dict[str, Any]:
        return {name: episode[name] for name in names}

    return {
        "scenario": scenario,
        **columns("seed", "steps", "duration", "success", "successful_robots"),
        "individual_success_rate_pct": episode["individual_success_rate"] * 100.0,
        **columns(
            "freeze_incident", "collisions_total", "collisions_robot", "collisions_static",
            "collisions_dynamic", "kinematic_violations", "min_clearance", "mean_arrival_time",
            "time_to_completion", "mean_distance_travelled", "mean_speed",
            "mean_freeze_time_per_robot",
        ),
        "decision_median_ms": episode["decision_times_ms"]["median"],
        "decision_p95_ms": episode["decision_times_ms"]["p95"],
    }  # fmt: skip


def export_to_csv(summary: BenchmarkSummary, json_path: Path) -> None:
    """Writes the two CSVs next to the JSON: a row per scenario, and a row per episode.

    Rates are in % (*_pct columns); continuous metrics have *_mean and *_std. The last columns of
    both repeat the main settings of the run (config_file and config_<key>, see run_settings).
    """
    settings = {
        key if key == "config_file" else f"config_{key}": value
        for key, value in run_settings(summary.config).items()
    }
    tables = {
        "summary": [_scenario_row(s, d, summary.total_time) for s, d in summary.scenarios.items()],
        "episodes": [
            _episode_row(scenario, episode)
            for scenario, data in summary.scenarios.items()
            for episode in data["episode_results"]
        ],
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for name, rows in tables.items():
        path = json_path.with_name(f"{json_path.stem}_{name}_{timestamp}.csv")
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=[*rows[0], *settings])
            writer.writeheader()
            writer.writerows({**row, **settings} for row in rows)
