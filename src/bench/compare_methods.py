"""Paired comparison of two methods, from the JSON that each run leaves.

An episode of one run is compared with the episode of the same scenario and the same seed of the other.
From the root: python -m src.bench.compare_methods A B [--scenarios name ...]
A and B are methods (their default results are read) or the paths of two JSONs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import comb, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from src.bench.methods import ROOT_DIR

# Metrics of the episodes that are compared, and whether only the episodes that both methods solved
# count: a robot that does not arrive has the horizon as its arrival time.
METRICS = {
    "mean_arrival_time": True,
    "min_clearance": False,
    "individual_success_rate": False,
}
MIN_PAIRS = 6  # with fewer pairs, no result of the exact tests reaches p < 0.05
BOOTSTRAP_SAMPLES = 10_000
# Options that must be equal for the pairs to be the same problem.
SHARED_OPTIONS = (
    "max_steps", "step_time", "goal_tolerance", "contact_tolerance", "stop_on_collision", "start_jitter",
    "acceleration_limits", "perception", "perception_pos_std", "perception_vel_alpha", "perception_level_std",
    "localization_std", "localization_level_std", "lidar_level_std",
)  # fmt: skip

Episodes = dict[tuple[str, int], dict[str, Any]]


# ---------- statistics ----------
def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Confidence interval of a rate (95% by default); it stays useful at 0% and at 100%."""
    p, scale = successes / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    return max(center - half, 0.0), min(center + half, 1.0)


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test, from the episodes that only one of the methods solved."""
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n)


def holm(p_values: list[float]) -> list[float]:
    """p-values corrected for the number of tests (Holm), in the order received."""
    adjusted, largest = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        largest = max(largest, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = largest
    return adjusted


def bootstrap_interval(differences: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """95% interval of the mean of the paired differences (percentile bootstrap)."""
    means = rng.choice(differences, (BOOTSTRAP_SAMPLES, len(differences))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


# ---------- comparison ----------
@dataclass(frozen=True)
class MetricDifference:
    """Mean of A - B in the paired episodes. ``p`` (Wilcoxon) is None if there was nothing to test."""

    pairs: int
    mean: float | None = None
    interval: tuple[float, float] | None = None
    p: float | None = None


@dataclass(frozen=True)
class ScenarioComparison:
    """Two methods in the paired episodes of one scenario."""

    scenario: str
    pairs: int
    successes: tuple[int, int]
    only_a: int
    only_b: int
    p: float
    metrics: dict[str, MetricDifference]


def results_path(name: str) -> Path:
    """The JSON of a path, or the default one of a method."""
    if name.lower().endswith(".json"):
        return Path(name).expanduser()
    return ROOT_DIR / "output_dir" / "BENCHMARK" / name / f"results_{name}.json"


def read_results(path: Path) -> tuple[dict[str, Any], Episodes]:
    """Configuration of the run, and its episodes by (scenario, seed)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    episodes = {
        (name, episode["seed"]): episode
        for name, scenario in data["scenarios"].items()
        for episode in scenario["episode_results"]
    }
    return data["config"], episodes


def different_options(config_a: dict[str, Any], config_b: dict[str, Any]) -> list[str]:
    """Options that make the paired episodes different problems."""
    return [key for key in SHARED_OPTIONS if config_a.get(key) != config_b.get(key)]


def compare_scenario(
    scenario: str, pairs: list[tuple[dict[str, Any], dict[str, Any]]], rng: np.random.Generator
) -> ScenarioComparison:
    a, b = (np.array([bool(pair[i]["success"]) for pair in pairs]) for i in (0, 1))
    metrics = {}
    for metric, only_solved in METRICS.items():
        differences = np.array([float(x[metric]) - float(y[metric]) for x, y in pairs])
        if only_solved:
            differences = differences[a & b]
        n = len(differences)
        if n < MIN_PAIRS or not differences.any():
            metrics[metric] = MetricDifference(n, float(differences.mean()) if n else None)
            continue
        metrics[metric] = MetricDifference(
            n,
            float(differences.mean()),
            bootstrap_interval(differences, rng),
            float(wilcoxon(differences).pvalue),
        )
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    return ScenarioComparison(
        scenario, len(pairs), (int(a.sum()), int(b.sum())), only_a, only_b, mcnemar_p(only_a, only_b), metrics
    )


def compare(a: Episodes, b: Episodes, scenarios: list[str] | None = None) -> list[ScenarioComparison]:
    """Compares the episodes that the two runs have in common, scenario by scenario."""
    pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for key, episode in a.items():
        if key in b and (scenarios is None or key[0] in scenarios):
            pairs.setdefault(key[0], []).append((episode, b[key]))
    rng = np.random.default_rng(0)
    return [compare_scenario(name, episodes, rng) for name, episodes in pairs.items()]


# ---------- text ----------
def format_comparison(comparisons: list[ScenarioComparison]) -> str:
    lines = []
    for c in comparisons:
        lines.append(f"{c.scenario}: {c.pairs} pairs")
        for name, k in zip("AB", c.successes):
            low, high = wilson_interval(k, c.pairs)
            lines.append(f"  success {name}: {k}/{c.pairs}, 95% CI [{low:.2f}, {high:.2f}]")
        lines.append(f"  only A: {c.only_a}, only B: {c.only_b}, McNemar p = {c.p:.2g}")
        for metric, d in c.metrics.items():
            if d.p is None:
                lines.append(f"  {metric}: {d.pairs} pairs, not tested")
                continue
            low, high = d.interval
            lines.append(
                f"  {metric} (A - B, {d.pairs} pairs): {d.mean:+.3f} [{low:+.3f}, {high:+.3f}], p = {d.p:.2g}"
            )
    lines += ["", f"Success in the {len(comparisons)} scenarios, corrected by Holm (* p < 0.05):"]
    width = max(len(c.scenario) for c in comparisons)
    lines.append(f"  {'scenario':<{width}}  {'A':>6}  {'B':>6}  {'McNemar':>8}  {'Holm':>8}")
    corrected = holm([c.p for c in comparisons])
    for c, p in sorted(zip(comparisons, corrected), key=lambda item: item[0].p):
        rate_a, rate_b = (f"{k / c.pairs:.0%}" for k in c.successes)
        mark = " *" if p < 0.05 else ""
        lines.append(f"  {c.scenario:<{width}}  {rate_a:>6}  {rate_b:>6}  {c.p:>8.2g}  {p:>8.2g}{mark}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("a", metavar="A", help="Method, or JSON of its results.")
    parser.add_argument("b", metavar="B", help="Method, or JSON of its results.")
    parser.add_argument("--scenarios", nargs="+", metavar="name", help="Only these (default: all in common).")
    args = parser.parse_args()
    paths = [results_path(name) for name in (args.a, args.b)]
    for path in paths:
        if not path.is_file():
            parser.error(f"results not found: {path}")
    (config_a, a), (config_b, b) = (read_results(path) for path in paths)
    comparisons = compare(a, b, args.scenarios)
    if not comparisons:
        parser.error("the two runs have no episode with the same scenario and seed")
    print(f"A = {paths[0]}\nB = {paths[1]}")
    different = different_options(config_a, config_b)
    if different:
        print("WARNING: the runs differ in " + ", ".join(different) + ": the pairs are not the same problem.")
    print("\n" + format_comparison(comparisons))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
