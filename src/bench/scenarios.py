"""Scenarios of the benchmark: their YAMLs, the ones each method runs, and their seeds.

``conf/scenarios.yaml`` lists, by environment N, the YAMLs of ``environments/benchmark/cenario<N>/``
that a run without ``--scenarios`` executes. A new scenario is one more line of that file.
"""

from __future__ import annotations

from functools import cache
import hashlib
from pathlib import Path
import re
from typing import Any

import yaml

from src.bench.methods import ROOT_DIR, get_method

BENCHMARK_DIR = ROOT_DIR / "environments" / "benchmark"
SCENARIOS_FILE = ROOT_DIR / "conf" / "scenarios.yaml"

# Noise levels, the suffix of the name of a scenario: <base>_<level>.
NOISE_LEVELS = ("low", "medium", "high")
_LEVEL_RE = re.compile(r"_(" + "|".join(NOISE_LEVELS) + r")$")

_YAML_SUFFIXES = (".yaml", ".yml")
_SEED_MODULUS = 2**31 - 1  # largest seed accepted by both numpy and IR-Sim


def _is_yaml_path(scenario: str | Path) -> bool:
    return Path(scenario).suffix.lower() in _YAML_SUFFIXES


def scenario_name(scenario: str | Path) -> str:
    """Name of a scenario given by its name or by the path of its YAML (the file name)."""
    return Path(scenario).stem if _is_yaml_path(scenario) else str(scenario)


def noise_level_of(scenario: str | Path) -> str | None:
    """'H_env5_high' -> 'high'; a scenario without a suffix -> None."""
    match = _LEVEL_RE.search(scenario_name(scenario))
    return match.group(1) if match else None


def episode_seeds(base_seed: int, scenario: str | Path, episodes: int) -> list[int]:
    """Seeds of the episodes of a scenario. They depend only on its name and on ``base_seed``.

    So the result of a scenario does not depend on the other ones of the run, and every method
    gets the same starts. The noise suffix is ignored: the three levels of a scenario use the same
    seeds, for a paired comparison. The same for the mixed geometry of scenario 4: H_G_env4 uses
    the seeds of H_env4.
    """
    name = _LEVEL_RE.sub("", scenario_name(scenario)).replace("_G_env", "_env")
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest()
    first = base_seed + int.from_bytes(digest, "big")
    return [(first + episode) % _SEED_MODULUS for episode in range(episodes)]


def _scenario_file(environment: int, name: str) -> Path:
    return BENCHMARK_DIR / f"cenario{environment}" / f"{name}.yaml"


@cache
def _read_scenarios(path: Path) -> dict[int, tuple[str, ...]]:
    """Reads the list of scenarios. Every mistake is reported with the name of the file."""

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


def resolve_scenario(scenario: str | Path) -> Path:
    """YAML of a scenario: a YAML path (a relative one starts at the repository root) or a name.

    A name is one of conf/scenarios.yaml, or the file name of any other YAML of a folder of
    environments/benchmark/ (SO_env2 -> cenario2/SO_env2.yaml), without the extension.
    """
    if _is_yaml_path(scenario):
        path = ROOT_DIR / Path(scenario).expanduser()  # an absolute path replaces ROOT_DIR
    else:
        listed = [
            _scenario_file(environment, str(scenario))
            for environment, names in scenario_catalog().items()
            if scenario in names
        ]
        found = listed or sorted(BENCHMARK_DIR.glob(f"*/{scenario}.yaml"))
        path = found[0] if len(found) == 1 else BENCHMARK_DIR / f"{scenario}.yaml"
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark environment not found: {path}")
    return path


def read_world(path: Path) -> dict[str, Any]:
    """The YAML of a scenario, whose ``robot`` is always a list. The loader in C is 10x faster."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    world = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=loader)
    if not isinstance(world["robot"], list):
        world["robot"] = [world["robot"]]
    return world


@cache
def _robot_kinematics(path: Path) -> frozenset[str]:
    """Kinematics of the robots of a scenario YAML."""
    return frozenset(str(robot["kinematics"]["name"]) for robot in read_world(path)["robot"])


def command_kinematics(method: str, path: Path) -> str | None:
    """Kinematics of the commands in a YAML that mixes omni and diff robots; None in the others.

    In the mixed ones (scenario 1 and the warehouses), the robots of the other kinematics get an
    onboard converter (src/onboard_converter.py). Outside them nothing changes: a method that
    does not accept the kinematics of the scenario is still refused.
    """
    return get_method(method).kinematics if len(_robot_kinematics(path)) > 1 else None


def method_scenarios(method: str, environments: tuple[int, ...] | None = None) -> tuple[str, ...]:
    """Scenarios of conf/scenarios.yaml that a method runs, in the order of the file.

    The ones whose robots all have the kinematics of its commands, plus the ones that mix
    kinematics, which run through the onboard converter. ``environments`` keeps only the ones of
    those environments, in the order given.
    """
    own = {get_method(method).kinematics}
    runs = {
        environment: [
            name
            for name in names
            if (kinds := _robot_kinematics(_scenario_file(environment, name))) == own
            or len(kinds) > 1
        ]
        for environment, names in scenario_catalog().items()
    }
    for environment in environments or ():
        if not runs.get(environment):
            raise ValueError(
                f"Method '{method}' has no scenarios of environment {environment} in its default "
                f"list (available: {[n for n, names in runs.items() if names]}). "
                "Use --scenarios to choose the YAML."
            )
    chosen = runs if environments is None else dict.fromkeys(environments)
    return tuple(name for environment in chosen for name in runs[environment])
