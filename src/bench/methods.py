"""Methods of the benchmark, read from ``conf/methods/<name>.yaml``.

A method is registered by creating its YAML, which points to the file of the method and saves its
configuration (kinematics, parameters, calibrated values). Nothing in this package has to change.
The fields are explained in ``conf/methods/README.md``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.scene import speed_limit

ROOT_DIR = Path(__file__).resolve().parents[2]
METHODS_DIR = ROOT_DIR / "conf" / "methods"
KINEMATICS = ("omni", "diff")
DEFAULT_METHOD = "hpstn"  # what runs when no method is given


def _limit(robot: Any, name: str, component: int) -> float:
    return float(np.asarray(getattr(robot, name), dtype=np.float64).reshape(-1)[component])


def _max_turn_rate(robot: Any) -> float:
    return abs(_limit(robot, "vel_max", 1))


# What the scenario can give to a constructor: name in the YAML -> value, from (env, options).
SCENARIO_VALUES: dict[str, Callable[[Any, Mapping[str, Any]], Any]] = {
    "time_step": lambda env, _: float(env.sim.step_time),
    "goal_tolerance": lambda _, options: float(options.get("arrival_threshold", 0.2)),
    # Limits that every robot of the team can follow.
    "v_max": lambda env, _: min(speed_limit(r) for r in env.sim.robot_list),
    "w_max": lambda env, _: min(_max_turn_rate(r) for r in env.sim.robot_list),
    "v_min": lambda env, _: max(_limit(r, "vel_min", 0) for r in env.sim.robot_list),
    # The limits of each robot, as an array.
    "v_max_per_robot": lambda env, _: np.array([speed_limit(r) for r in env.sim.robot_list]),
    "w_max_per_robot": lambda env, _: np.array([_max_turn_rate(r) for r in env.sim.robot_list]),
}
DEFAULT_SCENARIO = {"dt": "time_step", "v_max": "v_max"}


@dataclass
class PolicySetup:
    """What the ``loader`` of a learned method returns. It is called once per run."""

    make_policy: Callable[[Any, Mapping[str, Any]], Any]  # (env, options) -> object with act(obs)
    observation_adapter: Any = None  # observation of the network, given to IRSimGymEnv
    reward_function: Any = None


@dataclass(frozen=True)
class Method:
    """One YAML of ``conf/methods``. A planner has ``class``; a learned method has ``loader``."""

    name: str
    label: str
    kinematics: str  # of the commands: "omni" = [forward, lateral], "diff" = [v, w]
    file: str
    class_name: str | None = None
    loader: str | None = None
    draw_lidar: bool = True
    scenario: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_SCENARIO))
    parameters: Mapping[str, Any] = field(default_factory=dict)
    calibrated: Mapping[str, Any] = field(default_factory=dict)
    checkpoint: str | None = None

    @property
    def is_learned(self) -> bool:
        return self.loader is not None

    @property
    def holonomic(self) -> bool:
        return self.kinematics == "omni"

    def load(self) -> Any:
        """The class of the planner or the loader of the learned method.

        The import only happens here: some methods depend on compiled modules or on PyTorch.
        """
        module = import_module(".".join(Path(self.file).with_suffix("").parts))
        name = self.loader or self.class_name
        try:
            return getattr(module, name)
        except AttributeError:
            raise ValueError(f"Method {self.name!r}: {self.file} has no {name!r}.") from None


# Keys of the YAML: required, accepted in both types, and accepted in only one of them.
_REQUIRED = ("label", "kinematics", "file")
_COMMON = (*_REQUIRED, "draw_lidar", "parameters")
_PLANNER = ("class", "scenario", "calibrated")
_LEARNED = ("loader", "checkpoint")


def _parse(path: Path) -> Method:
    """Reads one YAML. Every mistake is reported with the name of the file."""

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"{path}: {message}")

    name = path.stem
    require(name == name.lower() and " " not in name, "use a lowercase file name, without spaces.")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML. {exc}") from exc
    require(isinstance(data, dict), "the file must have the fields of a method.")
    require(
        ("class" in data) != ("loader" in data),
        "give 'class' (geometric planner) or 'loader' (learned method), one of them.",
    )
    allowed = (*_COMMON, *(_LEARNED if "loader" in data else _PLANNER))
    unknown = sorted(set(map(str, data)) - set(allowed))
    require(not unknown, f"unknown fields {unknown}; the accepted ones are {sorted(allowed)}.")
    missing = [key for key in _REQUIRED if not data.get(key)]
    require(not missing, f"missing fields: {missing}.")
    require(
        data["kinematics"] in KINEMATICS, f"kinematics must be one of {list(KINEMATICS)}."
    )
    draw_lidar = data.get("draw_lidar", True)
    require(isinstance(draw_lidar, bool), "draw_lidar must be true or false.")
    file = Path(str(data["file"]))
    require(
        not file.is_absolute() and file.suffix == ".py" and (ROOT_DIR / file).is_file(),
        f"file {str(file)!r} must be a .py of the repository, relative to its root.",
    )
    for key in ("scenario", "parameters"):
        require(isinstance(data.get(key) or {}, dict), f"{key} must map names to values.")
    scenario = DEFAULT_SCENARIO if data.get("scenario") is None else data["scenario"]
    wrong = sorted({str(v) for v in scenario.values()} - set(SCENARIO_VALUES))
    require(not wrong, f"unknown scenario values {wrong}; use {sorted(SCENARIO_VALUES)}.")
    return Method(
        name=name,
        label=str(data["label"]),
        kinematics=data["kinematics"],
        file=file.as_posix(),
        class_name=data.get("class"),
        loader=data.get("loader"),
        draw_lidar=draw_lidar,
        scenario=dict(scenario),
        parameters=dict(data.get("parameters") or {}),
        calibrated=data.get("calibrated") or {},
        checkpoint=data.get("checkpoint"),
    )


def _resolve_calibration(method: Method, methods: Mapping[str, Method], path: Path) -> Method:
    """``calibrated: <method>`` uses the table of another method, without copying the numbers."""
    table = method.calibrated
    if isinstance(table, str):
        source = methods.get(table)
        if source is None or not isinstance(source.calibrated, dict):
            raise ValueError(
                f"{path}: calibrated: {table!r} must be the name of a method with its own table."
            )
        table = source.calibrated
    elif not isinstance(table, dict):
        raise ValueError(f"{path}: calibrated must map names to values or name another method.")
    given = [*method.scenario, *method.parameters, *table]
    repeated = sorted({key for key in given if given.count(key) > 1})
    if repeated:
        raise ValueError(
            f"{path}: {repeated} appear in more than one of scenario, parameters, and calibrated."
        )
    return Method(**{**vars(method), "calibrated": dict(table)})


@cache
def _read(folder: Path) -> dict[str, Method]:
    # A name that starts with "_" is not a method: it is a template or a draft.
    paths = {p.stem: p for p in sorted(folder.glob("*.yaml")) if not p.name.startswith("_")}
    if not paths:
        raise ValueError(f"No method found in {folder}.")
    methods = {name: _parse(path) for name, path in paths.items()}
    return {n: _resolve_calibration(m, methods, paths[n]) for n, m in methods.items()}


def all_methods() -> dict[str, Method]:
    return _read(METHODS_DIR)


def available_methods() -> tuple[str, ...]:
    return tuple(all_methods())


def get_method(name: str) -> Method:
    try:
        return all_methods()[name.strip().lower()]
    except KeyError:
        raise ValueError(
            f"Unknown benchmark method {name!r}; available methods: "
            f"{', '.join(available_methods())}"
        ) from None
