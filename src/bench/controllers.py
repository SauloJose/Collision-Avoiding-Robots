"""Adapters that expose the existing navigation methods to the benchmark."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from importlib import import_module
from typing import Any, Protocol

import numpy as np

from src.adapter import RADIUS_FACTOR, IRSimAdapter
from src.scene import speed_limit


class Controller(Protocol):
    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray: ...

    def reset(self) -> None: ...


ControllerFactory = Callable[[Any, dict[str, Any]], Controller]

def _check_kinematics(robots: Any, expected: str, name: str) -> None:
    """Every robot must accept commands in the kinematics of the method.

    In the mixed YAMLs of scenario 1 this already holds when the controller is created: the
    robots of the other kinematics have an onboard converter (``src/onboard_converter.py``).
    """
    kinematics = {str(robot.kinematics).lower() for robot in robots}
    if not robots or kinematics != {expected}:
        raise ValueError(
            f"{name} supports only {expected!r} robots in this benchmark adapter; "
            f"scenario has {sorted(kinematics)}."
        )


_METHODS: dict[str, ControllerFactory] = {}


def register_method(name: str, factory: ControllerFactory) -> None:
    """Register a controller factory under a name usable by BenchmarkConfig."""
    normalized_name = name.strip().lower()
    if not normalized_name:
        raise ValueError("Method name must not be empty.")
    if not callable(factory):
        raise TypeError("Method factory must be callable.")
    if normalized_name in _METHODS:
        raise ValueError(f"Benchmark method {normalized_name!r} is already registered.")
    _METHODS[normalized_name] = factory


def available_methods() -> tuple[str, ...]:
    return tuple(sorted(_METHODS))


def create_controller(name: str, env: Any, options: dict[str, Any]) -> Controller:
    try:
        factory = _METHODS[name.strip().lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown benchmark method {name!r}; available methods: "
            f"{', '.join(available_methods())}"
        ) from exc
    return factory(env, options)


class PlannerController:
    """Geometric planner (ORCA, RVO, VO, AVOCADO, S-ORCA, NH-ORCA, DWA) in the benchmark."""

    def __init__(
        self, planner: Any, perception: Any = None, radius_factor: float = RADIUS_FACTOR
    ) -> None:
        self.planner = planner
        self.perception = perception
        self.adapter = IRSimAdapter(planner, perception=perception, radius_factor=radius_factor)
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        return self.adapter.act(sim, observation)

    def reset(self) -> None:
        if self.perception is not None:
            self.perception.reset(self._episode_seed)
        self.adapter.reset(self._episode_seed)


class PolicyController:
    """Neural network policy: the observation of the environment goes in, the commands come out."""

    def __init__(self, policy: Any, perception: Any = None) -> None:
        self.policy = policy
        self.perception = perception
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        action = self.policy.act(observation)
        native_actions = getattr(self.policy, "native_actions", None)
        return action if native_actions is None else native_actions(sim, action)

    def reset(self) -> None:
        if self.perception is not None:
            self.perception.reset(self._episode_seed)
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()


# Geometric planners: kinematics of the commands, name in the reports, module, and class.
# The import only happens when the method is used (AVOCADO depends on a compiled module).
_PLANNERS = {
    "orca": ("omni", "ORCA", "src.orca", "PyORCA"),
    "rvo": ("omni", "RVO", "src.rvo", "PyRVO"),
    "vo": ("omni", "VO", "src.vo", "PyVO"),
    "avocado": ("omni", "AVOCADO", "src.avocado", "PyAVOCADO"),
    "sorca": ("diff", "S-ORCA", "src.sorca", "PySORCA"),
    "nhorca": ("diff", "NH-ORCA", "src.nhorca", "PyNHORCA"),
    "dwa": ("diff", "DWA", "src.dwa", "PyDWA"),
}


# Values calibrated in the circular scenarios, in place of the authors' defaults: neighborhood,
# horizons, and the angular deviation of the preferred velocity. Everything else is the authors',
# including the adaptive alpha and the 2.5 m range of AVOCADO. The results record this table, and
# conf/README.md compares each value with the authors' one.
CALIBRATED: dict[str, dict[str, float]] = {
    "orca": {
        "d_max": 3.0,  # m
        "max_neighbors": 10,
        "t_h": 1.0,  # s
        "t_h_obst": 1.0,  # s
        "base_bias": 0.10,  # rad
        "noise_scale": 0.02,  # rad
    },
    "avocado": {
        "max_neighbors": 14,
        "time_horizon": 1.0,  # s
        "time_horizon_obst": 3.0,  # s
        "base_bias": 0.15,  # rad
        "noise_scale": 0.02,  # rad
    },
}


def planner_parameters(name: str, env: Any, options: dict[str, Any]) -> dict[str, Any]:
    """Parameters of the planner constructor.

    What depends on the scenario (time step, robot limits, goal tolerance) comes from the
    environment; what is in ``CALIBRATED`` comes from there; the rest keeps the authors' values,
    which are the defaults of each class. ``BenchmarkConfig.controller_options["planner"]``
    replaces any of them.
    """
    robots = env.sim.robot_list
    parameters: dict[str, Any] = {
        "dt": float(env.sim.step_time),
        "v_max": min(speed_limit(robot) for robot in robots),
    }
    if name in ("rvo", "dwa"):
        parameters["goal_tolerance"] = float(options.get("arrival_threshold", 0.2))
    if name in ("nhorca", "dwa"):
        parameters["w_max"] = min(float(np.abs(r.vel_max).reshape(-1)[1]) for r in robots)
        parameters["v_min"] = max(float(np.asarray(r.vel_min).reshape(-1)[0]) for r in robots)
    return {**parameters, **CALIBRATED.get(name, {}), **dict(options.get("planner") or {})}


def _planner_controller(name: str, env: Any, options: dict[str, Any]) -> Controller:
    kinematics, label, module, class_name = _PLANNERS[name]
    _check_kinematics(env.sim.robot_list, kinematics, label)
    planner_class = getattr(import_module(module), class_name)
    planner = planner_class(**planner_parameters(name, env, options))
    return PlannerController(
        planner, options.get("perception"), float(options.get("radius_factor", RADIUS_FACTOR))
    )


def _rlrvo_controller(env: Any, options: dict[str, Any]) -> Controller:
    from src.nn.rlrvo.rl_rvo_policy import DEFAULT_CHECKPOINT, RLRVOConfig, RLRVOPolicy

    config = RLRVOConfig(
        arrival_threshold=float(options.get("arrival_threshold", 0.2)),
    )
    perception = options.get("perception")
    policy = RLRVOPolicy(
        env,
        checkpoint=options.get("checkpoint") or DEFAULT_CHECKPOINT,
        config=config,
        device=options.get("device", "cpu"),
        perception=perception,
    )
    return PolicyController(policy, perception)


def _hpstn_controller(env: Any, options: dict[str, Any]) -> Controller:
    _check_kinematics(env.sim.robot_list, "diff", "HPSTN")
    return PolicyController(options["policy"], options.get("perception"))


def _rlraw_controller(env: Any, options: dict[str, Any]) -> Controller:
    _check_kinematics(env.sim.robot_list, "diff", "RL-RAW")
    return PolicyController(options["policy"], options.get("perception"))


def _register_builtin_methods() -> None:
    for name in _PLANNERS:
        register_method(name, partial(_planner_controller, name))
    register_method("rlrvo", _rlrvo_controller)
    register_method("hpstn", _hpstn_controller)
    register_method("rlraw", _rlraw_controller)


_register_builtin_methods()
