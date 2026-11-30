"""Controllers that run the methods of ``conf/methods`` in the benchmark."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from src.adapter import RADIUS_FACTOR, IRSimAdapter
from src.bench.methods import SCENARIO_VALUES, Method, PolicySetup, get_method


class Controller(Protocol):
    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray: ...

    def reset(self) -> None: ...


class PlannerController:
    """Geometric planner in the benchmark."""

    def __init__(
        self, planner: Any, perception: Any = None, radius_factor: float = RADIUS_FACTOR
    ) -> None:
        self.planner = planner
        self.perception = perception
        self.adapter = IRSimAdapter(planner, perception=perception, radius_factor=radius_factor)
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def sense(self, sim: Any) -> None:
        self.adapter.sense(sim)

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


def _check_kinematics(robots: Any, method: Method) -> None:
    """Every robot must accept commands in the kinematics of the method.

    In the mixed YAMLs of scenario 1 this already holds when the controller is created: the
    robots of the other kinematics have an onboard converter (``src/onboard_converter.py``).
    """
    kinematics = {str(robot.kinematics).lower() for robot in robots}
    if not robots or kinematics != {method.kinematics}:
        raise ValueError(
            f"{method.label} supports only {method.kinematics!r} robots in this benchmark adapter; "
            f"scenario has {sorted(kinematics)}."
        )


def planner_parameters(name: str, env: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """Parameters of the planner constructor, from the YAML of the method.

    What depends on the scenario (time step, robot limits, goal tolerance) comes from the
    environment; what is in ``parameters`` and ``calibrated`` comes from there; the rest keeps the
    authors' values, which are the defaults of each class.
    ``BenchmarkConfig.controller_options["planner"]`` replaces any of them.
    """
    method = get_method(name)
    return {
        **{key: SCENARIO_VALUES[value](env, options) for key, value in method.scenario.items()},
        **method.parameters,
        **method.calibrated,
        **dict(options.get("planner") or {}),
    }


def load_policy(name: str, options: Mapping[str, Any]) -> PolicySetup | None:
    """Loads a learned method (network, observation), once per run. None in the planners."""
    method = get_method(name)
    return method.load()(_policy_options(method, options)) if method.is_learned else None


def _policy_options(method: Method, options: Mapping[str, Any]) -> dict[str, Any]:
    """What the loader receives: the YAML fills in what the run did not choose."""
    return {
        **options,
        "checkpoint": options.get("checkpoint") or method.checkpoint,
        "parameters": {**method.parameters, **dict(options.get("planner") or {})},
    }


def create_controller(name: str, env: Any, options: Mapping[str, Any]) -> Controller:
    """Controller of a registered method. ``options["setup"]`` reuses a policy already loaded."""
    method = get_method(name)
    _check_kinematics(env.sim.robot_list, method)
    perception = options.get("perception")
    if method.is_learned:
        setup = options.get("setup") or load_policy(name, options)
        policy = setup.make_policy(env, _policy_options(method, options))
        return PolicyController(policy, perception)
    planner = method.load()(**planner_parameters(name, env, options))
    return PlannerController(
        planner, perception, float(options.get("radius_factor", RADIUS_FACTOR))
    )
