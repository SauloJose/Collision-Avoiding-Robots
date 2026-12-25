"""Controllers that run the methods of ``conf/methods`` in the benchmark."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np

from src.adapter import RADIUS_FACTOR, IRSimAdapter
from src.bench.methods import SCENARIO_VALUES, Method, PolicySetup, get_method


class Controller(Protocol):
    """What drives the team: ``IRSimAdapter`` (geometric planners) or ``PolicyController``."""

    def reset(self, seed: int | None = None) -> None:
        """Beginning of an episode."""

    def sense(self, sim: Any) -> None:
        """Reads the sensors of the method. The runner leaves it out of the decision time."""

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Commands (N, 2) of the team, as the method asked for them."""


class PolicyController:
    """Learned method: from the state of the world to the observation of its network, and from
    the output of the network to the commands. All of it is the decision, as in the planners."""

    def __init__(self, policy: Any, observation_adapter: Any = None) -> None:
        self.policy = policy
        self.observation_adapter = observation_adapter  # None: the policy reads the world itself
        self._new_episode = True

    def reset(self, seed: int | None = None) -> None:
        del seed  # the policies draw nothing
        self._new_episode = True
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()

    def sense(self, sim: Any) -> None:
        """Reads the LiDAR of the method, if it has one of its own. ``act`` works without it."""
        self._start(sim)
        read_sensor = getattr(self.observation_adapter, "sense", None)
        if read_sensor is not None:
            read_sensor(sim)

    def _start(self, sim: Any) -> None:
        if self._new_episode and self.observation_adapter is not None:
            self.observation_adapter.reset(sim)
        self._new_episode = False

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        self._start(sim)
        if self.observation_adapter is not None:
            observation = self.observation_adapter.observe(sim, observation)
        action = self.policy.act(observation)
        native_actions = getattr(self.policy, "native_actions", None)
        return action if native_actions is None else native_actions(sim, action)


def _check_kinematics(robots: Any, method: Method) -> None:
    """Every robot must accept commands in the kinematics of the method.

    In the YAMLs that mix kinematics this already holds when the controller is created: the
    robots of the other kinematics have an onboard converter (``src/onboard_converter.py``).
    """
    kinematics = {str(robot.kinematics).lower() for robot in robots}
    if kinematics != {method.kinematics}:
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
        **(options.get("planner") or {}),
    }


def load_policy(name: str, options: Mapping[str, Any]) -> PolicySetup | None:
    """Loads a learned method (network, observation), once per run. None in the planners.

    The networks run on one core, as the planners do, so the decision times are comparable. It is
    also faster: the networks are small, and the other cores would only wait for each other.
    """
    method = get_method(name)
    if not method.is_learned:
        return None
    import torch  # takes seconds to import, and the planners do not need it

    torch.set_num_threads(1)
    return method.load()(_policy_options(method, options))


def _policy_options(method: Method, options: Mapping[str, Any]) -> dict[str, Any]:
    """What the loader receives: the YAML fills in what the run did not choose."""
    return {
        **options,
        "checkpoint": options.get("checkpoint") or method.checkpoint,
        "parameters": {**method.parameters, **(options.get("planner") or {})},
    }


def create_controller(name: str, env: Any, options: Mapping[str, Any]) -> Controller:
    """Controller of a registered method. ``options["setup"]`` reuses a policy already loaded."""
    method = get_method(name)
    _check_kinematics(env.sim.robot_list, method)
    if method.is_learned:
        setup = options.get("setup") or load_policy(name, options)
        adapter = setup.observation_adapter
        if adapter is not None:
            adapter.perception = options.get("perception")
        return PolicyController(setup.make_policy(env, _policy_options(method, options)), adapter)
    return IRSimAdapter(
        method.load()(**planner_parameters(name, env, options)),
        perception=options.get("perception"),
        radius_factor=options.get("radius_factor", RADIUS_FACTOR),
    )
