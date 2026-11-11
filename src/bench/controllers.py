"""Adapters that expose the existing navigation methods to the benchmark."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np


class Controller(Protocol):
    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray: ...

    def reset(self) -> None: ...


ControllerFactory = Callable[[Any, dict[str, Any]], Controller]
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


class AdapterController:
    """Use a planner supported by the repository's IRSimAdapter."""

    def __init__(self, planner: Any, mode: int, *, safety_margin: float) -> None:
        from src.adapter import IRSimAdapter

        self.adapter = IRSimAdapter(
            planner=planner,
            mode=mode,
            safety_margin=safety_margin,
        )

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        return self.adapter.act(sim, observation)

    def reset(self) -> None:
        self.adapter.reset()


class ObservationController:
    """Adapt policies whose act method accepts only a Gymnasium observation."""

    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        del sim
        return self.policy.act(observation)

    def reset(self) -> None:
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset()


class VOController:
    """Run the repository's velocity-obstacle method for omnidirectional teams."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        from src.vo import PyVO

        robots = env.sim.robot_list
        kinematics = {robot.kinematics for robot in robots}
        if kinematics != {"omni"}:
            raise ValueError(
                "VO supports only omnidirectional robots in this benchmark adapter."
            )
        max_speed = max(
            float(np.max(np.abs(np.asarray(robot.vel_max, dtype=np.float64))))
            for robot in robots
        )
        self.planner = PyVO(
            dt=float(env.sim.step_time),
            v_max=max_speed,
            a_max=float(options.get("max_acceleration", 2.0)),
            n_samples=int(options.get("n_samples", 30)),
        )
        self.safety_margin = float(options.get("safety_margin", 0.1))

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        del observation
        from src.adapter import IRSimAdapter

        geometry = IRSimAdapter(planner=self.planner, safety_margin=self.safety_margin)
        robot_list = sim.robot_list
        positions = [geometry._extract_vec2(robot) for robot in robot_list]
        velocities = [geometry._extract_world_velocity(robot) for robot in robot_list]
        radii = [geometry._extract_radius(robot) + self.safety_margin for robot in robot_list]
        goals = [
            geometry._extract_vec2(robot, "goal")
            if robot.goal is not None
            else positions[index]
            for index, robot in enumerate(robot_list)
        ]
        obstacles = []
        for obstacle in sim.obstacle_list:
            obstacles.append(
                {
                    "pos": geometry._extract_center(obstacle),
                    "v": geometry._extract_world_velocity(obstacle),
                    "radius": geometry._extract_radius(obstacle) + self.safety_margin,
                }
            )

        commands = np.zeros((len(robot_list), 2), dtype=np.float64)
        for robot_id in range(len(robot_list)):
            other_agents = [
                {
                    "pos": positions[other_id],
                    "v": velocities[other_id],
                    "radius": radii[other_id],
                }
                for other_id in range(len(robot_list))
                if other_id != robot_id
            ]
            world_velocity = self.planner.select_velocity(
                positions[robot_id],
                velocities[robot_id],
                radii[robot_id],
                [*other_agents, *obstacles],
                goals[robot_id],
            )
            commands[robot_id] = geometry._world_velocity_to_command(
                robot_list[robot_id],
                world_velocity,
            )
        return commands

    def reset(self) -> None:
        pass


class DWAController:
    """Run DWA independently for each robot in a differential-drive team."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        from src.dwa import DWA

        robots = env.sim.robot_list
        if not robots or any(robot.kinematics != "diff" for robot in robots):
            raise ValueError(
                "DWA requires a scenario containing only differential-drive robots."
            )
        self.planner = DWA(
            sampling_interval=float(env.sim.step_time),
            arrival_threshold=float(options.get("arrival_threshold", 0.2)),
        )

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        del observation
        commands = []
        for robot_id in range(len(sim.robot_list)):
            command, _, _ = self.planner.step(sim, robot_id=robot_id)
            commands.append(np.asarray(command, dtype=np.float64).reshape(2))
        return np.stack(commands)

    def reset(self) -> None:
        pass


class HPSTNController:
    """Adapt pretrained HPSTN actions to the benchmark's native commands."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        self.policy = options["policy"]

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        normalized_actions = self.policy.act(observation)
        return self.policy.native_actions(sim, normalized_actions)

    def reset(self) -> None:
        pass


def _adapter_controller(
    env: Any,
    options: dict[str, Any],
    *,
    algorithm: str,
    expected_kinematics: str,
    mode_name: str,
) -> AdapterController:
    from src.adapter import Mode

    sim = env.sim
    robots = sim.robot_list
    kinematics = {robot.kinematics for robot in robots}
    if kinematics != {expected_kinematics}:
        raise ValueError(
            f"{algorithm} supports only {expected_kinematics!r} robots in this "
            f"benchmark adapter; scenario has {sorted(kinematics)}."
        )

    dt = float(sim.step_time)
    max_speed = max(
        float(
            np.max(
                np.abs(np.asarray(robot.vel_max, dtype=np.float64).reshape(-1)[:1])
                if expected_kinematics == "diff"
                else np.abs(np.asarray(robot.vel_max, dtype=np.float64))
            )
        )
        for robot in robots
    )
    max_acceleration = float(options.get("max_acceleration", 20.5))
    common = {
        "dt": dt,
        "v_max": max_speed,
        "a_max": max_acceleration,
    }

    if algorithm == "orca":
        from src.orca import PyORCA

        planner = PyORCA(**common)
    elif algorithm == "rvo":
        from src.rvo import PyRVO

        planner = PyRVO(**common)
    elif algorithm == "sorca":
        from src.sorca import PySORCA

        planner = PySORCA(**common)
    elif algorithm == "nhorca":
        from src.nhorca import PyNHORCA

        planner = PyNHORCA(**common)
    else:
        raise ValueError(f"Unsupported adapter planner: {algorithm}")

    return AdapterController(
        planner,
        getattr(Mode, mode_name),
        safety_margin=float(options.get("safety_margin", 0.1)),
    )


def _rlrvo_controller(env: Any, options: dict[str, Any]) -> Controller:
    from src.nn.rlrvo.rl_rvo_policy import RLRVOConfig, RLRVOPolicy

    config = RLRVOConfig(
        arrival_threshold=float(options.get("arrival_threshold", 0.2)),
    )
    checkpoint = options.get("checkpoint")
    if checkpoint is None:
        policy = RLRVOPolicy(env, config=config)
    else:
        policy = RLRVOPolicy(env, checkpoint=checkpoint, config=config)
    return ObservationController(policy)


def _register_builtin_methods() -> None:
    register_method(
        "orca",
        lambda env, options: _adapter_controller(
            env, options, algorithm="orca", expected_kinematics="omni", mode_name="OMNI"
        ),
    )
    register_method(
        "rvo",
        lambda env, options: _adapter_controller(
            env, options, algorithm="rvo", expected_kinematics="omni", mode_name="RVO"
        ),
    )
    register_method(
        "sorca",
        lambda env, options: _adapter_controller(
            env, options, algorithm="sorca", expected_kinematics="diff", mode_name="DIFF"
        ),
    )
    register_method(
        "nhorca",
        lambda env, options: _adapter_controller(
            env, options, algorithm="nhorca", expected_kinematics="diff", mode_name="NH"
        ),
    )
    register_method("vo", VOController)
    register_method("dwa", DWAController)
    register_method("rlrvo", _rlrvo_controller)
    register_method("hpstn", HPSTNController)


_register_builtin_methods()
