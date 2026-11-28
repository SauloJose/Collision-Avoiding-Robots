"""Adapters that expose the existing navigation methods to the benchmark."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np


class Controller(Protocol):
    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray: ...

    def reset(self) -> None: ...


ControllerFactory = Callable[[Any, dict[str, Any]], Controller]

# Métodos de nível agente que já recebem percepção ruidosa (src/bench/perception.py).
PERCEPTION_WIRED = frozenset({
    "avocado", "vo", "orca", "rvo", "sorca", "nhorca", "hpstn"
})


def _is_dynamic_obstacle(obstacle: Any, velocity: np.ndarray) -> bool:
    kinematics = getattr(obstacle, "kinematics", None)
    return (kinematics not in (None, "static")) or bool(np.linalg.norm(velocity) > 1e-6)


def _linear_speed_limit(robot: Any) -> float:
    """Limite de velocidade linear do robô (diff: só o componente v; omni: o maior |componente|)."""
    vel_max = np.abs(np.asarray(robot.vel_max, dtype=np.float64).reshape(-1))
    if str(getattr(robot, "kinematics", "")).lower() == "diff":
        return float(vel_max[0])
    return float(np.max(vel_max))


def _check_kinematics(
    robots: Any, options: dict[str, Any], expected: str, name: str, label: str | None = None
) -> None:
    """Valida a cinemática dos robôs, exceto no cenário 1 misto.

    ``options["mixed_kinematics"]`` é ligado pelo benchmark só no cenário 1 (YAML com
    omni E diff, com o MixedKinematicsAdapter ativo). Lá a trava é dispensada, porque o
    adaptador converte o comando do método para a cinemática de cada robô. Fora dele,
    a trava continua valendo.
    """
    kinematics = {str(robot.kinematics).lower() for robot in robots}
    if options.get("mixed_kinematics") and kinematics <= {"omni", "diff"}:
        return
    if not robots or kinematics != {expected}:
        raise ValueError(
            f"{name} supports only {label or repr(expected)} robots in this "
            f"benchmark adapter; scenario has {sorted(kinematics)}."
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


class AdapterController:
    def __init__(
        self,
        planner: Any,
        mode: int,
        *,
        safety_margin: float,
        arrival_threshold: float = 0.1,
        perception: Any = None,
    ) -> None:
        from src.adapter import IRSimAdapter

        self.perception = perception
        self._episode_seed = 0
        self.adapter = IRSimAdapter(
            planner=planner,
            mode=mode,
            safety_margin=safety_margin,
            arrival_threshold=arrival_threshold,
            perception=perception,
            clip_commands=False,
        )

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        return self.adapter.act(sim, observation)

    def reset(self) -> None:
        if self.perception is not None:
            self.perception.reset(self._episode_seed)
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
        _check_kinematics(robots, options, "omni", "VO", "omnidirectional")
        max_speed = max(_linear_speed_limit(robot) for robot in robots)
        self.planner = PyVO(
            dt=float(env.sim.step_time),
            v_max=max_speed,
            a_max=float(options.get("max_acceleration", 2.0)),
            n_samples=int(options.get("n_samples", 30)),
        )
        self.safety_margin = float(options.get("safety_margin", 0.1))
        self.perception = options.get("perception")
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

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

        # Percepção ruidosa: só robôs e obstáculos dinâmicos; a pose própria é exata.
        n_robots = len(robot_list)
        dyn_idx = [
            k
            for k, obstacle in enumerate(sim.obstacle_list)
            if _is_dynamic_obstacle(obstacle, np.asarray(obstacles[k]["v"], dtype=np.float64))
        ]
        view_pos = view_vel = None
        if self.perception is not None and self.perception.enabled:
            ent_pos = np.array(
                [*positions, *[obstacles[k]["pos"] for k in dyn_idx]], dtype=np.float64
            ).reshape(-1, 2)
            ent_vel = np.array(
                [*velocities, *[obstacles[k]["v"] for k in dyn_idx]], dtype=np.float64
            ).reshape(-1, 2)
            view_pos, view_vel = self.perception.observe_per_observer(
                ent_pos, ent_vel, n_robots
            )

        commands = np.zeros((n_robots, 2), dtype=np.float64)
        for robot_id in range(n_robots):
            if view_pos is None:
                other_agents = [
                    {
                        "pos": positions[other_id],
                        "v": velocities[other_id],
                        "radius": radii[other_id],
                    }
                    for other_id in range(n_robots)
                    if other_id != robot_id
                ]
                visible_obstacles = obstacles
            else:
                other_agents = [
                    {
                        "pos": view_pos[robot_id, other_id],
                        "v": view_vel[robot_id, other_id],
                        "radius": radii[other_id],
                    }
                    for other_id in range(n_robots)
                    if other_id != robot_id
                ]
                visible_obstacles = list(obstacles)
                for j, k in enumerate(dyn_idx):
                    visible_obstacles[k] = {
                        **obstacles[k],
                        "pos": view_pos[robot_id, n_robots + j],
                        "v": view_vel[robot_id, n_robots + j],
                    }
            world_velocity = self.planner.select_velocity(
                positions[robot_id],
                velocities[robot_id],
                radii[robot_id],
                [*other_agents, *visible_obstacles],
                goals[robot_id],
            )
            commands[robot_id] = geometry._world_velocity_to_command(
                robot_list[robot_id],
                world_velocity,
            )
        return commands

    def reset(self) -> None:
        if self.perception is not None:
            self.perception.reset(self._episode_seed)


class DWAController:
    """Run DWA independently for each robot in a differential-drive team."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        from src.dwa import DWA

        robots = env.sim.robot_list
        _check_kinematics(robots, options, "diff", "DWA", "differential-drive")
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
    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        del env
        self.policy = options["policy"]
        self.perception = options.get("perception")
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        normalized_actions = self.policy.act(observation)
        return self.policy.native_actions(sim, normalized_actions)

    def reset(self) -> None:
        if self.perception is not None:
            self.perception.reset(self._episode_seed)
            
class AVOCADOController:
    """Run the compiled AVOCADO planner for omnidirectional robot teams."""

    def __init__(self, env: Any, options: dict[str, Any]) -> None:
        from src.adapter import IRSimAdapter
        from src.avocado import PyAVOCADO

        robots = env.sim.robot_list
        _check_kinematics(robots, options, "omni", "AVOCADO")

        self.safety_margin = float(options.get("safety_margin", 0.1))
        self._geometry = IRSimAdapter(planner=None, safety_margin=self.safety_margin)

        max_speed = max(_linear_speed_limit(robot) for robot in robots)
        default_radius = float(self._geometry._extract_radius(robots[0]) + self.safety_margin)

        self.planner = PyAVOCADO(
            dt=float(env.sim.step_time),
            v_max=max_speed,
            neighbor_dist=float(options.get("neighbor_dist", 10.0)),
            max_neighbors=int(options.get("max_neighbors", 14)),
            time_horizon=float(options.get("time_horizon", 1.0)),
            time_horizon_obst=float(options.get("time_horizon_obst", 3.0)),
            default_radius=default_radius,
            arrival_threshold=float(options.get("arrival_threshold", 0.2)),
            base_bias=float(options.get("base_bias", 0.15)),
            noise_scale=float(options.get("noise_scale", 0.02)),
        )
        self._initialized = False
        self.perception = options.get("perception")
        self._episode_seed = 0

    def set_episode_seed(self, seed: int) -> None:
        self._episode_seed = int(seed)

    def reset(self) -> None:
        self.planner.reset(self._episode_seed)
        if self.perception is not None:
            self.perception.reset(self._episode_seed)
        self._initialized = False

    def _split_obstacles(
        self, sim: Any
    ) -> tuple[
        list[np.ndarray],
        list[tuple[np.ndarray, float]],
        list[tuple[np.ndarray, np.ndarray, float]],
    ]:
        static_polygons: list[np.ndarray] = []
        static_circles: list[tuple[np.ndarray, float]] = []
        dynamic_obstacles: list[tuple[np.ndarray, np.ndarray, float]] = []

        for obs in sim.obstacle_list:
            vel = self._geometry._extract_world_velocity(obs)
            kinematics = getattr(obs, "kinematics", None)
            is_dynamic = (kinematics not in (None, "static")) or (np.linalg.norm(vel) > 1e-6)

            if is_dynamic:
                center = self._geometry._extract_center(obs)
                radius = self._geometry._extract_radius(obs) + self.safety_margin
                dynamic_obstacles.append((center, vel, radius))
            else:
                verts_xy = self._geometry._get_polygon_xy(obs)
                if verts_xy is not None and len(verts_xy) >= 3:
                    static_polygons.append(verts_xy)
                else:
                    center = self._geometry._extract_center(obs)
                    radius = self._geometry._extract_radius(obs) + self.safety_margin
                    static_circles.append((center, radius))

        return static_polygons, static_circles, dynamic_obstacles

    def act(self, sim: Any, observation: dict[str, np.ndarray]) -> np.ndarray:
        del observation
        robots = sim.robot_list
        positions = np.array(
            [self._geometry._extract_vec2(r, "state") for r in robots],
            dtype=np.float64,
        )
        velocities = np.array(
            [self._geometry._extract_world_velocity(r) for r in robots],
            dtype=np.float64,
        )
        radii = np.array(
            [self._geometry._extract_radius(r) + self.safety_margin for r in robots],
            dtype=np.float64,
        )
        max_speeds = np.array(
            [_linear_speed_limit(r) for r in robots],
            dtype=np.float64,
        )
        goals = np.array(
            [
                self._geometry._extract_vec2(r, "goal") if r.goal is not None else positions[i]
                for i, r in enumerate(robots)
            ],
            dtype=np.float64,
        )

        static_polygons, static_circles, dynamic_obstacles = self._split_obstacles(sim)

        # Percepção ruidosa (visão global única: o AVOCADO tem um simulador conjunto).
        if self.perception is not None and self.perception.enabled:
            n = len(robots)
            ent_pos = np.array(
                [*positions, *[d[0] for d in dynamic_obstacles]], dtype=np.float64
            ).reshape(-1, 2)
            ent_vel = np.array(
                [*velocities, *[d[1] for d in dynamic_obstacles]], dtype=np.float64
            ).reshape(-1, 2)
            seen_pos, seen_vel = self.perception.observe_shared(ent_pos, ent_vel)
            positions, velocities = seen_pos[:n], seen_vel[:n]
            dynamic_obstacles = [
                (seen_pos[n + k], seen_vel[n + k], d[2])
                for k, d in enumerate(dynamic_obstacles)
            ]

        if not self._initialized:
            self.planner.init_episode(
                positions=positions,
                velocities=velocities,
                radii=radii,
                max_speeds=max_speeds,
                static_polygons=static_polygons,
                static_circles=static_circles,
                dynamic_obstacles=dynamic_obstacles,
            )
            self._initialized = True

        world_velocities = self.planner.step(
            positions=positions,
            velocities=velocities,
            goals=goals,
            max_speeds=max_speeds,
            dynamic_obstacles=dynamic_obstacles,
        )

        commands = np.zeros((len(robots), 2), dtype=np.float64)
        for i, (robot, world_vel) in enumerate(zip(robots, world_velocities)):
            commands[i] = self._geometry._world_velocity_to_command(robot, world_vel)
        return commands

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
    _check_kinematics(robots, options, expected_kinematics, algorithm)

    dt = float(sim.step_time)
    max_speed = max(_linear_speed_limit(robot) for robot in robots)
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

        w_limits = [
            float(np.abs(np.asarray(robot.vel_max, dtype=np.float64).reshape(-1)[1]))
            for robot in robots
            if np.asarray(robot.vel_max).size >= 2
        ]
        nhorca_kwargs = {
            **common,
            "T_maneuver": float(options.get("T_maneuver", 0.35)),
            "w_max": (
                float(options["w_max"])
                if options.get("w_max") is not None
                else (max(w_limits) if w_limits else 1.5)
            ),
        }
        for key in ("t_h", "d_max", "max_neighbors", "base_bias", "E", "n_rays", "p_ahv_mode", "wheel_base"):
            if key in options and options[key] is not None:
                nhorca_kwargs[key] = options[key]
        planner = PyNHORCA(**nhorca_kwargs)
    else:
        raise ValueError(f"Unsupported adapter planner: {algorithm}")

    return AdapterController(
        planner,
        getattr(Mode, mode_name),
        safety_margin=float(options.get("safety_margin", 0.1)),
        arrival_threshold=float(options.get("arrival_threshold", 0.1)),
    )


def _rlrvo_controller(env: Any, options: dict[str, Any]) -> Controller:
    from src.nn.rlrvo.rl_rvo_policy import RLRVOConfig, RLRVOPolicy

    config = RLRVOConfig(
        arrival_threshold=float(options.get("arrival_threshold", 0.1)),
    )
    device = options.get("device", "cpu")
    checkpoint = options.get("checkpoint")
    if checkpoint is None:
        policy = RLRVOPolicy(env, config=config, device=device)
    else:
        policy = RLRVOPolicy(env, checkpoint=checkpoint, config=config, device=device)
    return ObservationController(policy)


def _rlraw_controller(env: Any, options: dict[str, Any]) -> Controller:
    _check_kinematics(
        env.sim.robot_list, options, "diff", "RL-RAW", "differential-drive"
    )
    return ObservationController(options["policy"])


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
    register_method("rlraw", _rlraw_controller)
    register_method("avocado", AVOCADOController)


_register_builtin_methods()