"""Observação do RL-RAW a partir do estado do IR-Sim, via ObservationAdapter do IRSimGymEnv.

Entradas da CNNPolicy do autor (por robô), como em ``circle_world.py``:
  * scan  (3, 512): últimas 3 leituras do laser, uma por passo, como ``range/6 - 0.5``
  * goal  (2,)    : meta no referencial do robô, em metros (sem normalizar)
  * speed (2,)    : [v, w] atuais (odometria)

O laser do treino (Stage: 512 feixes, 180 graus, 6 m, no centro do robô) é calculado aqui
sobre a geometria real dos obstáculos e dos outros robôs. Se o YAML configura um ``lidar2d``
com ruído, o mesmo desvio-padrão é somado a cada feixe, com o gerador do IR-Sim.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from irsim.util.random import rng

from src.nn.rlraw.utils.lidar import Lidar2D, polygon_to_segments
from src.scene import is_circle, is_moving, vertices

Observation = dict[str, np.ndarray]

_EMPTY_CIRCLES = np.empty((0, 3), dtype=np.float64)
_EMPTY_SEGMENTS = np.empty((0, 2, 2), dtype=np.float64)


def _geometry(obj: Any) -> tuple[np.ndarray, np.ndarray]:
    """Círculo analítico para ``circle``; arestas dos vértices para o resto."""
    if is_circle(obj):
        state = np.asarray(obj.state, dtype=np.float64).reshape(-1)
        size = float(np.asarray(obj.radius).reshape(-1)[0])
        return np.array([[state[0], state[1], size]]), _EMPTY_SEGMENTS
    if obj.shape == "linestring":
        points = np.asarray(obj.vertices, dtype=np.float64)
        points = points.T if points.shape[0] == 2 else points
        return _EMPTY_CIRCLES, polygon_to_segments(points, closed=False)
    return _EMPTY_CIRCLES, polygon_to_segments(vertices(obj))


def _collect(objects: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [_geometry(obj) for obj in objects]
    return (
        np.concatenate([_EMPTY_CIRCLES, *(c for c, _ in pairs)]),
        np.concatenate([_EMPTY_SEGMENTS, *(s for _, s in pairs)]),
    )


class RLRAWObservationAdapter:
    """Implementa o protocolo ``ObservationAdapter`` de ``src.gymnasium_env``."""

    def __init__(
        self,
        *,
        num_beams: int = 512,
        history: int = 3,
        fov: float = np.pi,
        max_range: float = 6.0,
    ) -> None:
        self.history = int(history)
        self.lidar = Lidar2D(num_beams=num_beams, fov=fov, max_range=max_range)
        self._stack: np.ndarray | None = None
        self._static = (_EMPTY_CIRCLES, _EMPTY_SEGMENTS)
        self._moving: list[Any] = []
        self._set_space(1)

    def _set_space(self, robot_count: int) -> None:
        inf = np.inf
        self.observation_space = spaces.Dict(
            {
                "scan": spaces.Box(
                    -0.5, 0.5, (robot_count, self.history, self.lidar.num_beams), np.float32
                ),
                "goal": spaces.Box(-inf, inf, (robot_count, 2), np.float32),
                "speed": spaces.Box(-inf, inf, (robot_count, 2), np.float32),
            }
        )

    # --------------------------------------------------- protocolo do IRSimGymEnv
    def reset(self, sim: Any) -> None:
        """Chamado a cada (re)criação do simulador: zera o histórico e relê o mapa."""
        self._stack = None
        self._set_space(len(sim.robot_list))
        self._static = _collect([o for o in sim.obstacle_list if not is_moving(o)])
        self._moving = [o for o in sim.obstacle_list if is_moving(o)]

    def _ranges(self, sim: Any, index: int, around: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        robot = sim.robot_list[index]
        state = np.asarray(robot.state, dtype=np.float64).reshape(-1)
        others = _collect([r for r in sim.robot_list if r is not robot])
        ranges = self.lidar.scan(
            state[:2],
            float(state[2]),
            np.concatenate([around[0], others[0]]),
            np.concatenate([around[1], others[1]]),
        )
        sensor = getattr(robot, "lidar", None)
        if sensor is not None and sensor.noise:
            ranges = ranges + rng.normal(0.0, sensor.std, ranges.shape)
        return np.clip(ranges, 0.0, self.lidar.max_range)

    def observe(self, sim: Any, observation: Observation) -> Observation:
        robots = np.asarray(observation["robots"], dtype=np.float64)  # x,y,th,gx,gy,vx,vy,r
        moving = _collect(self._moving)
        around = tuple(np.concatenate(pair) for pair in zip(self._static, moving))
        frame = np.stack([self._ranges(sim, i, around) for i in range(len(robots))])
        frame = (frame / self.lidar.max_range - 0.5).astype(np.float32)

        # As três últimas leituras, da mais antiga para a mais nova; no começo, a primeira se
        # repete (o ``deque`` do autor).
        if self._stack is None or len(self._stack) != len(frame):
            self._stack = np.repeat(frame[:, None], self.history, axis=1)
        else:
            self._stack = np.concatenate([self._stack[:, 1:], frame[:, None]], axis=1)

        dx, dy = robots[:, 3] - robots[:, 0], robots[:, 4] - robots[:, 1]
        cos_t, sin_t = np.cos(robots[:, 2]), np.sin(robots[:, 2])
        goal = np.stack([dx * cos_t + dy * sin_t, -dx * sin_t + dy * cos_t], axis=1)
        speed = np.stack(
            [np.asarray(r.velocity, dtype=np.float32).reshape(-1)[:2] for r in sim.robot_list]
        )
        return {"scan": self._stack.copy(), "goal": goal.astype(np.float32), "speed": speed}
