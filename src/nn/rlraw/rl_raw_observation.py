"""Observação do RL-RAW a partir do estado do IR-Sim, via ObservationAdapter do IRSimGymEnv.

Entradas da CNNPolicy do autor (por robô):
  * scan  (3, 512): últimas 3 leituras do laser, normalizadas como ``range/6 - 0.5``
  * goal  (2,)    : meta no referencial do robô, em metros (sem normalizar)
  * speed (2,)    : [v, w] atuais (odometria)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from src.nn.rlraw.utils.lidar import Lidar2D, polygon_to_segments

Observation = dict[str, np.ndarray]

_EMPTY_CIRCLES = np.empty((0, 3), dtype=np.float64)
_EMPTY_SEGMENTS = np.empty((0, 2, 2), dtype=np.float64)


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
        self._frames: np.ndarray | None = None
        self._static_circles = _EMPTY_CIRCLES
        self._static_segments = _EMPTY_SEGMENTS
        self._dynamic_obstacles: list[Any] = []
        self._set_space(1)

    # ------------------------------------------------------------------ espaço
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

    # ---------------------------------------------------------------- geometria
    @staticmethod
    def _speed(obstacle: Any) -> float:
        value = getattr(obstacle, "velocity_xy", None)
        if value is None:
            value = getattr(obstacle, "velocity", None)
        if value is None:
            return 0.0
        return float(np.linalg.norm(np.asarray(value, dtype=np.float64)))

    def _is_dynamic(self, obstacle: Any) -> bool:
        kinematics = getattr(obstacle, "kinematics", None)
        return kinematics not in (None, "static") or self._speed(obstacle) > 1e-6

    @staticmethod
    def _obstacle_geometry(obstacle: Any) -> tuple[np.ndarray, np.ndarray]:
        """Círculo analítico para ``circle``; arestas dos vértices para o resto."""
        shape = getattr(obstacle, "shape", None)
        state = np.asarray(obstacle.state, dtype=np.float64).reshape(-1)
        radius = float(np.asarray(getattr(obstacle, "radius", 0.0)).reshape(-1)[0])
        circle = np.array([[state[0], state[1], radius]], dtype=np.float64)
        if shape == "circle":
            return circle, _EMPTY_SEGMENTS

        vertices = getattr(obstacle, "vertices", None)
        if vertices is None:
            vertices = getattr(obstacle, "vertex", None)
        if vertices is not None:
            vertices = np.asarray(vertices, dtype=np.float64)
            if vertices.ndim == 2 and vertices.shape[0] == 2 and vertices.shape[1] >= 2:
                segments = polygon_to_segments(vertices.T, closed=shape != "linestring")
                return _EMPTY_CIRCLES, segments
        return circle, _EMPTY_SEGMENTS  # fallback: círculo envolvente

    def _collect(self, obstacles: list[Any]) -> tuple[np.ndarray, np.ndarray]:
        circles, segments = [], []
        for obstacle in obstacles:
            c, s = self._obstacle_geometry(obstacle)
            if len(c):
                circles.append(c)
            if len(s):
                segments.append(s)
        return (
            np.concatenate(circles) if circles else _EMPTY_CIRCLES,
            np.concatenate(segments) if segments else _EMPTY_SEGMENTS,
        )

    # --------------------------------------------------- protocolo do IRSimGymEnv
    def reset(self, sim: Any) -> None:
        """Chamado a cada (re)criação do simulador: zera o histórico e cacheia o estático."""
        self._frames = None
        self._set_space(len(sim.robot_list))
        static = [o for o in sim.obstacle_list if not self._is_dynamic(o)]
        self._dynamic_obstacles = [o for o in sim.obstacle_list if self._is_dynamic(o)]
        self._static_circles, self._static_segments = self._collect(static)

    def observe(self, sim: Any, observation: Observation) -> Observation:
        robots = np.asarray(observation["robots"], dtype=np.float64)  # x,y,th,gx,gy,vx,vy,r
        count = len(robots)

        dynamic_circles, dynamic_segments = self._collect(self._dynamic_obstacles)
        base_circles = np.concatenate([self._static_circles, dynamic_circles])
        base_segments = np.concatenate([self._static_segments, dynamic_segments])
        robot_circles = robots[:, [0, 1, 7]]

        frame = np.empty((count, self.lidar.num_beams), dtype=np.float32)
        for index in range(count):
            others = np.delete(robot_circles, index, axis=0)  # o próprio robô não se vê
            ranges = self.lidar.scan(
                robots[index, :2],
                robots[index, 2],
                np.concatenate([base_circles, others]),
                base_segments,
            )
            frame[index] = ranges / self.lidar.max_range - 0.5

        # Mesmo comportamento do autor: pilha iniciada com o 1º frame repetido.
        if self._frames is None or self._frames.shape[0] != count:
            self._frames = np.repeat(frame[:, None, :], self.history, axis=1)
        else:
            self._frames[:, :-1] = self._frames[:, 1:]
            self._frames[:, -1] = frame

        dx, dy = robots[:, 3] - robots[:, 0], robots[:, 4] - robots[:, 1]
        cos_t, sin_t = np.cos(robots[:, 2]), np.sin(robots[:, 2])
        goal = np.stack([dx * cos_t + dy * sin_t, -dx * sin_t + dy * cos_t], axis=1)

        speed = np.zeros((count, 2), dtype=np.float32)
        for index, robot in enumerate(sim.robot_list):
            velocity = np.asarray(robot.velocity, dtype=np.float64).reshape(-1)  # [v, w] (diff)
            speed[index, : min(2, velocity.size)] = velocity[:2]

        return {
            "scan": self._frames.copy(),
            "goal": goal.astype(np.float32),
            "speed": speed,
        }