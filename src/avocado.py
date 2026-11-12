"""
Wrapper reutilizável para o planejador AVOCADO (C++/Cython).
"""

from __future__ import annotations

from typing import Any

import avocado
import numpy as np


class PyAVOCADO:
    """Gerencia uma instância stateful de avocado.PyRVOSimulator por episódio."""

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.0,
        neighbor_dist: float = 6.0,
        max_neighbors: int = 10,
        time_horizon: float = 1.5,
        time_horizon_obst: float = 1.5,
        default_radius: float = 0.3,
        arrival_threshold: float = 0.2,
    ) -> None:
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.neighbor_dist = float(neighbor_dist)
        self.max_neighbors = int(max_neighbors)
        self.time_horizon = float(time_horizon)
        self.time_horizon_obst = float(time_horizon_obst)
        self.default_radius = float(default_radius)
        self.arrival_threshold = float(arrival_threshold)

        self._sim: Any = None
        self._robot_agent_ids: list[int] = []
        self._dyn_obs_agent_ids: list[int] = []

    def reset(self) -> None:
        """Descarta o simulador interno para que o próximo episódio reinicie as opiniões."""
        self._sim = None
        self._robot_agent_ids = []
        self._dyn_obs_agent_ids = []

    @staticmethod
    def _ensure_ccw(vertices: np.ndarray) -> list[tuple[float, float]]:
        """Garante orientação anti-horária (CCW) exigida pelo RVO2/AVOCADO para obstáculos."""
        x = vertices[:, 0]
        y = vertices[:, 1]
        signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        ordered = vertices[::-1] if signed_area < 0.0 else vertices
        return [(float(px), float(py)) for px, py in ordered]

    @staticmethod
    def _circle_to_ccw_polygon(
        center: np.ndarray, radius: float, num_sides: int = 12
    ) -> list[tuple[float, float]]:
        """Aproxima um obstáculo circular estático como polígono regular CCW."""
        angles = np.linspace(0.0, 2.0 * np.pi, num_sides, endpoint=False)
        return [
            (
                float(center[0] + radius * np.cos(a)),
                float(center[1] + radius * np.sin(a)),
            )
            for a in angles
        ]

    def init_episode(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        radii: np.ndarray,
        max_speeds: np.ndarray | None = None,
        static_polygons: list[np.ndarray] | None = None,
        static_circles: list[tuple[np.ndarray, float]] | None = None,
        dynamic_obstacles: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
    ) -> None:
        """Constrói o mundo interno do AVOCADO no início de um episódio."""
        num_robots = len(positions)
        if max_speeds is None:
            max_speeds = np.full(num_robots, self.v_max, dtype=np.float64)

        sim = avocado.PyRVOSimulator(
            self.dt,
            self.neighbor_dist,
            self.max_neighbors,
            self.time_horizon,
            self.time_horizon_obst,
            self.default_radius,
            float(np.max(max_speeds)) if num_robots > 0 else self.v_max,
        )

        # 1. Obstáculos estáticos (polígonos e círculos)
        for poly in static_polygons or []:
            if len(poly) >= 3:
                sim.addObstacle(self._ensure_ccw(poly))
        for center, radius in static_circles or []:
            sim.addObstacle(self._circle_to_ccw_polygon(center, radius))
        sim.processObstacles()

        # 2. Robôs controlados pelo AVOCADO
        robot_ids = []
        for i in range(num_robots):
            aid = sim.addAgent(
                (float(positions[i, 0]), float(positions[i, 1])),
                self.neighbor_dist,
                self.max_neighbors,
                self.time_horizon,
                self.time_horizon_obst,
                float(radii[i]),
                float(max_speeds[i]),
                (float(velocities[i, 0]), float(velocities[i, 1])),
            )
            robot_ids.append(aid)

        # 3. Obstáculos dinâmicos como agentes externos (AVOCADO adapta a opinião a eles)
        dyn_ids = []
        for pos, vel, rad in dynamic_obstacles or []:
            obs_speed = max(float(np.linalg.norm(vel)), self.v_max)
            aid = sim.addAgent(
                (float(pos[0]), float(pos[1])),
                self.neighbor_dist,
                self.max_neighbors,
                self.time_horizon,
                self.time_horizon_obst,
                float(rad),
                obs_speed,
                (float(vel[0]), float(vel[1])),
            )
            dyn_ids.append(aid)

        self._sim = sim
        self._robot_agent_ids = robot_ids
        self._dyn_obs_agent_ids = dyn_ids

    def step(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        max_speeds: np.ndarray | None = None,
        dynamic_obstacles: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
    ) -> np.ndarray:
        """Sincroniza o estado atual, executa 1 passo de opinião + ORCA e retorna velocidades globais."""
        if self._sim is None:
            raise RuntimeError("PyAVOCADO.init_episode() deve ser chamado antes de step().")

        num_robots = len(positions)
        if max_speeds is None:
            max_speeds = np.full(num_robots, self.v_max, dtype=np.float64)

        # Atualiza estado real dos robôs e define v_pref direto para o alvo (sem viés artificial)
        for i, aid in enumerate(self._robot_agent_ids):
            pos = positions[i]
            vel = velocities[i]
            goal = goals[i]

            self._sim.setAgentPosition(aid, (float(pos[0]), float(pos[1])))
            self._sim.setAgentVelocity(aid, (float(vel[0]), float(vel[1])))

            to_goal = goal - pos
            dist = float(np.linalg.norm(to_goal))
            if dist <= self.arrival_threshold or dist < 1e-9:
                v_pref = (0.0, 0.0)
            else:
                speed = min(float(max_speeds[i]), dist / self.dt)
                v_pref = (
                    float((to_goal[0] / dist) * speed),
                    float((to_goal[1] / dist) * speed),
                )
            self._sim.setAgentPrefVelocity(aid, v_pref)

        # Atualiza posição/velocidade de obstáculos dinâmicos, se houver
        for aid, (pos, vel, _) in zip(self._dyn_obs_agent_ids, dynamic_obstacles or []):
            self._sim.setAgentPosition(aid, (float(pos[0]), float(pos[1])))
            self._sim.setAgentVelocity(aid, (float(vel[0]), float(vel[1])))
            self._sim.setAgentPrefVelocity(aid, (float(vel[0]), float(vel[1])))

        self._sim.doStep()

        new_velocities = np.zeros((num_robots, 2), dtype=np.float64)
        for i, aid in enumerate(self._robot_agent_ids):
            vx, vy = self._sim.getAgentVelocity(aid)
            new_velocities[i, 0] = vx
            new_velocities[i, 1] = vy
        return new_velocities