"""Liga um planejador geométrico ao IR-Sim: lê o mundo, chama o planejador e devolve comandos.

O tipo do planejador sai da interface dele:

* ``compute_velocity``: planejador holonômico (ORCA, RVO, VO, AVOCADO). Devolve velocidades no
  mundo, convertidas para o comando [frente, lateral] de cada robô;
* ``compute_control``: planejador diferencial (S-ORCA, NH-ORCA, DWA). Devolve [v, w].

Os comandos saem como o método pediu, sem saturação: quem satura é o ambiente, e o benchmark
mede a violação cinemática antes disso.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.onboard_converter import tracking_error
from src.scene import (
    Obstacles,
    goal,
    heading,
    position,
    radius,
    read_obstacles,
    update_moving,
    velocity,
    world_to_command,
)


# Os planejadores veem os robôs e os obstáculos móveis 10% maiores. As garantias dos artigos
# são de distância zero entre discos, e um toque por arredondamento já conta como colisão. O
# valor é o do código dos autores do AVOCADO, que o usam no método deles e no ORCA de comparação.
RADIUS_FACTOR = 1.1


class IRSimAdapter:
    def __init__(
        self, planner: Any, *, perception: Any = None, radius_factor: float = RADIUS_FACTOR
    ) -> None:
        self.planner = planner
        self.perception = perception
        self.radius_factor = float(radius_factor)
        self._obstacles: Obstacles | None = None

    def reset(self, seed: int | None = None) -> None:
        """Novo episódio: relê o mapa e zera o estado interno do planejador."""
        self._obstacles = None
        self.planner.reset(seed)

    def act(self, sim: Any, observation: Any = None) -> np.ndarray:
        """Comandos (N, 2) na cinemática nativa do planejador."""
        del observation  # o estado vem do simulador
        robots = sim.robot_list
        obstacles = self._read_obstacles(sim)
        positions = np.stack([position(robot) for robot in robots])
        velocities = np.stack([velocity(robot) for robot in robots])
        goals = np.stack([goal(robot) for robot in robots])
        radii = np.array([self.radius_factor * radius(r) + tracking_error(r) for r in robots])
        views = self._views(positions, velocities, obstacles)

        if hasattr(self.planner, "compute_control"):
            return self._controls(robots, positions, velocities, goals, radii, obstacles, views)
        if views is None:
            world = self.planner.compute_velocities(positions, velocities, goals, radii, obstacles)
        else:
            world = np.stack(
                [
                    self.planner.compute_velocity(i, *view[:2], goals, radii, view[2])
                    for i, view in enumerate(views)
                ]
            )
        return np.stack([world_to_command(r, v) for r, v in zip(robots, world)])

    def _controls(
        self, robots, positions, velocities, goals, radii, obstacles, views
    ) -> np.ndarray:
        thetas = np.array([heading(robot) for robot in robots])
        commands = np.stack(
            [np.asarray(robot.velocity, dtype=np.float64).reshape(-1)[:2] for robot in robots]
        )
        # O NH-ORCA usa as velocidades holonômicas planejadas, que os robôs comunicam entre si.
        current_velocities = getattr(self.planner, "current_velocities", None)
        if current_velocities is not None:
            stopped = np.array([bool(getattr(r, "stop_flag", False)) for r in robots])
            velocities = current_velocities(velocities, stopped)

        controls = np.empty((len(robots), 2))
        for i in range(len(robots)):
            seen = (positions, velocities, commands, obstacles)
            if views is not None:
                # Dos outros, o robô só conhece a posição e a velocidade que percebeu.
                seen_pos, seen_vel, seen_obstacles = views[i]
                seen_vel = np.where(np.arange(len(robots))[:, None] == i, velocities, seen_vel)
                forward = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
                seen_commands = np.stack(
                    [np.sum(seen_vel * forward, axis=1), np.zeros(len(robots))], axis=1
                )
                seen_commands[i] = commands[i]
                seen = (seen_pos, seen_vel, seen_commands, seen_obstacles)
            controls[i] = self.planner.compute_control(
                i, seen[0], thetas, seen[1], seen[2], goals, radii, seen[3]
            )
        return controls

    def _read_obstacles(self, sim: Any) -> Obstacles:
        """Os estáticos são lidos uma vez por episódio; os móveis, a cada passo."""
        if self._obstacles is None:
            self._obstacles = read_obstacles(sim)
        else:
            self._obstacles = update_moving(sim, self._obstacles)
        obstacles = self._obstacles
        return obstacles._replace(moving_radii=self.radius_factor * obstacles.moving_radii)

    def _views(self, positions, velocities, obstacles):
        """O que cada robô percebe: [(posições, velocidades, obstáculos)], ou None sem ruído."""
        if self.perception is None or not self.perception.enabled:
            return None
        n = len(positions)
        seen_pos, seen_vel = self.perception.observe_per_observer(
            np.concatenate([positions, obstacles.moving_pos]),
            np.concatenate([velocities, obstacles.moving_vel]),
            n,
        )
        return [
            (p[:n], v[:n], obstacles._replace(moving_pos=p[n:], moving_vel=v[n:]))
            for p, v in zip(seen_pos, seen_vel)
        ]
