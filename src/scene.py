"""Leitura do mundo do IR-Sim, comum a todos os planejadores geométricos.

Separa os obstáculos nos três tipos que os métodos tratam de formas diferentes:

* círculos estáticos: centro e raio;
* polígonos estáticos (retângulos, polígonos e linhas): vértices em ordem anti-horária;
* obstáculos móveis: centro, velocidade no mundo e raio (círculo envolvente).

No IR-Sim um círculo também expõe ``vertices`` (64 pontos), por isso o tipo vem de
``shape`` e nunca da existência de vértices.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class Obstacles(NamedTuple):
    circle_pos: np.ndarray  # (C, 2)
    circle_radii: np.ndarray  # (C,)
    polygons: list[np.ndarray]  # cada um (V, 2), anti-horário; 2 vértices = segmento
    moving_pos: np.ndarray  # (M, 2)
    moving_vel: np.ndarray  # (M, 2)
    moving_radii: np.ndarray  # (M,)


def _flat(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=np.float64).reshape(-1)


def position(obj: Any) -> np.ndarray:
    return _flat(obj.state)[:2].copy()


def heading(obj: Any) -> float:
    state = _flat(obj.state)
    return float(state[2]) if state.size > 2 else 0.0


def goal(robot: Any) -> np.ndarray:
    """Meta do robô; sem meta, a própria posição (robô parado)."""
    return position(robot) if robot.goal is None else _flat(robot.goal)[:2].copy()


def velocity(obj: Any) -> np.ndarray:
    """Velocidade de translação no referencial do mundo."""
    value = getattr(obj, "velocity_xy", None)
    return np.zeros(2) if value is None else _flat(value)[:2].copy()


def radius(obj: Any) -> float:
    """Raio do círculo, ou do círculo envolvente de um retângulo/polígono."""
    return float(_flat(obj.radius)[0])


def vertices(obj: Any) -> np.ndarray:
    """Vértices (V, 2) em ordem anti-horária, sem repetir o primeiro no fim."""
    points = np.asarray(obj.vertices, dtype=np.float64)
    points = points.T.copy() if points.shape[0] == 2 else points.copy()
    if len(points) > 2 and np.allclose(points[0], points[-1]):
        points = points[:-1]
    x, y = points[:, 0], points[:, 1]
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return points[::-1].copy() if area < 0.0 else points


def is_circle(obj: Any) -> bool:
    return getattr(obj, "shape", "circle") == "circle"


def is_moving(obstacle: Any) -> bool:
    kinematics = getattr(obstacle, "kinematics", None)
    return kinematics not in (None, "static") or bool(np.linalg.norm(velocity(obstacle)) > 1e-6)


def speed_limit(robot: Any) -> float:
    """Velocidade linear máxima (diff: componente v; omni: raio do disco de velocidades)."""
    vel_max = np.abs(_flat(robot.vel_max))
    if str(getattr(robot, "kinematics", "")).lower() == "diff":
        return float(vel_max[0])
    return float(np.min(vel_max[:2]))


def world_to_command(robot: Any, world_velocity: np.ndarray) -> np.ndarray:
    """Velocidade no mundo -> comando [frente, lateral] do robô omnidirecional."""
    vx, vy = float(world_velocity[0]), float(world_velocity[1])
    theta = heading(robot)
    cosine, sine = np.cos(theta), np.sin(theta)
    return np.array([cosine * vx + sine * vy, -sine * vx + cosine * vy])


def read_obstacles(sim: Any) -> Obstacles:
    circle_pos, circle_radii, polygons = [], [], []
    moving_pos, moving_vel, moving_radii = [], [], []
    for obstacle in sim.obstacle_list:
        if is_moving(obstacle):
            moving_pos.append(position(obstacle))
            moving_vel.append(velocity(obstacle))
            moving_radii.append(radius(obstacle))
        elif is_circle(obstacle):
            circle_pos.append(position(obstacle))
            circle_radii.append(radius(obstacle))
        elif obstacle.shape == "linestring":
            points = np.asarray(obstacle.vertices, dtype=np.float64)
            points = points.T if points.shape[0] == 2 else points
            polygons += [points[i : i + 2].copy() for i in range(len(points) - 1)]
        else:
            polygons.append(vertices(obstacle))
    return Obstacles(
        np.array(circle_pos, dtype=np.float64).reshape(-1, 2),
        np.array(circle_radii, dtype=np.float64),
        polygons,
        np.array(moving_pos, dtype=np.float64).reshape(-1, 2),
        np.array(moving_vel, dtype=np.float64).reshape(-1, 2),
        np.array(moving_radii, dtype=np.float64),
    )


NO_OBSTACLES = Obstacles(
    np.empty((0, 2)), np.empty(0), [], np.empty((0, 2)), np.empty((0, 2)), np.empty(0)
)


def update_moving(sim: Any, obstacles: Obstacles) -> Obstacles:
    """Mesmos obstáculos estáticos, com os móveis relidos do simulador."""
    moving = [o for o in sim.obstacle_list if is_moving(o)]
    if not moving and not len(obstacles.moving_pos):
        return obstacles
    return obstacles._replace(
        moving_pos=np.array([position(o) for o in moving], dtype=np.float64).reshape(-1, 2),
        moving_vel=np.array([velocity(o) for o in moving], dtype=np.float64).reshape(-1, 2),
        moving_radii=np.array([radius(o) for o in moving], dtype=np.float64),
    )


def preferred_velocity(position: np.ndarray, goal: np.ndarray, speed: float) -> np.ndarray:
    """Direto para a meta, com ``speed`` limitada à distância que falta percorrer em 1 s.

    É a regra dos exemplos da RVO2 (Circle.cc, Blocks.cc) e do AVOCADO (simple_example.py).
    """
    to_goal = np.asarray(goal, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    return to_goal / max(1.0, float(np.linalg.norm(to_goal)) / speed)


def angular_bias(base_bias: float, n_robots: int) -> float:
    """Viés (rad) da direção preferida: base_bias / sqrt(N / 10), entre 0,03 e base_bias.

    Todos desviam para o mesmo lado, o que organiza a troca de posições em círculo numa
    rotatória; com mais robôs, cada um desvia menos.
    """
    if base_bias <= 0.0:
        return 0.0
    return float(np.clip(base_bias / np.sqrt(max(n_robots, 1) / 10.0), 0.03, base_bias))


def rotated(vector: np.ndarray, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array(
        [cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]]
    )
