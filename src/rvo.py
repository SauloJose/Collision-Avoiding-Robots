"""RVO (Reciprocal Velocity Obstacles), van den Berg, Lin e Manocha, ICRA 2008.

Cada robô escolhe, sozinho e ao mesmo tempo que os outros, a velocidade v' de menor

    penalidade(v') = w / tc(v') + ||v_pref - v'||

entre N velocidades amostradas no disco de raio v_max (artigo, seção V-C). O tempo até a
colisão tc vem do raio com velocidade relativa

    2 v' - v_A - v_B   para outro robô (o RVO: metade do esforço de cada um)
    v' - v_O           para obstáculos, parados ou móveis (o VO original)

O que o artigo deixa em aberto segue o código dos autores, a RVO Library 1.1.1
(https://gamma.cs.unc.edu/RVO2/downloads/): v_pref é a primeira amostra, as outras são
sorteadas no disco, segmentos viram dois discos e duas retas deslocadas, e um robô já em
contato procura sair o mais rápido possível (``Agent::computeNewVelocity``).
``src/test_methods.py`` compara este arquivo com uma transcrição direta daquele código.

Uma diferença deliberada: a biblioteca só penaliza um obstáculo estático quando já não dá
tempo de frear, porque lá um roadmap contorna os obstáculos. Aqui não há roadmap, então vale
o artigo: os obstáculos entram no tc como qualquer outro objeto.

RVO Library: Copyright 2008 University of North Carolina at Chapel Hill, Apache License 2.0.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.scene import NO_OBSTACLES, Obstacles

# Valores do exemplo oficial (example.cpp); N = 250 é também o do artigo (seção VI).
N_SAMPLES = 250
NEIGHBOR_DIST = 15.0  # m
MAX_NEIGHBORS = 10
SAFETY_FACTOR = 7.5  # w


@njit(cache=True)
def time_to_disc(dx, dy, vx, vy, radius, collision):
    """Tempo do raio até (ou, se ``collision``, para fora de) um disco em (dx, dy)."""
    speed_sq = vx * vx + vy * vy
    det = vx * dy - vy * dx
    discriminant = radius * radius * speed_sq - det * det
    if discriminant <= 0.0:
        return -np.inf if collision else np.inf
    dot = vx * dx + vy * dy
    if collision:
        time = (dot + np.sqrt(discriminant)) / speed_sq
        return time if time >= 0.0 else -np.inf
    time = (dot - np.sqrt(discriminant)) / speed_sq
    return time if time >= 0.0 else np.inf


@njit(cache=True)
def time_to_line(vx, vy, ax, ay, bx, by, collision):
    """Tempo do raio que sai da origem até o segmento a-b."""
    ex, ey = bx - ax, by - ay
    determinant = vx * ey - vy * ex
    if determinant != 0.0:
        t = (ax * ey - ay * ex) / determinant
        s = (ax * vy - ay * vx) / determinant
        if t >= 0.0 and 0.0 <= s <= 1.0:
            return t
    return -np.inf if collision else np.inf


@njit(cache=True)
def time_to_segment(ax, ay, bx, by, vx, vy, radius, collision):
    """Tempo até um segmento engordado de ``radius``: duas pontas e duas retas deslocadas."""
    ex, ey = bx - ax, by - ay
    length = np.sqrt(ex * ex + ey * ey)
    nx, ny = -ey / length * radius, ex / length * radius
    times = (
        time_to_disc(ax, ay, vx, vy, radius, collision),
        time_to_disc(bx, by, vx, vy, radius, collision),
        time_to_line(vx, vy, ax + nx, ay + ny, bx + nx, by + ny, collision),
        time_to_line(vx, vy, ax - nx, ay - ny, bx - nx, by - ny, collision),
    )
    return max(times) if collision else min(times)


@njit(cache=True)
def segment_distance(ax, ay, bx, by):
    """Distância da origem ao segmento a-b."""
    ex, ey = bx - ax, by - ay
    t = min(max(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0), 1.0)
    return np.sqrt((ax + t * ex) ** 2 + (ay + t * ey) ** 2)


@njit(cache=True)
def select_velocity(
    candidates, v_pref, vel, v_max, dt, weight,
    disc_rel, disc_vel, disc_radii, disc_reciprocal, segments, radius,
    neighbor_dist, max_neighbors, result,
):  # fmt: skip
    """Candidata de menor penalidade. ``disc_rel`` e ``segments`` são relativos ao robô."""
    n_discs, n_segments = disc_rel.shape[0], segments.shape[0]
    total = n_discs + n_segments

    # Vizinhos do mais próximo ao mais distante; em colisão, só os que colidem (biblioteca).
    distance = np.empty(total)
    touching = np.zeros(total, dtype=np.bool_)
    for k in range(total):
        if k < n_discs:
            distance[k] = np.sqrt(disc_rel[k, 0] ** 2 + disc_rel[k, 1] ** 2)
            touching[k] = distance[k] < disc_radii[k]
        else:
            s = segments[k - n_discs]
            distance[k] = segment_distance(s[0], s[1], s[2], s[3])
            touching[k] = distance[k] < radius
    collision = False
    for k in range(total):
        collision = collision or touching[k]
    order = np.argsort(distance)

    best = np.inf
    result[0], result[1] = 0.0, 0.0
    for c in range(candidates.shape[0]):
        cx, cy = candidates[c, 0], candidates[c, 1]
        deviation = 0.0
        if not collision:
            deviation = np.sqrt((cx - v_pref[0]) ** 2 + (cy - v_pref[1]) ** 2)
        shortest = np.inf
        used = 0
        for position in range(total):
            k = order[position]
            if collision and not touching[k]:
                continue
            if distance[k] >= neighbor_dist or used >= max_neighbors:
                break
            used += 1
            if k < n_discs:
                if disc_reciprocal[k]:
                    vx, vy = 2.0 * cx - vel[0] - disc_vel[k, 0], 2.0 * cy - vel[1] - disc_vel[k, 1]
                else:
                    vx, vy = cx - disc_vel[k, 0], cy - disc_vel[k, 1]
                time = time_to_disc(
                    disc_rel[k, 0], disc_rel[k, 1], vx, vy, disc_radii[k], collision
                )
            else:
                s = segments[k - n_discs]
                time = time_to_segment(s[0], s[1], s[2], s[3], cx, cy, radius, collision)
            if collision:
                time = -np.ceil(time / dt) - (cx * cx + cy * cy) / (v_max * v_max)
            if time < shortest:
                shortest = time
                bound = weight / shortest if shortest != 0.0 else np.inf
                if bound + deviation >= best:
                    break
        penalty = (weight / shortest if shortest != 0.0 else np.inf) + deviation
        if penalty < best:
            best = penalty
            result[0], result[1] = cx, cy
    return best


def polygon_segments(polygons: list[np.ndarray]) -> np.ndarray:
    """Arestas (S, 4) de todos os polígonos."""
    edges = [np.concatenate([p, np.roll(p, -1, axis=0)], axis=1) for p in polygons]
    edges = [e if len(e) > 2 else e[:1] for e in edges]
    return np.concatenate(edges) if edges else np.empty((0, 4))


class PyRVO:
    """Planejador RVO. ``safety_factor`` é o peso w da penalidade."""

    reciprocal = True

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        n_samples: int = N_SAMPLES,
        safety_factor: float = SAFETY_FACTOR,
        d_max: float = NEIGHBOR_DIST,
        max_neighbors: int = MAX_NEIGHBORS,
        goal_tolerance: float = 0.1,
    ) -> None:
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.n_samples = int(n_samples)
        self.safety_factor = float(safety_factor)
        self.d_max = float(d_max)
        self.max_neighbors = int(max_neighbors)
        self.goal_tolerance = float(goal_tolerance)
        self._polygons: list[np.ndarray] | None = None
        self._segments = np.empty((0, 4))
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(int(seed or 0))

    def preferred_velocity(self, position: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """v_max na direção da meta; nula perto dela (seção V-C)."""
        to_goal = goal - position
        distance = float(np.linalg.norm(to_goal))
        if distance <= self.goal_tolerance:
            return np.zeros(2)
        return to_goal / distance * min(self.v_max, distance / self.dt)

    def candidates(self, v_pref: np.ndarray) -> np.ndarray:
        """v_pref e N - 1 velocidades sorteadas uniformemente no disco de raio v_max."""
        speeds = self.v_max * np.sqrt(self._rng.random(self.n_samples - 1))
        angles = 2.0 * np.pi * self._rng.random(self.n_samples - 1)
        disc = np.stack([speeds * np.cos(angles), speeds * np.sin(angles)], axis=1)
        return np.concatenate([v_pref[None], disc])

    def neighborhood(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles,
    ) -> tuple[np.ndarray, ...]:
        """(discos relativos, velocidades, raios somados, recíprocos, segmentos, raio)."""
        if self._polygons is not obstacles.polygons:
            self._polygons = obstacles.polygons
            self._segments = polygon_segments(obstacles.polygons)
        others = np.arange(len(positions)) != index
        here = positions[index]
        radius = float(radii[index])
        circles = len(obstacles.circle_pos)
        centers = np.concatenate([positions[others], obstacles.circle_pos, obstacles.moving_pos])
        return (
            centers - here,
            np.concatenate([velocities[others], np.zeros((circles, 2)), obstacles.moving_vel]),
            radius
            + np.concatenate([radii[others], obstacles.circle_radii, obstacles.moving_radii]),
            np.arange(len(centers)) < int(others.sum()) if self.reciprocal
            else np.zeros(len(centers), dtype=np.bool_),
            self._segments - np.tile(here, 2),
            radius,
        )  # fmt: skip

    def compute_velocity(
        self,
        index: int,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """Nova velocidade (no mundo) do robô ``index``."""
        v_pref = self.preferred_velocity(positions[index], goals[index])
        discs = self.neighborhood(index, positions, velocities, radii, obstacles)
        result = np.empty(2)
        select_velocity(
            self.candidates(v_pref), v_pref, velocities[index], self.v_max, self.dt,
            self.safety_factor, *discs, self.d_max, self.max_neighbors, result,
        )  # fmt: skip
        return result

    def compute_velocities(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """Novas velocidades (N, 2) de todos os robôs, decididas ao mesmo tempo."""
        return np.stack(
            [
                self.compute_velocity(i, positions, velocities, goals, radii, obstacles)
                for i in range(len(positions))
            ]
        )
