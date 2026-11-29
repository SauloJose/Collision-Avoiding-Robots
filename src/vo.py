"""VO (Velocity Obstacles), Fiorini e Shiller, IJRR 1998.

O obstáculo de velocidade de B é o conjunto das velocidades do robô que, mantidas, levam a uma
colisão com B, que segue com a velocidade atual. A cada passo:

  1. RV: velocidades alcançáveis (disco de raio v_max; com ``a_max``, também as que a
     aceleração permite em um passo);
  2. RAV = RV menos os obstáculos de velocidade. Só contam colisões iminentes, que acontecem
     antes do horizonte de tempo T_h;
  3. uma heurística escolhe a velocidade em RAV:
       "MV": a de maior módulo a no máximo ``mv_angle`` da direção da meta (padrão);
       "TG": a de maior módulo na própria linha até a meta.

A TG é conservadora: diante de um obstáculo parado na linha, o robô vai parando e não o
contorna; por isso o padrão é a MV. RAV é varrido por uma grade polar alinhada à meta. Sem
velocidade livre dentro do ângulo, vale qualquer direção; com RAV vazio, caso que o artigo não
define, escolhe-se a velocidade cuja colisão demora mais.

Todos os outros robôs são tratados como obstáculos móveis: essa é a diferença para o RVO.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from src.rvo import PyRVO, time_to_disc, time_to_segment
from src.scene import NO_OBSTACLES, Obstacles

TIME_HORIZON = 5.0  # s
MV_ANGLE = np.pi / 2.0  # rad
N_SPEEDS, N_ANGLES = 15, 181  # grade: 0,1 m/s por 2 graus (para v_max = 1,5 m/s)


@njit(cache=True)
def _collision_time(vx, vy, disc_rel, disc_vel, disc_radii, segments, radius, horizon):
    """Instante da primeira colisão antes de ``horizon`` (inf se não houver)."""
    first = np.inf
    for k in range(disc_rel.shape[0]):
        rel_x, rel_y = disc_rel[k, 0], disc_rel[k, 1]
        rvx, rvy = vx - disc_vel[k, 0], vy - disc_vel[k, 1]
        if rel_x * rel_x + rel_y * rel_y < disc_radii[k] ** 2:  # em contato: não avançar
            time = 0.0 if rvx * rel_x + rvy * rel_y > 0.0 else np.inf
        else:
            time = time_to_disc(rel_x, rel_y, rvx, rvy, disc_radii[k], False)
        first = min(first, time)
    for k in range(segments.shape[0]):
        ax, ay, bx, by = segments[k]
        ex, ey = bx - ax, by - ay
        t = min(max(-(ax * ex + ay * ey) / (ex * ex + ey * ey), 0.0), 1.0)
        qx, qy = ax + t * ex, ay + t * ey
        if qx * qx + qy * qy < radius * radius:
            time = 0.0 if vx * qx + vy * qy > 0.0 else np.inf
        else:
            time = time_to_segment(ax, ay, bx, by, vx, vy, radius, False)
        first = min(first, time)
    return first if first < horizon else np.inf


@njit(cache=True)
def select_avoidance_velocity(
    goal_angle, speeds, offsets, vel, reach,
    disc_rel, disc_vel, disc_radii, segments, radius, horizon, result,
):  # fmt: skip
    """Percorre as velocidades (da maior) e os ângulos (do mais próximo da meta)."""
    latest = -1.0
    for speed in speeds:
        for offset in offsets:
            vx, vy = speed * np.cos(goal_angle + offset), speed * np.sin(goal_angle + offset)
            if (vx - vel[0]) ** 2 + (vy - vel[1]) ** 2 > reach * reach:
                continue
            time = _collision_time(
                vx, vy, disc_rel, disc_vel, disc_radii, segments, radius, horizon
            )
            if time == np.inf:
                result[0], result[1] = vx, vy
                return True
            if time > latest:  # a menos iminente, caso RAV seja vazio
                latest = time
                result[2], result[3] = vx, vy
            if speed == 0.0:
                break
    return False


class PyVO(PyRVO):
    """Planejador VO; a interface é a mesma do RVO."""

    reciprocal = False

    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        t_h: float = TIME_HORIZON,
        heuristic: str = "MV",
        mv_angle: float = MV_ANGLE,
        a_max: float | None = None,
        n_speeds: int = N_SPEEDS,
        n_angles: int = N_ANGLES,
        d_max: float = np.inf,
    ) -> None:
        super().__init__(dt=dt, v_max=v_max, d_max=d_max)
        if heuristic not in ("MV", "TG"):
            raise ValueError("heuristic must be 'MV' or 'TG'.")
        self.t_h = float(t_h)
        self.heuristic = heuristic
        self.mv_angle = float(mv_angle)
        self.reach = np.inf if a_max is None else float(a_max) * self.dt
        self.n_speeds = int(n_speeds)
        offsets = np.linspace(-np.pi, np.pi, int(n_angles))
        self._offsets = offsets[np.argsort(np.abs(offsets), kind="stable")]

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
        to_goal = goals[index] - positions[index]
        distance = float(np.linalg.norm(to_goal))
        rel, vel, sizes, _, segments, radius = self.neighborhood(
            index, positions, velocities, radii, obstacles
        )
        near = np.linalg.norm(rel, axis=1) <= self.d_max
        # Até a meta: a velocidade máxima, limitada à distância que falta percorrer em 1 s.
        speeds = np.linspace(min(self.v_max, distance), 0.0, self.n_speeds + 1)
        angle = float(np.arctan2(to_goal[1], to_goal[0]))
        inside = np.abs(self._offsets) <= self.mv_angle + 1e-9
        stages = (
            (self._offsets[:1], self._offsets)
            if self.heuristic == "TG"
            else (self._offsets[inside], self._offsets)
        )
        result = np.zeros(4)
        for offsets in stages:  # 1º: o que a heurística permite; 2º: qualquer direção
            if select_avoidance_velocity(
                angle, speeds, offsets, velocities[index], self.reach,
                rel[near], vel[near], sizes[near], segments, radius, self.t_h, result,
            ):  # fmt: skip
                return result[:2].copy()
        return result[2:].copy()
