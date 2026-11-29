"""S-ORCA (ORCA-DD): ORCA para robôs diferenciais, Snape et al., IROS 2010.

O centro de um robô diferencial não anda de lado, mas um ponto à frente do eixo anda em
qualquer direção. O ORCA é aplicado a esse ponto, o "centro efetivo" p = q + D (cos, sin),
com o "raio efetivo" R = r + D, que contém o robô inteiro. A velocidade escolhida vira
velocidade das rodas pela Equação (3), u = M(theta)^-1 v.

Com D = r (R = 2r) e L = 2r, as velocidades alcançáveis pelas rodas formam um quadrado, e o
círculo inscrito nele (raio v_max / sqrt(2)) é alcançável em qualquer orientação (seção III-B):
esse é o limite de velocidade do programa linear, então as rodas nunca saturam.

O artigo supõe rodas livres em [-v_max, v_max], ou seja, um robô que dá ré e gira rápido.
"""

from __future__ import annotations

import numpy as np

from src.orca import PyORCA, solve
from src.scene import NO_OBSTACLES, Obstacles


class PySORCA(PyORCA):
    """``v_max`` é a velocidade máxima de cada roda; as saídas são [v, w]."""

    def __init__(self, *args, D_scale: float = 1.0, wheel_base: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.D_scale = float(D_scale)  # D = D_scale * r (artigo: 1)
        self.wheel_base = wheel_base  # L; None = 2r (artigo)

    def effective(
        self, positions: np.ndarray, thetas: np.ndarray, commands: np.ndarray, radii: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Centros efetivos, suas velocidades, raios efetivos e D, a partir de [v, w]."""
        distance = self.D_scale * radii
        forward = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
        left = np.stack([-np.sin(thetas), np.cos(thetas)], axis=1)
        centers = positions + distance[:, None] * forward
        velocities = commands[:, :1] * forward + (distance * commands[:, 1])[:, None] * left
        return centers, velocities, radii + distance, distance

    @staticmethod
    def wheel_speeds(velocity: np.ndarray, theta: float, D: float, L: float) -> np.ndarray:
        """Equações (2) e (3): u = (v_l, v_r) = M(theta)^-1 v."""
        c, s = np.cos(theta), np.sin(theta)
        m = np.array([[c / 2 + D * s / L, c / 2 - D * s / L], [s / 2 - D * c / L, s / 2 + D * c / L]])
        return np.linalg.solve(m, velocity)

    def compute_control(
        self,
        index: int,
        positions: np.ndarray,
        thetas: np.ndarray,
        velocities: np.ndarray,
        commands: np.ndarray,
        goals: np.ndarray,
        radii: np.ndarray,
        obstacles: Obstacles = NO_OBSTACLES,
    ) -> np.ndarray:
        """Comando [v, w] do robô ``index``; ``commands`` são os [v, w] atuais de todos."""
        centers, velocities, effective_radii, distance = self.effective(
            positions, thetas, commands, radii
        )
        D = float(distance[index])
        L = 2.0 * float(radii[index]) if self.wheel_base is None else float(self.wheel_base)
        max_speed = self.v_max / np.sqrt(2.0)
        lines, num_hard = self.constraints(
            index, centers, velocities, effective_radii, obstacles, max_speed
        )
        # Meta do centro efetivo: onde ele estará quando o centro do robô estiver na meta.
        heading = np.array([np.cos(thetas[index]), np.sin(thetas[index])])
        v_pref = self.preferred_velocity(
            centers[index], goals[index] + D * heading, len(positions)
        )
        velocity = np.empty(2)
        solve(lines, num_hard, max_speed, v_pref, velocity)

        left_wheel, right_wheel = self.wheel_speeds(velocity, float(thetas[index]), D, L)
        return np.array([0.5 * (left_wheel + right_wheel), (right_wheel - left_wheel) / L])
