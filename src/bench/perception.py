"""Percepção ruidosa de outros agentes para planejadores de nível agente.

ORCA, NHORCA, AVOCADO, VO... leem o estado verdadeiro de ``env.sim``. HPSTN e
RL-RAW enxergam o mundo por LiDAR (com o ruído do YAML). Para a comparação ser
justa, os planejadores de nível agente recebem aqui posições/velocidades dos
OUTROS agentes com erro, sem tocar no ambiente: o ``MetricCollector`` continua
medindo colisões com o estado verdadeiro.

Modelo (o mesmo para todos os métodos):
  * posição percebida = posição real + N(0, pos_std²) por eixo;
  * velocidade percebida = diferença finita das posições percebidas, filtrada
    por média móvel exponencial (``vel_alpha``; 1.0 = sem filtro);
  * a própria pose do robô é exata (HPSTN/RL-RAW também a recebem exata);
  * obstáculos estáticos ficam exatos (mapa conhecido); só robôs e obstáculos
    dinâmicos são perturbados.

O ruído vem de um RNG próprio, derivado da seed do episódio, separado do RNG
interno dos planejadores.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

NOISE_LEVELS = ("low", "medium", "high")
_LEVEL_RE = re.compile(r"_(" + "|".join(NOISE_LEVELS) + r")$")

# DEFAULT_POS_STD: desvio-padrão (m) da posição percebida por nível.
# >>> VALORES PROVISÓRIOS: substitua pelo erro de posição equivalente ao ruído
# do LiDAR configurado nos YAMLs (std de alcance + efeito do erro angular). <<<
DEFAULT_POS_STD = {"low": 0.02, "medium": 0.05, "high": 0.10}
DEFAULT_VEL_ALPHA = 0.3

_SALT = 0x5EED_0B5E  # separa o RNG de percepção dos demais


def noise_level_of(scenario: str) -> str | None:
    """'H_env5_high' -> 'high'; cenários sem sufixo -> None."""
    match = _LEVEL_RE.search(str(scenario))
    return match.group(1) if match else None


@dataclass(frozen=True)
class PerceptionConfig:
    pos_std: float = 0.0
    vel_alpha: float = DEFAULT_VEL_ALPHA

    def __post_init__(self) -> None:
        if self.pos_std < 0:
            raise ValueError("pos_std must be nonnegative.")
        if not 0.0 < self.vel_alpha <= 1.0:
            raise ValueError("vel_alpha must be in (0, 1].")

    @property
    def enabled(self) -> bool:
        return self.pos_std > 0.0

    @classmethod
    def for_scenario(
        cls,
        scenario: str,
        *,
        pos_std: float | None = None,
        vel_alpha: float = DEFAULT_VEL_ALPHA,
    ) -> "PerceptionConfig":
        """Override explícito vale para todos os cenários; senão, vem do nível."""
        if pos_std is None:
            level = noise_level_of(scenario)
            pos_std = DEFAULT_POS_STD[level] if level else 0.0
        return cls(pos_std=float(pos_std), vel_alpha=float(vel_alpha))


class PerceptionNoise:
    """Gera visões ruidosas. Chamar uma vez por passo de simulação."""

    def __init__(self, config: PerceptionConfig, dt: float) -> None:
        self.config = config
        self.dt = float(dt)
        self._rng = np.random.default_rng([_SALT, 0])
        self._prev: dict[str, np.ndarray] = {}
        self._vel: dict[str, np.ndarray] = {}

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng([_SALT, int(seed or 0)])
        self._prev.clear()
        self._vel.clear()

    def _track(self, key: str, noisy: np.ndarray) -> np.ndarray:
        prev = self._prev.get(key)
        if prev is None or prev.shape != noisy.shape:
            vel = np.zeros_like(noisy)  # sem histórico no 1º passo
        else:
            raw = (noisy - prev) / self.dt
            a = self.config.vel_alpha
            vel = a * raw + (1.0 - a) * self._vel[key]
        self._prev[key] = noisy
        self._vel[key] = vel
        return vel

    def observe_per_observer(
        self, positions: np.ndarray, velocities: np.ndarray, n_observers: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Visão independente de cada robô (cada um com seu "LiDAR").

        ``positions``/``velocities``: (E, 2), com os ``n_observers`` robôs nas
        primeiras linhas, seguidos dos obstáculos dinâmicos.
        Retorna P, V de forma (n_observers, E, 2); a linha do próprio
        observador (P[o, o]) é exata.
        """
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(velocities, dtype=np.float64).reshape(-1, 2)
        n_ent = len(pos)
        if not self.enabled:
            return (
                np.broadcast_to(pos, (n_observers, n_ent, 2)).copy(),
                np.broadcast_to(vel, (n_observers, n_ent, 2)).copy(),
            )
        noise = self._rng.normal(0.0, self.config.pos_std, size=(n_observers, n_ent, 2))
        noisy = pos[None, :, :] + noise
        out_vel = self._track("per_observer", noisy).copy()
        out_pos = noisy.copy()
        idx = np.arange(n_observers)
        out_pos[idx, idx] = pos[:n_observers]
        out_vel[idx, idx] = vel[:n_observers]
        return out_pos, out_vel

    def observe_shared(
        self, positions: np.ndarray, velocities: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Uma única visão global, para planejadores com simulador conjunto.

        O AVOCADO mantém um único mundo interno com todos os agentes, então
        não há visão por observador. Para o erro RELATIVO entre dois agentes
        ficar igual ao do modo por observador, cada entidade recebe
        pos_std/sqrt(2). Limitação: a pose do próprio robô também sai ruidosa.
        """
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(velocities, dtype=np.float64).reshape(-1, 2)
        if not self.enabled:
            return pos.copy(), vel.copy()
        std = self.config.pos_std / np.sqrt(2.0)
        noisy = pos + self._rng.normal(0.0, std, size=pos.shape)
        return noisy, self._track("shared", noisy).copy()