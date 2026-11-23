"""Wrapper da política RL-RAW pré-treinada (Long et al., ICRA 2018).

Código e pesos do autor ficam intactos em ``extras/rl-collision-avoidance``.
Este módulo só carrega a ``CNNPolicy`` original e converte observação -> ação.

Chegada na meta
---------------
A rede do autor não tem comportamento de parada: a saída de v é um sigmoid
(sempre > 0) e, no treino, o episódio acabava ao chegar a ~0,5 m da meta. Com
w limitado a ±1 rad/s, um robô que chega com pequeno desvio lateral não
consegue fechar a curva e fica orbitando a meta. Para o benchmark terminar,
este wrapper adiciona uma **fase terminal** (não faz parte do RL-RAW original;
desative com ``approach_radius=None`` e declare no texto se comparar métodos):

* dentro de ``approach_radius`` da meta, e com o setor frontal livre, o comando
  vem de uma lei go-to-goal para unicíclo (``v = kv·d·cosα``, ``w = kw·α``),
  que converge à meta e gira no lugar quando o robô está de costas para ela;
* com algo à frente (outro robô, parede), a política da rede continua no
  comando, só com a velocidade limitada por ``approach_gain * distância``;
* dentro de ``arrival_threshold`` o comando é zerado.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.nn.rlraw.models.author_loader import load_cnn_policy


@dataclass(frozen=True)
class RLRAWConfig:
    # Sensor usado no treino (Stage): 512 feixes, 180°, 6 m, 3 frames empilhados.
    num_beams: int = 512
    laser_hist: int = 3
    fov: float = float(np.pi)
    max_range: float = 6.0
    # action_bound do autor: v in [0, 1] m/s, w in [-1, 1] rad/s.
    action_low: tuple[float, float] = (0.0, -1.0)
    action_high: tuple[float, float] = (1.0, 1.0)

    # Raio (m) em que o robô para. Deve ser <= arrival_threshold do IRSimGymEnv
    # (o sucesso exige TODOS os robôs dentro do limiar ao mesmo tempo).
    arrival_threshold: float = 0.15
    # Limite v <= approach_gain * distância (1/s) sobre a saída da rede. None desativa.
    approach_gain: float | None = 1.0

    # Fase terminal (go-to-goal). approach_radius=None desativa.
    approach_radius: float | None = 1.0
    terminal_kv: float = 1.5
    terminal_kw: float = 2.5
    # Só usa a fase terminal se o setor frontal estiver livre por esta distância (m).
    terminal_clearance: float = 0.5
    # Largura total (rad) do setor frontal checado.
    terminal_sector: float = float(np.pi / 2)


def terminal_command(goal: np.ndarray, config: RLRAWConfig) -> np.ndarray:
    """Go-to-goal para unicíclo. ``goal`` (N, 2) no referencial do robô -> (N, 2) = [v, w]."""
    goal = np.asarray(goal, dtype=np.float64)
    distance = np.linalg.norm(goal, axis=1)
    alpha = np.arctan2(goal[:, 1], goal[:, 0])  # ângulo até a meta (>0 = meta à esquerda)
    v = config.terminal_kv * distance * np.maximum(np.cos(alpha), 0.0)
    w = config.terminal_kw * alpha
    command = np.stack([v, w], axis=1)
    return np.clip(command, config.action_low, config.action_high)


class RLRAWPolicy:
    """Política diferencial: observação do ``RLRAWObservationAdapter`` -> (v, w)."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        config: RLRAWConfig | None = None,
        device: str = "cpu",
        repo_dir: str | Path | None = None,
    ) -> None:
        self.config = config or RLRAWConfig()
        self.device = torch.device(device)
        self.net = load_cnn_policy(
            repo_dir, checkpoint, device=self.device, frames=self.config.laser_hist
        )
        self._low = np.asarray(self.config.action_low, dtype=np.float64)
        self._high = np.asarray(self.config.action_high, dtype=np.float64)

    def reset(self) -> None:
        """Sem estado interno: o histórico de lasers vive no ObservationAdapter."""

    @torch.no_grad()
    def actor_mean(self, scan: torch.Tensor, goal: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        """Ramo do ator da CNNPolicy do autor (sem critic e sem amostragem).

        Idêntico ao ``mean`` retornado por ``CNNPolicy.forward`` — que também
        calcula o critic e sorteia ``torch.normal`` —, mas sem esse custo extra,
        para não inflar o tempo de decisão medido no benchmark.
        """
        net = self.net
        a = F.relu(net.act_fea_cv1(scan))
        a = F.relu(net.act_fea_cv2(a))
        a = a.view(a.shape[0], -1)
        a = F.relu(net.act_fc1(a))
        a = F.relu(net.act_fc2(torch.cat((a, goal, speed), dim=-1)))
        return torch.cat((torch.sigmoid(net.actor1(a)), torch.tanh(net.actor2(a))), dim=-1)

    def _front_clear(self, scan: np.ndarray) -> np.ndarray:
        """True onde o setor frontal do último frame está livre por ``terminal_clearance``."""
        cfg = self.config
        last = np.asarray(scan, dtype=np.float64)[:, -1, :]  # (N, beams), normalizado
        ranges = (last + 0.5) * cfg.max_range
        beams = ranges.shape[1]
        half = max(1, int(round(beams * (cfg.terminal_sector / cfg.fov) / 2)))
        lo, hi = beams // 2 - half, beams // 2 + half
        return ranges[:, lo:hi].min(axis=1) >= cfg.terminal_clearance

    @torch.no_grad()
    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Retorna comandos nativos (N, 2) = [v, w], já saturados no action_bound do autor."""
        cfg = self.config
        scan = torch.as_tensor(observation["scan"], dtype=torch.float32, device=self.device)
        goal_t = torch.as_tensor(observation["goal"], dtype=torch.float32, device=self.device)
        speed = torch.as_tensor(observation["speed"], dtype=torch.float32, device=self.device)

        mean = self.actor_mean(scan, goal_t, speed).cpu().numpy().astype(np.float64)
        action = np.clip(mean, self._low, self._high)

        # ``goal`` já está no referencial do robô: a norma é a distância à meta.
        goal = np.asarray(observation["goal"], dtype=np.float64)
        distance = np.linalg.norm(goal, axis=1)

        if cfg.approach_gain is not None:
            action[:, 0] = np.minimum(action[:, 0], cfg.approach_gain * distance)

        if cfg.approach_radius is not None:
            use_terminal = (distance <= cfg.approach_radius) & self._front_clear(
                observation["scan"]
            )
            if use_terminal.any():
                action[use_terminal] = terminal_command(goal, cfg)[use_terminal]

        action[distance <= cfg.arrival_threshold] = 0.0  # chegou: para
        return action