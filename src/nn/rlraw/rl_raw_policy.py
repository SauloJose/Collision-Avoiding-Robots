"""Wrapper da política RL-RAW pré-treinada (Long et al., ICRA 2018).

Código e pesos do autor ficam intactos em ``extras/RLRAW``. Este módulo só carrega a
``CNNPolicy`` original e converte observação -> ação, como o teste do autor
(``circle_test.py`` com ``generate_action_no_sampling``): usa a média da política e limita a
ação a v em [0, 1] m/s e w em [-1, 1] rad/s.

A rede não sabe parar (v sai de uma sigmoide, sempre positiva), porque no treino o robô que
chega sai do episódio (``liveflag = False`` em ``ppo_stage2.py``). Aqui ele para: v = w = 0
dentro de ``arrival_threshold``. Até lá, quem dirige é só a rede.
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
    # Distância (m) em que o robô chegou: goal_size do autor (0,5 no código de teste, 0,1 no
    # artigo). O benchmark usa a tolerância comum a todos os métodos.
    arrival_threshold: float = 0.5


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

    @torch.no_grad()
    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Retorna comandos nativos (N, 2) = [v, w], já saturados no action_bound do autor."""
        scan = torch.as_tensor(observation["scan"], dtype=torch.float32, device=self.device)
        goal = torch.as_tensor(observation["goal"], dtype=torch.float32, device=self.device)
        speed = torch.as_tensor(observation["speed"], dtype=torch.float32, device=self.device)
        mean = self.actor_mean(scan, goal, speed).cpu().numpy().astype(np.float64)
        action = np.clip(mean, self._low, self._high)
        # ``goal`` já está no referencial do robô: a norma é a distância à meta.
        arrived = np.linalg.norm(observation["goal"], axis=1) < self.config.arrival_threshold
        action[arrived] = 0.0
        return action
