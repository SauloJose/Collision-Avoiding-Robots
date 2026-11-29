"""Wrapper of the pretrained RL-RAW policy (Long et al., ICRA 2018).

The code and the weights of the authors stay untouched in ``extras/RLRAW``. This module only loads
the original ``CNNPolicy`` and converts observation -> action, as the authors' test
(``circle_test.py`` with ``generate_action_no_sampling``): it uses the mean of the policy and
limits the action to v in [0, 1] m/s and w in [-1, 1] rad/s.

The network cannot stop (v comes from a sigmoid, always positive), because in training a robot that
arrives leaves the episode (``liveflag = False`` in ``ppo_stage2.py``). Here it stops: v = w = 0
within ``arrival_threshold``. Until then, only the network drives it.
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
    # Sensor used in training (Stage): 512 beams, 180°, 6 m, 3 stacked frames.
    num_beams: int = 512
    laser_hist: int = 3
    fov: float = float(np.pi)
    max_range: float = 6.0
    # action_bound of the authors: v in [0, 1] m/s, w in [-1, 1] rad/s.
    action_low: tuple[float, float] = (0.0, -1.0)
    action_high: tuple[float, float] = (1.0, 1.0)
    # Distance (m) at which the robot has arrived: goal_size of the authors (0.5 in the test code,
    # 0.1 in the paper). The benchmark uses the tolerance common to every method.
    arrival_threshold: float = 0.5


class RLRAWPolicy:
    """Differential policy: observation of ``RLRAWObservationAdapter`` -> (v, w)."""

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
        """No internal state: the history of lasers lives in the ObservationAdapter."""

    @torch.no_grad()
    def actor_mean(self, scan: torch.Tensor, goal: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        """Actor branch of the authors' CNNPolicy (without critic and without sampling).

        Identical to the ``mean`` returned by ``CNNPolicy.forward``, which also computes the
        critic and draws ``torch.normal``, but without that extra cost, so the decision time
        measured in the benchmark is not inflated.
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
        """Returns native commands (N, 2) = [v, w], already saturated at the authors' action_bound."""
        scan = torch.as_tensor(observation["scan"], dtype=torch.float32, device=self.device)
        goal = torch.as_tensor(observation["goal"], dtype=torch.float32, device=self.device)
        speed = torch.as_tensor(observation["speed"], dtype=torch.float32, device=self.device)
        mean = self.actor_mean(scan, goal, speed).cpu().numpy().astype(np.float64)
        action = np.clip(mean, self._low, self._high)
        # ``goal`` is already in the robot frame: the norm is the distance to the goal.
        arrived = np.linalg.norm(observation["goal"], axis=1) < self.config.arrival_threshold
        action[arrived] = 0.0
        return action
