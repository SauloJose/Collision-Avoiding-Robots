"""Hybrid-RL (Fan, Long, Liu, and Pan, IJRR 2020): a network inside a hybrid control.

"Distributed multi-robot collision avoidance via deep reinforcement learning for navigation in
complex scenarios", https://doi.org/10.1177/0278364920916531 (preprint: arXiv:1808.03841). It continues
the policy of Long et al. (ICRA 2018), which "may wander around its goal". At each step a robot chooses
one of three sub-policies (Algorithm 2), from the nearest reading of its LiDAR and the distance to the
goal:

  * PID: the goal is nearer than every reading, or there is nothing within ``r_safe``;
  * safe: something is within ``r_risk``. The network, with the scan scaled down and limited speed
    (Algorithm 3);
  * RL: the network, in all the other cases.

The authors published neither code nor weights. The network and the weights are the ones of
``extras/HybridRL`` (https://github.com/Acmece/rl-collision-avoidance), a third-party implementation
of Long et al., untouched. The article does not give the law of the PID: the one here is ours.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.nn.hybridrl.models.author_loader import load_cnn_policy


@dataclass(frozen=True)
class HybridRLConfig:
    # Sensor of the training of the weights (Stage): 512 beams, 180°, 6 m, 3 stacked frames.
    num_beams: int = 512
    laser_hist: int = 3
    fov: float = float(np.pi)
    max_range: float = 6.0
    # Section 4.1.2: v in [0, 1] m/s, w in [-1, 1] rad/s.
    action_low: tuple[float, float] = (0.0, -1.0)
    action_high: tuple[float, float] = (1.0, 1.0)
    # Distance (m) at which the robot has arrived (equation 5). The benchmark uses the tolerance
    # common to every method.
    arrival_threshold: float = 0.1

    # False: only the network, the "RL policy" of the article (Long et al.).
    hybrid: bool = True
    # Table 2, with r_safe and r_risk exchanged: as printed (0.1 and 0.8) the network would never be
    # used, against the text and the figures. None turns the sub-policy off. Distances (m) from the
    # surface of the robot: the scanner of the article is at its front, and the one here, at the center.
    r_safe: float | None = 0.8
    r_risk: float | None = 0.1
    p_scale: float = 1.25
    v_safe: float = 0.5  # v_max of Algorithm 3
    # Gains of the PID (ours): proportional, because the velocity is followed without error.
    k_v: float = 1.5  # 1/s
    k_w: float = 2.5  # 1/s


def pid_command(goal: np.ndarray, config: HybridRLConfig) -> np.ndarray:
    """[v, w] (N, 2) that takes each robot to its goal (N, 2), given in the frame of the robot.

    With the goal behind, the robot turns in place.
    """
    goal = np.asarray(goal, dtype=np.float64)
    distance = np.linalg.norm(goal, axis=1)
    angle = np.arctan2(goal[:, 1], goal[:, 0])
    v = config.k_v * distance * np.cos(angle)  # negative with the goal behind: clipped to 0
    return np.clip(
        np.stack([v, config.k_w * angle], axis=1), config.action_low, config.action_high
    )


class HybridRLPolicy:
    """Differential policy: observation of ``HybridRLObservationAdapter`` -> (v, w)."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        config: HybridRLConfig | None = None,
        device: str = "cpu",
        repo_dir: str | Path | None = None,
    ) -> None:
        self.config = config or HybridRLConfig()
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
        """Actor branch of the original CNNPolicy (without critic and without sampling).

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

    def _network(self, scan: np.ndarray, goal: np.ndarray, speed: np.ndarray) -> np.ndarray:
        inputs = (
            torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in (scan, goal, speed)
        )
        mean = self.actor_mean(*inputs).cpu().numpy().astype(np.float64)
        return np.clip(mean, self._low, self._high)

    def _safe(self, scan: np.ndarray, goal: np.ndarray, speed: np.ndarray) -> np.ndarray:
        """Conservative policy (Algorithm 3). ``scan`` is normalized as ``range / max_range - 0.5``."""
        cfg = self.config
        action = self._network((scan + 0.5) / cfg.p_scale - 0.5, goal, speed)
        action = np.clip(action, -cfg.v_safe, cfg.v_safe)
        action[speed[:, 0] > cfg.v_safe] = 0.0
        return action

    def sub_policies(self, observation: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Who uses the PID and who uses the safe policy (Algorithm 2); the others use the network."""
        cfg = self.config
        nearest = (observation["scan"][:, -1].min(axis=1) + 0.5) * cfg.max_range
        simple = nearest > np.linalg.norm(observation["goal"], axis=1)
        emergent = np.zeros_like(simple)
        if not cfg.hybrid:
            return emergent, emergent
        clearance = nearest - observation["radius"]
        if cfg.r_safe is not None:
            simple |= clearance > cfg.r_safe
        if cfg.r_risk is not None:
            emergent = ~simple & (clearance <= cfg.r_risk)
        return simple, emergent

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Returns native commands (N, 2) = [v, w], already saturated."""
        scan, goal, speed = (observation[key] for key in ("scan", "goal", "speed"))
        action = self._network(scan, goal, speed)
        simple, emergent = self.sub_policies(observation)
        if emergent.any():
            action[emergent] = self._safe(scan[emergent], goal[emergent], speed[emergent])
        if simple.any():
            action[simple] = pid_command(goal[simple], self.config)
        # ``goal`` is already in the robot frame: the norm is the distance to the goal.
        action[np.linalg.norm(goal, axis=1) < self.config.arrival_threshold] = 0.0
        return action
