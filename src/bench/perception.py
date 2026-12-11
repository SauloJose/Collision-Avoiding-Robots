"""Noisy perception of other agents for the agent-level methods.

The geometric planners (ORCA, RVO, VO, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA) and RL-RVO read
the state of ``env.sim``; HPSTN, Heter-CA, and Hybrid-RL see the world through LiDAR (with the noise
of the YAML), and HPSTN and Heter-CA also receive the state of the neighbors. For the comparison to
be fair, the methods that use the state of the OTHER agents receive it from here, with an error,
without touching the environment: ``MetricCollector`` keeps measuring collisions with the true state. Hybrid-RL, which
only uses the LiDAR, is the only one that does not go through here.

Model (the same for every method):
  * perceived position = true position + N(0, pos_std²) per axis;
  * perceived velocity = finite difference of the perceived positions, filtered by an
    exponential moving average (``vel_alpha``; 1.0 = no filter);
  * each robot has its own view, with its exact pose;
  * static obstacles stay exact (known map); only robots and dynamic obstacles are perturbed.

The noise comes from its own RNG, derived from the seed of the episode and separate from the
internal RNG of the planners.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping

import numpy as np

NOISE_LEVELS = ("low", "medium", "high")
_LEVEL_RE = re.compile(r"_(" + "|".join(NOISE_LEVELS) + r")$")

# DEFAULT_POS_STD: standard deviation (m) of the perceived position per level.
# >>> PROVISIONAL VALUES: replace them with the position error equivalent to the LiDAR
# noise configured in the YAMLs (range std + effect of the angular error). <<<
DEFAULT_POS_STD = {"low": 0.02, "medium": 0.05, "high": 0.10}
DEFAULT_VEL_ALPHA = 0.3

_SALT = 0x5EED_0B5E  # keeps the perception RNG apart from the others


def noise_level_of(scenario: str) -> str | None:
    """'H_env5_high' -> 'high'; scenarios without a suffix -> None."""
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
        level_std: Mapping[str, float] | None = None,
    ) -> "PerceptionConfig":
        """An explicit override is valid for every scenario; otherwise it comes from the level.

        ``level_std`` replaces DEFAULT_POS_STD (deviation of each level).
        """
        if pos_std is None:
            level = noise_level_of(scenario)
            pos_std = (level_std or DEFAULT_POS_STD)[level] if level else 0.0
        return cls(pos_std=float(pos_std), vel_alpha=float(vel_alpha))


class PerceptionNoise:
    """Generates noisy views. Call it once per simulation step."""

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
            vel = np.zeros_like(noisy)  # no history in the 1st step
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
        """Independent view of each robot (each one with its own "LiDAR").

        ``positions``/``velocities``: (E, 2), with the ``n_observers`` robots in the first rows,
        followed by the dynamic obstacles.
        Returns P, V of shape (n_observers, E, 2); the row of the observer itself (P[o, o]) is
        exact.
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
