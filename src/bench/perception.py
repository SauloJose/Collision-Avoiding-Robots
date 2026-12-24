"""Noisy perception of the other agents, and noisy localization of the robot itself.

The geometric planners (ORCA, RVO, VO, AVOCADO, S-ORCA, NH-ORCA, DD-AVOCADO, DWA) and RL-RVO read
the state of ``env.sim``; HPSTN, Heter-CA, and Hybrid-RL see the world through LiDAR (with the noise
of the YAML), and HPSTN and Heter-CA also receive the state of the neighbors. For the comparison to
be fair, the methods that use the state of the OTHER agents receive it from here, with an error,
without touching the environment: ``MetricCollector`` keeps measuring collisions with the true state. Hybrid-RL, which
only uses the LiDAR, takes from here only its own position, to know where its goal is.

Model (the same for every method):
  * perceived position = true position + N(0, pos_std²) per axis;
  * perceived velocity = finite difference of the perceived positions, filtered by an
    exponential moving average (``vel_alpha``; 1.0 = no filter);
  * localization: the position a robot has of itself = true position + N(0, localization_std²) per
    axis, drawn at every step. Its heading and its velocity (odometry) stay exact;
  * each robot has its own view, and the errors are independent of each other;
  * static obstacles stay exact in the map; a robot with a localization error is misplaced in
    relation to them, to its goal, and to the others. The LiDAR is not affected: it measures from
    where the robot really is.

The noise comes from its own RNG, derived from the seed of the episode and separate from the
internal RNG of the planners. The localization has another one, so turning it on or off does not
change the noise of the others.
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
# DEFAULT_LOCALIZATION_STD: standard deviation (m) of the position a robot has of itself. The
# same values, because the position a robot communicates is its localization; not measured on a
# real robot.
DEFAULT_LOCALIZATION_STD = {"low": 0.02, "medium": 0.05, "high": 0.10}

_SALT = 0x5EED_0B5E  # keeps the perception RNG apart from the others
_LOCALIZATION_SALT = 0x5EED_10CA


def noise_level_of(scenario: str) -> str | None:
    """'H_env5_high' -> 'high'; scenarios without a suffix -> None."""
    match = _LEVEL_RE.search(str(scenario))
    return match.group(1) if match else None


@dataclass(frozen=True)
class PerceptionConfig:
    pos_std: float = 0.0
    vel_alpha: float = DEFAULT_VEL_ALPHA
    localization_std: float = 0.0

    def __post_init__(self) -> None:
        for name in ("pos_std", "localization_std"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        if not 0.0 < self.vel_alpha <= 1.0:
            raise ValueError("vel_alpha must be in (0, 1].")

    @property
    def enabled(self) -> bool:
        return self.pos_std > 0.0 or self.localization_std > 0.0

    @classmethod
    def for_scenario(
        cls,
        scenario: str,
        *,
        pos_std: float | None = None,
        vel_alpha: float = DEFAULT_VEL_ALPHA,
        level_std: Mapping[str, float] | None = None,
        localization_std: float | None = None,
        localization_level_std: Mapping[str, float] | None = None,
    ) -> "PerceptionConfig":
        """An explicit override is valid for every scenario; otherwise it comes from the level.

        ``level_std`` and ``localization_level_std`` replace DEFAULT_POS_STD and
        DEFAULT_LOCALIZATION_STD (deviation of each level).
        """
        level = noise_level_of(scenario)
        if pos_std is None:
            pos_std = (level_std or DEFAULT_POS_STD)[level] if level else 0.0
        if localization_std is None:
            levels = localization_level_std or DEFAULT_LOCALIZATION_STD
            localization_std = levels[level] if level else 0.0
        return cls(
            pos_std=float(pos_std),
            vel_alpha=float(vel_alpha),
            localization_std=float(localization_std),
        )


class PerceptionNoise:
    """Generates noisy views. Call it once per simulation step."""

    def __init__(self, config: PerceptionConfig, dt: float) -> None:
        self.config = config
        self.dt = float(dt)
        self._rng = np.random.default_rng([_SALT, 0])
        self._localization_rng = np.random.default_rng([_LOCALIZATION_SALT, 0])
        self._prev: dict[str, np.ndarray] = {}
        self._vel: dict[str, np.ndarray] = {}

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def reset(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng([_SALT, int(seed or 0)])
        self._localization_rng = np.random.default_rng([_LOCALIZATION_SALT, int(seed or 0)])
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

    def localize(self, positions: np.ndarray) -> np.ndarray:
        """Position (N, 2) that each robot has of itself. ``observe_per_observer`` already uses it."""
        pos = np.array(positions, dtype=np.float64).reshape(-1, 2)
        if self.config.localization_std > 0.0:
            pos += self._localization_rng.normal(0.0, self.config.localization_std, size=pos.shape)
        return pos

    def observe_per_observer(
        self, positions: np.ndarray, velocities: np.ndarray, n_observers: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Independent view of each robot (each one with its own "LiDAR").

        ``positions``/``velocities``: (E, 2), with the ``n_observers`` robots in the first rows,
        followed by the dynamic obstacles.
        Returns P, V of shape (n_observers, E, 2); in the row of the observer itself, P[o, o] is
        its localization and V[o, o] is exact.
        """
        pos = np.asarray(positions, dtype=np.float64).reshape(-1, 2)
        vel = np.asarray(velocities, dtype=np.float64).reshape(-1, 2)
        n_ent = len(pos)
        out_pos = np.broadcast_to(pos, (n_observers, n_ent, 2)).copy()
        out_vel = np.broadcast_to(vel, (n_observers, n_ent, 2)).copy()
        idx = np.arange(n_observers)
        if self.config.pos_std > 0.0:
            noisy = out_pos + self._rng.normal(0.0, self.config.pos_std, size=out_pos.shape)
            out_vel = self._track("per_observer", noisy).copy()
            out_vel[idx, idx] = vel[:n_observers]
            out_pos = noisy.copy()
        out_pos[idx, idx] = self.localize(pos[:n_observers])
        return out_pos, out_vel
