"""AVOCADO (Martinez-Baselga et al., IEEE T-RO 2025): integration with the C++ code of the authors.

The planner is the library of the authors (``extras/AVOCADO``), unmodified. This file repeats
``AVOCADO_Actor`` (actors.py, of the same repository), with the parameters of Table I:

* ``const_alpha = 100``: above 1 it turns the adaptation on; the default of the library, 0.5, is
  plain ORCA;
* preferred velocity straight to the goal (the radius of 1.1 times the one of the robot, which the
  authors use, is applied by the adapter to every planner: ``RADIUS_FACTOR``). ``base_bias`` and
  ``noise_scale`` (rad) do not exist in their code: they rotate the preferred velocity and are
  only used with the calibrated values of the benchmark (``conf/methods/avocado.yaml``);
* moving obstacles enter as non-cooperative agents (``const_alpha = 0``) and the static ones as
  polygons.

With noisy perception each robot sees a different world, so each one has its own simulator;
without noise, a single one serves all of them, as in the code of the authors.

The library draws a noise of up to ``max_noise`` in the perceived velocity (section IV of the
paper) with ``std::random_device``, which does not accept a seed: repeated runs are not identical.
"""

from __future__ import annotations

from typing import Any

import avocado
import numpy as np

from src.scene import NO_OBSTACLES, Obstacles, angular_bias, preferred_velocity, rotated

ADAPTIVE = 100.0
# Table I of the paper (b = bias) and simple_example.py.
OPINION = {"a": 0.3, "b": 0.0, "c": 0.7, "d": 2.0, "kappa": 14.15, "epsilon": 3.22, "delta": 0.57}
CIRCLE_SIDES = 16  # a static circle becomes a circumscribed polygon with this number of sides


def circle_polygon(center: np.ndarray, radius: float) -> np.ndarray:
    """Counter-clockwise regular polygon circumscribed to the circle (it contains the whole disc)."""
    angles = 2.0 * np.pi * np.arange(CIRCLE_SIDES) / CIRCLE_SIDES
    outer = radius / np.cos(np.pi / CIRCLE_SIDES)
    return np.asarray(center) + outer * np.stack([np.cos(angles), np.sin(angles)], axis=1)


class PyAVOCADO:
    def __init__(
        self,
        dt: float = 0.1,
        v_max: float = 1.5,
        neighbor_dist: float = 2.5,
        max_neighbors: int = 15,
        time_horizon: float = 2.5,
        time_horizon_obst: float = 2.5,
        max_noise: float = 0.0005,
        const_alpha: float = ADAPTIVE,
        base_bias: float = 0.0,
        noise_scale: float = 0.0,
        **opinion: float,
    ) -> None:
        self.dt = float(dt)
        self.v_max = float(v_max)
        self.neighbor_dist = float(neighbor_dist)
        self.max_neighbors = int(max_neighbors)
        self.time_horizon = float(time_horizon)
        self.time_horizon_obst = float(time_horizon_obst)
        self.max_noise = float(max_noise)
        self.const_alpha = float(const_alpha)
        self.base_bias = float(base_bias)
        self.noise_scale = float(noise_scale)
        unknown = set(opinion) - set(OPINION)
        if unknown:
            raise TypeError(f"Unknown AVOCADO parameters: {sorted(unknown)}")
        self.opinion = {**OPINION, **{k: float(v) for k, v in opinion.items()}}
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        """Discards the simulators: the opinions start over in each episode."""
        self._rng = np.random.default_rng(int(seed or 0))  # the C++ generator does not accept a seed
        self._sims: dict[int, Any] = {}

    def _make_sim(self, positions, velocities, radii, obstacles: Obstacles) -> Any:
        sim = avocado.PyRVOSimulator(
            self.dt, self.neighbor_dist, self.max_neighbors, self.time_horizon,
            self.time_horizon_obst, float(np.max(radii)), self.v_max,
        )  # fmt: skip
        polygons = list(obstacles.polygons)
        polygons += [circle_polygon(c, r) for c, r in zip(obstacles.circle_pos, obstacles.circle_radii)]
        for polygon in polygons:
            sim.addObstacle([(float(x), float(y)) for x, y in polygon])
        sim.processObstacles()

        def add(position, velocity, radius, alpha, **opinion):
            sim.addAgent(
                tuple(map(float, position)), self.neighbor_dist, self.max_neighbors,
                self.time_horizon, self.time_horizon_obst, float(radius),
                self.v_max, tuple(map(float, velocity)), const_alpha=alpha, **opinion,
            )  # fmt: skip

        for position, velocity, radius in zip(positions, velocities, radii):
            add(
                position, velocity, radius, self.const_alpha,
                max_noise=self.max_noise, **self.opinion,
            )  # fmt: skip
        for position, velocity, radius in zip(
            obstacles.moving_pos, obstacles.moving_vel, obstacles.moving_radii
        ):
            add(position, velocity, radius, 0.0)
        return sim

    def _step(self, key: int, positions, velocities, goals, radii, obstacles: Obstacles) -> Any:
        if key not in self._sims:
            self._sims[key] = self._make_sim(positions, velocities, radii, obstacles)
        sim = self._sims[key]
        if sim.getNumAgents() != len(positions) + len(obstacles.moving_pos):
            # The library cannot remove agents, and the opinions belong to each of them.
            raise ValueError("AVOCADO needs the same moving obstacles in the whole episode.")
        for agent, (position, velocity) in enumerate(
            zip(
                np.concatenate([positions, obstacles.moving_pos]),
                np.concatenate([velocities, obstacles.moving_vel]),
            )
        ):
            sim.setAgentPosition(agent, tuple(map(float, position)))
            sim.setAgentVelocity(agent, tuple(map(float, velocity)))
        bias = angular_bias(self.base_bias, len(positions))
        noise = self._rng.uniform(-self.noise_scale, self.noise_scale, len(positions))
        for agent, (position, goal) in enumerate(zip(positions, goals)):
            v_pref = preferred_velocity(position, goal, self.v_max)
            v_pref = rotated(v_pref, bias + noise[agent])
            sim.setAgentPrefVelocity(agent, tuple(map(float, v_pref)))
        sim.doStep()
        return sim

    def _filtered(self, velocity: tuple[float, float]) -> np.ndarray:
        """``filter_vel`` of the code of the authors."""
        result = np.array(velocity, dtype=np.float64)
        speed = float(np.linalg.norm(result))
        return result if speed <= self.v_max else result / speed * self.v_max

    def compute_velocities(
        self, positions, velocities, goals, radii, obstacles: Obstacles = NO_OBSTACLES
    ) -> np.ndarray:
        """New velocities (N, 2), with all the robots in the same simulator."""
        sim = self._step(-1, positions, velocities, goals, radii, obstacles)
        return np.stack([self._filtered(sim.getAgentVelocity(i)) for i in range(len(positions))])

    def compute_velocity(
        self, index: int, positions, velocities, goals, radii, obstacles: Obstacles = NO_OBSTACLES
    ) -> np.ndarray:
        """New velocity of robot ``index``, in its own simulator."""
        sim = self._step(index, positions, velocities, goals, radii, obstacles)
        return self._filtered(sim.getAgentVelocity(index))

    def cooperation(self, robot: int, other: int, *, own_simulator: bool = False) -> float:
        """Degree of cooperation (alpha) that ``robot`` assigns to ``other``."""
        return float(self._sims[robot if own_simulator else -1].getAlpha(robot, other))
