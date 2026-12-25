"""Reward of the original HPSTN environment. Only the training uses it (``train.py``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.gymnasium_env import Observation

# Constants of the original environment: Robot.goal_tolerance and d_safe of
# env_base.cal_reward_done_info.
ARRIVAL_THRESHOLD = 0.1  # m
SAFE_DISTANCE = 0.5  # m


def _to_goals(robots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance and direction of the goal of each robot."""
    vectors = robots[:, 3:5] - robots[:, :2]
    return np.linalg.norm(vectors, axis=1), np.arctan2(vectors[:, 1], vectors[:, 0])


def hpstn_reward_function(
    previous_observation: Observation,
    action: np.ndarray,
    observation: Observation,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> float:
    """Collision-avoidance and goal reward of each robot; returns the mean of the team.

    * collision: ``-20`` on collision, otherwise a ``tanh`` penalty when the clearance is below
      ``SAFE_DISTANCE``. The clearance is the lidar/RVO distance (walls and polygons included)
      that ``HPSTNObservationAdapter``, required here, leaves in the observation.
    * goal: ``+20`` when the robot arrives, otherwise
      ``3 * progress * cos(change of the direction of the goal)``.
    * a robot that had already arrived or collided gets ``0`` (the original sets the reward to
      zero once ``done_flag`` is set).
    """
    del action, terminated, truncated
    distances, directions = _to_goals(observation["robots"])
    previous_distances, previous_directions = _to_goals(previous_observation["robots"])
    clearances = observation["hpstn_clearance"]
    collision_penalties = np.where(
        info["robot_collisions"],
        -20.0,
        np.where(
            clearances < SAFE_DISTANCE,
            np.tanh(3.0 * clearances / SAFE_DISTANCE) / np.tanh(3.0) - 1.0,
            0.0,
        ),
    )
    goal_rewards = np.where(
        distances < ARRIVAL_THRESHOLD,
        20.0,
        3.0 * (previous_distances - distances) * np.cos(directions - previous_directions),
    )
    done = previous_observation["hpstn_collided"] | (previous_distances < ARRIVAL_THRESHOLD)
    return float(np.mean(np.where(done, 0.0, collision_penalties + goal_rewards)))
