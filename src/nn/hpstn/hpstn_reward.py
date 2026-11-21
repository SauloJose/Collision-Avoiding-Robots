"""HPSTN-specific reward hook passed to the generic IR-Sim wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.gymnasium_env import Observation

# Same constants as the original HPSTN environment (env_base.cal_reward_done_info
# and Robot.goal_tolerance).
ARRIVAL_THRESHOLD = 0.1
SAFE_DISTANCE = 0.2


def hpstn_reward_function(
    previous_observation: Observation,
    action: np.ndarray,
    observation: Observation,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> float:
    """Calculate the HPSTN collision-avoidance and goal reward.

    Follows the original per-robot reward and returns the team mean:

    * collision: ``-20`` on collision, otherwise a ``tanh`` penalty when the
      clearance is below 0.5 m. The clearance is the lidar/RVO distance
      published by ``HPSTNObservationAdapter`` (walls and polygons included),
      with a center/radius estimate as a fallback.
    * goal: ``+20`` when the robot arrives, otherwise
      ``3 * progress * cos(change of the bearing to the goal)``.
    * a robot that had already arrived or collided gets ``0`` (the original
      sets the reward to zero once ``done_flag`` is set).
    """
    del action, terminated, truncated
    previous_robots = previous_observation["robots"]
    current_robots = observation["robots"]
    robot_count = len(current_robots)

    goal_vectors = current_robots[:, 3:5] - current_robots[:, :2]
    goal_distances = np.linalg.norm(goal_vectors, axis=1)
    previous_goal_vectors = (
        previous_robots[:, 3:5] - previous_robots[:, :2]
    )
    previous_goal_distances = np.linalg.norm(previous_goal_vectors, axis=1)

    # Original: cos(current_dir2goal - previous_dir2goal), bearings only.
    current_goal_bearings = np.arctan2(goal_vectors[:, 1], goal_vectors[:, 0])
    previous_goal_bearings = np.arctan2(
        previous_goal_vectors[:, 1],
        previous_goal_vectors[:, 0],
    )
    bearing_change = current_goal_bearings - previous_goal_bearings

    minimum_clearances = _clearances(observation, robot_count)
    if minimum_clearances is None:
        minimum_clearances = _geometric_clearances(observation)

    collided = np.asarray(info["robot_collisions"], dtype=bool)
    collision_penalties = np.where(
        collided,
        -20.0,
        np.where(
            minimum_clearances < SAFE_DISTANCE,
            np.tanh(6.0 * minimum_clearances) / np.tanh(3.0) - 1.0,
            0.0,
        ),
    )
    goal_rewards = np.where(
        goal_distances < ARRIVAL_THRESHOLD,
        20.0,
        3.0
        * (previous_goal_distances - goal_distances)
        * np.cos(bearing_change),
    )

    previously_collided = _flags(previous_observation, "hpstn_collided", robot_count)
    previously_arrived = previous_goal_distances < ARRIVAL_THRESHOLD
    rewards = np.where(
        previously_collided | previously_arrived,
        0.0,
        collision_penalties + goal_rewards,
    )
    return float(np.mean(rewards))


def _clearances(observation: Observation, robot_count: int) -> np.ndarray | None:
    values = observation.get("hpstn_clearance")
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (robot_count,):
        return None
    return values


def _flags(observation: Observation, name: str, robot_count: int) -> np.ndarray:
    values = observation.get(name)
    if values is None:
        return np.zeros(robot_count, dtype=bool)
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (robot_count,):
        return np.zeros(robot_count, dtype=bool)
    return values > 0.5


def _geometric_clearances(observation: Observation) -> np.ndarray:
    """Fallback: clearance from obstacle/robot centers and radii.

    Only exact for circular obstacles; used when the HPSTN observation adapter
    is not attached to the environment.
    """
    current_robots = observation["robots"]
    obstacles = observation["obstacles"]
    robot_positions = current_robots[:, :2]
    robot_radii = current_robots[:, 7]
    minimum_clearances = np.full(len(current_robots), np.inf, dtype=np.float64)

    if len(obstacles):
        obstacle_clearances = (
            np.linalg.norm(
                robot_positions[:, np.newaxis, :] - obstacles[np.newaxis, :, :2],
                axis=2,
            )
            - robot_radii[:, np.newaxis]
            - obstacles[np.newaxis, :, 4]
        )
        minimum_clearances = np.minimum(
            minimum_clearances,
            obstacle_clearances.min(axis=1),
        )

    if len(current_robots) > 1:
        robot_clearances = (
            np.linalg.norm(
                robot_positions[:, np.newaxis, :] - robot_positions[np.newaxis, :, :],
                axis=2,
            )
            - robot_radii[:, np.newaxis]
            - robot_radii[np.newaxis, :]
        )
        np.fill_diagonal(robot_clearances, np.inf)
        minimum_clearances = np.minimum(
            minimum_clearances,
            robot_clearances.min(axis=1),
        )
    return minimum_clearances


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))