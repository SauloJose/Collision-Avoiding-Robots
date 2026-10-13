"""HPSTN-specific reward hook passed to the generic IR-Sim wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.gymnasium_env import Observation


def hpstn_reward_function(
    previous_observation: Observation,
    action: np.ndarray,
    observation: Observation,
    terminated: bool,
    truncated: bool,
    info: dict[str, Any],
) -> float:
    """Calculate the HPSTN paper's collision-avoidance and goal reward.

    The team receives the mean of the per-robot rewards. Clearance is
    estimated from the obstacle and robot center/radius observations.
    """
    del action, terminated, truncated
    previous_robots = previous_observation["robots"]
    current_robots = observation["robots"]

    goal_vectors = current_robots[:, 3:5] - current_robots[:, :2]
    goal_distances = np.linalg.norm(goal_vectors, axis=1)
    previous_goal_vectors = (
        previous_robots[:, 3:5] - previous_robots[:, :2]
    )
    previous_goal_distances = np.linalg.norm(previous_goal_vectors, axis=1)

    current_goal_bearings = np.arctan2(goal_vectors[:, 1], goal_vectors[:, 0])
    previous_goal_bearings = np.arctan2(
        previous_goal_vectors[:, 1],
        previous_goal_vectors[:, 0],
    )
    current_heading_errors = _wrap_angle(
        current_goal_bearings - current_robots[:, 2]
    )
    previous_heading_errors = _wrap_angle(
        previous_goal_bearings - previous_robots[:, 2]
    )
    heading_error_change = _wrap_angle(
        previous_heading_errors - current_heading_errors
    )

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

    collision_penalties = np.where(
        np.asarray(info["robot_collisions"], dtype=bool),
        -20.0,
        np.where(
            minimum_clearances < 0.5,
            np.tanh(6.0 * minimum_clearances) / np.tanh(3.0) - 1.0,
            0.0,
        ),
    )
    goal_rewards = np.where(
        goal_distances < 0.1,
        20.0,
        3.0
        * (previous_goal_distances - goal_distances)
        * np.cos(heading_error_change),
    )
    return float(np.mean(collision_penalties + goal_rewards))


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))
