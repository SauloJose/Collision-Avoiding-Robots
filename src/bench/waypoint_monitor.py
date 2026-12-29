"""Drawing and messages of the goals of a team, for the test projects (docs/waypoints.md)."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.scene import final_goal, goal_sequence, goals_left, position

COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf")


class WaypointMonitor:
    """Draws the route of each robot and prints when it moves on to its next waypoint.

    It is a step callback, ``monitor(sim, step)``, for one episode. A robot with a single goal has
    a route of one waypoint. ``arrival_threshold`` (m) should be the one of the environment; it is
    only used for the message of the last waypoint.
    """

    def __init__(self, arrival_threshold: float = 0.2) -> None:
        self.arrival_threshold = arrival_threshold
        self.totals: list[int] = []
        self.reached: list[int] = []

    def __call__(self, sim: Any, step: int) -> None:
        if not self.totals:
            self._start(sim)
        for i, robot in enumerate(sim.robot_list):
            left = goals_left(robot)  # the last goal is never removed
            distance = np.linalg.norm(position(robot) - final_goal(robot))
            if left == 1 and distance <= self.arrival_threshold:
                left = 0
            reached = self.totals[i] - left
            if reached > self.reached[i]:
                self.reached[i] = reached
                time = step * sim.step_time
                print(f"{time:6.1f} s  {robot.name}: waypoint {reached}/{self.totals[i]} reached")

    def _start(self, sim: Any) -> None:
        self.totals = [goals_left(robot) for robot in sim.robot_list]
        self.reached = [0] * len(self.totals)
        for i, robot in enumerate(sim.robot_list):
            if getattr(robot, "ax", None) is None:  # --no-render
                continue
            color = COLORS[i % len(COLORS)]
            route = np.vstack([position(robot), goal_sequence(robot)])
            robot.ax.plot(*route.T, "--", color=color, linewidth=1.0, alpha=0.6, zorder=1)
            for number, (x, y) in enumerate(route[1:], start=1):
                robot.ax.text(
                    x, y, f"{robot.name}.{number}", color="white", fontsize=6, ha="center",
                    va="center", zorder=2, bbox={"boxstyle": "round,pad=0.2", "fc": color, "lw": 0},
                )  # fmt: skip
