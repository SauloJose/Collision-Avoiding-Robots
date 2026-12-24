"""Run AVOCADO on teams that follow a sequence of waypoints (scenarios in ``env/``)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main
from src.scene import final_goal, goal_sequence, goals_left, position

ARRIVAL = 0.2  # m, the default --arrival-threshold; only for the message of the last waypoint
DEFAULT_WORLD = Path(__file__).resolve().parent / "env" / "WP_env6.yaml"
COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf")


class WaypointMonitor:
    """Draws the route of each robot and prints when it moves on to its next waypoint."""

    def __init__(self) -> None:
        self.totals: list[int] = []
        self.reached: list[int] = []

    def __call__(self, sim: Any, step: int) -> None:
        if not self.totals:
            self._start(sim)
        for i, robot in enumerate(sim.robot_list):
            left = goals_left(robot)  # the last goal is never removed
            if left == 1 and np.linalg.norm(position(robot) - final_goal(robot)) <= ARRIVAL:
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
            route = np.vstack([np.ravel(robot.state)[:2], goal_sequence(robot)])
            robot.ax.plot(*route.T, "--", color=color, linewidth=1.0, alpha=0.6, zorder=1)
            for number, (x, y) in enumerate(route[1:], start=1):
                robot.ax.text(
                    x, y, f"{robot.name}.{number}", color="white", fontsize=6, ha="center",
                    va="center", zorder=2, bbox={"boxstyle": "round,pad=0.2", "fc": color, "lw": 0},
                )  # fmt: skip


if __name__ == "__main__":
    planner_main(
        "dwa",
        __doc__,
        (),
        num_robots=8,
        kinematics="holonomic",
        default_world=str(DEFAULT_WORLD),
        after_step=lambda commands: WaypointMonitor(),
        command_kinematics="diff",  # env6 mixes omni and diff robots
    )
