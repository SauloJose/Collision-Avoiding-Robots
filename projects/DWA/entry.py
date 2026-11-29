"""Run DWA (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np

from src.planner_entry import planner_main

OPTIONS = (
    ("--alpha", "alpha", float, "Weight of the heading term."),
    ("--beta", "beta", float, "Weight of the clearance term."),
    ("--gamma", "gamma", float, "Weight of the velocity term."),
    ("--acceleration", "acceleration", float, "Linear acceleration of the dynamic window (m/s^2)."),
    ("--angular-acceleration", "angular_acceleration", float, "Angular acceleration (rad/s^2)."),
    ("--side-clearance", "side_clearance", float, "Side margin per unit of speed (s)."),
    ("--obstacle-range", "obstacle_range", float, "Obstacle range and free-curvature distance (m)."),
    ("--v-max", "v_max", float, "Maximum linear speed (m/s)."),
    ("--w-max", "w_max", float, "Maximum angular speed (rad/s)."),
)
PREDICTION_TIME = 2.0  # s, length of the arc drawn for the first moving robot


def draw_curvature(commands):
    """Draw the circular trajectory that the first moving robot has just chosen."""

    def after_step(sim, step):
        del step
        moving = np.flatnonzero(np.abs(commands[:, 0]) > 1e-3)
        if not moving.size or not hasattr(sim, "draw_trajectory"):
            return
        robot = sim.robot_list[int(moving[0])]
        x, y, theta = np.asarray(robot.state, dtype=np.float64).reshape(-1)[:3]
        v, w = commands[int(moving[0])]
        headings = theta + w * np.linspace(0.0, PREDICTION_TIME, 20)
        step_length = v * PREDICTION_TIME / 19
        path = np.vstack(
            (
                x + np.cumsum(step_length * np.cos(headings)),
                y + np.cumsum(step_length * np.sin(headings)),
            )
        )
        sim.draw_trajectory(path, traj_type="r--", refresh=True, linewidth=1.5)

    return after_step


if __name__ == "__main__":
    planner_main(
        "dwa",
        __doc__,
        OPTIONS,
        num_robots=50,
        kinematics="non_holonomic",
        default_world="NH_env4",
        after_step=draw_curvature,
    )
