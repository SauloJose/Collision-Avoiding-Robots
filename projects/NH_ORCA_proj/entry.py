"""Run NH-ORCA (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--t-h", "t_h", float, "Time horizon for robots and moving obstacles (s)."),
    ("--t-h-obst", "t_h_obst", float, "Time horizon for static obstacles (s)."),
    ("--d-max", "d_max", float, "Neighbor distance (m)."),
    ("--max-neighbors", "max_neighbors", int, "Maximum number of neighbors."),
    ("--v-max", "v_max", float, "Maximum linear speed (m/s)."),
    ("--w-max", "w_max", float, "Maximum angular speed (rad/s)."),
    ("--error-ratio", "error_ratio", float, "Maximum tracking error E, in robot radii (paper: 0.2)."),
    ("--t-maneuver", "T_maneuver", float, "Time T to reach the new heading (s)."),
    ("--wheel-base", "wheel_base", float, "Wheel base that couples the v and w limits (0: independent)."),
)

if __name__ == "__main__":
    planner_main(
        "nhorca",
        __doc__,
        OPTIONS,
        num_robots=50,
        kinematics="non_holonomic",
        default_world="NO_NH_env2",
    )
