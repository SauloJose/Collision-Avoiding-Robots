"""Run S-ORCA (ORCA-DD, differential-drive robots) in IR-Sim."""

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
    ("--v-max", "v_max", float, "Maximum speed of each wheel (m/s)."),
    ("--d-scale", "D_scale", float, "Offset D of the effective center, in robot radii (paper: 1)."),
    ("--wheel-base", "wheel_base", float, "Wheel base L in meters (paper: 2 r)."),
)

if __name__ == "__main__":
    planner_main(
        "sorca",
        __doc__,
        OPTIONS,
        num_robots=100,
        kinematics="non_holonomic",
        wide=True,
    )
