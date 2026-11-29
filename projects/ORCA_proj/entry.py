"""Run ORCA (holonomic robots) in IR-Sim."""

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
    ("--base-bias", "base_bias", float, "Angular bias of the preferred velocity (rad)."),
    ("--noise-scale", "noise_scale", float, "Angular noise of the preferred velocity (rad)."),
    ("--v-max", "v_max", float, "Maximum and preferred speed (m/s)."),
)

if __name__ == "__main__":
    planner_main(
        "orca",
        __doc__,
        OPTIONS,
        num_robots=20,
        kinematics="holonomic",
        default_world="env4",
    )
