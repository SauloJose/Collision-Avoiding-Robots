"""Run VO (velocity obstacles, holonomic robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--t-h", "t_h", float, "Time horizon of imminent collisions (s)."),
    ("--heuristic", "heuristic", str, "MV (maximum velocity) or TG (to goal)."),
    ("--mv-angle", "mv_angle", float, "Maximum angle to the goal direction in MV (rad)."),
    ("--a-max", "a_max", float, "Acceleration limit (m/s^2); default: none."),
    ("--d-max", "d_max", float, "Neighbor distance (m)."),
    ("--v-max", "v_max", float, "Maximum speed (m/s)."),
)

if __name__ == "__main__":
    planner_main(
        "vo",
        __doc__,
        OPTIONS,
        num_robots=50,
        kinematics="holonomic",
        default_world="environments/teste/homo/linear/holonomic/objects/mixed/homo_env_1.yaml",
    )
