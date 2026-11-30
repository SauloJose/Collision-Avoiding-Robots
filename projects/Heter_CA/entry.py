"""Run Heter-CA (heterogeneous differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--fov-depth", "fov_depth", float, "Depth of the field of view (m; article: 1.2)."),
    ("--fov-angle", "fov_angle", float, "Total angle of the field of view (rad; article: 220 degrees)."),
    ("--delta", "delta", float, "Safe steering angle (rad; article: pi / 2)."),
    ("--n-sep", "n_sep", int, "Beams without a reading that separate two obstacles (article: 4)."),
    ("--position-error", "position_error", float, "Upper bound of the localization error (m)."),
    ("--range-error", "range_error", float, "Lower bound of the LiDAR error (m)."),
    ("--d-max", "d_max", float, "Distance of the final mode (m; default: the smallest one of Eq. 38)."),
    ("--responsibility", "responsibility", float, "Share lambda of each robot in a pair."),
    ("--angle-threshold", "angle_threshold", float, "Angle that tells an obstacle from a robot (rad)."),
    ("--parallel-tolerance", "parallel_tolerance", float, "Headings taken as parallel (rad)."),
    ("--rightmost", "rightmost", int, "1: avoid the right-most robot (text) instead of the nearest."),
    ("--ignore-robots", "ignore_robots", int, "1: discard the LiDAR readings of the other robots."),
    ("--v-max", "v_max", float, "Maximum linear speed of every robot (m/s)."),
    ("--w-max", "w_max", float, "Maximum angular speed of every robot (rad/s)."),
)

if __name__ == "__main__":
    planner_main(
        "heterca",
        __doc__,
        OPTIONS,
        num_robots=10,
        kinematics="non_holonomic",
        default_world="NO_NH_env2",
    )
