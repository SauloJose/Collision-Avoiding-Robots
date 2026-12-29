"""Run one method in the warehouses of scenario 6, with the route and the arrivals of each robot."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.waypoint_monitor import WaypointMonitor
from src.planner_entry import planner_main

METHOD = "avocado"  # any method of conf/methods/

# Scenario of a run without options. The ones of scenario 6: env6, AISLE_env6_medium,
# DOCK_env6_medium, PICK_env6_medium, BLOCK_env6_medium (one goal per robot). With six waypoints
# per robot: projects/waypoints/env/WP_env6.yaml. On the command line: --benchmark or --path.
SCENARIO = "env6"

if __name__ == "__main__":
    planner_main(
        METHOD,
        __doc__,
        default_world=SCENARIO,
        after_step=lambda commands: WaypointMonitor(),
    )
