"""Run RVO (holonomic robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--safety-factor", "safety_factor", float, "Weight w of the time to collision in the penalty."),
    ("--n-samples", "n_samples", int, "Number of candidate velocities."),
    ("--d-max", "d_max", float, "Neighbor distance (m)."),
    ("--max-neighbors", "max_neighbors", int, "Maximum number of neighbors."),
    ("--v-max", "v_max", float, "Maximum and preferred speed (m/s)."),
)

if __name__ == "__main__":
    planner_main(
        "rvo",
        __doc__,
        OPTIONS,
        num_robots=50,
        kinematics="holonomic",
        default_world="environments/benchmark/cenario2/NO_env2.yaml",
    )
