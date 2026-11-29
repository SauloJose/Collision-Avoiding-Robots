"""Run AVOCADO (holonomic robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--time-horizon", "time_horizon", float, "Time horizon for other agents (s)."),
    ("--time-horizon-obst", "time_horizon_obst", float, "Time horizon for static obstacles (s)."),
    ("--neighbor-dist", "neighbor_dist", float, "Sensing range (m)."),
    ("--max-neighbors", "max_neighbors", int, "Maximum number of neighbors."),
    ("--base-bias", "base_bias", float, "Angular bias of the preferred velocity (rad)."),
    ("--noise-scale", "noise_scale", float, "Angular noise of the preferred velocity (rad)."),
    ("--max-noise", "max_noise", float, "Maximum noise added to the perceived velocity (m/s)."),
    ("--const-alpha", "const_alpha", float, "Above 1: adaptive (AVOCADO); 0.5: plain ORCA."),
    ("--v-max", "v_max", float, "Maximum speed (m/s)."),
    ("--a", "a", float, "Opinion parameter a."),
    ("--b", "b", float, "Bias b of the opinion."),
    ("--c", "c", float, "Opinion parameter c."),
    ("--d", "d", float, "Opinion parameter d."),
    ("--kappa", "kappa", float, "Attention parameter kappa."),
    ("--epsilon", "epsilon", float, "Cooperation estimator parameter epsilon."),
    ("--delta", "delta", float, "Attention parameter delta."),
)

if __name__ == "__main__":
    planner_main(
        "avocado",
        __doc__,
        OPTIONS,
        num_robots=100,
        kinematics="holonomic",
        default_world="env2",
    )
