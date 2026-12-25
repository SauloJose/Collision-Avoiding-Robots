"""Run the Hybrid-RL policy (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--hybrid", "hybrid", int, "0: only the network, the RL policy of the article."),
    ("--r-safe", "r_safe", float, "PID in open space: the nearest obstacle is farther than this (m)."),
    ("--r-risk", "r_risk", float, "Safe policy: the nearest obstacle is closer than this (m)."),
    ("--p-scale", "p_scale", float, "Safe policy: the scan is divided by this (article: 1.25)."),
    ("--v-safe", "v_safe", float, "Safe policy: maximum speed (m/s; article: 0.5)."),
    ("--k-v", "k_v", float, "Linear gain of the PID (1/s)."),
    ("--k-w", "k_w", float, "Angular gain of the PID (1/s)."),
)

if __name__ == "__main__":
    planner_main("hybridrl", __doc__, OPTIONS, default_world="NO_NH_env2", max_steps=1000)
