"""Run the pretrained RL-RVO policy (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

OPTIONS = (
    ("--mu", "mu", float, "Weight of the action in the command: v = mu * action + v."),
    ("--tau", "guarantee_time", float, "Heading-correction time (s)."),
    ("--radius-margin", "radius_margin", float, "Added to the radius of the robot (m)."),
    ("--v-max", "v_max", float, "Maximum linear speed (m/s)."),
)

if __name__ == "__main__":
    planner_main("rlrvo", __doc__, OPTIONS, default_world="NO_NH_env2", max_steps=1000)
