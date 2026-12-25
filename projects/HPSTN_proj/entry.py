"""Run a trained HPSTN policy (differential-drive robots) in IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.planner_entry import planner_main

if __name__ == "__main__":
    planner_main("hpstn", __doc__, default_world="world_ro", max_steps=300, show_lidar=False)
