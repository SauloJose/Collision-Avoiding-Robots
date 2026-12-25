"""Command-line entrypoint for the reusable benchmark runner.

Without --config, it reads configs/default.yaml of this folder; --config <name> reads
configs/<name>.yaml, and --config <path> any YAML.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench.command_line import main

CONFIG_DIR = Path(__file__).resolve().parent / "configs"


if __name__ == "__main__":
    main(config_dir=CONFIG_DIR)
