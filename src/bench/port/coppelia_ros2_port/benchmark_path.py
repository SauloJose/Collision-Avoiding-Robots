"""Makes the code of the benchmark (``src.*``) importable from the ROS 2 package.

``colcon`` installs this package far from the repository, and the benchmark reads conf/ and
environments/ from its own checkout. Importing this module puts the root of the checkout in
``sys.path``. The root is, in this order: the variable ``HEDCA_ROOT``, a folder above this file
(source tree, or ``colcon build --symlink-install``), or a folder above the current one.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


def find_benchmark_root() -> Path:
    given = os.environ.get("HEDCA_ROOT")
    here, current = Path(__file__).resolve(), Path.cwd().resolve()
    candidates = [Path(given).expanduser()] if given else [*here.parents, current, *current.parents]
    for folder in candidates:
        if (folder / "conf" / "methods").is_dir() and (folder / "src" / "bench").is_dir():
            return folder
    raise ImportError(
        "The HeDCA-Bench repository was not found. Set HEDCA_ROOT to the root of its checkout."
    )


ROOT = find_benchmark_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
