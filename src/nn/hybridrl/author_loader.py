"""Loads the CNNPolicy of rl-collision-avoidance (extras/HybridRL) without modifying it.

Its ``model/net.py`` does ``from model.utils import log_normal_density``, so it needs a top-level
package called ``model``. Such a generic name could collide with another one, so it only exists
during the import.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import sys

import torch

REPO_DIR = Path(__file__).resolve().parents[3] / "extras" / "HybridRL"
DEFAULT_CHECKPOINT = "stage2"  # stage1_1 | stage1_2 | stage2 (policy/ folder of the repository)


def _author_modules() -> list[str]:
    return [name for name in sys.modules if name == "model" or name.startswith("model.")]


@contextmanager
def _author_imports() -> Iterator[None]:
    """Exposes the ``model`` package of the repository only during the ``with``."""
    others = {name: sys.modules.pop(name) for name in _author_modules()}
    sys.path.insert(0, str(REPO_DIR))
    try:
        yield
    finally:
        sys.path.remove(str(REPO_DIR))
        for name in _author_modules():
            del sys.modules[name]
        sys.modules.update(others)


def _checkpoint_path(checkpoint: str | Path) -> Path:
    """A .pth file, or the name of one of the ``policy/`` folder of the repository."""
    path = Path(checkpoint).expanduser()
    if path.is_file():
        return path
    path = REPO_DIR / "policy" / f"{path.stem}.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Hybrid-RL checkpoint not found: {path} "
            "(options of the repository: stage1_1, stage1_2, stage2)."
        )
    return path


def load_cnn_policy(
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    *,
    device: str | torch.device = "cpu",
    frames: int = 3,
) -> torch.nn.Module:
    """Instantiates the original ``CNNPolicy`` and loads the trained weights."""
    if not (REPO_DIR / "model" / "net.py").is_file():
        raise FileNotFoundError(
            f"rl-collision-avoidance not found in {REPO_DIR}. Clone it with:\n"
            "  git clone https://github.com/Acmece/rl-collision-avoidance.git extras/HybridRL"
        )
    with _author_imports():
        from model.net import CNNPolicy  # noqa: PLC0415  (original file)

    net = CNNPolicy(frames=frames, action_space=2)
    net.load_state_dict(torch.load(_checkpoint_path(checkpoint), map_location=device))
    net.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net
