"""Loads the CNNPolicy of rl-collision-avoidance (extras/HybridRL) without modifying it.

Its ``model/net.py`` does ``from model.utils import log_normal_density``, that is, it
depends on a top-level package called ``model``. To keep the ``sys.path``/``sys.modules`` of the
project clean (generic name, risk of collision), the import is done inside an isolated scope and
undone right after it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

import torch

# src/nn/hybridrl/models/author_loader.py -> parents[4] = root of the project
ROOT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_REPO_DIR = ROOT_DIR / "extras" / "HybridRL"
DEFAULT_CHECKPOINT = "stage2"  # stage1_1 | stage1_2 | stage2 (policy/ folder of the repository)


def _is_author_module(name: str) -> bool:
    return name == "model" or name.startswith("model.")


@contextmanager
def author_import_scope(repo_dir: Path) -> Iterator[None]:
    """Exposes the ``model`` package of the repository only during the ``with``."""
    repo = str(repo_dir)
    stash = {n: sys.modules.pop(n) for n in list(sys.modules) if _is_author_module(n)}
    sys.path.insert(0, repo)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        if repo in sys.path:
            sys.path.remove(repo)
        for name in [n for n in sys.modules if _is_author_module(n)]:
            del sys.modules[name]
        sys.modules.update(stash)


def resolve_checkpoint(repo_dir: Path, checkpoint: str | Path | None = None) -> Path:
    """Accepts a .pth path or the name of a checkpoint in the ``policy/`` folder of the repository."""
    name = DEFAULT_CHECKPOINT if checkpoint is None else str(checkpoint)
    candidate = Path(name).expanduser()
    if candidate.suffix == ".pth" and candidate.is_file():
        return candidate.resolve()
    stem = candidate.name[:-4] if candidate.suffix == ".pth" else candidate.name
    path = repo_dir / "policy" / f"{stem}.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Hybrid-RL checkpoint not found: {path} "
            "(options of the repository: stage1_1, stage1_2, stage2)."
        )
    return path


def load_cnn_policy(
    repo_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
    frames: int = 3,
) -> torch.nn.Module:
    """Instantiates the original ``CNNPolicy`` and loads the trained weights."""
    repo = Path(repo_dir or DEFAULT_REPO_DIR).resolve()
    if not (repo / "model" / "net.py").is_file():
        raise FileNotFoundError(
            f"rl-collision-avoidance not found in {repo}. Clone it with:\n"
            "  git clone https://github.com/Acmece/rl-collision-avoidance.git "
            "extras/HybridRL"
        )
    weights = resolve_checkpoint(repo, checkpoint)

    with author_import_scope(repo):
        from model.net import CNNPolicy  # noqa: PLC0415  (original file)

    net = CNNPolicy(frames=frames, action_space=2)
    net.load_state_dict(torch.load(weights, map_location=device))
    net.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net