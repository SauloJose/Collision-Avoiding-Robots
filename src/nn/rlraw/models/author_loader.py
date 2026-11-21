"""Carrega a CNNPolicy do autor (extras/rl-collision-avoidance) sem modificá-la.

O ``model/net.py`` do autor faz ``from model.utils import log_normal_density``,
ou seja, depende de um pacote top-level chamado ``model``. Para não poluir o
``sys.path``/``sys.modules`` do projeto (nome genérico, risco de colisão),
o import é feito dentro de um escopo isolado e desfeito logo depois.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

import torch

# src/nn/rlraw/models/author_loader.py -> parents[4] = raiz do projeto
ROOT_DIR = Path(__file__).resolve().parents[4]
DEFAULT_REPO_DIR = ROOT_DIR / "extras" / "RLRAW"
DEFAULT_CHECKPOINT = "stage2"  # stage1_1 | stage1_2 | stage2 (pasta policy/ do autor)


def _is_author_module(name: str) -> bool:
    return name == "model" or name.startswith("model.")


@contextmanager
def author_import_scope(repo_dir: Path) -> Iterator[None]:
    """Expõe o pacote ``model`` do autor só durante o ``with``."""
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
    """Aceita um caminho .pth ou o nome de um checkpoint da pasta ``policy/`` do autor."""
    name = DEFAULT_CHECKPOINT if checkpoint is None else str(checkpoint)
    candidate = Path(name).expanduser()
    if candidate.suffix == ".pth" and candidate.is_file():
        return candidate.resolve()
    stem = candidate.name[:-4] if candidate.suffix == ".pth" else candidate.name
    path = repo_dir / "policy" / f"{stem}.pth"
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint do RL-RAW não encontrado: {path} "
            "(opções do autor: stage1_1, stage1_2, stage2)."
        )
    return path


def load_cnn_policy(
    repo_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
    *,
    device: str | torch.device = "cpu",
    frames: int = 3,
) -> torch.nn.Module:
    """Instancia ``CNNPolicy`` do autor e carrega os pesos treinados."""
    repo = Path(repo_dir or DEFAULT_REPO_DIR).resolve()
    if not (repo / "model" / "net.py").is_file():
        raise FileNotFoundError(
            f"Repositório do RL-RAW não encontrado em {repo}. Clone-o com:\n"
            "  git clone https://github.com/Acmece/rl-collision-avoidance.git "
            "extras/rl-collision-avoidance"
        )
    weights = resolve_checkpoint(repo, checkpoint)

    with author_import_scope(repo):
        from model.net import CNNPolicy  # noqa: PLC0415  (arquivo original do autor)

    net = CNNPolicy(frames=frames, action_space=2)
    net.load_state_dict(torch.load(weights, map_location=device))
    net.to(device).eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net