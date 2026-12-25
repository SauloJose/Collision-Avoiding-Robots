"""RL-RVO in the benchmark (``conf/methods/rlrvo.yaml``)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.bench.methods import ROOT_DIR, PolicySetup
from src.nn.rlrvo.rl_rvo_policy import RLRVOConfig, RLRVOPolicy


def _make_policy(env: Any, options: Mapping[str, Any]) -> RLRVOPolicy:
    checkpoint = Path(options["checkpoint"]).expanduser()
    if not checkpoint.is_file():  # the YAML gives it relative to the root of the repository
        checkpoint = ROOT_DIR / checkpoint
    tolerance = float(options.get("arrival_threshold", 0.2))
    return RLRVOPolicy(
        env,
        checkpoint=checkpoint,
        config=RLRVOConfig(**{"arrival_threshold": tolerance, **options["parameters"]}),
        device=options.get("device", "cpu"),
        perception=options.get("perception"),
    )


def load(options: Mapping[str, Any]) -> PolicySetup:
    """The policy depends on the team, so it is built with the environment of each scenario."""
    return PolicySetup(make_policy=_make_policy)
