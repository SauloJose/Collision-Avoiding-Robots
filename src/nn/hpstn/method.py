"""HPSTN in the benchmark (``conf/methods/hpstn.yaml``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.bench.methods import PolicySetup
from src.nn.hpstn.hpstn_policy import HPSTNPolicy


def load(options: Mapping[str, Any]) -> PolicySetup:
    policy = HPSTNPolicy(
        options["checkpoint"], device=options.get("device", "cpu"), **options["parameters"]
    )
    return PolicySetup(
        make_policy=lambda env, options: policy, observation_adapter=policy.observation_adapter
    )
