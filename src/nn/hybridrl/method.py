"""Hybrid-RL in the benchmark (``conf/methods/hybridrl.yaml``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.bench.methods import PolicySetup
from src.nn.hybridrl.hybrid_rl_observation import HybridRLObservationAdapter
from src.nn.hybridrl.hybrid_rl_policy import HybridRLConfig, HybridRLPolicy


def load(options: Mapping[str, Any]) -> PolicySetup:
    tolerance = float(options.get("arrival_threshold", 0.2))
    config = HybridRLConfig(**{"arrival_threshold": tolerance, **options["parameters"]})
    policy = HybridRLPolicy(
        options["checkpoint"], config=config, device=options.get("device", "cpu")
    )
    return PolicySetup(
        make_policy=lambda env, options: policy,
        observation_adapter=HybridRLObservationAdapter(
            num_beams=config.num_beams,
            history=config.laser_hist,
            fov=config.fov,
            max_range=config.max_range,
        ),
    )
