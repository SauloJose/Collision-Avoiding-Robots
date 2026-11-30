"""HPSTN in the benchmark (``conf/methods/hpstn.yaml``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.bench.methods import PolicySetup
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.hpstn.hpstn_reward import hpstn_reward_function
from src.nn.hpstn.hpstn_runner import HPSTNPolicy


def load(options: Mapping[str, Any]) -> PolicySetup:
    policy = HPSTNPolicy(
        options["checkpoint"], device=options.get("device", "cpu"), **options["parameters"]
    )
    return PolicySetup(
        make_policy=lambda env, options: policy,
        observation_adapter=HPSTNObservationAdapter(
            observation_radius=float(policy.config["observation_radius"]),
            max_obstacles=int(policy.config["max_obstacles"]),
            max_neighbors=int(policy.config["max_neighbors"]),
        ),
        reward_function=hpstn_reward_function,
    )
