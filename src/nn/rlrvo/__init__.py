"""Reusable RL-RVO inference and observation utilities."""

from importlib import import_module

from .rl_rvo_obs import (
    build_self_state,
    clip_segment,
    expected_collision_time,
    get_robot_mode,
    get_world_velocity,
    is_in_neighbor_region,
    line_features,
    neighbor_features,
    omni_to_diff,
    select_neighbors,
)

_POLICY_EXPORTS = {
    "DEFAULT_CHECKPOINT",
    "RLRVOConfig",
    "RLRVOPolicy",
    "load_rl_rvo_model",
    "predict_action",
}
_RUNNER_EXPORTS = {"make_argument_parser", "run_episode", "run_trained_policy"}

__all__ = [
    "DEFAULT_CHECKPOINT",
    "RLRVOConfig",
    "RLRVOPolicy",
    "build_self_state",
    "clip_segment",
    "expected_collision_time",
    "get_robot_mode",
    "get_world_velocity",
    "is_in_neighbor_region",
    "line_features",
    "load_rl_rvo_model",
    "make_argument_parser",
    "neighbor_features",
    "omni_to_diff",
    "predict_action",
    "run_episode",
    "run_trained_policy",
    "select_neighbors",
]


def __getattr__(name):
    if name in _POLICY_EXPORTS:
        module = import_module(".rl_rvo_policy", __name__)
    elif name in _RUNNER_EXPORTS:
        module = import_module(".rl_rvo_runner", __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)
