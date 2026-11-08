"""CLI / episode loop for the pretrained RL-RVO policy on IR-Sim.

The reusable pieces live in ``rl_rvo_policy`` (class ``RLRVOPolicy``) and
``rl_rvo_obs`` (numpy-only feature code); this module only wires them to
``IRSimGymEnv`` and re-exports the old helper names.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.gymnasium_env import IRSimGymEnv

from .rl_rvo_obs import (  # noqa: F401  (re-exported for backwards compatibility)
    expected_collision_time,
    get_robot_mode,
    get_world_velocity,
    is_in_neighbor_region,
    neighbor_features,
    omni_to_diff,
    select_neighbors,
)
from .rl_rvo_policy import (  # noqa: F401
    DEFAULT_CHECKPOINT,
    RLRVOConfig,
    RLRVOPolicy,
    load_rl_rvo_model,
    predict_action,
)

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]


def make_argument_parser(description, *, render_default=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument(
        "--config",
        type=Path,
        #default=_REPO / "environments" / "teste" / "homo" / "circular"
        #/ "holonomic" / "objects" / "none" / "homo_env_10.yaml",
        default=_REPO / "environments"/ "benchmark"/ "env6.yaml"
    )
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arrival-threshold", type=float, default=0.2)
    p.add_argument("--render-interval", type=float, default=0.05)
    p.add_argument("--mu", type=float, default=RLRVOConfig.mu)
    p.add_argument("--tau", type=float, default=RLRVOConfig.guarantee_time,
                   help="Heading-correction time for differential-drive robots.")
    p.add_argument("--radius-margin", type=float, default=RLRVOConfig.radius_margin,
                   help="Inflation added to the robot's own radius (training used 0.2).")
    p.add_argument("--v-max", type=float, default=RLRVOConfig.v_max,
                   help="Maximum linear speed in m/s (default: 1.0).")
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions instead of using the Gaussian mean.")
    p.add_argument("--device", type=str, default="cpu", help="'cpu' or 'cuda'")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--render", dest="render", action="store_true")
    g.add_argument("--no-render", dest="render", action="store_false")
    p.set_defaults(render=render_default)
    p.add_argument("--verbose", action="store_true")
    return p


def run_episode(env, policy, max_steps, *, seed=None):
    """Run one episode; returns ``{'success', 'collision', 'steps'}``."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    info = {"is_success": False, "collision": False}
    steps = 0
    for steps in range(1, max_steps + 1):
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        if terminated or truncated:
            break
    return {
        "success": bool(info.get("is_success", False)),
        "collision": bool(info.get("collision", False)),
        "steps": steps,
    }


def run_trained_policy(args):
    env = IRSimGymEnv(
        environment_path=args.config,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_steps,
        arrival_threshold=args.arrival_threshold,
        seed=args.seed,
    )
    try:
        cfg = RLRVOConfig(
            mu=args.mu,
            guarantee_time=args.tau,
            radius_margin=args.radius_margin,
            arrival_threshold=args.arrival_threshold,
            v_max=args.v_max,
            deterministic=not args.stochastic,
        )
        policy = RLRVOPolicy(env, args.checkpoint, device=args.device, config=cfg)
        print(f"[info] {policy.n} robots | modes={sorted(set(policy.modes))} | device={policy.device}")
        result = run_episode(env, policy, args.max_steps)
        print(f"[fim] steps={result['steps']} success={result['success']} "
              f"collision={result['collision']}")
        return result
    finally:
        env.close()