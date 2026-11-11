"""Evaluate a pretrained HPSTN checkpoint through Gymnasium and IR-Sim."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.nn.hpstn.hpstn_runner import (
    HPSTNPolicy,
    make_argument_parser,
)


def main() -> None:
    parser = make_argument_parser(
        "Evaluate a trained HPSTN policy through Gymnasium and IR-Sim."
    )
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.arrival_threshold <= 0:
        parser.error("--arrival-threshold must be positive")
    if args.render_interval <= 0:
        parser.error("--render-interval must be positive")

    checkpoint = HPSTNPolicy(args.checkpoint)
    env = checkpoint.make_env(args.world, args)
    successes = 0
    collisions = 0
    timeouts = 0
    episode_returns: list[float] = []
    episode_lengths: list[int] = []

    try:
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            total_reward = 0.0
            steps = 0
            info: dict[str, object] = {}

            for steps in range(1, args.max_steps + 1):
                actions = checkpoint.native_actions(
                    env.sim,
                    checkpoint.act(observation),
                )
                observation, reward, terminated, truncated, info = env.step(actions)
                total_reward += reward
                if terminated or truncated:
                    break

            successes += int(bool(info["is_success"]))
            collisions += int(bool(info["collision"]))
            timeouts += int(not info["is_success"] and not info["collision"])
            episode_returns.append(total_reward)
            episode_lengths.append(steps)

        print(
            f"HPSTN {args.checkpoint} on {args.world}: "
            f"episodes={args.episodes}, "
            f"success_rate={successes / args.episodes:.3f}, "
            f"collision_rate={collisions / args.episodes:.3f}, "
            f"timeout_rate={timeouts / args.episodes:.3f}, "
            f"mean_steps={np.mean(episode_lengths):.1f}, "
            f"mean_return={np.mean(episode_returns):.3f}, device=cpu"
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
