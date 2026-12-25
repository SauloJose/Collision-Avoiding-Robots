"""Train an HPSTN policy with PPO in the shared Gymnasium environment."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import random

import numpy as np
import torch

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_policy import (
    CHECKPOINT_NAMES,
    MODELS_DIR,
    ROOT_DIR,
    checkpoint_directory,
    create_observation_adapter,
    load_config,
)
from src.nn.hpstn.hpstn_reward import ARRIVAL_THRESHOLD, hpstn_reward_function
from src.nn.hpstn.hpstn_trainer import HPSTNPPOTrainer
from src.world_utils import add_environment_arguments, selected_world_path


def _number(kind: type, accepted: Callable[[float], bool], text: str) -> Callable[[str], float]:
    """Type of an argparse option whose values must be accepted; ``text`` says which ones are."""

    def parse(value: str) -> float:
        number = kind(value)
        if not accepted(number):
            raise argparse.ArgumentTypeError(f"{value} is not {text}")
        return number

    parse.__name__ = kind.__name__  # argparse writes it when the value is not a number
    return parse


_count = _number(int, lambda n: n > 0, "positive")
_positive = _number(float, lambda n: n > 0, "positive")
_nonnegative = _number(float, lambda n: n >= 0, "zero or positive")
_seed = _number(int, lambda n: n >= 0, "zero or positive")
_discount = _number(float, lambda n: 0 < n <= 1, "in (0, 1]")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-checkpoint",
        choices=CHECKPOINT_NAMES,
        default="O_HPSTN",
        help="Checkpoint whose configuration sets the architecture of the network.",
    )
    parser.add_argument(
        "--init-checkpoint", help="Checkpoint (name or folder) whose weights are trained further."
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Default: src/nn/hpstn/models/runs/run_<date>_<time>."
    )
    add_environment_arguments(parser, default_world="world_ro")
    group = parser.add_argument_group("Simulation")
    group.add_argument("--max-episode-steps", type=_count, help="Default: the checkpoint's.")
    group.add_argument(
        "--arrival-threshold",
        type=_positive,
        default=ARRIVAL_THRESHOLD,
        help=f"The episode ends with every robot this near its goal (default: {ARRIVAL_THRESHOLD} m, "
        "the arrival of the reward).",
    )
    group.add_argument("--render", action="store_true")
    group.add_argument("--render-interval", type=_positive, default=0.05)
    group = parser.add_argument_group("PPO")
    group.add_argument("--total-steps", type=_count, default=1_200_000)
    group.add_argument("--rollout-steps", type=_count, help="Default: the checkpoint's.")
    group.add_argument("--update-epochs", type=_count, help="Default: the checkpoint's.")
    group.add_argument("--minibatch-size", type=_count, default=64)
    group.add_argument("--seed", type=_seed, default=7)
    group.add_argument("--learning-rate-actor", type=_positive, help="Default: the checkpoint's.")
    group.add_argument("--learning-rate-critic", type=_positive, help="Default: the checkpoint's.")
    group.add_argument("--clip-ratio", type=_positive, default=0.2)
    group.add_argument("--gamma", type=_discount, default=0.99)
    group.add_argument("--gae-lambda", type=_discount, default=0.95)
    group.add_argument("--entropy-coefficient", type=_nonnegative, default=0.01)
    group.add_argument("--value-coefficient", type=_positive, default=0.5)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    try:
        environment_path = selected_world_path(args)
        initial = args.init_checkpoint and checkpoint_directory(args.init_checkpoint)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    config = load_config(checkpoint_directory(args.config_checkpoint))
    run = f"run_{datetime.now():%Y%m%d_%H%M%S}"
    # A relative path starts at the repository root.
    output_dir = ROOT_DIR / (args.output_dir or MODELS_DIR / "runs" / run).expanduser()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=args.max_episode_steps or config["episode_max_steps"],
        arrival_threshold=args.arrival_threshold,
        reward_function=hpstn_reward_function,
        observation_adapter=create_observation_adapter(config),
    )
    try:
        trainer = HPSTNPPOTrainer(
            env,
            config,
            device=torch.device("cpu"),
            learning_rate_actor=args.learning_rate_actor or config["pi_lr"],
            learning_rate_critic=args.learning_rate_critic or config["v_lr"],
            clip_ratio=args.clip_ratio,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            entropy_coefficient=args.entropy_coefficient,
            value_coefficient=args.value_coefficient,
        )
        rollout_steps = args.rollout_steps or config["steps_per_epoch"]
        update_epochs = args.update_epochs or config["train_iters"]
        print(
            f"Training HPSTN with PPO on {environment_path}; steps={args.total_steps}, "
            f"rollout={rollout_steps}, updates={update_epochs}, device=cpu, output={output_dir}"
        )
        trainer.train(
            total_steps=args.total_steps,
            rollout_steps=rollout_steps,
            update_epochs=update_epochs,
            minibatch_size=args.minibatch_size,
            output_dir=output_dir,
            seed=args.seed,
            initial_checkpoint=initial,
        )
    finally:
        env.close()
    print(f"Training finished. Checkpoint: {output_dir / 'latest_model.pt'}")


if __name__ == "__main__":
    main()
