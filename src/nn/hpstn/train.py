"""Train an HPSTN policy through its Gymnasium adapter and IR-Sim."""

from __future__ import annotations

import argparse
from datetime import datetime
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.hpstn.hpstn_reward import hpstn_reward_function
from src.nn.hpstn.hpstn_runner import (
    BENCHMARK_NAMES,
    CHECKPOINT_NAMES,
    WORLD_NAMES,
    checkpoint_directory,
    checkpoint_weights_path,
    selected_world_path,
)
from src.nn.hpstn.hpstn_trainer import HPSTNPPOTrainer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the HPSTN actor-critic with PPO through Gymnasium."
    )
    parser.add_argument(
        "--config-checkpoint",
        choices=CHECKPOINT_NAMES,
        default="O_HPSTN",
        help="Existing HPSTN config used to construct the network architecture.",
    )
    world_group = parser.add_mutually_exclusive_group()
    world_group.add_argument(
        "--world",
        "--environment",
        dest="world",
        choices=WORLD_NAMES,
        help="Known paper-world shortcut.",
    )
    world_group.add_argument(
        "--benchmark",
        dest="world",
        choices=BENCHMARK_NAMES,
        help="Benchmark shortcut (env1, H_env2..H_env5, NH_env2..NH_env5, or env6).",
    )
    world_group.add_argument(
        "--path",
        help=(
            "Path to an IR-Sim YAML file (relative paths are based at the "
            "repository root)."
        ),
    )
    parser.set_defaults(world="world_ro", path=None)
    parser.add_argument("--total-steps", type=int, default=1_200_000)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--update-epochs", type=int)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--init-checkpoint",
        help="Optional built-in checkpoint name or directory to fine-tune.",
    )
    parser.add_argument("--learning-rate-actor", type=float)
    parser.add_argument("--learning-rate-critic", type=float)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--render-interval", type=float, default=0.05)
    parser.add_argument("--arrival-threshold", type=float, default=0.2)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    for name in (
        "total_steps",
        "minibatch_size",
    ):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("rollout_steps", "update_epochs", "max_episode_steps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in (
        "learning_rate_actor",
        "learning_rate_critic",
        "clip_ratio",
        "value_coefficient",
        "render_interval",
        "arrival_threshold",
    ):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.entropy_coefficient < 0:
        parser.error("--entropy-coefficient cannot be negative")
    if not 0 < args.gamma <= 1:
        parser.error("--gamma must be in (0, 1]")
    if not 0 < args.gae_lambda <= 1:
        parser.error("--gae-lambda must be in (0, 1]")
    if args.seed < 0:
        parser.error("--seed cannot be negative")

    config_path = checkpoint_directory(args.config_checkpoint) / "config.yaml"
    if not config_path.is_file():
        parser.error(f"HPSTN architecture config not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.full_load(config_file)

    seed_everything(args.seed)
    environment_path = selected_world_path(args.world, args.path)
    max_steps = args.max_episode_steps or config["episode_max_steps"]
    observation_adapter = HPSTNObservationAdapter(
        observation_radius=float(config["observation_radius"]),
        max_obstacles=int(config["max_obstacles"]),
        max_neighbors=int(config["max_neighbors"]),
    )
    env = IRSimGymEnv(
        environment_path,
        render_mode="human" if args.render else None,
        render_interval=args.render_interval,
        max_episode_steps=max_steps,
        arrival_threshold=args.arrival_threshold,
        reward_function=hpstn_reward_function,
        observation_adapter=observation_adapter,
    )

    output_dir = args.output_dir
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = (
            ROOT_DIR
            / "src"
            / "nn"
            / "hpstn"
            / "models"
            / "runs"
            / f"run_{timestamp}"
        )
    elif not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir

    initial_checkpoint = None
    if args.init_checkpoint:
        initial_checkpoint = (
            checkpoint_weights_path(checkpoint_directory(args.init_checkpoint))
        )
        if not initial_checkpoint.is_file():
            env.close()
            parser.error(f"Initial checkpoint not found: {initial_checkpoint}")

    trainer = HPSTNPPOTrainer(
        env,
        observation_adapter,
        config,
        device=torch.device("cpu"),
        learning_rate_actor=(
            config["pi_lr"]
            if args.learning_rate_actor is None
            else args.learning_rate_actor
        ),
        learning_rate_critic=(
            config["v_lr"]
            if args.learning_rate_critic is None
            else args.learning_rate_critic
        ),
        clip_ratio=args.clip_ratio,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        entropy_coefficient=args.entropy_coefficient,
        value_coefficient=args.value_coefficient,
    )
    rollout_steps = args.rollout_steps or config["steps_per_epoch"]
    update_epochs = args.update_epochs or config["train_iters"]
    print(
        f"Training HPSTN with PPO on {environment_path}; "
        f"steps={args.total_steps}, rollout={rollout_steps}, "
        f"updates={update_epochs}, device=cpu, output={output_dir}"
    )
    try:
        trainer.train(
            total_steps=args.total_steps,
            rollout_steps=rollout_steps,
            update_epochs=update_epochs,
            minibatch_size=args.minibatch_size,
            output_dir=output_dir.resolve(),
            seed=args.seed,
            initial_checkpoint=initial_checkpoint,
        )
    finally:
        env.close()
    print(f"Training finished. Checkpoint: {output_dir.resolve() / 'latest_model.pt'}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


if __name__ == "__main__":
    main()
