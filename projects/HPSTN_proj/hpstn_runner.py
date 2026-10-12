"""Checkpoint loading and inference through the HPSTN Gymnasium environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from gymnasium import spaces

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parents[1]
for directory in (PROJECT_DIR, ROOT_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from hpstn_gym_env import HPSTNGymEnv, HISTORY_LENGTH
from src.nn.hpstn.actor_critic import PPOActorCritic

WORLD_NAMES = ("world", "world_c", "world_co", "world_r", "world_ro")
CHECKPOINT_NAMES = ("R_HPSTN", "O_HPSTN", "C_HPSTN")


class HPSTNCheckpoint:
    """Adapt Gymnasium observations to the exact input structure of a checkpoint."""

    def __init__(self, checkpoint_name: str) -> None:
        if checkpoint_name not in CHECKPOINT_NAMES:
            raise ValueError(
                f"Unknown checkpoint {checkpoint_name!r}; "
                f"choose from {CHECKPOINT_NAMES}."
            )
        self.device = torch.device("cpu")
        checkpoint_dir = ROOT_DIR / "output_dir" / "HPSTN" / checkpoint_name
        config_path = checkpoint_dir / "config.yaml"
        checkpoint_path = checkpoint_dir / "best_model.pt"
        if not config_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Expected config and checkpoint under {checkpoint_dir}."
            )
        with config_path.open(encoding="utf-8") as config_file:
            self.config = yaml.full_load(config_file)
        training_world_path = (
            PROJECT_DIR / "env" / "worlds" / self.config["world_file"]
        )
        with training_world_path.open(encoding="utf-8") as world_file:
            training_world = yaml.full_load(world_file)
        action_scale = np.asarray(
            training_world["robots"]["robot_vel_max"][:2],
            dtype=np.float32,
        )
        if action_scale.shape != (2,) or not np.isfinite(action_scale).all():
            raise ValueError(
                f"Invalid HPSTN action scale in {training_world_path}."
            )
        policy_env = SimpleNamespace(
            action_space=spaces.Box(
                low=-np.ones(2, dtype=np.float32),
                high=np.ones(2, dtype=np.float32),
                dtype=np.float32,
            )
        )
        self.policy = PPOActorCritic(
            policy_env,
            self.config["policy_name"],
            self.config["ego_state_dim"],
            self.config["sensor_obs_dim"],
            self.config["agent_obs_dim"],
            self.config["costmap_obs_dim"],
            self.config["obs_hn_dim"],
            self.config["hidden_sizes"],
            self.config["obs_type"],
            self.config["ST_type"],
            self.device,
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        self.policy.load_state_dict(checkpoint["model"])
        self.policy.eval()
        self.action_scale = action_scale

    def make_env(self, world_name: str, args: argparse.Namespace) -> HPSTNGymEnv:
        return HPSTNGymEnv(
            world_path(world_name),
            render_mode="human" if args.render else None,
            render_interval=args.render_interval,
            max_episode_steps=args.max_steps,
            arrival_threshold=args.arrival_threshold,
            observation_radius=self.config["observation_radius"],
            max_obstacles=self.config["max_obstacles"],
            max_neighbors=self.config["max_neighbors"],
            action_scale=self.action_scale,
        )

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        ego = observation["ego"]
        obstacles = observation["obstacles"]
        neighbors = observation["neighbors"]
        expected_shape = (ego.shape[0], HISTORY_LENGTH)
        if ego.ndim != 3 or ego.shape[1:] != (HISTORY_LENGTH, 6):
            raise ValueError(
                f"Expected ego observation shape (robots, {HISTORY_LENGTH}, 6), "
                f"got {ego.shape}."
            )
        if obstacles.shape[:2] != expected_shape or neighbors.shape[:2] != expected_shape:
            raise ValueError("HPSTN feature observations have inconsistent history shapes.")

        robot_histories: list[list[list[torch.Tensor]]] = []
        for robot_id in range(ego.shape[0]):
            history = []
            for time_id in range(HISTORY_LENGTH):
                history.append(
                    [
                        torch.as_tensor(ego[robot_id, time_id], dtype=torch.float32),
                        torch.as_tensor(
                            obstacles[robot_id, time_id],
                            dtype=torch.float32,
                        ),
                        torch.as_tensor(
                            neighbors[robot_id, time_id],
                            dtype=torch.float32,
                        ),
                    ]
                )
            robot_histories.append(history)
        actions = np.asarray(
            self.policy.act(robot_histories),
            dtype=np.float32,
        )
        if actions.shape != (ego.shape[0], 2):
            raise RuntimeError(
                f"HPSTN returned action shape {actions.shape}; "
                f"expected {(ego.shape[0], 2)}."
            )
        return actions


def make_argument_parser(
    description: str,
    *,
    render_default: bool = False,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", choices=CHECKPOINT_NAMES, default="O_HPSTN")
    parser.add_argument("--world", choices=WORLD_NAMES, default="world_ro")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    render_group = parser.add_mutually_exclusive_group()
    render_group.add_argument(
        "--render",
        dest="render",
        action="store_true",
        help="Show the simulation window.",
    )
    render_group.add_argument(
        "--no-render",
        dest="render",
        action="store_false",
        help="Run without opening the simulation window.",
    )
    parser.set_defaults(render=render_default)
    parser.add_argument("--render-interval", type=float, default=0.05)
    parser.add_argument("--arrival-threshold", type=float, default=0.2)
    return parser


def world_path(world_name: str) -> Path:
    if world_name not in WORLD_NAMES:
        raise ValueError(f"Unknown world {world_name!r}; choose from {WORLD_NAMES}.")
    return ROOT_DIR / "environments" / "paper_figures" / f"{world_name}.yaml"


def run_gymnasium(args: argparse.Namespace) -> None:
    checkpoint = HPSTNCheckpoint(args.checkpoint)
    env = checkpoint.make_env(args.world, args)
    try:
        observation, _ = env.reset(seed=args.seed)
        steps = 0
        for steps in range(1, args.max_steps + 1):
            observation, _, terminated, truncated, info = env.step(
                checkpoint.act(observation)
            )
            if terminated or truncated:
                break
        print(
            f"HPSTN {args.checkpoint} on {args.world}: "
            f"{steps} steps, success={info['is_success']}, "
            f"collision={info['collision']}, device=cpu, interface=Gymnasium"
        )
    finally:
        env.close()
