"""Checkpoint loading and inference through the HPSTN Gymnasium environment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml
from gymnasium import spaces

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import (
    HPSTNObservationAdapter,
    HISTORY_LENGTH,
)
from src.nn.hpstn.hpstn_reward import hpstn_reward_function
from src.nn.hpstn.actor_critic import PPOActorCritic

WORLD_NAMES = (
    "world",
    "world_c",
    "world_co",
    "world_do",
    "world_r",
    "world_ro",
)
BENCHMARK_NAMES = (
    "env1",
    *(f"{variant}_env{index}" for index in range(2, 6) for variant in ("H", "NH")),
    "env6",
    *(f"env{index}" for index in range(2, 6)),
    "NO_NH_env2",
)
CHECKPOINT_NAMES = ("R_HPSTN", "O_HPSTN", "C_HPSTN")


def resolve_device(device: str | torch.device = "cpu") -> torch.device:
    """Validate a device request ('cpu', 'cuda' or 'cuda:N').

    There is no silent fallback: asking for CUDA when it is unavailable (or
    for a GPU index that does not exist) raises, so a benchmark never reports
    CPU timings as if they were GPU timings.
    """
    if isinstance(device, torch.device):
        resolved = device
    else:
        text = str(device).strip().lower()
        if text not in ("cpu", "cuda") and not (
            text.startswith("cuda:") and text[5:].isdigit()
        ):
            raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'.")
        resolved = torch.device(text)

    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"--device {resolved} requested, but CUDA is not available.")
        if resolved.index is not None and resolved.index >= torch.cuda.device_count():
            raise ValueError(
                f"{resolved} does not exist: {torch.cuda.device_count()} GPU(s) visible."
            )
    elif resolved.type != "cpu":
        raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'.")
    return resolved


def _to_numpy(output: Any) -> np.ndarray:
    """Convert a policy output (tensor, list of tensors or array) to float32 numpy."""
    if isinstance(output, torch.Tensor):
        output = output.detach().cpu().numpy()
    elif isinstance(output, (list, tuple)):
        output = [
            item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else item
            for item in output
        ]
    return np.asarray(output, dtype=np.float32)


class HPSTNPolicy:
    """Load an HPSTN checkpoint and adapt observations for policy inference."""

    def __init__(
        self,
        checkpoint_name: str | Path,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = resolve_device(device)
        checkpoint_dir = checkpoint_directory(checkpoint_name)
        config_path = checkpoint_dir / "config.yaml"
        checkpoint_path = checkpoint_weights_path(checkpoint_dir)
        if not config_path.is_file() or not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Expected config and checkpoint under {checkpoint_dir}."
            )
        with config_path.open(encoding="utf-8") as config_file:
            self.config = yaml.full_load(config_file)
        if "action_scale" in self.config:
            action_scale = np.asarray(self.config["action_scale"], dtype=np.float32)
        else:
            training_world_path = (
                ROOT_DIR
                / "environments"
                / "benchmark"
                / "worlds"
                / self.config["world_file"]
            )
            with training_world_path.open(encoding="utf-8") as world_file:
                training_world = yaml.full_load(world_file)
            if "robots" in training_world:
                action_scale = np.asarray(
                    training_world["robots"]["robot_vel_max"][:2],
                    dtype=np.float32,
                )
            else:
                robot_specs = training_world.get("robot", [])
                if isinstance(robot_specs, dict):
                    robot_specs = [robot_specs]
                scales = []
                for robot_spec in robot_specs:
                    velocity_limits = np.asarray(
                        robot_spec.get("vel_max", []),
                        dtype=np.float32,
                    ).reshape(-1)
                    count = int(robot_spec.get("number", 1))
                    if velocity_limits.size < 2 or count < 1:
                        raise ValueError(
                            f"Invalid robot velocity configuration in "
                            f"{training_world_path}."
                        )
                    scales.extend([velocity_limits[:2]] * count)
                if not scales:
                    raise ValueError(
                        f"No robot velocity limits found in {training_world_path}."
                    )
                action_scale = np.stack(scales)
                if np.allclose(action_scale, action_scale[0]):
                    action_scale = action_scale[0]
        if (
            action_scale.ndim not in (1, 2)
            or action_scale.shape[-1] != 2
            or not np.isfinite(action_scale).all()
            or np.any(action_scale <= 0)
        ):
            raise ValueError(
                f"Invalid HPSTN action scale in {config_path}."
            )
        self.policy = create_policy(self.config, self.device)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        self.policy.load_state_dict(checkpoint["model"])
        self.policy.to(self.device)
        self.policy.eval()
        # action_scale stays a numpy array on CPU: native_actions() is numpy-only.
        self.action_scale = action_scale
        self.checkpoint_dir = checkpoint_dir

    def make_env(self, world_name: str, args: argparse.Namespace) -> IRSimGymEnv:
        observation_adapter = HPSTNObservationAdapter(
            observation_radius=float(self.config["observation_radius"]),
            max_obstacles=int(self.config["max_obstacles"]),
            max_neighbors=int(self.config["max_neighbors"]),
            lidar_display=getattr(args, "lidar_display", False),
        )
        return IRSimGymEnv(
            selected_world_path(world_name, args.path),
            render_mode="human" if args.render else None,
            render_interval=args.render_interval,
            max_episode_steps=args.max_steps,
            arrival_threshold=args.arrival_threshold,
            seed=args.seed,
            reward_function=hpstn_reward_function,
            observation_adapter=observation_adapter,
        )

    def native_actions(self, sim: Any, actions: np.ndarray) -> np.ndarray:
        return HPSTNObservationAdapter.to_native_actions(
            sim,
            actions,
            self.action_scale,
        )

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        ego = observation["ego"]
        obstacles = observation["obstacles"]
        neighbors = observation["neighbors"]
        if ego.ndim != 3 or ego.shape[1:] != (HISTORY_LENGTH, 6):
            raise ValueError(
                f"Expected ego observation shape (robots, {HISTORY_LENGTH}, 6), "
                f"got {ego.shape}."
            )
        expected_shape = (ego.shape[0], HISTORY_LENGTH)
        if obstacles.shape[:2] != expected_shape or neighbors.shape[:2] != expected_shape:
            raise ValueError("HPSTN feature observations have inconsistent history shapes.")

        # One host->device transfer per observation block (instead of one per
        # robot and per history step); indexing below yields views on-device.
        ego_t = torch.as_tensor(ego, dtype=torch.float32, device=self.device)
        obstacles_t = torch.as_tensor(obstacles, dtype=torch.float32, device=self.device)
        neighbors_t = torch.as_tensor(neighbors, dtype=torch.float32, device=self.device)

        robot_histories: list[list[list[torch.Tensor]]] = [
            [
                [
                    ego_t[robot_id, time_id],
                    obstacles_t[robot_id, time_id],
                    neighbors_t[robot_id, time_id],
                ]
                for time_id in range(HISTORY_LENGTH)
            ]
            for robot_id in range(ego.shape[0])
        ]
        with torch.no_grad():
            output = self.policy.act(robot_histories)
        actions = _to_numpy(output)  # always back on CPU as numpy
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
    parser.add_argument(
        "--checkpoint",
        default="O_HPSTN",
        help=(
            "Built-in checkpoint name or a checkpoint directory containing "
            "config.yaml and best_model.pt."
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu, cuda or cuda:N (default: cpu).",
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
        help="Benchmark shortcut (env1, H_env2..H_env5, NH_env2..NH_env5, NO_NH_env2, or env6).",
    )
    world_group.add_argument(
        "--path",
        help=(
            "Path to an IR-Sim YAML file (relative paths are based at the "
            "repository root)."
        ),
    )
    parser.set_defaults(world="world_ro", path=None)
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


def create_policy(config: dict, device: torch.device) -> PPOActorCritic:
    policy_env = SimpleNamespace(
        action_space=spaces.Box(
            low=-np.ones(2, dtype=np.float32),
            high=np.ones(2, dtype=np.float32),
            dtype=np.float32,
        )
    )
    return PPOActorCritic(
        policy_env,
        config["policy_name"],
        config["ego_state_dim"],
        config["sensor_obs_dim"],
        config["agent_obs_dim"],
        config["costmap_obs_dim"],
        config["obs_hn_dim"],
        config["hidden_sizes"],
        config["obs_type"],
        config["ST_type"],
        device,
    )


def world_path(world_name: str) -> Path:
    if world_name in WORLD_NAMES:
        path = (
            ROOT_DIR
            / "environments"
            / "benchmark"
            / "worlds"
            / f"{world_name}.yaml"
        )
    elif world_name in BENCHMARK_NAMES:
        scenario_number = (
            world_name.removeprefix("NO_").removeprefix("NH_")
            .removeprefix("H_")
            .removeprefix("env")
        )
        path = (
            ROOT_DIR
            / "environments"
            / "benchmark"
            / f"cenario{scenario_number}"
            / f"{world_name}.yaml"
        )
    else:
        path = Path(world_name).expanduser()
        if not path.is_absolute():
            path = ROOT_DIR / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"IR-Sim environment YAML not found: {path}")
    return path


def selected_world_path(
    world_name: str | None,
    path: str | Path | None,
) -> Path:
    if path is not None:
        return world_path(str(path))
    if world_name is None:
        raise ValueError("Select a known --world or provide a YAML --path.")
    return world_path(world_name)


def checkpoint_directory(checkpoint: str | Path) -> Path:
    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.is_absolute() or checkpoint_path.exists() or len(checkpoint_path.parts) > 1:
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT_DIR / checkpoint_path
        if checkpoint_path.is_file():
            checkpoint_path = checkpoint_path.parent
        return checkpoint_path.resolve()
    if checkpoint in CHECKPOINT_NAMES:
        return (ROOT_DIR / "src" / "nn" / "hpstn" / "models" / checkpoint).resolve()
    raise ValueError(
        f"Unknown checkpoint {checkpoint!r}; choose a built-in name "
        f"{CHECKPOINT_NAMES} or a checkpoint directory."
    )


def checkpoint_weights_path(checkpoint_dir: Path) -> Path:
    for filename in ("best_model.pt", "latest_model.pt"):
        candidate = checkpoint_dir / filename
        if candidate.is_file():
            return candidate
    return checkpoint_dir / "best_model.pt"


def run_trained_policy(args: argparse.Namespace) -> None:
    checkpoint = HPSTNPolicy(args.checkpoint, device=getattr(args, "device", "cpu"))
    environment_path = selected_world_path(args.world, args.path)
    print(environment_path)
    env = checkpoint.make_env(args.world, args)
    try:
        observation, _ = env.reset()
        steps = 0
        for steps in range(1, args.max_steps + 1):
            policy_actions = checkpoint.act(observation)
            actions = checkpoint.native_actions(env.sim, policy_actions)
            observation, _, terminated, truncated, info = env.step(actions)
            if terminated or truncated:
                break
        print(
            f"HPSTN {args.checkpoint} on {environment_path}: "
            f"{steps} steps, success={info['is_success']}, "
            f"collision={info['collision']}, device={checkpoint.device}, "
            f"simulator=IR-Sim"
        )
    finally:
        env.close()