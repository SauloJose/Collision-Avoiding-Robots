"""HPSTN policy: loads a checkpoint and turns the observation of the team into commands."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml
from gymnasium import spaces

from src.nn.device import resolve_device
from src.nn.hpstn.actor_critic import PPOActorCritic
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter

ROOT_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = Path(__file__).resolve().parent / "models"
WORLDS_DIR = ROOT_DIR / "environments" / "benchmark" / "worlds"
CHECKPOINT_NAMES = ("R_HPSTN", "O_HPSTN", "C_HPSTN")  # the ones of the authors


def checkpoint_directory(checkpoint: str | Path) -> Path:
    """Folder of a checkpoint: a name of the authors, a folder, or a file inside it.

    A relative path starts at the repository root.
    """
    if checkpoint in CHECKPOINT_NAMES:
        return MODELS_DIR / checkpoint
    path = ROOT_DIR / Path(checkpoint).expanduser()  # an absolute path replaces ROOT_DIR
    path = path.parent if path.is_file() else path
    if not (path / "config.yaml").is_file():
        raise FileNotFoundError(
            f"HPSTN checkpoint not found: {checkpoint}. Use one of {', '.join(CHECKPOINT_NAMES)}, "
            "or the folder of a training, with its config.yaml."
        )
    return path.resolve()


def load_config(directory: Path) -> dict[str, Any]:
    # full_load: the files of the authors have Python tuples.
    return yaml.full_load((directory / "config.yaml").read_text(encoding="utf-8"))


def load_weights(policy: PPOActorCritic, directory: Path, device: torch.device) -> None:
    """best_model.pt, of the authors, or latest_model.pt, which the training writes."""
    names = ("best_model.pt", "latest_model.pt")
    path = next((directory / name for name in names if (directory / name).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"No {' or '.join(names)} in {directory}.")
    policy.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])


def create_policy(config: dict[str, Any], device: torch.device) -> PPOActorCritic:
    """Network of a configuration, without its weights."""
    return PPOActorCritic(
        SimpleNamespace(action_space=spaces.Box(-1.0, 1.0, (2,), np.float32)),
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


def create_observation_adapter(config: dict[str, Any]) -> HPSTNObservationAdapter:
    return HPSTNObservationAdapter(
        observation_radius=float(config["observation_radius"]),
        max_obstacles=int(config["max_obstacles"]),
        max_neighbors=int(config["max_neighbors"]),
    )


def robot_histories(
    observation: dict[str, np.ndarray], device: torch.device
) -> list[list[list[torch.Tensor]]]:
    """Input of the network: for each robot and each step, [ego, obstacles, neighbors]."""
    blocks = [
        torch.as_tensor(observation[name], dtype=torch.float32, device=device)
        for name in ("ego", "obstacles", "neighbors")
    ]
    robots, steps = blocks[0].shape[:2]
    return [[[block[i, t] for block in blocks] for t in range(steps)] for i in range(robots)]


def _action_scale(config: dict[str, Any]) -> np.ndarray:
    """Speeds (m/s) of an action of 1: the limits of the robots of the training.

    The checkpoints of the authors only have the name of the world, whose robots are all equal.
    """
    if "action_scale" in config:  # written by the training
        return np.asarray(config["action_scale"], dtype=np.float32)
    world = yaml.safe_load((WORLDS_DIR / config["world_file"]).read_text(encoding="utf-8"))
    return np.asarray(world["robot"][0]["vel_max"][:2], dtype=np.float32)


class HPSTNPolicy:
    """Network of a checkpoint. ``observation_adapter`` is the one its environment must use."""

    def __init__(self, checkpoint: str | Path, device: str | torch.device = "cpu") -> None:
        directory = checkpoint_directory(checkpoint)
        config = load_config(directory)
        self.device = resolve_device(device)
        self.observation_adapter = create_observation_adapter(config)
        self.action_scale = _action_scale(config)
        self.net = create_policy(config, self.device)
        load_weights(self.net, directory, self.device)
        self.net.to(self.device).eval()

    def act(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        """Actions (N, 2) in [-1, 1], without the draw of the training."""
        return self.net.act(robot_histories(observation, self.device))

    def native_actions(self, sim: Any, actions: np.ndarray) -> np.ndarray:
        """Commands [v, w] of the actions for the last observation."""
        return self.observation_adapter.to_native_actions(sim, actions, self.action_scale)
