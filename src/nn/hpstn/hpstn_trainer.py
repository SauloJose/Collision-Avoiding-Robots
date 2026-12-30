"""PPO training of the HPSTN network: one policy shared by the team, with the reward of the team."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_policy import create_policy, load_weights, robot_histories

History = list[list[torch.Tensor]]  # of a robot: for each step, [ego, obstacles, neighbors]


def _yaml_compatible(value: Any) -> Any:
    """The configurations of the authors have tuples, which ``yaml.safe_dump`` does not write."""
    if isinstance(value, dict):
        return {key: _yaml_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_compatible(item) for item in value]
    return value


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


class HPSTNPPOTrainer:
    """``env`` must have the observation adapter and the reward of HPSTN."""

    def __init__(
        self,
        env: IRSimGymEnv,
        config: dict[str, Any],
        *,
        device: torch.device,
        learning_rate_actor: float,
        learning_rate_critic: float,
        clip_ratio: float,
        gamma: float,
        gae_lambda: float,
        entropy_coefficient: float,
        value_coefficient: float,
        max_gradient_norm: float = 0.5,
    ) -> None:
        self.env = env
        self.config = config
        self.device = device
        self.policy = create_policy(config, device)
        self.clip_ratio = clip_ratio
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.max_gradient_norm = max_gradient_norm
        # The encoder of the observation belongs to both, and learns at the rate of the actor.
        actor = list(self.policy.pi.parameters())
        in_actor = {id(parameter) for parameter in actor}
        critic = [p for p in self.policy.v.parameters() if id(p) not in in_actor]
        self.optimizer = torch.optim.Adam(
            [
                {"params": actor, "lr": learning_rate_actor},
                {"params": critic, "lr": learning_rate_critic},
            ]
        )

    def _save_config(self, output_dir: Path, action_scales: np.ndarray) -> None:
        equal = np.allclose(action_scales, action_scales[0])
        config = {
            **self.config,
            "action_scale": (action_scales[0] if equal else action_scales).tolist(),
            "world_file": str(self.env.environment_path),
        }
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as config_file:
            yaml.safe_dump(_yaml_compatible(config), config_file, sort_keys=False)

    def train(
        self,
        *,
        total_steps: int,
        rollout_steps: int,
        update_epochs: int,
        minibatch_size: int,
        output_dir: Path,
        seed: int,
        initial_checkpoint: Path | None = None,
    ) -> None:
        """Writes config.yaml and latest_model.pt, which is saved again after each update."""
        if initial_checkpoint is not None:
            load_weights(self.policy, initial_checkpoint, self.device)
        action_scales = np.asarray(self.env.action_space.high, dtype=np.float32)
        output_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(output_dir, action_scales)

        observation, _ = self.env.reset(seed=seed)
        completed_steps = update = 0
        episode_return = 0.0
        self.policy.train()
        while completed_steps < total_steps:
            histories: list[list[History]] = []
            actions, log_probabilities, values = [], [], []
            rewards: list[float | np.ndarray] = []
            dones: list[bool] = []
            finished: list[tuple[float, bool, bool]] = []  # return, success, collision
            for _ in range(min(rollout_steps, total_steps - completed_steps)):
                histories.append(robot_histories(observation, self.device))
                action, value, log_probability = self.policy.step(histories[-1])
                commands = self.env.observation_adapter.to_native_actions(
                    self.env.sim, action, action_scales
                )
                observation, reward, terminated, truncated, info = self.env.step(commands)
                actions.append(action)
                log_probabilities.append(log_probability)
                values.append(value)
                rewards.append(reward)
                dones.append(terminated or truncated)
                completed_steps += 1
                episode_return += reward
                if truncated:
                    # The time ran out, but the task did not end: the value of what would come
                    # next goes into the reward, because the advantages stop at the end of the
                    # episode.
                    rewards[-1] = reward + self.gamma * self._values(observation)
                if dones[-1]:
                    finished.append((episode_return, info["is_success"], info["collision"]))
                    observation, _ = self.env.reset(seed=seed + completed_steps)
                    episode_return = 0.0

            advantages, returns = self._advantages(
                rewards, np.asarray(values), dones, self._values(observation)
            )
            policy_loss, value_loss = self._update(
                [history for team in histories for history in team],
                np.concatenate(actions),
                np.concatenate(log_probabilities),
                advantages.reshape(-1),
                returns.reshape(-1),
                update_epochs=update_epochs,
                minibatch_size=minibatch_size,
            )
            update += 1
            mean_return, success, collision = map(_mean, zip(*finished) if finished else ((),) * 3)
            print(
                f"steps={completed_steps}/{total_steps} update={update} "
                f"episode_return={mean_return:.3f} success={success:.3f} "
                f"collision={collision:.3f} policy_loss={policy_loss:.5f} "
                f"value_loss={value_loss:.5f}"
            )
            torch.save(
                {"model": self.policy.state_dict(), "steps": completed_steps},
                output_dir / "latest_model.pt",
            )

    def _values(self, observation: Any) -> np.ndarray:
        """Value (robots,) that the critic gives to an observation."""
        with torch.no_grad():
            return self.policy.v(robot_histories(observation, self.device)).cpu().numpy()

    def _advantages(
        self,
        rewards: Sequence[float | np.ndarray],
        values: np.ndarray,
        dones: Sequence[bool],
        final_value: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generalized advantage estimation: advantages and returns (steps, robots)."""
        advantages = np.zeros_like(values)
        gae = np.zeros_like(final_value)
        next_value = final_value
        for step in reversed(range(len(rewards))):
            mask = 0.0 if dones[step] else 1.0
            delta = rewards[step] + self.gamma * next_value * mask - values[step]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[step] = gae
            next_value = values[step]
        return advantages, advantages + values

    def _update(
        self,
        histories: list[History],
        actions: np.ndarray,
        old_log_probabilities: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        *,
        update_epochs: int,
        minibatch_size: int,
    ) -> tuple[float, float]:
        """Update with the samples of all the robots. Returns the mean losses (policy, value)."""
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        action, old_log_probability, advantage, target = (
            torch.as_tensor(array, dtype=torch.float32, device=self.device)
            for array in (actions, old_log_probabilities, advantages, returns)
        )
        losses: list[tuple[float, float]] = []
        for _ in range(update_epochs):
            for indices in torch.randperm(len(histories)).split(minibatch_size):
                batch = [histories[index] for index in indices.tolist()]
                distribution, _, log_probability = self.policy.pi(batch, action[indices])
                ratios = torch.exp(log_probability - old_log_probability[indices])
                clipped = torch.clamp(ratios, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                policy_loss = -torch.minimum(
                    ratios * advantage[indices], clipped * advantage[indices]
                ).mean()
                value_loss = torch.square(self.policy.v(batch) - target[indices]).mean()
                entropy = distribution.entropy().sum(dim=-1).mean()
                loss = (
                    policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_gradient_norm)
                self.optimizer.step()
                losses.append((float(policy_loss.detach()), float(value_loss.detach())))
        policy_loss, value_loss = np.mean(losses, axis=0)
        return float(policy_loss), float(value_loss)
