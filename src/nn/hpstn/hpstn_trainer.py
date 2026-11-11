"""PPO training loop for the pretrained HPSTN actor-critic architecture."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.gymnasium_env import IRSimGymEnv
from src.nn.hpstn.hpstn_observation import HPSTNObservationAdapter
from src.nn.hpstn.hpstn_runner import create_policy


def _robot_histories(
    observation: dict[str, np.ndarray],
) -> list[list[list[torch.Tensor]]]:
    histories: list[list[list[torch.Tensor]]] = []
    for robot_id in range(observation["ego"].shape[0]):
        histories.append(
            [
                [
                    torch.as_tensor(observation["ego"][robot_id, frame], dtype=torch.float32),
                    torch.as_tensor(
                        observation["obstacles"][robot_id, frame],
                        dtype=torch.float32,
                    ),
                    torch.as_tensor(
                        observation["neighbors"][robot_id, frame],
                        dtype=torch.float32,
                    ),
                ]
                for frame in range(observation["ego"].shape[1])
            ]
        )
    return histories


def _yaml_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _yaml_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_compatible(item) for item in value]
    return value


class HPSTNPPOTrainer:
    """Train one shared HPSTN policy over a team using shared team rewards."""

    def __init__(
        self,
        env: IRSimGymEnv,
        observation_adapter: HPSTNObservationAdapter,
        config: dict[str, Any],
        *,
        device: torch.device,
        learning_rate_actor: float,
        learning_rate_critic: float,
        clip_ratio: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        entropy_coefficient: float = 0.01,
        value_coefficient: float = 0.5,
        max_gradient_norm: float = 0.5,
    ) -> None:
        self.env = env
        self.observation_adapter = observation_adapter
        self.config = config
        self.device = device
        self.policy = create_policy(config, device)
        self.clip_ratio = clip_ratio
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_coefficient = entropy_coefficient
        self.value_coefficient = value_coefficient
        self.max_gradient_norm = max_gradient_norm

        actor_parameters = list(self.policy.pi.parameters())
        critic_parameters = list(self.policy.v.parameters())
        critic_ids = {id(parameter) for parameter in critic_parameters}
        shared_parameters = [
            parameter
            for parameter in actor_parameters
            if id(parameter) in critic_ids
        ]
        shared_ids = {id(parameter) for parameter in shared_parameters}
        actor_only = [
            parameter
            for parameter in actor_parameters
            if id(parameter) not in shared_ids
        ]
        critic_only = [
            parameter
            for parameter in critic_parameters
            if id(parameter) not in shared_ids
        ]
        parameter_groups = [
            {"params": shared_parameters, "lr": learning_rate_actor},
            {"params": actor_only, "lr": learning_rate_actor},
            {"params": critic_only, "lr": learning_rate_critic},
        ]
        self.optimizer = torch.optim.Adam(
            [group for group in parameter_groups if group["params"]]
        )

    def train(
        self,
        *,
        total_steps: int,
        rollout_steps: int,
        update_epochs: int,
        minibatch_size: int,
        output_dir: Path,
        seed: int,
        log_interval: int = 1,
        initial_checkpoint: Path | None = None,
    ) -> None:
        if initial_checkpoint is not None:
            checkpoint = torch.load(
                initial_checkpoint,
                map_location=self.device,
                weights_only=True,
            )
            self.policy.load_state_dict(checkpoint["model"])

        output_dir.mkdir(parents=True, exist_ok=True)
        config = dict(self.config)
        action_scales = np.asarray(self.env.action_space.high, dtype=np.float32)
        config["action_scale"] = (
            action_scales[0].tolist()
            if np.allclose(action_scales, action_scales[0])
            else action_scales.tolist()
        )
        config["world_file"] = str(self.env.environment_path)
        with (output_dir / "config.yaml").open("w", encoding="utf-8") as config_file:
            yaml.safe_dump(_yaml_compatible(config), config_file, sort_keys=False)

        observation, _ = self.env.reset(seed=seed)
        completed_steps = 0
        update = 0
        episode_return = 0.0
        recent_returns: list[float] = []
        recent_successes: list[bool] = []
        recent_collisions: list[bool] = []
        self.policy.train()

        while completed_steps < total_steps:
            batch_observations: list[list[list[list[torch.Tensor]]]] = []
            batch_actions: list[np.ndarray] = []
            batch_log_probabilities: list[np.ndarray] = []
            batch_values: list[np.ndarray] = []
            batch_rewards: list[float] = []
            batch_dones: list[bool] = []
            rollout_length = min(rollout_steps, total_steps - completed_steps)

            for _ in range(rollout_length):
                histories = _robot_histories(observation)
                actions, values, log_probabilities = self.policy.step(histories)
                native_actions = self.observation_adapter.to_native_actions(
                    self.env.sim,
                    np.asarray(actions, dtype=np.float32),
                    action_scales,
                )
                next_observation, reward, terminated, truncated, info = self.env.step(
                    native_actions
                )
                done = terminated or truncated

                batch_observations.append(histories)
                batch_actions.append(np.asarray(actions, dtype=np.float32))
                batch_log_probabilities.append(
                    np.asarray(log_probabilities, dtype=np.float32)
                )
                batch_values.append(np.asarray(values, dtype=np.float32))
                batch_rewards.append(float(reward))
                batch_dones.append(done)
                completed_steps += 1
                episode_return += float(reward)
                observation = next_observation

                if done:
                    recent_returns.append(episode_return)
                    recent_successes.append(bool(info["is_success"]))
                    recent_collisions.append(bool(info["collision"]))
                    observation, _ = self.env.reset(
                        seed=seed + completed_steps
                    )
                    episode_return = 0.0

            final_value = self._value(_robot_histories(observation))
            advantages, returns = self._advantages(
                batch_rewards,
                batch_values,
                batch_dones,
                final_value,
            )
            metrics = self._update(
                batch_observations,
                batch_actions,
                batch_log_probabilities,
                advantages,
                returns,
                update_epochs=update_epochs,
                minibatch_size=minibatch_size,
            )
            update += 1
            if update % log_interval == 0:
                mean_return = float(np.mean(recent_returns)) if recent_returns else float("nan")
                success_rate = float(np.mean(recent_successes)) if recent_successes else float("nan")
                collision_rate = float(np.mean(recent_collisions)) if recent_collisions else float("nan")
                print(
                    f"steps={completed_steps}/{total_steps} update={update} "
                    f"episode_return={mean_return:.3f} success={success_rate:.3f} "
                    f"collision={collision_rate:.3f} "
                    f"policy_loss={metrics['policy_loss']:.5f} "
                    f"value_loss={metrics['value_loss']:.5f}"
                )
                recent_returns.clear()
                recent_successes.clear()
                recent_collisions.clear()

            torch.save(
                {"model": self.policy.state_dict(), "steps": completed_steps},
                output_dir / "latest_model.pt",
            )

    def _value(self, histories: list[list[list[torch.Tensor]]]) -> np.ndarray:
        with torch.no_grad():
            return self.policy.v(histories).cpu().numpy().astype(np.float32)

    def _advantages(
        self,
        rewards: Sequence[float],
        values: Sequence[np.ndarray],
        dones: Sequence[bool],
        final_value: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        value_array = np.asarray(values, dtype=np.float32)
        advantages = np.zeros_like(value_array)
        gae = np.zeros_like(final_value, dtype=np.float32)
        next_value = final_value
        for step in reversed(range(len(rewards))):
            mask = 0.0 if dones[step] else 1.0
            delta = rewards[step] + self.gamma * next_value * mask - value_array[step]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[step] = gae
            next_value = value_array[step]
        return advantages, advantages + value_array

    def _update(
        self,
        observations: list[list[list[list[torch.Tensor]]]],
        actions: list[np.ndarray],
        old_log_probabilities: list[np.ndarray],
        advantages: np.ndarray,
        returns: np.ndarray,
        *,
        update_epochs: int,
        minibatch_size: int,
    ) -> dict[str, float]:
        robot_count = len(observations[0])
        sample_histories = [
            observations[step][robot_id]
            for step in range(len(observations))
            for robot_id in range(robot_count)
        ]
        sample_actions = np.concatenate(actions, axis=0)
        sample_log_probabilities = np.concatenate(old_log_probabilities, axis=0)
        sample_advantages = advantages.reshape(-1)
        sample_returns = returns.reshape(-1)
        sample_advantages = (
            sample_advantages - sample_advantages.mean()
        ) / (sample_advantages.std() + 1e-8)

        action_tensor = torch.as_tensor(
            sample_actions,
            dtype=torch.float32,
            device=self.device,
        )
        log_probability_tensor = torch.as_tensor(
            sample_log_probabilities,
            dtype=torch.float32,
            device=self.device,
        )
        advantage_tensor = torch.as_tensor(
            sample_advantages,
            dtype=torch.float32,
            device=self.device,
        )
        return_tensor = torch.as_tensor(
            sample_returns,
            dtype=torch.float32,
            device=self.device,
        )
        totals = {"policy_loss": 0.0, "value_loss": 0.0}
        update_count = 0

        for _ in range(update_epochs):
            permutation = torch.randperm(len(sample_histories))
            for start in range(0, len(sample_histories), minibatch_size):
                indices = permutation[start : start + minibatch_size]
                index_list = indices.tolist()
                distribution, _, new_log_probabilities = self.policy.pi(
                    [sample_histories[index] for index in index_list],
                    action_tensor[indices],
                )
                values = self.policy.v(
                    [sample_histories[index] for index in index_list]
                )
                ratios = torch.exp(
                    new_log_probabilities - log_probability_tensor[indices]
                )
                unclipped = ratios * advantage_tensor[indices]
                clipped = torch.clamp(
                    ratios,
                    1.0 - self.clip_ratio,
                    1.0 + self.clip_ratio,
                ) * advantage_tensor[indices]
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = torch.square(values - return_tensor[indices]).mean()
                entropy = distribution.entropy().sum(dim=-1).mean()
                loss = (
                    policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_gradient_norm,
                )
                self.optimizer.step()
                totals["policy_loss"] += float(policy_loss.detach())
                totals["value_loss"] += float(value_loss.detach())
                update_count += 1

        return {name: value / update_count for name, value in totals.items()}
