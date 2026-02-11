from dataclasses import dataclass

import gymnasium as gym
import mlflow
import torch
from alive_progress import alive_it
from torch import Tensor, softmax
from torch.optim import Optimizer

from envs import build_wrappers
from models import Actor
from utils import entropy, one_hot_to_int


@dataclass
class Step:
    obs: Tensor
    actions: Tensor
    rewards: Tensor
    log_probs: Tensor
    terminations: Tensor
    truncations: Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.buffer: list[Step] = []

    def store(
        self,
        obs,
        actions,
        rewards,
        log_probs,
        terminations,
        truncations,
    ):
        self.buffer.append(
            Step(
                obs=obs,
                actions=actions,
                rewards=rewards,
                log_probs=log_probs,
                terminations=terminations,
                truncations=truncations,
            )
        )


def policy_gradient_algo(
    policy: Actor,
    optimizer: Optimizer,
    training_config,
    env_config,
    use_mlflow: bool = True,
):
    n_rollouts = training_config.n_rollouts
    n_cells = env_config.n_cells
    horizon = training_config.horizon
    gamma = training_config.gamma

    envs = gym.make_vec(
        env_config.env,
        n_rollouts,
        max_episode_steps=env_config.max_episode_steps,
        vectorization_mode=training_config.vectorization_mode,
        n_cells=n_cells,
        wrappers=build_wrappers(env_config.wrappers, n_cells),
    )
    obs, _ = envs.reset()
    obs = torch.as_tensor(obs)

    for i in alive_it(range(training_config.n_steps)):
        optimizer.zero_grad()
        rollout_buffer = RolloutBuffer()
        entropy_acc = []
        for _ in range(horizon):
            logits, actions, log_probs, _ = policy(obs)
            obs_t = obs
            with torch.no_grad():
                step_out = envs.step(actions.tolist())
                obs, rewards, terminations, truncations = map(
                    torch.as_tensor, step_out[:4]
                )
                assert rewards.shape == torch.Size([n_rollouts])

                probs = softmax(logits, -1)
                ents = entropy(probs)
                assert ents.shape == torch.Size([n_rollouts])
                entropy_acc.append(ents)

                rollout_buffer.store(
                    obs=obs_t,
                    actions=actions,
                    rewards=rewards,
                    log_probs=log_probs,
                    terminations=terminations,
                    truncations=truncations,
                )

        buf = rollout_buffer.buffer
        rewards = torch.stack([s.rewards for s in buf])
        log_probs = torch.stack([s.log_probs for s in buf])
        terminations = torch.stack([s.terminations for s in buf])
        truncations = torch.stack([s.truncations for s in buf])
        dones = terminations | truncations

        assert rewards.shape == torch.Size((horizon, n_rollouts))
        assert log_probs.shape == torch.Size((horizon, n_rollouts))

        returns = torch.zeros(horizon, n_rollouts)
        adv = 0
        for t in reversed(range(horizon)):
            adv = rewards[t] + gamma * (~dones[t]) * adv
            returns[t] = adv

        loss = -(log_probs * returns.detach()).mean()
        loss.backward()

        with torch.no_grad():
            entropies = torch.cat(entropy_acc, 0)
            if i % training_config.log_every == 0 and use_mlflow:
                returns = sum(
                    (step.rewards for step in rollout_buffer.buffer),
                    torch.zeros(n_rollouts),
                )
                mlflow.log_metrics(  # type: ignore
                    {
                        "loss": loss.item(),
                        "return/mean": returns.mean().item(),
                        "return/std": returns.std().item(),
                        "entropy/mean": entropies.mean().item(),
                        "entropy/std": entropies.std().item(),
                    },
                    step=i,
                )

            state_history = [
                str(one_hot_to_int(step.obs)) for step in rollout_buffer.buffer
            ]
            action_history = [
                str(step.actions.tolist()) for step in rollout_buffer.buffer
            ]
            if i % training_config.trace_every == 0 and use_mlflow:
                mlflow.log_dict(  # type: ignore
                    {
                        "step": i,
                        "state_history": state_history,
                        "action_history": action_history,
                    },
                    f"traces/step_{str(i).zfill(6)}.json",
                )

        optimizer.step()
