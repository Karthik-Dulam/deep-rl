from dataclasses import dataclass

import gymnasium as gym
import mlflow
import torch
from alive_progress import alive_it
from torch import Tensor, softmax
from torch.optim import Optimizer

from envs import build_wrappers
from models import ActorCritic
from utils import entropy, one_hot_to_int


@dataclass
class Step:
    obs: Tensor
    actions: Tensor
    rewards: Tensor
    values: Tensor
    log_probs: Tensor
    terminations: Tensor
    truncations: Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.buffer: list[Step] = []
        self.last_value = None

    def store(
        self,
        obs,
        actions,
        rewards,
        values,
        log_probs,
        terminations,
        truncations,
    ):
        self.buffer.append(
            Step(
                obs=obs,
                actions=actions,
                rewards=rewards,
                values=values,
                log_probs=log_probs,
                terminations=terminations,
                truncations=truncations,
            )
        )


def actor_critic_algo(
    actor_critic: ActorCritic,
    optimizer: Optimizer,
    training_config,
    env_config,
    use_mlflow: bool = True,
):
    n_rollouts = training_config.n_rollouts
    n_cells = env_config.n_cells
    horizon = training_config.horizon
    gamma = training_config.gamma
    lam = training_config.lam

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
            logits, actions, log_probs, value = actor_critic(obs)
            value = value.flatten(0)
            assert value.shape == torch.Size((n_rollouts,))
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
                    values=value,
                    log_probs=log_probs,
                    terminations=terminations,
                    truncations=truncations,
                )

        with torch.no_grad():
            rollout_buffer.last_value = actor_critic.value(obs).flatten(0)

        buf = rollout_buffer.buffer
        rewards = torch.stack([s.rewards for s in buf])
        log_probs = torch.stack([s.log_probs for s in buf])
        values = torch.stack([s.values for s in buf] + [rollout_buffer.last_value])
        terminations = torch.stack([s.terminations for s in buf])

        assert rewards.shape == torch.Size((horizon, n_rollouts))
        assert log_probs.shape == torch.Size((horizon, n_rollouts))
        assert values.shape == torch.Size((horizon + 1, n_rollouts))

        advantages = torch.zeros(horizon, n_rollouts)
        gae = 0
        for t in reversed(range(horizon)):
            delta_t = (
                rewards[t] + gamma * (~terminations[t]) * values[t + 1] - values[t]
            )
            gae = delta_t + lam * gamma * (~terminations[t]) * gae
            advantages[t] = gae

        loss_pol = -(log_probs * advantages.detach()).mean()
        with torch.no_grad():
            returns = (advantages + values[:horizon]).detach()
        loss_val = (returns - values[:horizon]).pow(2).mean()
        loss = loss_pol + loss_val
        loss.backward()

        with torch.no_grad():
            entropies = torch.cat(entropy_acc, 0)
            if i % training_config.log_every == 0 and use_mlflow:
                returns = sum(
                    (step.rewards for step in rollout_buffer.buffer),
                    torch.zeros(n_rollouts),
                )
                value = rollout_buffer.buffer[0].values
                mlflow.log_metrics(  # type: ignore
                    {
                        "loss/total": loss.item(),
                        "loss/policy": loss_pol.item(),
                        "loss/val": loss_val.item(),
                        "return/mean": returns.mean().item(),
                        "return/std": returns.std().item(),
                        "entropy/mean": entropies.mean().item(),
                        "entropy/std": entropies.std().item(),
                        "value/mean": value.mean().item(),
                        "value/std": value.std().item(),
                    },
                    step=i,
                )

            state_history = [
                str(one_hot_to_int(step.obs)) for step in rollout_buffer.buffer
            ]
            action_history = [
                str(step.actions.tolist()) for step in rollout_buffer.buffer
            ]
            fake_env = gym.make(env_config.env, n_cells=n_cells)
            for wrapper in build_wrappers(env_config.wrappers, n_cells):
                fake_env = wrapper(fake_env)
            value_fn = str(
                [
                    actor_critic.value(torch.tensor(obs)).item()
                    for obs in fake_env.iter_observations()  # type: ignore
                ]
            )
            if i % training_config.trace_every == 0 and use_mlflow:
                mlflow.log_dict(  # type: ignore
                    {
                        "step": i,
                        "state_history": state_history,
                        "action_history": action_history,
                        "value_fn": value_fn,
                    },
                    f"traces/step_{str(i).zfill(6)}.json",
                )

        optimizer.step()
