import logging
import numpy as np
from gymnasium.wrappers import TransformObservation
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from logging import getLogger
from typing import Any

import dotenv
import gymnasium as gym
import mlflow
import torch
import typer
from alive_progress import alive_it
from torch import Tensor, nn, softmax
from torch.distributions import Categorical
from torch.optim import SGD, Optimizer

dotenv.load_dotenv(override=True)

logger = getLogger(__name__)
app = typer.Typer()


@contextmanager
def mlflow_context(enabled: bool):
    if enabled:
        logger.info(f"Using tracking URI: {mlflow.get_tracking_uri()}")
        mlflow.set_experiment("test")
        with mlflow.start_run():  # type: ignore
            yield
    else:
        yield


@dataclass
class History:
    state_history: list[Tensor]
    action_history: list[Tensor]


class NorLinear(nn.Module):
    def __init__(self, d_in, d_out, p=0.2):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out, False)
        self.norm = nn.LayerNorm(d_out)
        self.dropout = nn.Dropout(p)

    def forward(self, x):
        return self.dropout(nn.functional.relu(self.norm(self.linear(x))))


class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_hidden, d_out: int | None = None):
        super().__init__()
        self.linear_in = NorLinear(d_in, d_hidden)
        self.hidden_layers = nn.Sequential(
            *[NorLinear(d_hidden, d_hidden) for _ in range(n_hidden)]
        )
        if d_out is not None:
            self.linear_out = nn.Linear(d_hidden, d_out)
            self.d_out = d_out
        else:
            self.linear_out = lambda x: x
            self.d_out = d_hidden

    def forward(self, x):
        return self.linear_out(self.hidden_layers(self.linear_in(x)))


class MLPOut(nn.Module):
    def __init__(self, mlp, d_out):
        super().__init__()
        self.mlp = mlp
        self.d_out = d_out
        self.linear_out = nn.Linear(mlp.d_out, d_out)

    def forward(self, x):
        return self.linear_out(self.mlp(x))


class NNPolicy(nn.Module):
    def __init__(self, net, temp=1.0):
        super().__init__()
        self.net = net
        self.temp = temp

    def forward(self, obs):
        logits = self.net(obs) / self.temp
        distr = Categorical(logits=logits)
        actions = distr.sample()
        log_probs = distr.log_prob(actions)
        return (
            logits,  # n_rollouts x n_actions
            actions,  # n_rollouts
            log_probs,  # n_rollouts
        )


class NNValue(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs):
        return self.net(obs)


def entropy(probs):
    return -(probs * (probs + 1e-7).log()).sum(-1)


@dataclass
class Step:
    obs: Tensor
    actions: Tensor | int | str
    rewards: Tensor
    values: Tensor
    log_probs: Tensor
    terminations: Tensor
    truncations: Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.buffer: list[Step] = []
        self.last_value = None
        # self.gamma = gamma

    def store(
        self, obs, actions, rewards, values, log_probs, terminations, truncations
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


def once():
    yield True
    while True:
        yield False


one = once()


@dataclass
class ModelConfig:
    d_in: int
    d_hidden: int
    n_hidden: int
    d_out: int
    temp: float


@dataclass
class Config:
    env: str
    n_rollouts: int
    n_cells: int
    n_steps: int
    horizon: int
    gamma: float
    lam: float
    lr: float
    optimizer: str
    algo: str
    max_episode_steps: int = 20
    vectorization_mode: str = "async"
    log_every: int = 10
    trace_every: int = 500


class TwinPolVal(nn.Module):
    def __init__(self, policy: NNPolicy, value: NNValue) -> None:
        super().__init__()
        self.policy = policy
        self.value = value
        self.tail = (
            self.policy.net.mlp if self.policy.net.mlp == self.value.net.mlp else None
        )

    def forward(self, obs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.tail:
            feed = self.tail(obs)
            value = self.value.net.linear_out(feed)
            logits = self.policy.net.linear_out(feed) / self.policy.temp
        else:
            value = self.value(obs)
            logits = self.policy.net(obs) / self.policy.temp
        distr = Categorical(logits=logits)
        actions = distr.sample()
        log_probs = distr.log_prob(actions)
        return (
            logits,  # n_rollouts x n_actions
            actions,  # n_rollouts
            log_probs,  # n_rollouts
            value,  # n_rollouts
        )

    @classmethod
    def from_config(cls, model_config: ModelConfig) -> "TwinPolVal":
        net = MLP(model_config.d_in, model_config.d_hidden, model_config.n_hidden)
        policy_net = MLPOut(net, model_config.d_out)
        value_net = MLPOut(net, 1)
        return TwinPolVal(NNPolicy(policy_net, model_config.temp), NNValue(value_net))


def policy_gradient_algo(
    polval: TwinPolVal,
    optimizer: Optimizer,
    config: Config,
    use_mlflow: bool = True,
):
    n_rollouts = config.n_rollouts
    n_cells = config.n_cells
    horizon = config.horizon
    gamma = config.gamma
    lam = config.lam

    envs = gym.make_vec(
        config.env,
        n_rollouts,
        max_episode_steps=config.max_episode_steps,
        vectorization_mode=config.vectorization_mode,
        n_cells=n_cells,
        wrappers=[one_hot_obs(n_cells)],
    )
    obs, _ = envs.reset()
    obs = torch.as_tensor(obs)

    for i in alive_it(range(config.n_steps)):
        optimizer.zero_grad()
        rollout_buffer = RolloutBuffer()
        entropy_acc = []
        for _ in range(horizon):  # loop over time
            logits, actions, log_probs, value = polval(obs)
            value = value.flatten(0)
            assert value.shape == torch.Size((n_rollouts,))
            with torch.no_grad():
                step_out = envs.step(actions.tolist())
                # info = step_out[-1]
                obs, rewards, terminations, truncations = map(
                    torch.as_tensor, step_out[:4]
                )
                assert rewards.shape == torch.Size([n_rollouts])

                probs = softmax(logits, -1)
                ents = entropy(probs)  # n_rollouts
                assert ents.shape == torch.Size([n_rollouts])
                entropy_acc.append(ents)

                rollout_buffer.store(
                    obs=obs,
                    actions=actions,
                    rewards=rewards,
                    values=value,
                    log_probs=log_probs,
                    terminations=terminations,
                    truncations=truncations,
                )
        with torch.no_grad():
            rollout_buffer.last_value = polval.value(obs).flatten(0)

        buf = rollout_buffer.buffer
        rewards = torch.stack([s.rewards for s in buf])
        log_probs = torch.stack([s.log_probs for s in buf])
        values = torch.stack([s.values for s in buf] + [rollout_buffer.last_value])
        terminations = torch.stack([s.terminations for s in buf])
        truncations = torch.stack([s.truncations for s in buf])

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
            if i % config.log_every == 0 and use_mlflow:
                returns = sum(
                    (buf.rewards for buf in rollout_buffer.buffer),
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

            if i % config.trace_every == 0 and use_mlflow:
                mlflow.log_dict(  # type: ignore
                    {
                        "step": i,
                        # "state_history": state_history,
                        # "action_history": action_history,
                        # "value_fn": value_fn,
                    },
                    f"traces/step_{str(i).zfill(6)}.json",
                )

        optimizer.step()


class LineWorld(gym.Env[int, int]):
    def __init__(self, n_cells: int):
        self.n_cells = n_cells
        self._agent_location: int = 0

        self.observation_space = gym.spaces.Discrete(n_cells)
        self.action_space = gym.spaces.Discrete(2)
        self._action_to_direction: dict[int, int] = {0: -1, 1: 1}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed)
        self._agent_location = 0
        return self._agent_location, {"info": ""}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        direction = self._action_to_direction[action]
        self._agent_location = max(
            0, min(self.n_cells - 1, self._agent_location + direction)
        )
        terminated = self._agent_location == self.n_cells - 1
        truncated = False

        reward = 1 if terminated else 0
        reward += -1 if self._agent_location == self.n_cells // 2 else 0
        return self._agent_location, reward, terminated, truncated, {"info": ""}


def one_hot_obs(n_cells: int):
    eye = np.eye(n_cells, dtype=np.float32)

    def wrap(env: gym.Env[int, int]):
        return TransformObservation(
            env,
            lambda obs: eye[int(obs)],
            observation_space=gym.spaces.Box(
                0.0, 1.0, shape=(n_cells,), dtype=np.float32
            ),
        )

    return wrap


gym.register(
    id="LineWorld",
    entry_point=lambda **kw: LineWorld(**kw),
    kwargs={"n_cells": 8},
    max_episode_steps=300,
)


def test_lineworld():
    env = gym.make("LineWorld", n_cells=2, max_episode_steps=20)
    obs, _ = env.reset()
    assert isinstance(obs, int)

    n_cells = 24
    num_envs = 4
    env = gym.make_vec(
        "LineWorld",
        n_cells=n_cells,
        num_envs=num_envs,
        max_episode_steps=69,
        vectorization_mode="async",
        wrappers=[one_hot_obs(n_cells)],
    )
    obs, _ = env.reset()
    assert obs.shape == (num_envs, n_cells)


@app.command()
def main(
    no_mlflow: bool = typer.Option(False, "--nomlf", help="Disable mlflow logging"),
):
    logging.basicConfig(filename="experiment.log", level=logging.INFO)
    use_mlflow = not no_mlflow

    config = Config(
        env="LineWorld",
        n_rollouts=2**5,
        # n_rollouts=3,
        n_cells=8,
        # n_steps=20000,
        n_steps=200,
        horizon=10,
        gamma=0.99,
        lam=0.8,
        log_every=10,
        trace_every=500,
        lr=1e-1,
        optimizer="SGD",
        algo="policy_gradient",
    )
    model_config = ModelConfig(8, 5, 1, 2, 1)
    polval = TwinPolVal.from_config(model_config)
    optimizer = SGD(
        (p for _, p in polval.named_parameters(remove_duplicate=True)), lr=config.lr
    )

    with mlflow_context(use_mlflow):
        if use_mlflow:
            mlflow.log_params(asdict(config))

        policy_gradient_algo(polval, optimizer, config, use_mlflow)
    print("Training Finsihed Sucessfully!")


if __name__ == "__main__":
    app()
