from collections.abc import Iterator
import logging
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from logging import getLogger
from typing import Protocol

import dotenv
import mlflow
import torch
import typer
from alive_progress import alive_it
from torch import Tensor, nn, softmax, zeros
from torch.distributions import Categorical
from torch.nn.functional import one_hot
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


class Environment(Protocol):
    def reset(self, n_rollouts): ...

    def transition(self, action) -> tuple[Tensor, Tensor]: ...

    def get_obs(self) -> Tensor: ...

    def get_history(self) -> History: ...

    def state_it(self) -> list | Iterator: ...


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
    action: Tensor | int | str
    reward: Tensor
    done: Tensor
    log_probs: Tensor
    value: Tensor


class RolloutBuffer:
    def __init__(self) -> None:
        self.buffer: list[Step] = []
        # self.gamma = gamma

    def store(self, obs, action, reward, value, log_probs, done):

        self.buffer.append(
            Step(
                obs=obs,
                action=action,
                reward=reward,
                done=done,
                log_probs=log_probs,
                value=value,
            )
        )

    #
    # def reward_to_go(self, horizon):
    #     trunc_buf = self.buffer[:horizon]
    #     rtgs = [torch.zeros_like(buf.reward) for buf in trunc_buf]
    #     for i in range(len(trunc_buf)):
    #         rtgs[-i - 1] = trunc_buf[-i - 1].reward + (
    #             self.gamma * rtgs[-i] if i > 0 else 0
    #         )
    #     return rtgs
    #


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
    env: Environment,
    n_rollouts: int,
    horizon: int,
    n_steps: int,
    gamma: float,
    optimizer: Optimizer,
    log_every: int,
    trace_every: int,
    use_mlflow: bool = True,
):
    for i in alive_it(range(n_steps)):
        optimizer.zero_grad()
        env.reset(n_rollouts)
        rollout_buffer = RolloutBuffer()
        entropy_acc = []
        for _ in range(horizon):  # loop over time
            obs = env.get_obs()
            logits, actions, log_probs, value = polval(obs)
            value = value.flatten(0)
            assert value.shape == torch.Size((n_rollouts,))
            with torch.no_grad():

                reward, done = env.transition(actions)  # n_rollouts
                assert reward.shape == torch.Size([n_rollouts])

                probs = softmax(logits, -1)
                ents = entropy(probs)  # n_rollouts
                assert ents.shape == torch.Size([n_rollouts])
                entropy_acc.append(ents)

                rollout_buffer.store(
                    obs=obs,
                    action=actions,
                    reward=reward,
                    done=done,
                    log_probs=log_probs,
                    value=value,
                )

        buf = rollout_buffer.buffer
        rewards = torch.stack([s.reward for s in buf], dim=1)
        log_probs = torch.stack([s.log_probs for s in buf], dim=1)
        values = torch.stack([s.value for s in buf], dim=1)
        dones = torch.stack([s.done for s in buf], dim=1)

        assert rewards.shape == torch.Size((n_rollouts, horizon))
        assert log_probs.shape == torch.Size((n_rollouts, horizon))
        assert values.shape == torch.Size((n_rollouts, horizon))

        if gamma == 0:
            rtgs = rewards
        else:
            pow_t = gamma ** torch.arange(horizon)
            weighted = rewards * pow_t
            prefix_sums = weighted.cumsum(dim=1)
            rtgs = (weighted + prefix_sums[:, -1:] - prefix_sums) / pow_t
        advantages = rtgs - values
        loss_pol = -(log_probs * advantages.detach()).mean()
        loss_val = torch.norm(advantages)
        loss = loss_pol + loss_val
        loss.backward()

        with torch.no_grad():
            entropies = torch.cat(entropy_acc, 0)
            if i % log_every == 0 and use_mlflow:

                returns = sum(
                    (buf.reward for buf in rollout_buffer.buffer),
                    torch.zeros(n_rollouts),
                )
                value = rollout_buffer.buffer[0].value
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

            if i % trace_every == 0 and use_mlflow:
                history = env.get_history()
                value_fn = [polval.value(s.view(1, -1)).item() for s in env.state_it()]
                state_history = [str(x.tolist()) for x in history.state_history]
                action_history = [str(x.tolist()) for x in history.action_history]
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


class LineWorld(Environment):
    def __init__(self, n_cells: int):
        self.n_cells = n_cells
        self.n_rollouts = 1
        self.reset(1)

    def reset(self, n_rollouts):
        self.n_rollouts = n_rollouts
        self.state = zeros(n_rollouts, dtype=torch.int64)
        self.state_history = [self.state]
        self.action_history = []
        self.done = torch.zeros(n_rollouts)

    def get_obs(self):
        return one_hot(self.state, self.n_cells).float()

    def transition(self, action):
        action = 2 * action - 1  # (n_rollouts) of +/- 1
        self.state = (self.state + action).clamp(0, self.n_cells - 1)
        reward = (self.state == self.n_cells - 1).float()
        reward -= (self.state == self.n_cells // 2).float()
        self.state_history.append(self.state)
        self.action_history.append(action)
        return reward, self.done

    def get_history(self) -> History:
        return History(self.state_history, self.action_history)

    def state_it(self):

        return [
            one_hot(torch.tensor(i, dtype=torch.int64), self.n_cells).float()
            for i in range(self.n_cells)
        ]


@dataclass
class Config:
    n_rollouts: int
    n_cells: int
    n_steps: int
    horizon: int
    lr: float
    gamma: float
    optimizer: str
    algo: str


@app.command()
def main(
    no_mlflow: bool = typer.Option(False, "--nomlf", help="Disable mlflow logging"),
):
    logging.basicConfig(filename="experiment.log", level=logging.INFO)
    use_mlflow = not no_mlflow

    config = Config(
        n_rollouts=100,
        # n_rollouts=3,
        n_cells=8,
        n_steps=20000,
        # n_steps=10,
        horizon=10,
        lr=1e-1,
        gamma=1.0,
        optimizer="SGD",
        algo="policy_gradient",
    )
    model_config = ModelConfig(8, 5, 1, 2, 1)
    log_every = 10
    trace_every = 500
    env = LineWorld(config.n_cells)
    polval = TwinPolVal.from_config(model_config)
    optimizer = SGD(
        (p for _, p in polval.named_parameters(remove_duplicate=True)), lr=config.lr
    )
    with mlflow_context(use_mlflow):
        if use_mlflow:
            mlflow.log_params(asdict(config))  # type: ignore
        policy_gradient_algo(
            polval,
            env,
            config.n_rollouts,
            config.horizon,
            config.n_steps,
            config.gamma,
            optimizer,
            log_every,
            trace_every,
            use_mlflow,
        )


if __name__ == "__main__":
    app()
