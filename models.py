from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.distributions import Categorical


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


@dataclass
class ModelConfig:
    d_in: int
    d_hidden: int
    n_hidden: int
    d_out: int
    temp: float
    shared_trunk: bool = True


class Actor(nn.Module):
    def __init__(self, policy_net: nn.Module, model_config: ModelConfig) -> None:
        super().__init__()
        self.policy_net = policy_net
        self.temp = model_config.temp
        self.model_config = model_config

    def forward(self, obs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        logits = self.policy_net(obs) / self.temp
        distr = Categorical(logits=logits)
        actions = distr.sample()
        log_probs = distr.log_prob(actions)
        value = torch.zeros_like(log_probs)
        return logits, actions, log_probs, value

    @classmethod
    def from_config(cls, model_config: ModelConfig) -> "Actor":
        policy_net = MLP(
            model_config.d_in,
            model_config.d_hidden,
            model_config.n_hidden,
            model_config.d_out,
        )
        return Actor(
            policy_net,
            model_config=model_config,
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.state_dict(),
                "model_config": asdict(self.model_config),
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str,
        map_location: str | torch.device | None = None,
    ) -> "Actor":
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)

        model = cls.from_config(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return model


class ActorCritic(nn.Module):
    def __init__(
        self,
        policy_net: nn.Module,
        value_net: nn.Module,
        model_config: ModelConfig,
        trunk: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        self.policy_net = policy_net
        self.value_net = value_net
        self.temp = model_config.temp
        self.model_config = model_config

    def forward(self, obs) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.trunk is not None:
            feed = self.trunk(obs)
            value = self.value_net(feed)
            logits = self.policy_net(feed) / self.temp
        else:
            value = self.value_net(obs)
            logits = self.policy_net(obs) / self.temp
        distr = Categorical(logits=logits)
        actions = distr.sample()
        log_probs = distr.log_prob(actions)
        return logits, actions, log_probs, value

    def value(self, obs):
        if self.trunk is not None:
            return self.value_net(self.trunk(obs))
        return self.value_net(obs)

    @classmethod
    def from_config(cls, model_config: ModelConfig) -> "ActorCritic":
        if model_config.shared_trunk:
            trunk = MLP(model_config.d_in, model_config.d_hidden, model_config.n_hidden)
            policy_net = nn.Linear(trunk.d_out, model_config.d_out)
            value_net = nn.Linear(trunk.d_out, 1)
            return ActorCritic(
                policy_net=policy_net,
                value_net=value_net,
                model_config=model_config,
                trunk=trunk,
            )

        policy_net = MLP(
            model_config.d_in,
            model_config.d_hidden,
            model_config.n_hidden,
            model_config.d_out,
        )
        value_net = MLP(
            model_config.d_in,
            model_config.d_hidden,
            model_config.n_hidden,
            1,
        )
        return ActorCritic(
            policy_net=policy_net,
            value_net=value_net,
            model_config=model_config,
        )

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.state_dict(),
                "model_config": asdict(self.model_config),
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: str,
        map_location: str | torch.device | None = None,
    ) -> "ActorCritic":
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)

        model = cls.from_config(ModelConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["state_dict"])
        return model
