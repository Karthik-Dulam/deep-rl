import logging
from dataclasses import asdict, dataclass
from logging import getLogger
from typing import cast

import dotenv
import mlflow
import mlflow.pytorch as mlflow_pytorch
import typer
from torch.optim import Adam, SGD

from algos.actor_critic import actor_critic_algo
from algos.policy_gradient import policy_gradient_algo
from models import Actor, ActorCritic, ModelConfig
from utils import mlflow_context

dotenv.load_dotenv(override=True)

logger = getLogger(__name__)
app = typer.Typer()


@dataclass
class TrainingConfig:
    n_rollouts: int
    n_steps: int
    horizon: int
    gamma: float
    lam: float
    lr: float
    optimizer: str
    algo: str
    vectorization_mode: str = "async"
    log_every: int = 10
    trace_every: int = 500


@dataclass
class EnvConfig:
    env: str
    n_cells: int
    max_episode_steps: int
    wrappers: list[str]


def build_optimizer(params, training_config):
    if training_config.optimizer == "SGD":
        return SGD(params, lr=training_config.lr)
    if training_config.optimizer == "Adam":
        return Adam(params, lr=training_config.lr)
    raise ValueError(f"Unknown optimizer: {training_config.optimizer}")


def build_model(training_config, model_config):
    if training_config.algo == "actor_critic":
        return ActorCritic.from_config(model_config)
    if training_config.algo == "policy_gradient":
        return Actor.from_config(model_config)
    raise ValueError(f"Unknown algo: {training_config.algo}")


@app.command()
def main(
    no_mlflow: bool = typer.Option(False, "--nomlf", help="Disable mlflow logging"),
    algo: str = typer.Option(
        "actor_critic",
        help="Training algorithm: actor_critic or policy_gradient",
    ),
    optimizer_name: str = typer.Option(
        "SGD",
        "--optimizer",
        help="Optimizer: SGD or Adam",
    ),
    shared_trunk: bool = typer.Option(
        True,
        "--shared-trunk/--separate-trunks",
        help="Use shared actor-critic trunk or separate networks",
    ),
):
    logging.basicConfig(filename="experiment.log", level=logging.INFO)
    use_mlflow = not no_mlflow

    env_config = EnvConfig(
        env="LineWorld",
        n_cells=8,
        max_episode_steps=20,
        wrappers=["one_hot_obs"],
    )
    training_config = TrainingConfig(
        n_rollouts=2**5,
        n_steps=20000,
        horizon=10,
        gamma=0.99,
        lam=0.8,
        log_every=10,
        trace_every=500,
        lr=1e-2,
        optimizer=optimizer_name,
        algo=algo,
    )
    model_config = ModelConfig(8, 5, 1, 2, 1, shared_trunk=shared_trunk)

    with mlflow_context(use_mlflow, logger, experiment_name="test"):
        if use_mlflow:
            mlflow.log_params(asdict(training_config))
            mlflow.log_dict(asdict(training_config), "training_config.json")
            mlflow.log_dict(asdict(env_config), "env_config.json")
            mlflow.log_dict(asdict(model_config), "model_config.json")

        model = build_model(training_config, model_config)
        optimizer = build_optimizer(model.parameters(), training_config)

        if training_config.algo == "actor_critic":
            actor_critic_algo(
                cast(ActorCritic, model),
                optimizer,
                training_config,
                env_config,
                use_mlflow,
            )
        elif training_config.algo == "policy_gradient":
            policy_gradient_algo(
                cast(Actor, model),
                optimizer,
                training_config,
                env_config,
                use_mlflow,
            )
        else:
            raise ValueError(f"Unknown algo: {training_config.algo}")

        if use_mlflow:
            mlflow_pytorch.log_model(
                model,
                artifact_path="model",
                code_paths=["models.py"],
            )
    print("Training Finished Successfully!")


if __name__ == "__main__":
    app()
