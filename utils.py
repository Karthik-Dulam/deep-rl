from contextlib import contextmanager
from logging import Logger

import gymnasium as gym
import mlflow
import torch
from torch import Tensor


@contextmanager
def mlflow_context(enabled: bool, logger: Logger, experiment_name: str = "test"):
    if enabled:
        logger.info(f"Using tracking URI: {mlflow.get_tracking_uri()}")
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run():  # type: ignore
            yield
    else:
        yield


def entropy(probs: Tensor) -> Tensor:
    return -(probs * (probs + 1e-7).log()).sum(-1)


def one_hot_to_int(obs: Tensor) -> list[int]:
    return [x[1].item() for x in torch.argwhere(obs)]


def wrapper_iter_observations(self):
    base_iter = self.env.iter_observations()

    if isinstance(self, gym.ObservationWrapper):
        for obs in base_iter:
            yield self.observation(obs)
    else:
        yield from base_iter
