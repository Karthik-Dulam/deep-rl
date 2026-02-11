from dataclasses import dataclass

import gymnasium as gym
import mlflow.artifacts as mlflow_artifacts
import mlflow.pytorch as mlflow_pytorch
import numpy as np
import torch
import typer
from mlflow.tracking import MlflowClient

from envs import build_wrappers

app = typer.Typer()


@dataclass
class EvalTask:
    name: str
    max_episode_steps: int


@dataclass
class EnvConfig:
    env: str
    n_cells: int
    max_episode_steps: int
    wrappers: list[str]


def resolve_run_id(run_id: str | None, experiment_name: str) -> str:
    if run_id is not None:
        return run_id

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")

    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if len(runs) == 0:
        raise ValueError(f"No finished runs found in experiment '{experiment_name}'")

    return runs[0].info.run_id


def load_env_config(run_id: str) -> EnvConfig:
    env_config = mlflow_artifacts.load_dict(f"runs:/{run_id}/env_config.json")
    return EnvConfig(
        env=env_config["env"],
        n_cells=int(env_config["n_cells"]),
        max_episode_steps=int(env_config["max_episode_steps"]),
        wrappers=list(env_config["wrappers"]),
    )


def rollout_episode(
    model,
    env,
    deterministic: bool,
) -> tuple[float, int, bool]:
    obs, _ = env.reset()
    done = False
    ep_return = 0.0
    ep_len = 0
    success = False

    while not done:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits, actions, _, _ = model(obs_tensor)
            action = (
                int(torch.argmax(logits, dim=-1).item())
                if deterministic
                else int(actions.item())
            )

        obs, reward, terminated, truncated, _ = env.step(action)
        ep_return += float(reward)
        ep_len += 1
        done = bool(terminated or truncated)
        success = bool(terminated)

    return ep_return, ep_len, success


def evaluate_task(
    model,
    env_config: EnvConfig,
    episodes: int,
    task: EvalTask,
    deterministic: bool,
) -> dict[str, float]:
    env = gym.make(
        env_config.env,
        n_cells=env_config.n_cells,
        max_episode_steps=task.max_episode_steps,
    )
    for wrapper in build_wrappers(env_config.wrappers, env_config.n_cells):
        env = wrapper(env)

    returns: list[float] = []
    lengths: list[int] = []
    successes = 0
    for _ in range(episodes):
        ep_return, ep_len, success = rollout_episode(model, env, deterministic)
        returns.append(ep_return)
        lengths.append(ep_len)
        successes += int(success)

    env.close()
    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "episode_len_mean": float(np.mean(lengths)),
        "success_rate": successes / episodes,
    }


@app.command()
def main(
    run_id: str | None = typer.Option(
        None,
        help="Run ID to evaluate. If omitted, latest FINISHED run from experiment is used.",
    ),
    experiment_name: str = typer.Option(
        "test",
        help="Experiment name used when resolving latest run.",
    ),
    episodes: int = typer.Option(50, help="Episodes per task."),
    deterministic: bool = typer.Option(
        True,
        "--deterministic/--stochastic",
        help="Use argmax actions or sampled actions.",
    ),
):
    selected_run_id = resolve_run_id(run_id, experiment_name)
    env_config = load_env_config(selected_run_id)
    model_uri = f"runs:/{selected_run_id}/model"
    model = mlflow_pytorch.load_model(model_uri, map_location="cpu")
    model.eval()

    tasks = [
        EvalTask(
            name=f"task_default_h{env_config.max_episode_steps}",
            max_episode_steps=env_config.max_episode_steps,
        ),
        EvalTask(
            name=f"task_long_h{env_config.max_episode_steps * 2}",
            max_episode_steps=env_config.max_episode_steps * 2,
        ),
    ]

    typer.echo(f"run_id={selected_run_id}")
    typer.echo(f"model_uri={model_uri}")
    typer.echo(f"env={env_config.env}")
    typer.echo(f"n_cells={env_config.n_cells}")
    typer.echo(f"wrappers={','.join(env_config.wrappers)}")
    typer.echo("")

    for task in tasks:
        metrics = evaluate_task(model, env_config, episodes, task, deterministic)
        typer.echo(
            " ".join(
                [
                    f"task={task.name}",
                    f"return_mean={metrics['return_mean']:.4f}",
                    f"return_std={metrics['return_std']:.4f}",
                    f"episode_len_mean={metrics['episode_len_mean']:.2f}",
                    f"success_rate={metrics['success_rate']:.3f}",
                ]
            )
        )


if __name__ == "__main__":
    app()
