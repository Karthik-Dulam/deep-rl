# AGENTS.md

## Purpose

This repo is for learning and iteration, not production hardening.
Prefer clear, direct code that makes ideas easy to inspect and modify.

## Core Style Rules

- Implement only what is requested.
- No fallback branches unless explicitly requested.
- No backward-compatibility paths unless explicitly requested.
- No defensive checks for situations we do not expect in this project.
- Fail fast instead of silently handling unexpected states.
- Keep edits small and local.

## Python / CLI Rules

- Use `uv run` and `uv add`.
- Use Typer for CLI scripts.
- Assume Python 3.12+.
- Prefer dataclasses for structured config.

## Project Structure

- `models.py`: model definitions and model save/load logic.
- `main.py`: training loop, envs/wrappers, MLflow logging.
- `eval.py`: evaluation CLI that loads model + env config from MLflow.

## Config Boundaries

Keep configs separate and explicit:

- `TrainingConfig`: optimization/training knobs only.
- `EnvConfig`: env name, env-specific params, wrappers.
- `ModelConfig`: architecture/model params only.

Do not mix these concerns.

## Env / Wrapper Rules

- Do not hardcode env/wrappers in training or eval logic.
- Env behavior must come from `EnvConfig`.
- Wrapper selection is explicit (`EnvConfig.wrappers`) and resolved by name.
- Unknown wrappers should error immediately.

## MLflow Rules

Log these at run start:

- `training_config.json`
- `env_config.json`
- `model_config.json`

Log final model at run end with MLflow PyTorch model logging.

## Validation

- Prefer `uv run ruff check` as the primary validation command.
- Do not rely on `python -m py_compile` as the main quality signal.
- When possible, run at least one behavioral check (CLI run or short smoke test).

## RL Task List Rules

When updating `RL_TASK_LIST.md`, copy and follow these list mechanics:

- Single rolling file (no new file per day).
- Add tasks under a date tag.
- Use checkboxes.
- When finished, mark **[x]** only for tasks finished the day the task was assigned.
- Prepend every day.

Task content scope for `RL_TASK_LIST.md`:

- Prefer experiment-progress items: sanity runs, smoke checks, metric trend checks, and next validation steps.
- Include implementation tasks for new algorithms when that is part of the active plan (for example: PPO, DQN, SAC).
- Avoid plumbing-only items (refactors, class reshapes, internal file moves) unless the user explicitly asks to track them.
- If the user provides exact task wording, keep that wording.
- If the user lists items to exclude, do not add those items.
