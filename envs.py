from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TransformObservation

from utils import wrapper_iter_observations

gym.Wrapper.iter_observations = wrapper_iter_observations  # type: ignore[attr-defined]


class LineWorld(gym.Env[int, int]):
    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(self, n_cells: int, render_mode: str | None = None):
        self.n_cells = n_cells
        self._agent_location: int = 0
        self.render_mode = render_mode

        self.observation_space = gym.spaces.Discrete(n_cells)
        self.action_space = gym.spaces.Discrete(2)
        self._action_to_direction: dict[int, int] = {0: -1, 1: 1}

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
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

        reward = 3 if terminated else 0
        reward += -1 if self._agent_location == self.n_cells // 2 else 0
        return self._agent_location, reward, terminated, truncated, {"info": ""}

    def iter_observations(self):
        yield from range(self.n_cells)

    def _render_line(self) -> str:
        line = ["."] * self.n_cells
        line[0] = "S"
        line[-1] = "G"
        penalty_cell = self.n_cells // 2
        if penalty_cell not in (0, self.n_cells - 1):
            line[penalty_cell] = "X"

        if self._agent_location == 0:
            line[self._agent_location] = "A/S"
        elif self._agent_location == self.n_cells - 1:
            line[self._agent_location] = "A/G"
        elif self._agent_location == penalty_cell:
            line[self._agent_location] = "A/X"
        else:
            line[self._agent_location] = "A"

        return "|".join(line)

    def render(self):
        frame = self._render_line()
        if self.render_mode == "human":
            print(frame)
            return None
        return frame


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


def build_wrappers(wrapper_names: list[str], n_cells: int):
    wrappers = []
    for wrapper_name in wrapper_names:
        if wrapper_name == "one_hot_obs":
            wrappers.append(one_hot_obs(n_cells))
            continue
        raise ValueError(f"Unknown wrapper: {wrapper_name}")
    return wrappers


gym.register(
    id="LineWorld",
    entry_point=lambda **kw: LineWorld(**kw),
    kwargs={"n_cells": 8},
    max_episode_steps=300,
)


def test_lineworld():
    env = gym.make("LineWorld", n_cells=2, max_episode_steps=20)
    obs, _ = env.reset()
    obs_iter = env.iter_observations()  # type: ignore
    assert isinstance(obs, int)
    assert list(obs_iter) == list(range(2))

    render_env = gym.make("LineWorld", n_cells=8, render_mode="ansi")
    render_env.reset()
    frame = render_env.render()
    assert isinstance(frame, str)
    assert "A/S" in frame
    assert "X" in frame

    render_env.step(1)
    frame = render_env.render()
    assert isinstance(frame, str)
    assert "|A|" in frame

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

    env = gym.make(
        "LineWorld",
        n_cells=n_cells,
        max_episode_steps=10,
    )
    env = one_hot_obs(n_cells)(env)
    obs_iter = env.iter_observations()  # type: ignore
    assert obs.shape == (num_envs, n_cells)
    got = np.stack(list(obs_iter))
    expected = np.eye(n_cells)
    np.testing.assert_array_equal(got, expected)
