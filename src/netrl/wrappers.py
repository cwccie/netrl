"""Environment wrappers."""
from __future__ import annotations
import numpy as np
from typing import Any


class NormalizeObservation:
    """Normalizes observations to [0, 1] range."""

    def __init__(self, env: Any):
        self.env = env
        self._obs_min: np.ndarray | None = None
        self._obs_max: np.ndarray | None = None

    def reset(self, **kwargs) -> tuple[np.ndarray, dict]:
        obs, info = self.env.reset(**kwargs)
        self._update_stats(obs)
        return self._normalize(obs), info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, term, trunc, info = self.env.step(action)
        self._update_stats(obs)
        return self._normalize(obs), reward, term, trunc, info

    def _update_stats(self, obs: np.ndarray) -> None:
        if self._obs_min is None:
            self._obs_min = obs.copy()
            self._obs_max = obs.copy()
        else:
            self._obs_min = np.minimum(self._obs_min, obs)
            self._obs_max = np.maximum(self._obs_max, obs)

    def _normalize(self, obs: np.ndarray) -> np.ndarray:
        if self._obs_min is None or self._obs_max is None:
            return obs
        range_ = self._obs_max - self._obs_min
        range_[range_ == 0] = 1.0
        return (obs - self._obs_min) / range_

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


class EpisodeStats:
    """Tracks episode statistics."""

    def __init__(self, env: Any):
        self.env = env
        self.episode_rewards: list[float] = []
        self.episode_lengths: list[int] = []
        self._current_reward = 0.0
        self._current_length = 0

    def reset(self, **kwargs) -> tuple[np.ndarray, dict]:
        if self._current_length > 0:
            self.episode_rewards.append(self._current_reward)
            self.episode_lengths.append(self._current_length)
        self._current_reward = 0.0
        self._current_length = 0
        return self.env.reset(**kwargs)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict]:
        obs, reward, term, trunc, info = self.env.step(action)
        self._current_reward += reward
        self._current_length += 1
        if term or trunc:
            info["episode_reward"] = self._current_reward
            info["episode_length"] = self._current_length
        return obs, reward, term, trunc, info

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)
