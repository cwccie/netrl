"""Base network environment."""
from __future__ import annotations
import numpy as np
from typing import Any


class BaseNetworkEnv:
    """Base class for network RL environments (Gymnasium-compatible interface)."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_reward = 0.0

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_reward = 0.0
        raise NotImplementedError

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]:
        raise NotImplementedError

    def render(self) -> str | None:
        return None

    def close(self) -> None:
        pass
