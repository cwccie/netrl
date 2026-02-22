"""Routing Optimization RL environment."""
from __future__ import annotations
import numpy as np
from netrl.envs.base import BaseNetworkEnv
from netrl.network import SimpleNetwork
from netrl.traffic import gravity_demands
from netrl.rewards import composite_reward


class RoutingEnv(BaseNetworkEnv):
    """RL environment for routing optimization via link cost adjustment.
    
    State: link utilizations + link costs (num_links * 2,)
    Action: link cost adjustments (num_links,)
    Reward: composite (max_util + congestion + throughput)
    """

    def __init__(self, num_nodes: int = 9, max_steps: int = 50,
                 seed: int | None = None):
        super().__init__(seed=seed)
        self.max_steps = max_steps
        self.num_nodes = num_nodes
        self.network = SimpleNetwork.create_mesh(3, 3, seed=seed)
        self.num_links = len(self.network.links)

        self.observation_space_shape = (self.num_links * 2,)
        self.action_space_shape = (self.num_links,)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_reward = 0.0

        # Reset link costs
        for link in self.network.links:
            link.cost = 1

        self.network.demands = gravity_demands(self.num_nodes, rng=self.rng)
        self.network.route_demands()

        obs = self._get_obs()
        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._step_count += 1

        # Apply link cost adjustments
        action = np.clip(action, -1.0, 1.0)
        for i, link in enumerate(self.network.links):
            if i < len(action):
                cost_delta = int(action[i] * 5)
                link.cost = max(1, link.cost + cost_delta)

        self.network.route_demands()

        obs = self._get_obs()
        reward = composite_reward(self.network)
        self._episode_reward += reward

        terminated = self._step_count >= self.max_steps
        info = {
            "max_util": self.network.max_link_utilization(),
            "mean_util": self.network.mean_link_utilization(),
            "step": self._step_count,
        }
        return obs, reward, terminated, False, info

    def _get_obs(self) -> np.ndarray:
        utils = self.network.get_utilizations()
        costs = np.array([link.cost for link in self.network.links], dtype=np.float32)
        costs_norm = costs / max(costs.max(), 1.0)
        return np.concatenate([utils, costs_norm])
