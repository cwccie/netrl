"""Traffic Engineering RL environment."""
from __future__ import annotations
import numpy as np

from netrl.envs.base import BaseNetworkEnv
from netrl.network import SimpleNetwork
from netrl.traffic import uniform_demands
from netrl.rewards import max_utilization_reward


class TrafficEngineeringEnv(BaseNetworkEnv):
    """RL environment for traffic engineering via ECMP weight adjustment.
    
    State: link utilizations (num_links,)
    Action: weight adjustments per link (num_links,) in [-1, 1]
    Reward: -max_link_utilization
    """

    def __init__(self, num_nodes: int = 9, topology: str = "mesh",
                 max_steps: int = 100, seed: int | None = None):
        super().__init__(seed=seed)
        self.max_steps = max_steps
        self.num_nodes = num_nodes

        if topology == "mesh":
            self.network = SimpleNetwork.create_mesh(3, 3, seed=seed)
        else:
            self.network = SimpleNetwork.create_fat_tree(4, seed=seed)

        self.num_links = len(self.network.links)

        # Gymnasium-compatible spaces (as dicts for compatibility without gymnasium import)
        self.observation_space_shape = (self.num_links,)
        self.action_space_shape = (self.num_links,)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_reward = 0.0

        self.network.reset_utilizations()
        self.network.demands = uniform_demands(self.num_nodes, rng=self.rng)
        self.network.route_demands()

        obs = self.network.get_utilizations()
        return obs, {"max_util": self.network.max_link_utilization()}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._step_count += 1

        # Apply action: adjust link capacities (simulates weight redistribution)
        action = np.clip(action, -1.0, 1.0)
        for i, link in enumerate(self.network.links):
            adjustment = 1.0 + 0.2 * float(action[i]) if i < len(action) else 1.0
            link.capacity = max(100.0, link.capacity * adjustment)

        self.network.route_demands()

        obs = self.network.get_utilizations()
        reward = max_utilization_reward(self.network)
        self._episode_reward += reward

        terminated = self._step_count >= self.max_steps
        truncated = False

        info = {
            "max_util": self.network.max_link_utilization(),
            "mean_util": self.network.mean_link_utilization(),
            "congested_links": len(self.network.congested_links()),
            "episode_reward": self._episode_reward,
            "step": self._step_count,
        }

        return obs, reward, terminated, truncated, info

    def render(self) -> str:
        lines = [f"Step {self._step_count} | Max util: {self.network.max_link_utilization():.3f}"]
        for i, link in enumerate(self.network.links):
            bar = "#" * int(link.load * 20)
            lines.append(f"  Link {link.src}->{link.dst}: [{bar:20s}] {link.load:.1%}")
        return "\n".join(lines)
