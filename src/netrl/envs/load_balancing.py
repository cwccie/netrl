"""Load Balancing RL environment."""
from __future__ import annotations
import numpy as np
from netrl.envs.base import BaseNetworkEnv


class LoadBalancingEnv(BaseNetworkEnv):
    """RL environment for server load balancing.
    
    State: server loads (num_servers,) + queue depths (num_servers,)
    Action: flow-to-server assignment probabilities (num_servers,)
    Reward: -max_server_load + throughput_bonus
    """

    def __init__(self, num_servers: int = 5, num_flows_per_step: int = 10,
                 server_capacities: list[float] | None = None,
                 max_steps: int = 100, seed: int | None = None):
        super().__init__(seed=seed)
        self.num_servers = num_servers
        self.num_flows_per_step = num_flows_per_step
        self.max_steps = max_steps
        self.capacities = np.array(server_capacities or [100.0] * num_servers, dtype=np.float32)
        self.loads = np.zeros(num_servers, dtype=np.float32)
        self.queues = np.zeros(num_servers, dtype=np.float32)

        self.observation_space_shape = (num_servers * 2,)
        self.action_space_shape = (num_servers,)

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._episode_reward = 0.0
        self.loads = np.zeros(self.num_servers, dtype=np.float32)
        self.queues = np.zeros(self.num_servers, dtype=np.float32)
        obs = np.concatenate([self.loads / self.capacities, self.queues / 100.0])
        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._step_count += 1

        # Convert action to probability distribution
        action = np.clip(action, 0.0, 1.0)
        if action.sum() > 0:
            probs = action / action.sum()
        else:
            probs = np.ones(self.num_servers) / self.num_servers

        # Generate flows and assign based on probabilities
        flow_sizes = self.rng.exponential(10.0, size=self.num_flows_per_step).astype(np.float32)
        assignments = self.rng.choice(self.num_servers, size=self.num_flows_per_step, p=probs)

        # Decay existing load
        self.loads *= 0.8

        # Add new flows
        for flow_size, server in zip(flow_sizes, assignments):
            self.loads[server] += flow_size
            if self.loads[server] > self.capacities[server]:
                self.queues[server] += flow_size

        # Drain queues
        self.queues = np.maximum(0, self.queues - 5.0)

        # Compute reward
        max_load_ratio = np.max(self.loads / self.capacities)
        throughput = float(np.sum(np.minimum(self.loads, self.capacities)) / np.sum(self.capacities))
        reward = -max_load_ratio + 0.5 * throughput - 0.1 * float(np.sum(self.queues > 0))
        self._episode_reward += reward

        obs = np.concatenate([self.loads / self.capacities, self.queues / 100.0])
        terminated = self._step_count >= self.max_steps
        info = {
            "max_load_ratio": float(max_load_ratio),
            "throughput": throughput,
            "queued_servers": int(np.sum(self.queues > 0)),
            "step": self._step_count,
        }
        return obs, reward, terminated, False, info

    def render(self) -> str:
        lines = [f"Step {self._step_count}"]
        for i in range(self.num_servers):
            ratio = self.loads[i] / self.capacities[i]
            bar = "#" * int(ratio * 20)
            q = f" Q={self.queues[i]:.0f}" if self.queues[i] > 0 else ""
            lines.append(f"  Server {i}: [{bar:20s}] {ratio:.1%}{q}")
        return "\n".join(lines)
