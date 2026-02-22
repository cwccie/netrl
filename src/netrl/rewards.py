"""Reward functions for network RL environments."""
from __future__ import annotations
from netrl.network import SimpleNetwork


def max_utilization_reward(network: SimpleNetwork) -> float:
    return -network.max_link_utilization()


def mean_utilization_reward(network: SimpleNetwork) -> float:
    return -network.mean_link_utilization()


def congestion_penalty(network: SimpleNetwork, threshold: float = 0.8,
                       penalty_per_link: float = -1.0) -> float:
    congested = network.congested_links(threshold)
    return len(congested) * penalty_per_link


def throughput_bonus(network: SimpleNetwork, max_throughput: float = 1.0) -> float:
    total_demand = sum(d.volume for d in network.demands)
    total_routed = sum(min(link.utilization, link.capacity) for link in network.links)
    if total_demand == 0:
        return 0.0
    return max_throughput * min(1.0, total_routed / total_demand)


def composite_reward(network: SimpleNetwork, weights: dict[str, float] | None = None) -> float:
    w = weights or {"max_util": 1.0, "congestion": 0.5, "throughput": 0.3}
    reward = 0.0
    if "max_util" in w:
        reward += w["max_util"] * max_utilization_reward(network)
    if "congestion" in w:
        reward += w["congestion"] * congestion_penalty(network)
    if "throughput" in w:
        reward += w["throughput"] * throughput_bonus(network)
    if "mean_util" in w:
        reward += w["mean_util"] * mean_utilization_reward(network)
    return reward
