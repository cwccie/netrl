"""Traffic demand generators."""
from __future__ import annotations
import numpy as np
from netrl.network import Demand


def uniform_demands(num_nodes: int, volume_range: tuple[float, float] = (10.0, 100.0),
                    density: float = 0.3, rng: np.random.Generator | None = None) -> list[Demand]:
    rng = rng or np.random.default_rng()
    demands = []
    for src in range(num_nodes):
        for dst in range(num_nodes):
            if src != dst and rng.random() < density:
                vol = rng.uniform(*volume_range)
                demands.append(Demand(src=src, dst=dst, volume=vol))
    return demands


def gravity_demands(num_nodes: int, node_weights: np.ndarray | None = None,
                    scale: float = 50.0, rng: np.random.Generator | None = None) -> list[Demand]:
    rng = rng or np.random.default_rng()
    if node_weights is None:
        node_weights = rng.exponential(1.0, size=num_nodes)
    total = node_weights.sum()
    demands = []
    for src in range(num_nodes):
        for dst in range(num_nodes):
            if src != dst:
                vol = scale * node_weights[src] * node_weights[dst] / total
                if vol > 1.0:
                    demands.append(Demand(src=src, dst=dst, volume=float(vol)))
    return demands


def hotspot_demands(num_nodes: int, hotspot_nodes: list[int] | None = None,
                    hotspot_volume: float = 200.0, base_volume: float = 20.0,
                    rng: np.random.Generator | None = None) -> list[Demand]:
    rng = rng or np.random.default_rng()
    if hotspot_nodes is None:
        hotspot_nodes = [0]
    demands = []
    for src in range(num_nodes):
        for dst in range(num_nodes):
            if src != dst:
                if src in hotspot_nodes or dst in hotspot_nodes:
                    vol = rng.uniform(hotspot_volume * 0.5, hotspot_volume * 1.5)
                else:
                    vol = rng.uniform(base_volume * 0.5, base_volume * 1.5)
                demands.append(Demand(src=src, dst=dst, volume=float(vol)))
    return demands


def time_varying_demands(base_demands: list[Demand], t: float,
                          amplitude: float = 0.3, period: float = 24.0,
                          noise: float = 0.1, rng: np.random.Generator | None = None) -> list[Demand]:
    rng = rng or np.random.default_rng()
    factor = 1.0 + amplitude * np.sin(2 * np.pi * t / period)
    demands = []
    for d in base_demands:
        vol = d.volume * factor * (1.0 + rng.normal(0, noise))
        demands.append(Demand(src=d.src, dst=d.dst, volume=max(0.0, float(vol))))
    return demands
