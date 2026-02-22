"""Simple network simulation model."""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class Link:
    """A network link."""
    src: int
    dst: int
    capacity: float = 1000.0  # Mbps
    utilization: float = 0.0
    cost: int = 1
    delay: float = 1.0  # ms

    @property
    def load(self) -> float:
        return self.utilization / self.capacity if self.capacity > 0 else 0.0


@dataclass
class Demand:
    """A traffic demand between nodes."""
    src: int
    dst: int
    volume: float = 0.0  # Mbps


class SimpleNetwork:
    """Simple network model with shortest-path routing."""

    def __init__(self, num_nodes: int, links: list[tuple[int, int, float]] | None = None,
                 seed: int | None = None):
        self.num_nodes = num_nodes
        self.rng = np.random.default_rng(seed)
        self.links: list[Link] = []
        self.demands: list[Demand] = []
        self._adj: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
        self._link_map: dict[tuple[int, int], int] = {}

        if links:
            for src, dst, cap in links:
                self.add_link(src, dst, cap)

    def add_link(self, src: int, dst: int, capacity: float = 1000.0,
                 cost: int = 1, delay: float = 1.0) -> int:
        idx = len(self.links)
        self.links.append(Link(src=src, dst=dst, capacity=capacity, cost=cost, delay=delay))
        self._adj[src].append(dst)
        self._adj[dst].append(src)
        self._link_map[(src, dst)] = idx
        self._link_map[(dst, src)] = idx
        return idx

    def get_link(self, src: int, dst: int) -> Link | None:
        idx = self._link_map.get((src, dst))
        return self.links[idx] if idx is not None else None

    def shortest_path(self, src: int, dst: int) -> list[int]:
        """BFS shortest path using link costs."""
        if src == dst:
            return [src]
        visited = {src}
        queue = [(src, [src])]
        while queue:
            node, path = queue.pop(0)
            for neighbor in self._adj[node]:
                if neighbor not in visited:
                    new_path = path + [neighbor]
                    if neighbor == dst:
                        return new_path
                    visited.add(neighbor)
                    queue.append((neighbor, new_path))
        return []

    def route_demands(self) -> None:
        """Route all demands using shortest paths and update link utilizations."""
        for link in self.links:
            link.utilization = 0.0

        for demand in self.demands:
            path = self.shortest_path(demand.src, demand.dst)
            for i in range(len(path) - 1):
                link = self.get_link(path[i], path[i + 1])
                if link:
                    link.utilization += demand.volume

    def max_link_utilization(self) -> float:
        if not self.links:
            return 0.0
        return max(link.load for link in self.links)

    def mean_link_utilization(self) -> float:
        if not self.links:
            return 0.0
        return float(np.mean([link.load for link in self.links]))

    def congested_links(self, threshold: float = 0.8) -> list[Link]:
        return [link for link in self.links if link.load > threshold]

    def get_utilizations(self) -> np.ndarray:
        return np.array([link.load for link in self.links], dtype=np.float32)

    def get_capacities(self) -> np.ndarray:
        return np.array([link.capacity for link in self.links], dtype=np.float32)

    def reset_utilizations(self) -> None:
        for link in self.links:
            link.utilization = 0.0

    @classmethod
    def create_fat_tree(cls, k: int = 4, link_capacity: float = 1000.0,
                        seed: int | None = None) -> "SimpleNetwork":
        """Create a simplified fat-tree topology."""
        num_nodes = k * k  # simplified
        net = cls(num_nodes=num_nodes, seed=seed)
        # Create ring + cross links
        for i in range(num_nodes):
            net.add_link(i, (i + 1) % num_nodes, link_capacity)
            if i < num_nodes // 2:
                net.add_link(i, i + num_nodes // 2, link_capacity)
        return net

    @classmethod
    def create_mesh(cls, rows: int = 3, cols: int = 3, link_capacity: float = 1000.0,
                    seed: int | None = None) -> "SimpleNetwork":
        """Create a mesh/grid topology."""
        num_nodes = rows * cols
        net = cls(num_nodes=num_nodes, seed=seed)
        for r in range(rows):
            for c in range(cols):
                node = r * cols + c
                if c + 1 < cols:
                    net.add_link(node, node + 1, link_capacity)
                if r + 1 < rows:
                    net.add_link(node, node + cols, link_capacity)
        return net
