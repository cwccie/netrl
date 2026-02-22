"""Tests for reward functions."""
import numpy as np
from netrl.network import SimpleNetwork
from netrl.traffic import uniform_demands
from netrl.rewards import (
    max_utilization_reward, mean_utilization_reward,
    congestion_penalty, throughput_bonus, composite_reward,
)


class TestRewards:
    def setup_method(self):
        self.net = SimpleNetwork.create_mesh(3, 3, seed=42)
        self.net.demands = uniform_demands(9, rng=np.random.default_rng(42))
        self.net.route_demands()

    def test_max_util_negative(self):
        r = max_utilization_reward(self.net)
        assert r <= 0

    def test_mean_util_negative(self):
        r = mean_utilization_reward(self.net)
        assert r <= 0

    def test_congestion_penalty_negative(self):
        r = congestion_penalty(self.net)
        assert r <= 0

    def test_throughput_bonus_positive(self):
        r = throughput_bonus(self.net)
        assert r >= 0

    def test_composite(self):
        r = composite_reward(self.net)
        assert isinstance(r, float)

    def test_empty_network(self):
        net = SimpleNetwork(2)
        assert max_utilization_reward(net) == 0
        assert mean_utilization_reward(net) == 0
