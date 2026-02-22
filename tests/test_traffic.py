"""Tests for traffic generators."""
import numpy as np
from netrl.traffic import uniform_demands, gravity_demands, hotspot_demands, time_varying_demands


class TestUniform:
    def test_basic(self):
        demands = uniform_demands(5, rng=np.random.default_rng(42))
        assert len(demands) > 0
        assert all(d.src != d.dst for d in demands)

    def test_density(self):
        low = uniform_demands(5, density=0.1, rng=np.random.default_rng(42))
        high = uniform_demands(5, density=0.9, rng=np.random.default_rng(42))
        assert len(high) > len(low)


class TestGravity:
    def test_basic(self):
        demands = gravity_demands(5, rng=np.random.default_rng(42))
        assert len(demands) > 0

    def test_custom_weights(self):
        weights = np.array([10.0, 1.0, 1.0, 1.0, 1.0])
        demands = gravity_demands(5, node_weights=weights, rng=np.random.default_rng(42))
        # Node 0 should have highest demands
        node0_volume = sum(d.volume for d in demands if d.src == 0 or d.dst == 0)
        other_volume = sum(d.volume for d in demands if d.src != 0 and d.dst != 0)
        assert node0_volume > other_volume


class TestHotspot:
    def test_basic(self):
        demands = hotspot_demands(5, rng=np.random.default_rng(42))
        assert len(demands) > 0

    def test_hotspot_higher(self):
        demands = hotspot_demands(5, hotspot_nodes=[0], hotspot_volume=500, base_volume=10,
                                   rng=np.random.default_rng(42))
        hot = [d for d in demands if d.src == 0 or d.dst == 0]
        cold = [d for d in demands if d.src != 0 and d.dst != 0]
        if hot and cold:
            assert np.mean([d.volume for d in hot]) > np.mean([d.volume for d in cold])


class TestTimeVarying:
    def test_basic(self):
        base = uniform_demands(5, rng=np.random.default_rng(42))
        varied = time_varying_demands(base, t=12.0, rng=np.random.default_rng(42))
        assert len(varied) == len(base)

    def test_varies_with_time(self):
        base = uniform_demands(5, rng=np.random.default_rng(42))
        d1 = time_varying_demands(base, t=0.0, rng=np.random.default_rng(42))
        d2 = time_varying_demands(base, t=6.0, rng=np.random.default_rng(42))
        v1 = sum(d.volume for d in d1)
        v2 = sum(d.volume for d in d2)
        assert v1 != v2
