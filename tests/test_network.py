"""Tests for network model."""
import numpy as np
from netrl.network import SimpleNetwork, Link


class TestSimpleNetwork:
    def test_create_mesh(self, mesh_network):
        assert mesh_network.num_nodes == 9
        assert len(mesh_network.links) == 12  # 3x3 grid

    def test_create_fat_tree(self, fat_tree_network):
        assert fat_tree_network.num_nodes == 16
        assert len(fat_tree_network.links) > 0

    def test_add_link(self):
        net = SimpleNetwork(4)
        net.add_link(0, 1, 1000)
        net.add_link(1, 2, 500)
        assert len(net.links) == 2

    def test_shortest_path(self, mesh_network):
        path = mesh_network.shortest_path(0, 8)
        assert path[0] == 0
        assert path[-1] == 8
        assert len(path) >= 3

    def test_shortest_path_self(self, mesh_network):
        assert mesh_network.shortest_path(0, 0) == [0]

    def test_route_demands(self, mesh_network):
        from netrl.traffic import uniform_demands
        mesh_network.demands = uniform_demands(9, rng=np.random.default_rng(42))
        mesh_network.route_demands()
        assert mesh_network.max_link_utilization() > 0

    def test_utilizations(self, mesh_network):
        utils = mesh_network.get_utilizations()
        assert len(utils) == len(mesh_network.links)

    def test_congested_links(self, mesh_network):
        for link in mesh_network.links:
            link.utilization = link.capacity * 0.9
        congested = mesh_network.congested_links(0.8)
        assert len(congested) == len(mesh_network.links)

    def test_link_load(self):
        link = Link(src=0, dst=1, capacity=1000, utilization=500)
        assert link.load == 0.5
