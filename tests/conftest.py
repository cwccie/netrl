"""Test fixtures for netrl."""
import pytest
from netrl.network import SimpleNetwork
from netrl.envs import TrafficEngineeringEnv, LoadBalancingEnv, RoutingEnv


@pytest.fixture
def mesh_network():
    return SimpleNetwork.create_mesh(3, 3, seed=42)

@pytest.fixture
def fat_tree_network():
    return SimpleNetwork.create_fat_tree(4, seed=42)

@pytest.fixture
def te_env():
    return TrafficEngineeringEnv(seed=42, max_steps=10)

@pytest.fixture
def lb_env():
    return LoadBalancingEnv(seed=42, max_steps=10)

@pytest.fixture
def routing_env():
    return RoutingEnv(seed=42, max_steps=10)
