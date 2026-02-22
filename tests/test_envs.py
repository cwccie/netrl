"""Tests for RL environments."""
import numpy as np


class TestTrafficEngineering:
    def test_reset(self, te_env):
        obs, info = te_env.reset()
        assert obs.shape == te_env.observation_space_shape
        assert isinstance(info, dict)

    def test_step(self, te_env):
        te_env.reset()
        action = np.zeros(te_env.action_space_shape, dtype=np.float32)
        obs, reward, term, trunc, info = te_env.step(action)
        assert obs.shape == te_env.observation_space_shape
        assert isinstance(reward, float)
        assert isinstance(term, bool)

    def test_episode(self, te_env):
        obs, _ = te_env.reset()
        for _ in range(10):
            action = np.random.uniform(-1, 1, size=te_env.action_space_shape).astype(np.float32)
            obs, reward, term, trunc, info = te_env.step(action)
            if term:
                break
        assert info.get("step", 0) > 0

    def test_render(self, te_env):
        te_env.reset()
        te_env.step(np.zeros(te_env.action_space_shape, dtype=np.float32))
        rendered = te_env.render()
        assert isinstance(rendered, str)
        assert "Link" in rendered


class TestLoadBalancing:
    def test_reset(self, lb_env):
        obs, info = lb_env.reset()
        assert obs.shape == lb_env.observation_space_shape

    def test_step(self, lb_env):
        lb_env.reset()
        action = np.ones(lb_env.action_space_shape, dtype=np.float32) / lb_env.num_servers
        obs, reward, term, trunc, info = lb_env.step(action)
        assert obs.shape == lb_env.observation_space_shape

    def test_uniform_vs_skewed(self, lb_env):
        lb_env.reset(seed=42)
        uniform_action = np.ones(lb_env.action_space_shape) / lb_env.num_servers
        skewed_action = np.zeros(lb_env.action_space_shape)
        skewed_action[0] = 1.0

        # Run uniform episode
        lb_env.reset(seed=42)
        uniform_reward = 0
        for _ in range(10):
            _, r, t, _, _ = lb_env.step(uniform_action.astype(np.float32))
            uniform_reward += r
            if t:
                break

        # Run skewed episode
        lb_env.reset(seed=42)
        skewed_reward = 0
        for _ in range(10):
            _, r, t, _, _ = lb_env.step(skewed_action.astype(np.float32))
            skewed_reward += r
            if t:
                break

        # Uniform should generally perform better
        assert uniform_reward > skewed_reward

    def test_render(self, lb_env):
        lb_env.reset()
        lb_env.step(np.ones(lb_env.action_space_shape, dtype=np.float32))
        rendered = lb_env.render()
        assert "Server" in rendered


class TestRouting:
    def test_reset(self, routing_env):
        obs, info = routing_env.reset()
        assert obs.shape == routing_env.observation_space_shape

    def test_step(self, routing_env):
        routing_env.reset()
        action = np.zeros(routing_env.action_space_shape, dtype=np.float32)
        obs, reward, term, trunc, info = routing_env.step(action)
        assert "max_util" in info

    def test_episode_completes(self, routing_env):
        routing_env.reset()
        for _ in range(50):
            action = np.random.uniform(-1, 1, size=routing_env.action_space_shape).astype(np.float32)
            _, _, term, _, _ = routing_env.step(action)
            if term:
                break
        assert term
