"""Tests for environment wrappers."""
import numpy as np
from netrl.envs import TrafficEngineeringEnv
from netrl.wrappers import NormalizeObservation, EpisodeStats


class TestNormalizeObservation:
    def test_normalized_range(self):
        env = TrafficEngineeringEnv(seed=42, max_steps=10)
        wrapped = NormalizeObservation(env)
        obs, _ = wrapped.reset()
        for _ in range(5):
            action = np.zeros(env.action_space_shape, dtype=np.float32)
            obs, _, _, _, _ = wrapped.step(action)
        assert obs.min() >= 0.0
        assert obs.max() <= 1.0


class TestEpisodeStats:
    def test_tracks_episodes(self):
        env = TrafficEngineeringEnv(seed=42, max_steps=5)
        wrapped = EpisodeStats(env)
        
        obs, _ = wrapped.reset()
        for _ in range(5):
            action = np.zeros(env.action_space_shape, dtype=np.float32)
            obs, _, term, _, info = wrapped.step(action)
            if term:
                assert "episode_reward" in info
                break

        # Start new episode
        wrapped.reset()
        assert len(wrapped.episode_rewards) == 1
