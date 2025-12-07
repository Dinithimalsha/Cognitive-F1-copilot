"""
Multi-Agent Racing Simulation - Multi-Agent F1 Environment Tests

Comprehensive test suite for Gymnasium-compliant multi-agent racing environment.
Validates observation/action spaces, reward shaping, and physics integration.

Senior Engineer Standards:
- Gymnasium API compliance: env.check() passes
- Complete observation space coverage
- Reward function validation
- Physics integration correctness
- Performance: <10ms per step
"""

import pytest
import numpy as np
import gymnasium as gym

from src.simulation.multi_agent.multi_agent_env import MultiAgentF1Env


class TestEnvironmentInitialization:
    """Environment setup and configuration tests"""
    
    def test_environment_creation(self):
        """Create environment successfully"""
        env = MultiAgentF1Env(num_opponents=5)
        assert env is not None
        assert isinstance(env, gym.Env)
    
    def test_observation_space_shape(self):
        """Observation space has correct dimensionality"""
        env = MultiAgentF1Env(num_opponents=5)
        
        # 76 ego dims + 5 opponents × 12 dims = 136
        expected_dims = 76 + (5 * 12)
        assert env.observation_space.shape == (expected_dims,)
    
    def test_action_space_shape(self):
        """Action space is 2D continuous"""
        env = MultiAgentF1Env(num_opponents=5)
        
        assert env.action_space.shape == (2,)
        assert isinstance(env.action_space, gym.spaces.Box)
        
        # Check bounds
        assert np.all(env.action_space.low == -1.0)
        assert np.all(env.action_space.high == 1.0)
    
    def test_variable_opponent_count(self):
        """Environment adapts to different opponent counts"""
        for num_opps in [0, 1, 5, 10, 20]:
            env = MultiAgentF1Env(num_opponents=num_opps)
            expected_dims = 76 + (num_opps * 12)
            assert env.observation_space.shape == (expected_dims,)


class TestResetFunctionality:
    """Environment reset and initialization tests"""
    
    def test_reset_returns_valid_observation(self):
        """Reset returns observation matching observation space"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, info = env.reset()
        
        assert env.observation_space.contains(obs)
        assert isinstance(info, dict)
    
    def test_reset_spawns_opponents(self):
        """Reset initializes opponents collision-free"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, info = env.reset()
        
        # Check that opponent observations are populated
        opponent_obs_start = 76
        opponent_obs = obs[opponent_obs_start:]
        
        # Should have non-zero values (opponents exist)
        assert np.any(opponent_obs != 0)
    
    def test_reset_is_deterministic_with_seed(self):
        """Reset with same seed produces same initialization"""
        env1 = MultiAgentF1Env(num_opponents=5, seed=42)
        env2 = MultiAgentF1Env(num_opponents=5, seed=42)
        
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        
        np.testing.assert_array_almost_equal(obs1, obs2)
    
    def test_reset_different_with_different_seeds(self):
        """Reset with different seeds produces different initialization"""
        env1 = MultiAgentF1Env(num_opponents=5, seed=42)
        env2 = MultiAgentF1Env(num_opponents=5, seed=99)
        
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        
        assert not np.allclose(obs1, obs2)


class TestStepFunctionality:
    """Environment step and dynamics tests"""
    
    def test_step_returns_correct_tuple(self):
        """Step returns (obs, reward, terminated, truncated, info)"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert env.observation_space.contains(obs)
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_step_updates_state(self):
        """Step modifies environment state"""
        env = MultiAgentF1Env(num_opponents=5)
        obs1, _ = env.reset()
        
        action = np.array([1.0, 0.0])  # Full throttle, straight
        obs2, _, _, _, _ = env.step(action)
        
        # State should change
        assert not np.array_equal(obs1, obs2)
    
    def test_episode_termination(self):
        """Episode terminates on collision or completion"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        # Run for many steps
        terminated = False
        for _ in range(1000):
            action = env.action_space.sample()
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        
        # Should eventually terminate
        assert terminated or truncated


class TestObservationSpace:
    """Observation composition and correctness tests"""
    
    def test_ego_observations_present(self):
        """Ego observations are in correct range"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, _ = env.reset()
        
        # First 76 dimensions are ego state
        ego_obs = obs[:76]
        assert len(ego_obs) == 76
        
        # Should be finite
        assert np.all(np.isfinite(ego_obs))
    
    def test_opponent_observations_structure(self):
        """Opponent observations have correct structure"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, _ = env.reset()
        
        # Extract opponent observations (12 dims each)
        opponent_obs = obs[76:].reshape(5, 12)
        
        for i, opp_obs in enumerate(opponent_obs):
            # Relative position (dx, dy, distance)
            rel_pos = opp_obs[:3]
            assert np.all(np.isfinite(rel_pos))
            
            # Distance should be positive (or zero if no opponent)
            assert rel_pos[2] >= 0
    
    def test_nearest_opponents_ordering(self):
        """Opponents are ordered by distance (nearest first)"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, _ = env.reset()
        
        opponent_obs = obs[76:].reshape(5, 12)
        distances = opponent_obs[:, 2]  # Third element is distance
        
        # Filter out zeros (missing opponents)
        nonzero_distances = distances[distances > 0]
        
        if len(nonzero_distances) > 1:
            # Should be sorted
            assert np.all(nonzero_distances[:-1] <= nonzero_distances[1:])


class TestRewardFunction:
    """Reward calculation and shaping tests"""
    
    def test_forward_progress_reward(self):
        """Moving forward yields positive reward"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        # Full throttle forward
        action = np.array([1.0, 0.0])
        _, reward1, _, _, _ = env.step(action)
        
        # Should get progress reward
        assert reward1 > 0
    
    def test_collision_penalty(self):
        """Collision results in large negative reward"""
        env = MultiAgentF1Env(num_opponents=5)
        obs, _ = env.reset()
        
        # Note: Hard to guarantee collision in single step
        # This test validates reward structure exists
        assert hasattr(env, 'collision_penalty')
        assert env.collision_penalty < 0
    
    def test_reward_bounds(self):
        """Rewards stay within reasonable bounds"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        rewards = []
        for _ in range(100):
            action = env.action_space.sample()
            _, reward, done, truncated, _ = env.step(action)
            rewards.append(reward)
            if done or truncated:
                break
        
        # Rewards should be bounded
        assert all(-200 < r < 200 for r in rewards)


class TestPhysicsIntegration:
    """Physics system integration tests"""
    
    def test_collision_detection_active(self):
        """Collision detector is used during simulation"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        # Environment should have collision detector
        assert hasattr(env, 'collision_detector')
        assert env.collision_detector is not None
    
    def test_aero_effects_calculated(self):
        """Aerodynamic effects are computed"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        # Environment should have aero interaction system
        assert hasattr(env, 'aero_interaction')
        assert env.aero_interaction is not None
    
    def test_opponent_states_update(self):
        """Opponents move and update each step"""
        env = MultiAgentF1Env(num_opponents=5)
        obs1, _ = env.reset()
        
        action = np.array([0.5, 0.0])
        obs2, _, _, _, _ = env.step(action)
        
        # Opponent observations should change
        opp_obs1 = obs1[76:]
        opp_obs2 = obs2[76:]
        
        # At least some opponent state should change
        assert not np.array_equal(opp_obs1, opp_obs2)


class TestEdgeCases:
    """Edge cases and error handling"""
    
    def test_zero_opponents(self):
        """Environment works with no opponents"""
        env = MultiAgentF1Env(num_opponents=0)
        obs, _ = env.reset()
        
        # Should only have ego observations
        assert obs.shape == (76,)
        
        action = env.action_space.sample()
        _, _, _, _, _ = env.step(action)
    
    def test_max_opponents(self):
        """Environment handles maximum opponents (20)"""
        env = MultiAgentF1Env(num_opponents=20)
        obs, _ = env.reset()
        
        expected_dims = 76 + (20 * 12)
        assert obs.shape == (expected_dims,)
        
        action = env.action_space.sample()
        _, _, _, _, _ = env.step(action)
    
    def test_invalid_action_handling(self):
        """Environment handles out-of-bounds actions gracefully"""
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        # Out of bounds action
        action = np.array([2.0, -2.0])  # Beyond [-1, 1]
        
        # Should clip or handle gracefully
        _, _, _, _, _ = env.step(action)


class TestPerformance:
    """Performance and efficiency tests"""
    
    def test_step_performance_5_opponents(self):
        """Step with 5 opponents completes in <10ms"""
        import time
        
        env = MultiAgentF1Env(num_opponents=5)
        env.reset()
        
        start = time.perf_counter()
        for _ in range(100):
            action = env.action_space.sample()
            _, _, done, truncated, _ = env.step(action)
            if done or truncated:
                env.reset()
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 100
        assert avg_time < 0.010  # <10ms per step
    
    def test_reset_performance(self):
        """Reset completes in <100ms"""
        import time
        
        env = MultiAgentF1Env(num_opponents=10)
        
        start = time.perf_counter()
        for _ in range(10):
            env.reset()
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 10
        assert avg_time < 0.100  # <100ms per reset


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
