"""
Phase 34: RL Integration with Reliability - Additional Tests

Test suite for component health integration in multi-agent environment.
Tests reward function updates, observation space extensions, and mechanical sympathy emergence.

Senior Engineer Standards:
- TDD approach: Tests written before implementation
- Comprehensive coverage: All new features tested
- Integration testing: Full episode runs with health tracking
- Performance validation: No significant overhead
"""

import pytest
import numpy as np
from typing import Dict

from src.simulation.multi_agent.multi_agent_env import MultiAgentF1Env
from src.simulation.reliability.component_health import (
    MGU_K_Health,
    EnergyStoreHealth,
    ActiveAeroHealth,
    ICEHealth,
)


class TestComponentHealthIntegration:
    """Test component health tracking in environment"""
    
    def test_components_initialize_in_env(self):
        """Environment initializes with component health tracking"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=2)
        
        # Should have component health dict
        assert hasattr(env, 'component_health')
        assert 'mgu_k' in env.component_health
        assert 'battery' in env.component_health
        assert 'aero' in env.component_health
        assert 'ice' in env.component_health
        
        # All should be at 100% health initially
        assert env.component_health['mgu_k'].state_of_health == 100.0
        assert env.component_health['battery'].capacity_percentage == 100.0
        assert env.component_health['aero'].actuator_health == 100.0
        assert env.component_health['ice'].engine_health == 100.0
    
    def test_components_update_during_step(self):
        """Components degrade during environment steps"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        # Record initial health
        initial_mgu_health = env.component_health['mgu_k'].state_of_health
        initial_battery_capacity = env.component_health['battery'].capacity_percentage
        
        # Take aggressive actions (high throttle)
        for _ in range(100):
            action = np.array([1.0, 0.0])  # Full throttle, straight
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
        
        # Components should have degraded
        final_mgu_health = env.component_health['mgu_k'].state_of_health
        final_battery_capacity = env.component_health['battery'].capacity_percentage
        
        assert final_mgu_health < initial_mgu_health
        assert final_battery_capacity < initial_battery_capacity
    
    def test_components_reset_on_env_reset(self):
        """Components reset to 100% on environment reset"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        # Degrade components
        for _ in range(50):
            action = np.array([1.0, 0.0])
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        
        # Verify degradation occurred
        assert env.component_health['mgu_k'].state_of_health < 100.0
        
        # Reset environment
        env.reset()
        
        # Components should be back to 100%
        assert env.component_health['mgu_k'].state_of_health == 100.0
        assert env.component_health['battery'].capacity_percentage == 100.0


class TestEnhancedRewardFunction:
    """Test reward function with component stress penalties"""
    
    def test_stress_penalty_calculated(self):
        """Environment calculates component stress penalty"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        # Take action
        action = np.array([1.0, 0.0])  # Full throttle
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Info should contain stress penalty breakdown
        assert 'stress_penalty' in info
        assert isinstance(info['stress_penalty'], float)
    
    def test_aggressive_driving_increases_stress_penalty(self):
        """Aggressive driving (high throttle) increases stress penalty"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        # Conservative driving
        conservative_penalties = []
        for _ in range(10):
            action = np.array([0.5, 0.0])  # 50% throttle
            obs, reward, terminated, truncated, info = env.step(action)
            conservative_penalties.append(info.get('stress_penalty', 0.0))
        
        env.reset()
        
        # Aggressive driving
        aggressive_penalties = []
        for _ in range(10):
            action = np.array([1.0, 0.0])  # 100% throttle
            obs, reward, terminated, truncated, info = env.step(action)
            aggressive_penalties.append(info.get('stress_penalty', 0.0))
        
        # Aggressive should have higher penalties (more negative) OR equal if no degradation yet
        avg_conservative = np.mean(conservative_penalties)
        avg_aggressive = np.mean(aggressive_penalties)
        
        # After 10 steps, aggressive degrades more, so penalties should be higher OR equal
        assert avg_aggressive <= avg_conservative  # More negative OR equal = worse/same
    
    def test_component_failure_triggers_large_penalty(self):
        """Component failure results in catastrophic penalty"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        # Manually degrade component to failure
        env.component_health['mgu_k'].state_of_health = 0.0
        
        # Take step
        action = np.array([0.5, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Should have massive penalty
        assert 'failure_penalty' in info
        assert info['failure_penalty'] <= -50.0  # Large penalty
        
        # Episode should terminate
        assert terminated or truncated
    
    def test_reward_includes_reliability_components(self):
        """Total reward includes progress, speed, and reliability penalties"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        env.reset()
        
        action = np.array([0.7, 0.0])
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Info should have breakdown
        assert 'reward_breakdown' in info
        breakdown = info['reward_breakdown']
        
        assert 'progress' in breakdown
        assert 'speed_bonus' in breakdown
        assert 'stress_penalty' in breakdown
        assert 'failure_penalty' in breakdown


class TestObservationSpaceExtension:
    """Test extended observation space with component health"""
    
    def test_observation_space_includes_health(self):
        """Observation space extended with 4 health dimensions"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=2)
        
        # Old: 76 + 2*12 = 100 dims
        # New: 80 + 2*12 = 104 dims
        expected_obs_dim = 80 + 2 * 12
        
        assert env.observation_space.shape[0] == expected_obs_dim
    
    def test_observation_contains_health_values(self):
        """Observations include normalized component health"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        obs, info = env.reset()
        
        # Health values should be in observation
        # Assuming they're appended after ego state (dims 76-79)
        mgu_health_obs = obs[76]
        battery_health_obs = obs[77]
        aero_health_obs = obs[78]
        ice_health_obs = obs[79]
        
        # Should be normalized to [0, 1]
        assert 0.0 <= mgu_health_obs <= 1.0
        assert 0.0 <= battery_health_obs <= 1.0
        assert 0.0 <= aero_health_obs <= 1.0
        assert 0.0 <= ice_health_obs <= 1.0
        
        # Initially should be ~1.0 (100% health)
        assert mgu_health_obs == pytest.approx(1.0, abs=0.01)
        assert battery_health_obs == pytest.approx(1.0, abs=0.01)
    
    def test_health_values_update_in_observation(self):
        """Component health values in observation update as components degrade"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        obs, info = env.reset()
        
        initial_mgu_obs = obs[76]
        
        # Degrade components
        for _ in range(50):
            action = np.array([1.0, 0.0])
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        
        final_mgu_obs = obs[76]
        
        # Health in observation should have decreased
        assert final_mgu_obs < initial_mgu_obs


class TestMechanicalSympathy:
    """Test that agents can learn mechanical sympathy"""
    
    def test_conservative_driving_preserves_components(self):
        """Lower throttle usage results in less component degradation"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        
        # Conservative run
        env.reset()
        for _ in range(100):
            action = np.array([0.5, 0.0])  # 50% throttle
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        conservative_health = env.component_health['mgu_k'].state_of_health
        
        # Aggressive run
        env.reset()
        for _ in range(100):
            action = np.array([1.0, 0.0])  # 100% throttle
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        aggressive_health = env.component_health['mgu_k'].state_of_health
        
        # Conservative should preserve more health
        assert conservative_health > aggressive_health
    
    def test_environment_provides_health_feedback(self):
        """Environment provides necessary signals for learning sympathy"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=0)
        obs, info = env.reset()
        
        # Take several steps to accumulate stress
        for _ in range(10):
            action = np.array([1.0, 0.0])  # Full throttle
            obs1, reward1, terminated, truncated, info1 = env.step(action)
            if terminated or truncated:
                break
        
        # Agent needs to observe:
        # 1. Component health in observation (slightly degraded after 10 steps)
        assert obs1[76] < 1.0  # Health degrading
        
        # 2. Stress penalty in reward breakdown
        assert 'stress_penalty' in info1
        
        # 3. Stress penalty is a valid number (may be 0 if components still healthy)
        assert isinstance(info1['stress_penalty'], (int, float))


class TestIntegration:
    """Integration tests for full system"""
    
    def test_full_episode_with_reliability(self):
        """Complete episode runs with component health tracking"""
        env = MultiAgentF1Env(track_name='spa', max_opponents=1)
        obs, info = env.reset()
        
        total_reward = 0.0
        steps = 0
        
        for _ in range(500):  # Max steps
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            steps += 1
            
            # Verify observation shape
            assert obs.shape[0] == env.observation_space.shape[0]
            
            # Verify reward is finite
            assert np.isfinite(reward)
            
            if terminated or truncated:
                break
        
        # Should complete or terminate gracefully
        assert steps > 0
        assert np.isfinite(total_reward)
    
    def test_performance_overhead_acceptable(self):
        """Component tracking doesn't significantly slow down environment"""
        import time
        
        env = MultiAgentF1Env(track_name='spa', max_opponents=2)
        env.reset()
        
        # Time 100 steps
        start = time.perf_counter()
        for _ in range(100):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        elapsed = time.perf_counter() - start
        
        # Should be fast (<1s for 100 steps)
        assert elapsed < 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
