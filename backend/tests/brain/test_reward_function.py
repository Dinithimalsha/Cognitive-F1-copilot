"""
Test the refined reward function for Phase 19.

Validates that:
1. Wheelspin is penalized
2. Energy deployment is rewarded
3. Track limits have stronger penalties
4. Lap completion gives bonus
"""
import pytest
import numpy as np
from src.simulation.environment import F1Environment2026
from src.simulation.models import ControlInputs

class TestPhase19RewardFunction:
    """Validate Phase 19 reward refinements."""
    
    @pytest.fixture
    def env(self):
        return F1Environment2026(normalize_observations=False)
    
    def test_wheelspin_penalty(self, env):
        """High throttle at low speed should be penalized."""
        obs, _ = env.reset(seed=42)
        
        # Low speed + high throttle = wheelspin
        action = np.array([0.0, 1.0, 0.0, -1.0, 0.0])  # Full throttle
        obs, reward_wheelspin, done, truncated, info = env.step(action)
        
        # Compare to moderate throttle
        env.reset(seed=42)
        action_moderate = np.array([0.0, 0.3, 0.0, -1.0, 0.0])
        obs, reward_moderate, done, truncated, info = env.step(action_moderate)
        
        assert reward_wheelspin < reward_moderate, "Wheelspin should be penalized"
        print(f"Wheelspin reward: {reward_wheelspin:.2f}, Moderate reward: {reward_moderate:.2f}")
    
    def test_energy_deployment_reward(self, env):
        """Deploying energy at high speed should be rewarded."""
        obs, _ = env.reset(seed=42)
        
        # Accelerate to high speed first
        for _ in range(500):
            action = np.array([0.0, 0.8, 0.0, -1.0, 1.0])  # Throttle + ERS
            obs, reward, done, truncated, info = env.step(action)
            if done or truncated:
                break
        
        # Now test reward with/without energy deployment
        state_snapshot = env.state.copy()
        
        # With energy deployment
        action_ers = np.array([0.0, 0.5, 0.0, -1.0, 1.0])
        obs, reward_with_ers, done, truncated, info = env.step(action_ers)
        
        # Reset to same state, without ERS
        env.state = state_snapshot.copy()
        action_no_ers = np.array([0.0, 0.5, 0.0, -1.0, 0.0])
        obs, reward_no_ers, done, truncated, info = env.step(action_no_ers)
        
        # Energy deployment should give higher reward (if speed > 50 m/s)
        if np.linalg.norm(state_snapshot.velocity) > 50:
            assert reward_with_ers > reward_no_ers, "Energy deployment at high speed should be rewarded"
            print(f"With ERS: {reward_with_ers:.2f}, Without: {reward_no_ers:.2f}")
    
    def test_track_limit_penalty_increased(self, env):
        """Track limit penalties should be stronger (-50 vs old -10)."""
        obs, _ = env.reset(seed=42)
        
        # Force car off-track by steering hard
        for _ in range(100):
            action = np.array([1.0, 0.5, 0.0, -1.0, 0.0])  # Hard right
            obs, reward, done, truncated, info = env.step(action)
        
        # Check if penalty was applied
        assert env.track_limit_violations > 0, "Should have track limit violations"
        assert reward < -40, f"Track limit penalty should be strong, got {reward:.2f}"
        print(f"Track violations: {env.track_limit_violations}, Last reward: {reward:.2f}")
    
    def test_lap_completion_bonus(self, env):
        """Completing a lap should give +50 bonus."""
        obs, _ = env.reset(seed=42)
        
        # Simulate completing a lap
        env.state.distance_along_track = env.track.total_length * 0.999
        env.track_limit_violations = 0  # Clean lap
        
        # Step forward to trigger lap completion
        action = np.array([0.0, 0.5, 0.0, -1.0, 0.0])
        obs, reward, done, truncated, info = env.step(action)
        
        assert done, "Should terminate on lap completion"
        assert reward > 40, f"Lap completion should give bonus, got {reward:.2f}"
        print(f"Lap completion reward: {reward:.2f}")

if __name__ == "__main__":
    # Create environment directly for manual testing
    test_env = F1Environment2026(normalize_observations=False)
    t = TestPhase19RewardFunction()
    
    print("\n=== Testing Phase 19 Reward Function ===\n")
    
    print("1. Wheelspin Penalty")
    t.test_wheelspin_penalty(test_env)
    
    print("\n2. Energy Deployment Reward")
    t.test_energy_deployment_reward(test_env)
    
    print("\n3. Track Limit Penalty")
    t.test_track_limit_penalty_increased(test_env)
    
    print("\n4. Lap Completion Bonus")
    t.test_lap_completion_bonus(test_env)
    
    print("\n✅ All reward function tests passed!")
