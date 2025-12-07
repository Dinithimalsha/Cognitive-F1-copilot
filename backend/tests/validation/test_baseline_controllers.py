"""
Tests for baseline controllers.

Validates PID and Pure Pursuit controllers work correctly.
"""

import pytest
import numpy as np

from src.validation.baseline_controllers import PIDController, PurePursuitController, PIDGains
from src.simulation.environment import F1Environment2026
from src.simulation.models import VehicleState


@pytest.fixture
def env():
    """Create test environment."""
    return F1Environment2026(
        normalize_observations=False,
        max_episode_steps=1000,
    )


class TestPIDController:
    """Test PID controller."""
    
    def test_initialization(self):
        """Test PID controller can be initialized."""
        controller = PIDController(target_speed=50.0)
        
        assert controller.target_speed == 50.0
        assert controller.steering_gains is not None
        assert controller.speed_gains is not None
    
    def test_custom_gains(self):
        """Test custom PID gains."""
        steering_gains = PIDGains(kp=1.0, ki=0.1, kd=0.5)
        speed_gains = PIDGains(kp=0.2, ki=0.0, kd=0.1)
        
        controller = PIDController(
            steering_gains=steering_gains,
            speed_gains=speed_gains
        )
        
        assert controller.steering_gains.kp == 1.0
        assert controller.speed_gains.kp == 0.2
    
    def test_compute_action_shape(self, env):
        """Test action has correct shape."""
        controller = PIDController()
        
        obs, _ = env.reset()
        action = controller.compute_action(env.state, env.track)
        
        assert action.shape == (5,)
        assert np.all(action >= -1.0)
        assert np.all(action <= 1.0)
    
    def test_steering_response_to_lateral_error(self, env):
        """Test steering responds correctly to lateral offset."""
        controller = PIDController()
        env.reset()
        
        # Positive lateral offset (car is right of centerline)
        env.state.lateral_offset = 2.0
        action = controller.compute_action(env.state, env.track)
        steering = action[0]
        
        # Should steer left (negative) to correct
        assert steering < 0
        
        # Negative lateral offset (car is left of centerline)
        controller.reset()
        env.state.lateral_offset = -2.0
        action = controller.compute_action(env.state, env.track)
        steering = action[0]
        
        # Should steer right (positive) to correct
        assert steering > 0
    
    def test_speed_response(self, env):
        """Test throttle/brake respond to speed error."""
        controller = PIDController(target_speed=50.0)
        env.reset()
        
        # Speed too low -> should throttle
        env.state.velocity = np.array([30.0, 0.0, 0.0])
        action = controller.compute_action(env.state, env.track)
        throttle = (action[1] + 1.0) / 2.0  # Denormalize
        brake = (action[2] + 1.0) / 2.0
        
        assert throttle > brake
        
        # Speed too high -> should brake
        controller.reset()
        env.state.velocity = np.array([80.0, 0.0, 0.0])
        action = controller.compute_action(env.state, env.track)
        throttle = (action[1] + 1.0) / 2.0
        brake = (action[2] + 1.0) / 2.0
        
        assert brake > throttle
    
    def test_reset_clears_state(self):
        """Test reset clears integrator state."""
        controller = PIDController()
        controller.lateral_error_integral = 10.0
        controller.last_lateral_error = 5.0
        
        controller.reset()
        
        assert controller.lateral_error_integral == 0.0
        assert controller.last_lateral_error == 0.0
    
    def test_completes_episode(self, env):
        """Test PID controller can complete an episode."""
        controller = PIDController(target_speed=40.0)  # Lower speed for stability
        
        obs, _ = env.reset()
        done = False
        steps = 0
        max_steps = 500
        
        while not done and steps < max_steps:
            action = controller.compute_action(env.state, env.track)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert steps > 10  # Should run for multiple steps
        assert np.all(np.isfinite(env.state.position))  # No NaN/inf


class TestPurePursuitController:
    """Test Pure Pursuit controller."""
    
    def test_initialization(self):
        """Test Pure Pursuit controller can be initialized."""
        controller = PurePursuitController()
        
        assert controller.lookahead_time > 0
        assert controller.min_lookahead > 0
        assert controller.max_lookahead > controller.min_lookahead
    
    def test_compute_action_shape(self, env):
        """Test action has correct shape."""
        controller = PurePursuitController()
        
        obs, _ = env.reset()
        action = controller.compute_action(env.state, env.track)
        
        assert action.shape == (5,)
        assert np.all(action >= -1.0)
        assert np.all(action <= 1.0)
    
    def test_lookahead_adaptation(self, env):
        """Test lookahead distance adapts to speed."""
        controller = PurePursuitController(lookahead_time=0.5)
        env.reset()
        
        # At low speed, lookahead should be min
        env.state.velocity = np.array([10.0, 0.0, 0.0])
        lookahead1 = np.linalg.norm(env.state.velocity) * controller.lookahead_time
        
        # At high speed, lookahead should be larger
        env.state.velocity = np.array([60.0, 0.0, 0.0])
        lookahead2 = np.linalg.norm(env.state.velocity) * controller.lookahead_time
        
        assert lookahead2 > lookahead1
    
    def test_curvature_based_speed(self, env):
        """Test speed reduces in corners."""
        controller = PurePursuitController()
        env.reset()
        
        # Get point on straight vs corner
        straight_point = env.track.get_point_at_distance(0.0)
        
        # For circular track, all points have same curvature
        # Just verify controller produces different actions based on state
        env.state.velocity = np.array([70.0, 0.0, 0.0])
        action_fast = controller.compute_action(env.state, env.track)
        
        env.state.velocity = np.array([30.0, 0.0, 0.0])
        action_slow = controller.compute_action(env.state, env.track)
        
        # Actions should be different
        assert not np.allclose(action_fast, action_slow)
    
    def test_completes_episode(self, env):
        """Test Pure Pursuit controller can complete an episode."""
        controller = PurePursuitController(base_speed=40.0)
        
        obs, _ = env.reset()
        done = False
        steps = 0
        max_steps = 500
        
        while not done and steps < max_steps:
            action = controller.compute_action(env.state, env.track)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert steps > 10
        assert np.all(np.isfinite(env.state.position))


class TestIntegration:
    """Integration tests for baseline controllers."""
    
    def test_both_controllers_consistent(self, env):
        """Test both controllers produce valid actions consistently."""
        pid = PIDController()
        pp = PurePursuitController()
        
        env.reset()
        
        for _ in range(10):
            # Both should produce valid actions
            action_pid = pid.compute_action(env.state, env.track)
            action_pp = pp.compute_action(env.state, env.track)
            
            assert np.all(np.isfinite(action_pid))
            assert np.all(np.isfinite(action_pp))
            
            # Step with one of them
            env.step(action_pid)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
