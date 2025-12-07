"""
Unit Tests for Safety Monitor.
"""

import pytest
import numpy as np
from src.safety.safety_monitor import SafetyMonitor, SafetyConfig

def test_steering_rate_limit():
    """Test that steering changes are clamped."""
    config = SafetyConfig(max_steering_rate=10.0) # 10 units/sec
    monitor = SafetyMonitor(config)
    
    # Initial state: 0 steering
    
    # Proposed action: Jump to 1.0 instantly
    # dt = 0.016s (60Hz)
    # Max change = 10 * 0.016 = 0.16
    
    action = np.array([1.0, 0.5, 0.0])
    telemetry = {}
    dt = 0.016
    
    safe_action, overridden, reason = monitor.validate_action(action, telemetry, dt)
    
    assert overridden is True
    assert "Steering Rate Limit" in reason
    assert safe_action[0] < 1.0
    assert np.isclose(safe_action[0], 0.16)

def test_off_track_throttle_limit():
    """Test throttle limiting when off-track."""
    config = SafetyConfig(max_throttle_off_track=0.3)
    monitor = SafetyMonitor(config)
    
    # Proposed: Full throttle
    action = np.array([0.0, 1.0, 0.0])
    
    # Telemetry: Off track (track_pos = 1.5)
    # Obs index 6 is track_pos
    obs = [0.0] * 10
    obs[6] = 1.5
    telemetry = {"observation": obs}
    
    safe_action, overridden, reason = monitor.validate_action(action, telemetry, dt=0.016)
    
    assert overridden is True
    assert "Off-Track Throttle Limit" in reason
    assert safe_action[1] == 0.3

def test_safe_action_pass_through():
    """Test that safe actions are not modified."""
    monitor = SafetyMonitor()
    
    action = np.array([0.01, 0.5, 0.0]) # Small steering change
    obs = [0.0] * 10 # On track
    telemetry = {"observation": obs}
    
    safe_action, overridden, reason = monitor.validate_action(action, telemetry, dt=0.016)
    
    assert overridden is False
    assert np.array_equal(safe_action, action)
