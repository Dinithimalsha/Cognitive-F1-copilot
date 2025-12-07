import pytest
import numpy as np
from src.simulation.powertrain import PowertrainModel
from src.simulation.models import VehicleConfig, VehicleState, ControlInputs

def test_rev_limiter_hard_cut():
    """Verify that torque is cut when RPM exceeds max_rpm."""
    config = VehicleConfig()
    powertrain = PowertrainModel(config)
    
    # Case 1: Normal Operation (Below Limit)
    rpm_normal = 12000.0
    torque_normal = powertrain._calculate_ice_torque(rpm_normal, throttle=1.0)
    assert torque_normal > 0, "Torque should be positive below limit"
    
    # Case 2: At Limit
    rpm_limit = config.max_rpm # 15000
    torque_limit = powertrain._calculate_ice_torque(rpm_limit, throttle=1.0)
    assert torque_limit > 0, "Torque should be positive at limit"
    
    # Case 3: Above Limit (Rev Limiter Active)
    rpm_above = config.max_rpm + 100.0
    torque_cut = powertrain._calculate_ice_torque(rpm_above, throttle=1.0)
    
    # Expect negative torque (engine braking) or zero
    assert torque_cut <= 0, f"Rev limiter failed! Torque {torque_cut} should be <= 0"
    assert torque_cut == -50.0, "Expected specific engine braking value"

def test_gear_selection_at_limit():
    """Verify gear selection logic handles high RPM."""
    config = VehicleConfig()
    powertrain = PowertrainModel(config)
    
    # If we are at high RPM in 1st gear, should we shift?
    # Logic is stateless, based on velocity.
    # 1st gear ratio = 3.5. Final drive = 6.0. Total = 21.0.
    # Wheel RPM = Engine RPM / 21.0
    # Max Engine RPM = 15000 -> Max Wheel RPM = 714.
    # Max Speed = 714 * 2 * pi * 0.34 / 60 = 25.4 m/s = 91 km/h.
    
    # So at 100 km/h (27.7 m/s), 1st gear would require:
    # Wheel RPM = 27.7 / (2*pi*0.34) * 60 = 778.
    # Engine RPM = 778 * 21 = 16338.
    # This is > 15000.
    
    # Check if select_optimal_gear recommends shifting up at this speed.
    velocity = 27.7 # 100 km/h
    best_gear = powertrain.select_optimal_gear(velocity, rpm=16000, throttle=1.0)
    
    assert best_gear > 1, f"Should shift out of 1st gear at 100km/h. Got {best_gear}"
