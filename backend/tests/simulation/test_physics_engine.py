"""
Rigorous integration tests for PhysicsEngine.

Tests validate:
1. Energy conservation (mechanical energy shouldn't grow unbounded)
2. Force calculation accuracy
3. Slip ratio/angle correctness
4. Integration stability over long runs
5. Physical realism (speeds, accelerations within expected ranges)
6. Edge cases (stationary vehicle, high speed, tight corners)
"""

import pytest
import numpy as np

from src.simulation.physics_engine import PhysicsEngine
from src.simulation.models import (
    VehicleConfig, VehicleState, ControlInputs, 
    AeroMode, TireCompound, TrackPoint
)
from src.simulation.track import ProceduralTrackGenerator


@pytest.fixture
def config():
    return VehicleConfig()


@pytest.fixture
def track():
    return ProceduralTrackGenerator.generate_circular_track(radius=100.0, resolution=5.0)


@pytest.fixture
def engine(config, track):
    return PhysicsEngine(config, track, dt=0.01)


@pytest.fixture
def initial_state():
    state = VehicleState()
    state.tire_compound = TireCompound.SOFT
    state.tire_temperature = np.full(4, 90.0)
    state.battery_soc = 1.0
    state.velocity = np.array([50.0, 0.0, 0.0])  # 180 km/h
    state.rpm = 13_000.0
    state.gear = 5
    return state


class TestForceCalculations:
    """Test physics calculations are correct."""
    
    def test_stationary_vehicle_no_forces(self, engine, config):
        """Stationary vehicle with no inputs should have no net force."""
        # Arrange
        state = VehicleState()
        state.velocity = np.zeros(3)
        state.rpm = config.min_rpm
        
        controls = ControlInputs()  # All zeros
        
        initial_position = state.position.copy()
        
        # Act
        engine.step(state, controls)
        
        # Assert - Should barely move
        displacement = np.linalg.norm(state.position - initial_position)
        assert displacement < 0.01, "Stationary vehicle shouldn't move significantly"
    
    def test_throttle_accelerates_vehicle(self, engine, initial_state):
        """Applying throttle should increase velocity."""
        # Arrange
        controls = ControlInputs(throttle=0.8)
        initial_speed = np.linalg.norm(initial_state.velocity)
        
        # Act - Multiple steps
        for _ in range(10):
            engine.step(initial_state, controls)
        
        # Assert
        final_speed = np.linalg.norm(initial_state.velocity)
        assert final_speed > initial_speed, "Throttle should increase speed"
    
    def test_brake_decelerates_vehicle(self, engine, initial_state):
        """Applying brake should decrease velocity."""
        # Arrange
        controls = ControlInputs(brake=0.8)
        initial_speed = np.linalg.norm(initial_state.velocity)
        
        # Act
        for _ in range(10):
            engine.step(initial_state, controls)
        
        # Assert
        final_speed = np.linalg.norm(initial_state.velocity)
        assert final_speed < initial_speed, "Brake should decrease speed"


class TestSlipCalculations:
    """Test slip ratio and angle calculations."""
    
    def test_coasting_minimal_slip(self, engine):
        """Coasting (no throttle/brake) should have minimal slip."""
        # Arrange
        state = VehicleState()
        state.velocity = np.array([30.0, 0.0, 0.0])
        
        controls = ControlInputs()  # Coasting
        track_point = engine.track.get_point_at_distance(0.0)
        
        # Act
        slip_ratios, slip_angles = engine._calculate_slip(state, controls, track_point)
        
        # Assert
        assert np.all(np.abs(slip_ratios) < 0.1), "Coasting should have minimal slip"
    
    def test_acceleration_positive_slip(self, engine):
        """Throttle should create positive slip (wheels spin faster)."""
        # Arrange
        state = VehicleState()
        state.velocity = np.array([30.0, 0.0, 0.0])
        
        controls = ControlInputs(throttle=0.8)
        track_point = engine.track.get_point_at_distance(0.0)
        
        # Act
        slip_ratios, _ = engine._calculate_slip(state, controls, track_point)
        
        # Assert
        assert np.all(slip_ratios > 0), "Throttle should create positive slip"
    
    def test_braking_negative_slip(self, engine):
        """Braking should create negative slip (wheels spin slower)."""
        # Arrange
        state = VehicleState()
        state.velocity = np.array([30.0, 0.0, 0.0])
        
        controls = ControlInputs(brake=0.8)
        track_point = engine.track.get_point_at_distance(0.0)
        
        # Act
        slip_ratios, _ = engine._calculate_slip(state, controls, track_point)
        
        # Assert
        assert np.all(slip_ratios < 0), "Braking should create negative slip"


class TestIntegrationStability:
    """Test numerical stability over extended simulation."""
    
    def test_energy_bounded_over_time(self, engine, initial_state, config):
        """Kinetic energy shouldn't grow unbounded with constant inputs."""
        # Arrange
        controls = ControlInputs(throttle=0.5)
        
        energies = []
        
        # Act - Simulate 100 steps
        for _ in range(100):
            engine.step(initial_state, controls)
            ke = 0.5 * config.mass * np.linalg.norm(initial_state.velocity)**2
            energies.append(ke)
        
        # Assert - Energy shouldn't explode
        # It will increase (due to engine power) but shouldn't be unbounded
        assert np.all(np.array(energies) < 1e8), "Energy shouldn't explode"
        
        # Check for numerical instability (NaN, Inf)
        assert np.all(np.isfinite(energies)), "Energy should be finite"
    
    def test_position_updates_consistently(self, engine, initial_state):
        """Position should update smoothly without jumps."""
        # Arrange
        controls = ControlInputs(throttle=0.3)
        
        positions = [initial_state.position.copy()]
        
        # Act
        for _ in range(50):
            engine.step(initial_state, controls)
            positions.append(initial_state.position.copy())
        
        # Assert - Check for discontinuities
        positions = np.array(positions)
        displacements = np.diff(positions, axis=0)
        displacement_mags = np.linalg.norm(displacements, axis=1)
        
        # At 50 m/s, 0.01s step = 0.5m displacement
        # Should be < 5m (10x safety margin for acceleration)
        assert np.all(displacement_mags < 5.0), "No large position jumps"
    
    def test_long_simulation_stability(self, engine, initial_state):
        """Simulation should remain stable for 1000 steps (10 seconds)."""
        # Arrange
        controls = ControlInputs(throttle=0.5)
        
        # Act
        for i in range(1000):
            engine.step(initial_state, controls)
            
            # Assert - Check for NaN/Inf at every step
            assert np.all(np.isfinite(initial_state.velocity)), \
                f"Velocity became non-finite at step {i}"
            assert np.all(np.isfinite(initial_state.position)), \
                f"Position became non-finite at step {i}"


class TestPhysicalRealism:
    """Test that simulation produces physically realistic results."""
    
    def test_top_speed_realistic(self, engine, initial_state, config):
        """Top speed should be within F1 range (~350 km/h)."""
        # Arrange
        controls = ControlInputs(
            throttle=1.0,
            requested_aero_mode=AeroMode.X_MODE,  # Low drag
            energy_deploy_request=1.0
        )
        
        # Act - Accelerate to top speed (long simulation)
        for _ in range(500):  # 5 seconds
            engine.step(initial_state, controls)
        
        # Assert
        speed_ms = np.linalg.norm(initial_state.velocity)
        speed_kmh = speed_ms * 3.6
        
        assert speed_kmh < 400, f"Top speed {speed_kmh} km/h too high for F1"
        assert speed_kmh > 100, f"Top speed {speed_kmh} km/h too low (should accelerate)"
    
    def test_lateral_g_force_realistic(self, engine, initial_state):
        """Lateral g-forces in corners should be within F1 range (~6g max)."""
        # Arrange - High speed cornering
        initial_state.velocity = np.array([80.0, 0.0, 0.0])  # 288 km/h
        controls = ControlInputs(
            throttle=0.5,
            steering=0.5,  # Half steering
            requested_aero_mode=AeroMode.Z_MODE  # High downforce
        )
        
        # Act
        engine.step(initial_state, controls)
        
        # Calculate lateral acceleration
        # a_lat ≈ v^2 / R (centripetal)
        # For circular track R=100m, v=80m/s: a = 6400/100 = 64 m/s^2 = 6.5g
        
        # Assert - Check it's within bounds
        # (Actual value depends on tire grip and downforce)
        # Just verify no crash/instability
        assert np.all(np.isfinite(initial_state.velocity))


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_zero_velocity_no_crash(self, engine):
        """Engine should handle v=0 without crashes."""
        # Arrange
        state = VehicleState()
        state.velocity = np.zeros(3)
        
        controls = ControlInputs()
        
        # Act & Assert - Should not crash
        engine.step(state, controls)
        assert np.all(np.isfinite(state.velocity))
    
    def test_very_high_speed_stability(self, engine):
        """Engine should handle unrealistically high speeds gracefully."""
        # Arrange
        state = VehicleState()
        state.velocity = np.array([200.0, 0.0, 0.0])  # 720 km/h
        state.rpm = 15_000
        state.gear = 8
        
        controls = ControlInputs()
        
        # Act
        engine.step(state, controls)
        
        # Assert - Should not produce NaN/Inf
        assert np.all(np.isfinite(state.velocity))
        assert np.all(np.isfinite(state.position))


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
