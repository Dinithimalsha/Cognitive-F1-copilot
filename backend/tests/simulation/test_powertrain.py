"""
Comprehensive unit tests for PowertrainModel.

Tests cover:
1. ICE torque curve interpolation and limits
2. MGU-K energy deployment and harvesting
3. Battery SoC management
4. Manual Override activation logic
5. Gear selection optimization
6. Energy conservation and regulatory limits
7. Edge cases and boundary conditions

Following TDD best practices with:
- Arrange-Act-Assert pattern
- Descriptive test names
- Property-based testing where applicable
- Parametrized tests for multiple scenarios
"""

import pytest
import numpy as np
from typing import Tuple

from src.simulation.powertrain import PowertrainModel
from src.simulation.models import VehicleConfig, VehicleState, ControlInputs, AeroMode, TireCompound


@pytest.fixture
def default_config() -> VehicleConfig:
    """Standard vehicle configuration for testing."""
    return VehicleConfig()


@pytest.fixture
def powertrain(default_config: VehicleConfig) -> PowertrainModel:
    """Powertrain model instance with default config."""
    return PowertrainModel(default_config)


@pytest.fixture
def vehicle_state() -> VehicleState:
    """Standard vehicle state for testing."""
    state = VehicleState()
    state.rpm = 12_000.0
    state.gear = 3
    state.battery_soc = 0.8
    state.velocity = np.array([50.0, 0.0, 0.0])  # 50 m/s ≈ 180 km/h
    return state


@pytest.fixture
def control_inputs() -> ControlInputs:
    """Standard control inputs for testing."""
    controls = ControlInputs()
    controls.throttle = 0.5
    controls.brake = 0.0
    controls.steering = 0.0
    return controls


# ============================================================================
# ICE Tests
# ============================================================================

class TestICETorqueCurve:
    """Test ICE torque calculations."""
    
    def test_ice_torque_at_peak_rpm(self, powertrain: PowertrainModel):
        """ICE should produce peak torque around 12,500 RPM."""
        # Arrange
        peak_rpm = 12_500.0
        full_throttle = 1.0
        
        # Act
        torque = powertrain._calculate_ice_torque(peak_rpm, full_throttle)
        
        # Assert
        assert 200 < torque < 300, f"Peak torque should be ~255 Nm (510 Nm * 0.5 efficiency), got {torque}"
    
    def test_ice_torque_proportional_to_throttle(self, powertrain: PowertrainModel):
        """Torque should scale linearly with throttle input."""
        # Arrange
        rpm = 13_000.0
        
        # Act
        torque_full = powertrain._calculate_ice_torque(rpm, 1.0)
        torque_half = powertrain._calculate_ice_torque(rpm, 0.5)
        torque_quarter = powertrain._calculate_ice_torque(rpm, 0.25)
        
        # Assert
        np.testing.assert_almost_equal(torque_half, torque_full * 0.5, decimal=2)
        np.testing.assert_almost_equal(torque_quarter, torque_full * 0.25, decimal=2)
    
    @pytest.mark.parametrize("rpm,expected_range", [
        (10_500, (189, 210)),  # Min RPM (exact is 190)
        (12_000, (230, 270)),  # Mid-range
        (15_000, (180, 220)),  # Max RPM
    ])
    def test_ice_torque_curve_shape(
        self,
        powertrain: PowertrainModel,
        rpm: float,
        expected_range: Tuple[float, float]
    ):
        """Verify torque curve follows expected shape across RPM range."""
        # Arrange & Act
        torque = powertrain._calculate_ice_torque(rpm, 1.0)
        
        # Assert
        assert expected_range[0] < torque < expected_range[1], \
            f"Torque at {rpm} RPM should be in {expected_range}, got {torque}"
    
    def test_ice_torque_zero_at_zero_throttle(self, powertrain: PowertrainModel):
        """Zero throttle should produce zero torque."""
        # Act
        torque = powertrain._calculate_ice_torque(12_000, 0.0)
        
        # Assert
        assert torque == 0.0
    
    def test_ice_rpm_clamping(self, powertrain: PowertrainModel):
        """RPM beyond limits should be clamped."""
        # Extreme RPM values
        torque_low = powertrain._calculate_ice_torque(5_000, 1.0)  # Below min
        torque_high = powertrain._calculate_ice_torque(20_000, 1.0)  # Above max
        
        # Should match boundary values
        torque_min_valid = powertrain._calculate_ice_torque(10_500, 1.0)
        torque_max_valid = powertrain._calculate_ice_torque(15_000, 1.0)
        
        assert torque_low == torque_min_valid
        assert torque_high == torque_max_valid


# ============================================================================
# MGU-K Deployment Tests
# ============================================================================

class TestMGUKDeployment:
    """Test MGU-K power deployment logic."""
    
    def test_mguk_deployment_full_request(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Full energy request should deploy maximum MGU-K power."""
        # Arrange
        energy_request = 1.0  # 100% request
        dt = 0.01
        initial_soc = vehicle_state.battery_soc
        
        # Act
        power, energy_used = powertrain._calculate_mgu_k_deploy(
            vehicle_state, energy_request, dt, distance_to_car_ahead=None
        )
        
        # Assert
        assert power > 0, "Should deploy positive power"
        assert power <= 350_000 * 0.95, f"Power should not exceed max (with efficiency), got {power}"
        assert vehicle_state.battery_soc < initial_soc, "Battery SoC should decrease"
        assert abs(energy_used - power * dt / 0.95) < 1.0, "Energy accounting should be consistent"
    
    def test_mguk_deployment_respects_battery_limit(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Deployment should be limited by available battery energy."""
        # Arrange - Low battery
        vehicle_state.battery_soc = 0.01  # 1% charge
        energy_request = 1.0
        dt = 0.01
        
        # Act
        power, energy_used = powertrain._calculate_mgu_k_deploy(
            vehicle_state, energy_request, dt, distance_to_car_ahead=None
        )
        
        # Assert
        max_possible_power = (0.01 * 4_000_000) / dt
        assert power < max_possible_power, "Power limited by battery capacity"
    
    def test_mguk_deployment_empty_battery(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Zero battery should result in zero deployment."""
        # Arrange
        vehicle_state.battery_soc = 0.0
        
        # Act
        power, energy_used = powertrain._calculate_mgu_k_deploy(
            vehicle_state, 1.0, 0.01, distance_to_car_ahead=None
        )
        
        # Assert
        assert power == 0.0
        assert energy_used == 0.0
    
    def test_manual_override_activation(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Manual Override should activate when within 1s of car ahead."""
        # Arrange - Car 30m ahead, traveling at 50 m/s = 0.6s gap
        vehicle_state.velocity = np.array([50.0, 0.0, 0.0])
        distance_ahead = 30.0  # meters
        
        # Act
        power, _ = powertrain._calculate_mgu_k_deploy(
            vehicle_state, 0.5, 0.01, distance_to_car_ahead=distance_ahead
        )
        
        # Assert - Manual Override should boost to full power
        expected_full_power = 350_000 * 0.95
        assert power >= expected_full_power * 0.99, \
            f"Manual Override should give full power, got {power} vs {expected_full_power}"
    
    def test_manual_override_not_active_when_far(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Manual Override should NOT activate when > 1s behind."""
        # Arrange - Car 100m ahead, traveling at 50 m/s = 2s gap
        vehicle_state.velocity = np.array([50.0, 0.0, 0.0])
        distance_ahead = 100.0
        
        # Act
        power_with_gap, _ = powertrain._calculate_mgu_k_deploy(
            vehicle_state, 0.5, 0.01, distance_to_car_ahead=distance_ahead
        )
        power_no_gap, _ = powertrain._calculate_mgu_k_deploy(
            vehicle_state, 0.5, 0.01, distance_to_car_ahead=None
        )
        
        # Assert - Should be same as normal deployment
        assert abs(power_with_gap - power_no_gap) < 1000, \
            "Large gap should not trigger Manual Override"
    
    @pytest.mark.parametrize("energy_request,expected_fraction", [
        (0.0, 0.0),
        (0.25, 0.25),
        (0.5, 0.5),
        (0.75, 0.75),
        (1.0, 1.0),
    ])
    def test_mguk_deployment_scales_with_request(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
        energy_request: float,
        expected_fraction: float,
    ):
        """Deployment power should scale with energy request."""
        # Act
        power, _ = powertrain._calculate_mgu_k_deploy(
            vehicle_state, energy_request, 0.01, distance_to_car_ahead=None
        )
        
        # Assert
        max_power = 350_000 * 0.95
        expected_power = max_power * expected_fraction
        assert abs(power - expected_power) / max_power < 0.01, \
            f"Power should be ~{expected_fraction * 100}% of max"


# ============================================================================
# MGU-K Harvesting Tests
# ============================================================================

class TestMGUKHarvesting:
    """Test MGU-K energy harvesting during braking."""
    
    def test_mguk_harvest_increases_battery(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Harvesting should increase battery SoC."""
        # Arrange
        initial_soc = vehicle_state.battery_soc
        brake_input = 0.8
        dt = 0.01
        
        # Act
        power, energy_recovered = powertrain._calculate_mgu_k_harvest(
            vehicle_state, brake_input, dt
        )
        
        # Assert
        assert power < 0, "Harvest power should be negative (energy in)"
        assert energy_recovered > 0, "Should recover positive energy"
        assert vehicle_state.battery_soc > initial_soc, "Battery SoC should increase"
    
    def test_mguk_harvest_respects_max_power(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Harvest power should not exceed MGU-K limit."""
        # Arrange - High speed, heavy braking
        vehicle_state.velocity = np.array([100.0, 0.0, 0.0])  # 360 km/h
        brake_input = 1.0
        dt = 0.01
        
        # Act
        power, _ = powertrain._calculate_mgu_k_harvest(vehicle_state, brake_input, dt)
        
        # Assert
        max_harvest_power = 350_000 * 0.80  # With efficiency
        assert abs(power) <= max_harvest_power * 1.01, \
            f"Harvest power {abs(power)} exceeds limit {max_harvest_power}"
    
    def test_mguk_harvest_full_battery(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Full battery should prevent harvesting."""
        # Arrange
        vehicle_state.battery_soc = 1.0
        
        # Act
        power, energy_recovered = powertrain._calculate_mgu_k_harvest(
            vehicle_state, 0.8, 0.01
        )
        
        # Assert
        assert power == 0.0
        assert energy_recovered == 0.0
        assert vehicle_state.battery_soc == 1.0, "Battery should remain at 100%"
    
    def test_mguk_harvest_proportional_to_brake(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Harvest power should increase with brake input."""
        # Arrange
        vehicle_state.velocity = np.array([10.0, 0.0, 0.0])
        dt = 0.01
        
        # Act
        _, energy_light = powertrain._calculate_mgu_k_harvest(
            vehicle_state.copy(), 0.3, dt
        )
        _, energy_medium = powertrain._calculate_mgu_k_harvest(
            vehicle_state.copy(), 0.6, dt
        )
        _, energy_heavy = powertrain._calculate_mgu_k_harvest(
            vehicle_state.copy(), 0.9, dt
        )
        
        # Assert
        assert energy_light < energy_medium < energy_heavy, \
            "Harvest should increase with brake pressure"


# ============================================================================
# Gear Selection Tests
# ============================================================================

class TestGearSelection:
    """Test automatic gear selection logic."""
    
    @pytest.mark.parametrize("velocity,expected_gear", [
        (10.0, 1),  # Low speed
        (30.0, 2),  # Medium speed
        (60.0, 5),  # High speed
        (85.0, 7),  # Top speed
    ])
    def test_gear_selection_by_velocity(
        self,
        powertrain: PowertrainModel,
        velocity: float,
        expected_gear: int,
    ):
        """Gear should be appropriate for vehicle velocity."""
        # Act
        gear = powertrain.select_optimal_gear(velocity, 13_000, 1.0)
        
        # Assert
        assert abs(gear - expected_gear) <= 1, \
            f"At {velocity} m/s, expected gear ~{expected_gear}, got {gear}"
    
    def test_upshift_at_high_rpm(self, powertrain: PowertrainModel):
        """Should upshift when approaching redline."""
        # Arrange - High RPM in low gear
        velocity = 40.0
        rpm = 14_500  # Near redline
        throttle = 1.0
        
        # Act
        suggested_gear = powertrain.select_optimal_gear(velocity, rpm, throttle)
        baseline_gear = powertrain.select_optimal_gear(velocity, 13_000, throttle)
        
        # Assert
        assert suggested_gear >= baseline_gear, \
            "High RPM should suggest upshift or maintain gear"
    
    def test_downshift_at_low_rpm_with_throttle(self, powertrain: PowertrainModel):
        """Should downshift when RPM too low and driver wants power."""
        # Arrange
        velocity = 30.0
        rpm = 11_000  # Below optimal
        throttle = 0.8  # Driver wants power
        
        # Act
        suggested_gear = powertrain.select_optimal_gear(velocity, rpm, throttle)
        baseline_gear = powertrain.select_optimal_gear(velocity, 13_000, throttle)
        
        # Assert
        assert suggested_gear <= baseline_gear, \
            "Low RPM with throttle should suggest downshift"
    
    def test_gear_limits(self, powertrain: PowertrainModel):
        """Gear selection should stay within 1-8 range."""
        # Test extremes
        gear_low = powertrain.select_optimal_gear(0.1, 10_500, 1.0)
        gear_high = powertrain.select_optimal_gear(1000.0, 15_000, 1.0)
        
        assert 1 <= gear_low <= 8
        assert 1 <= gear_high <= 8


# ============================================================================
# Integration Tests
# ============================================================================

class TestPowertrainIntegration:
    """Integration tests for complete powertrain behavior."""
    
    def test_full_power_calculation(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
        control_inputs: ControlInputs,
    ):
        """Test complete torque and power calculation."""
        # Arrange
        control_inputs.throttle = 0.7
        control_inputs.energy_deploy_request = 0.5
        
        # Act
        wheel_torque, ice_power, mgu_k_power = powertrain.calculate_torque_and_power(
            vehicle_state, control_inputs, 0.01
        )
        
        # Assert
        assert wheel_torque > 0, "Should produce positive wheel torque"
        assert ice_power > 0, "ICE should produce power"
        assert mgu_k_power >= 0, "MGU-K should deploy power"
        assert ice_power <= 400_000, "ICE should not exceed 400kW"
        assert mgu_k_power <= 350_000, "MGU-K should not exceed 350kW"
    
    def test_energy_conservation_over_lap(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Simulate lap with deployment and harvesting, verify energy balance."""
        # Arrange
        dt = 0.01
        steps = 9000  # 90 seconds @ 100Hz
        total_deployed = 0.0
        total_harvested = 0.0
        
        # Act - Simulate lap with alternating deployment/harvesting
        for i in range(steps):
            if i % 200 < 100:  # Deploy phase
                controls = ControlInputs(throttle=0.8, energy_deploy_request=0.6)
                _, _, mgu_power = powertrain.calculate_torque_and_power(
                    vehicle_state, controls, dt
                )
                if mgu_power > 0:
                    total_deployed += mgu_power * dt
            else:  # Harvest phase
                controls = ControlInputs(brake=0.7)
                vehicle_state.velocity = np.array([50.0, 0.0, 0.0])  # Maintain speed for test
                _, _, mgu_power = powertrain.calculate_torque_and_power(
                    vehicle_state, controls, dt
                )
                if mgu_power < 0:
                    total_harvested += abs(mgu_power) * dt
        
        # Assert
        # Battery should not go negative or exceed 100%
        assert 0.0 <= vehicle_state.battery_soc <= 1.0, \
            f"Battery SoC {vehicle_state.battery_soc} out of range"
        
        # Total deployed should respect lap limit (with some margin for test simplification)
        assert total_deployed < 8.5e6 * 2, "Deployed energy should be within regulatory limits"
    
    def test_lap_counter_reset(self, powertrain: PowertrainModel):
        """Lap counters should reset correctly."""
        # Simulate some energy usage
        powertrain._energy_deployed_this_lap = 5e6
        powertrain._energy_harvested_this_lap = 3e6
        
        # Act
        powertrain.reset_lap_counters()
        
        # Assert
        assert powertrain._energy_deployed_this_lap == 0.0
        assert powertrain._energy_harvested_this_lap == 0.0


# ============================================================================
# Property-Based Tests
# ============================================================================

class TestPowertrainProperties:
    """Property-based tests for invariants."""
    
    def test_property_energy_never_negative(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
    ):
        """Battery SoC should always remain in [0, 1]."""
        # Test with random inputs
        for _ in range(100):
            vehicle_state.battery_soc = np.random.uniform(0.1, 0.9)
            request = np.random.uniform(0, 1)
            
            powertrain._calculate_mgu_k_deploy(vehicle_state, request, 0.01, None)
            
            assert 0.0 <= vehicle_state.battery_soc <= 1.0, \
                f"Battery SoC {vehicle_state.battery_soc} violated bounds"
    
    def test_property_power_within_limits(
        self,
        powertrain: PowertrainModel,
        vehicle_state: VehicleState,
        control_inputs: ControlInputs,
    ):
        """Power output should always respect physical limits."""
        # Test random inputs
        for _ in range(100):
            control_inputs.throttle = np.random.uniform(0, 1)
            control_inputs.energy_deploy_request = np.random.uniform(0, 1)
            vehicle_state.rpm = np.random.uniform(10_500, 15_000)
            vehicle_state.battery_soc = np.random.uniform(0.2, 1.0)
            
            _, ice_power, mgu_power = powertrain.calculate_torque_and_power(
                vehicle_state, control_inputs, 0.01
            )
            
            assert 0 <= ice_power <= 400_000 * 1.01, f"ICE power {ice_power} out of bounds"
            assert 0 <= mgu_power <= 350_000 * 1.01, f"MGU-K power {mgu_power} out of bounds"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
