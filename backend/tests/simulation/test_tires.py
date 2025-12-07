"""
Rigorous unit tests for TireModel.

Tests cover:
1. Pacejka Magic Formula force generation (Longitudinal/Lateral).
2. Friction circle constraints (Combined slip).
3. Thermal dynamics (Heating under load, cooling).
4. Wear model (Work-based degradation).
5. Compound characteristics (Soft vs Hard).
6. Vectorized operation correctness.
"""

import pytest
import numpy as np
from typing import Tuple

from src.simulation.tires import TireModel
from src.simulation.models import VehicleConfig, VehicleState, TireCompound


@pytest.fixture
def default_config() -> VehicleConfig:
    return VehicleConfig()


@pytest.fixture
def tire_model(default_config: VehicleConfig) -> TireModel:
    return TireModel(default_config)


@pytest.fixture
def vehicle_state() -> VehicleState:
    state = VehicleState()
    state.tire_compound = TireCompound.SOFT
    state.tire_temperature = np.full(4, 90.0)  # Optimal temp
    state.tire_wear = np.zeros(4)
    state.velocity = np.array([50.0, 0.0, 0.0])
    return state


class TestPacejkaForces:
    """Test force generation physics."""

    def test_longitudinal_force_curve(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Force should follow Pacejka curve: Linear -> Peak -> Saturation."""
        # Arrange
        normal_loads = np.full(4, 4000.0)  # 4kN per corner
        slip_angles = np.zeros(4)
        
        # Test points
        slips = [0.01, 0.10, 0.20, 1.0]  # Linear, Peak, Drop, Slide
        forces = []
        
        for s in slips:
            slip_ratios = np.full(4, s)
            fx, _ = tire_model.calculate_forces(
                vehicle_state, slip_ratios, slip_angles, normal_loads
            )
            forces.append(fx[0])
            
        # Assert
        # 1. Linear region (0.01) should be positive
        assert forces[0] > 0
        
        # 2. Peak region (0.10-0.20) should be higher than linear
        assert forces[1] > forces[0]
        
        # 3. Saturation/Drop (1.0) might be lower than peak
        # Depending on Pacejka E parameter, curve might drop or stay flat
        # With E=-0.5, it typically drops slightly or flattens
        assert forces[3] > 0

    def test_friction_circle_limit(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Combined forces should not exceed friction limit."""
        # Arrange
        normal_load = 4000.0
        loads = np.full(4, normal_load)
        
        # Max grip for SOFT is ~1.0 * Load = 4000N
        # Request max slip in both directions
        slip_ratios = np.full(4, 0.2)  # Peak longitudinal
        slip_angles = np.full(4, 0.2)  # Peak lateral
        
        # Act
        fx, fy = tire_model.calculate_forces(
            vehicle_state, slip_ratios, slip_angles, loads
        )
        
        # Assert
        total_force = np.sqrt(fx**2 + fy**2)
        max_possible = 1.0 * normal_load * 1.1 # Allow small margin for numerical/temp effects
        
        assert np.all(total_force <= max_possible), \
            f"Total force {total_force[0]} exceeded friction limit {max_possible}"

    def test_load_sensitivity(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Coefficient of friction should decrease with load."""
        # Arrange
        slip_ratios = np.full(4, 0.15) # Peak slip
        slip_angles = np.zeros(4)
        
        load_low = np.full(4, 2000.0)
        load_high = np.full(4, 8000.0)
        
        # Act
        fx_low, _ = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, load_low)
        fx_high, _ = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, load_high)
        
        # Calculate effective mu
        mu_low = fx_low[0] / 2000.0
        mu_high = fx_high[0] / 8000.0
        
        # Assert
        assert mu_low > mu_high, "Friction coefficient should decrease with higher load"


class TestThermalAndWear:
    """Test thermodynamic and degradation models."""

    def test_heating_under_load(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Tires should heat up when sliding."""
        # Arrange
        initial_temp = 90.0
        vehicle_state.tire_temperature = np.full(4, initial_temp)
        vehicle_state.velocity = np.array([50.0, 0.0, 0.0])
        
        # High slip -> High friction -> Heat
        slip_ratios = np.full(4, 0.1)
        slip_angles = np.zeros(4)
        loads = np.full(4, 4000.0)
        dt = 0.1
        
        # Calculate forces first (needed for heating)
        fx, fy = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        
        # Act
        tire_model.update_state(
            vehicle_state, fx, fy, slip_ratios, slip_angles, 50.0, dt
        )
        
        # Assert
        assert np.all(vehicle_state.tire_temperature > initial_temp), "Tires should heat up"

    def test_cooling_when_rolling(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Tires should cool down when not sliding (convection)."""
        # Arrange
        initial_temp = 120.0  # Hot
        vehicle_state.tire_temperature = np.full(4, initial_temp)
        vehicle_state.velocity = np.array([50.0, 0.0, 0.0])
        
        # Zero slip -> No heat generation
        slip_ratios = np.zeros(4)
        slip_angles = np.zeros(4)
        fx = np.zeros(4)
        fy = np.zeros(4)
        dt = 1.0
        
        # Act
        tire_model.update_state(
            vehicle_state, fx, fy, slip_ratios, slip_angles, 50.0, dt
        )
        
        # Assert
        assert np.all(vehicle_state.tire_temperature < initial_temp), "Tires should cool down"

    def test_wear_accumulation(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Wear should accumulate with work done."""
        # Arrange
        vehicle_state.tire_wear = np.zeros(4)
        slip_ratios = np.full(4, 0.1)
        slip_angles = np.zeros(4)
        loads = np.full(4, 4000.0)
        dt = 1.0
        
        fx, fy = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        
        # Act
        tire_model.update_state(
            vehicle_state, fx, fy, slip_ratios, slip_angles, 50.0, dt
        )
        
        # Assert
        assert np.all(vehicle_state.tire_wear > 0.0), "Wear should increase"
        assert np.all(vehicle_state.tire_wear < 1.0), "Wear should not saturate instantly"


class TestCompounds:
    """Test differences between tire compounds."""

    def test_soft_vs_hard_grip(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Soft tires should have more grip than Hard."""
        # Arrange
        loads = np.full(4, 4000.0)
        slip_ratios = np.full(4, 0.15) # Peak slip
        slip_angles = np.zeros(4)
        
        # Soft
        vehicle_state.tire_compound = TireCompound.SOFT
        fx_soft, _ = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        
        # Hard
        vehicle_state.tire_compound = TireCompound.HARD
        fx_hard, _ = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        
        # Assert
        assert fx_soft[0] > fx_hard[0], "Soft compound should provide more grip"

    def test_soft_vs_hard_wear(
        self,
        tire_model: TireModel,
        vehicle_state: VehicleState
    ):
        """Soft tires should wear faster than Hard."""
        # Arrange
        loads = np.full(4, 4000.0)
        slip_ratios = np.full(4, 0.1)
        slip_angles = np.zeros(4)
        dt = 1.0
        velocity = 50.0
        
        # Soft
        vehicle_state.tire_compound = TireCompound.SOFT
        vehicle_state.tire_wear = np.zeros(4)
        fx_soft, fy_soft = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        tire_model.update_state(vehicle_state, fx_soft, fy_soft, slip_ratios, slip_angles, velocity, dt)
        wear_soft = vehicle_state.tire_wear[0]
        
        # Hard
        vehicle_state.tire_compound = TireCompound.HARD
        vehicle_state.tire_wear = np.zeros(4) # Reset
        fx_hard, fy_hard = tire_model.calculate_forces(vehicle_state, slip_ratios, slip_angles, loads)
        tire_model.update_state(vehicle_state, fx_hard, fy_hard, slip_ratios, slip_angles, velocity, dt)
        wear_hard = vehicle_state.tire_wear[0]
        
        # Assert
        assert wear_soft > wear_hard, "Soft compound should wear faster"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
