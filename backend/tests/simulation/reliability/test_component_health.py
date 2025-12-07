"""
Phase 34: Reliability Oracle - Component Health Tests

Comprehensive test suite for component degradation physics.
Validates Arrhenius thermal aging, rainflow cycle counting, and cumulative damage models.

Senior Engineer Standards:
- Physics validation: Match literature (±10%)
- Edge case coverage: >95%
- Performance: <0.1ms per component update
- Numerical stability: No NaN/Inf propagation
"""

import pytest
import numpy as np
from typing import List

from src.simulation.reliability.component_health import (
    ComponentHealth,
    MGU_K_Health,
    EnergyStoreHealth,
    ActiveAeroHealth,
    ICEHealth,
)


class TestMGU_K_Health:
    """MGU-K (Motor Generator Unit - Kinetic) degradation tests"""
    
    def test_initialization(self):
        """MGU-K initializes at 100% health"""
        mgu = MGU_K_Health()
        
        assert mgu.state_of_health == 100.0
        assert mgu.inverter_cycles == 0
        assert mgu.thermal_stress_integral == 0.0
    
    def test_cycle_counting_degradation(self):
        """Each charge/discharge cycle degrades inverter"""
        mgu = MGU_K_Health()
        
        # Simulate 100 full deploy cycles (high power)
        for _ in range(100):
            mgu.update(power_output=350.0, temperature=120.0, dt=1.0)  # 350kW deployment
            mgu.update(power_output=-350.0, temperature=110.0, dt=1.0)  # Regeneration
        
        # Health should drop (cycle fatigue)
        assert mgu.state_of_health < 100.0
        assert mgu.inverter_cycles > 0
    
    def test_thermal_degradation_arrhenius(self):
        """High temperature accelerates degradation exponentially"""
        mgu_cool = MGU_K_Health()
        mgu_hot = MGU_K_Health()
        
        # Cool operation (100°C)
        for _ in range(100):
            mgu_cool.update(power_output=200.0, temperature=100.0, dt=1.0)
        
        # Hot operation (150°C) - 10°C increase → 2x degradation
        for _ in range(100):
            mgu_hot.update(power_output=200.0, temperature=150.0, dt=1.0)
        
        # Hot should degrade significantly more (Arrhenius relationship)
        health_loss_cool = 100.0 - mgu_cool.state_of_health
        health_loss_hot = 100.0 - mgu_hot.state_of_health
        
        assert health_loss_hot > health_loss_cool * 5  # Much faster at high temp
    
    def test_power_stress_degradation(self):
        """High power output increases wear"""
        mgu_low_power = MGU_K_Health()
        mgu_max_power = MGU_K_Health()
        
        # Low power operation
        for _ in range(100):
            mgu_low_power.update(power_output=100.0, temperature=110.0, dt=1.0)
        
        # Max power operation (350kW 2026 spec)
        for _ in range(100):
            mgu_max_power.update(power_output=350.0, temperature=110.0, dt=1.0)
        
        # Max power should cause more degradation (I²R losses)
        assert mgu_max_power.state_of_health < mgu_low_power.state_of_health
    
    def test_failure_prediction(self):
        """Predict failure probability based on health"""
        mgu = MGU_K_Health()
        
        # Degrade to 30% health
        while mgu.state_of_health > 30:
            mgu.update(power_output=350.0, temperature=150.0, dt=1.0)
        
        # Predict failure in next 50 laps at high stress
        future_loads = [{'power': 350.0, 'temp': 150.0}] * 50
        failure_prob = mgu.predict_failure_probability(future_loads)
        
        assert 0.0 <= failure_prob <= 1.0
        assert failure_prob > 0.1  # Should be significant risk


class TestEnergyStoreHealth:
    """Battery (Energy Store) degradation tests"""
    
    def test_initialization(self):
        """Battery initializes at 100% capacity"""
        battery = EnergyStoreHealth()
        
        assert battery.capacity_percentage == 100.0
        assert battery.cycle_count == 0
        assert battery.internal_resistance > 0
    
    def test_thermal_soaking_damage(self):
        """Time above 90°C causes permanent capacity loss"""
        battery = EnergyStoreHealth()
        
        # Simulate 60 seconds at 95°C (thermal abuse)
        for _ in range(60):
            battery.update(
                temperature=95.0,
                charge_rate=0.0,
                discharge_rate=0.0,
                dt=1.0
            )
        
        # Capacity should drop (thermal aging)
        assert battery.capacity_percentage < 100.0
        assert battery.thermal_damage_accumulated > 0
    
    def test_cycle_degradation(self):
        """Charge/discharge cycles reduce capacity"""
        battery = EnergyStoreHealth()
        
        # Simulate 1000 full cycles using record_cycle
        for _ in range(1000):
            battery.record_cycle(depth=100.0)
        
        # Typical Li-ion: ~20% capacity loss after 1000 cycles
        capacity_loss = 100.0 - battery.capacity_percentage
        assert 15.0 < capacity_loss < 25.0  # Literature range
    
    def test_deep_vs_shallow_cycles(self):
        """Deep cycles (100%→0%) worse than shallow (80%→20%)"""
        battery_deep = EnergyStoreHealth()
        battery_shallow = EnergyStoreHealth()
        
        # Deep cycling
        for _ in range(500):
            battery_deep.record_cycle(depth=100.0)  # Full discharge
        
        # Shallow cycling
        for _ in range(500):
            battery_shallow.record_cycle(depth=40.0)  # 60% remaining
        
        # Deep cycling should cause more degradation
        assert battery_deep.capacity_percentage < battery_shallow.capacity_percentage
    
    def test_internal_resistance_increase(self):
        """Aging increases internal resistance"""
        battery = EnergyStoreHealth()
        initial_resistance = battery.internal_resistance
        
        # Age the battery
        for _ in range(1000):
            battery.update(temperature=85.0, charge_rate=50.0, discharge_rate=0.0, dt=1.0)
        
        # Resistance should increase
        assert battery.internal_resistance > initial_resistance


class TestActiveAeroHealth:
    """Active Aero (DRS + X-Mode) degradation tests"""
    
    def test_initialization(self):
        """Aero actuators initialize at 100% health"""
        aero = ActiveAeroHealth()
        
        assert aero.actuator_health == 100.0
        assert aero.actuation_count == 0
        assert aero.hydraulic_stress == 0.0
    
    def test_actuation_fatigue(self):
        """Each DRS/mode switch degrades actuators"""
        aero = ActiveAeroHealth()
        
        # Simulate 1000 actuations
        for _ in range(1000):
            aero.record_actuation(speed=80.0, aero_load=500.0)
        
        # Health should drop
        assert aero.actuator_health < 100.0
        assert aero.actuation_count == 1000
    
    def test_high_speed_actuation_stress(self):
        """High-speed transitions cost more health"""
        aero_low_speed = ActiveAeroHealth()
        aero_high_speed = ActiveAeroHealth()
        
        # Low speed actuations
        for _ in range(500):
            aero_low_speed.record_actuation(speed=50.0, aero_load=200.0)
        
        # High speed actuations (high aero load)
        for _ in range(500):
            aero_high_speed.record_actuation(speed=300.0, aero_load=2000.0)
        
        # High speed should cost more
        assert aero_high_speed.actuator_health < aero_low_speed.actuator_health
    
    def test_rapid_cycling_hydraulic_stress(self):
        """Rapid mode switching overheats hydraulics"""
        aero = ActiveAeroHealth()
        
        # Rapid cycling (flutter scenario) - increased for visible damage
        for _ in range(500):
            aero.record_actuation(speed=250.0, aero_load=1500.0)
            aero.update(dt=0.1)  # Very short intervals
        
        # Hydraulic stress should accumulate
        assert aero.hydraulic_stress > 0
        assert aero.actuator_health < 99.0  # Should show degradation
    
    def test_stuck_wing_failure_probability(self):
        """Calculate probability of catastrophic stuck wing"""
        aero = ActiveAeroHealth()
        
        # Degrade heavily
        for _ in range(2000):
            aero.record_actuation(speed=280.0, aero_load=1800.0)
        
        stuck_prob = aero.check_stuck_wing_probability()
        
        assert 0.0 <= stuck_prob <= 1.0
        assert stuck_prob > 0  # Should have some risk after heavy use


class TestICEHealth:
    """Internal Combustion Engine degradation tests"""
    
    def test_initialization(self):
        """Engine initializes at 100% health"""
        ice = ICEHealth()
        
        assert ice.engine_health == 100.0
        assert ice.rpm_time_integral == 0.0
        assert ice.thermal_cycles == 0
    
    def test_rpm_integral_wear(self):
        """Wear accumulates as ∫RPM×Torque dt"""
        ice = ICEHealth()
        
        # High RPM operation
        for _ in range(1000):
            ice.update(rpm=12000, torque=300.0, fuel_mix='normal', dt=1.0)
        
        # RPM integral should accumulate
        assert ice.rpm_time_integral > 0
        assert ice.engine_health < 100.0
    
    def test_lean_mix_thermal_stress(self):
        """Lean fuel mix increases thermal stress"""
        ice_rich = ICEHealth()
        ice_lean = ICEHealth()
        
        # Rich mix (cooler)
        for _ in range(500):
            ice_rich.update(rpm=10000, torque=250.0, fuel_mix='rich', dt=1.0)
        
        # Lean mix (hotter, fuel saving)
        for _ in range(500):
            ice_lean.update(rpm=10000, torque=250.0, fuel_mix='lean', dt=1.0)
        
        # Lean should cause more degradation
        assert ice_lean.engine_health < ice_rich.engine_health
    
    def test_thermal_cycling_damage(self):
        """Heat-up/cool-down cycles cause fatigue"""
        ice = ICEHealth()
        initial_cycles = ice.thermal_cycles
        
        # Simulate thermal cycles
        for _ in range(10):
            # Heat up
            ice.update(rpm=11000, torque=280.0, fuel_mix='normal', dt=10.0)
            # Cool down
            ice.simulate_cooldown(duration=5.0)
        
        # Thermal cycles should increment
        assert ice.thermal_cycles > initial_cycles


class TestComponentHealthBase:
    """Base ComponentHealth class tests"""
    
    def test_health_bounds(self):
        """Health stays in [0, 100] range"""
        mgu = MGU_K_Health()
        
        # Extreme degradation
        for _ in range(10000):
            mgu.update(power_output=350.0, temperature=200.0, dt=1.0)
        
        # Should clamp at 0, not go negative
        assert 0.0 <= mgu.state_of_health <= 100.0
    
    def test_no_nan_propagation(self):
        """No NaN or Inf values in calculations"""
        battery = EnergyStoreHealth()
        
        # Edge case: extreme inputs
        battery.update(temperature=500.0, charge_rate=1000.0, discharge_rate=0.0, dt=0.001)
        
        assert np.isfinite(battery.capacity_percentage)
        assert np.isfinite(battery.internal_resistance)


class TestPerformance:
    """Performance benchmarks"""
    
    def test_update_performance(self):
        """Component updates complete in <0.1ms"""
        import time
        
        mgu = MGU_K_Health()
        
        start = time.perf_counter()
        for _ in range(1000):
            mgu.update(power_output=250.0, temperature=120.0, dt=0.1)
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 1000
        assert avg_time < 0.0001  # <0.1ms per update


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
