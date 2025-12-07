"""Unit Tests for ThermalManagementService - Phase 40"""
import pytest
import time
from strategic_oracle.thermal_management_service import (
    ThermalManagementService, ComponentState
)

class TestDegradation:
    def test_battery_high_temp_accelerated(self):
        """Battery >50°C should degrade faster."""
        service = ThermalManagementService()
        state_normal = ComponentState('BATTERY', 50.0, 1000.0)
        state_hot = ComponentState('BATTERY', 70.0, 1000.0)
        
        pred_normal = service.predict_degradation(state_normal, 10, 5.0)
        pred_hot = service.predict_degradation(state_hot, 10, 5.0)
        
        assert pred_hot.degradation_rate > pred_normal.degradation_rate
    
    def test_turbo_mileage_dependent(self):
        """Turbo degradation independent of load."""
        service = ThermalManagementService()
        state_low = ComponentState('TURBO', 110.0, 1000.0, current_load=30.0)
        state_high = ComponentState('TURBO', 110.0, 1000.0, current_load=90.0)
        
        pred_low = service.predict_degradation(state_low, 10, 5.0)
        pred_high = service.predict_degradation(state_high, 10, 5.0)
        
        assert abs(pred_low.degradation_rate - pred_high.degradation_rate) < 0.1

class TestCooling:
    def test_cooling_calculation(self):
        """Should calculate valid cooling strategy."""
        service = ThermalManagementService()
        state = ComponentState('ICE', 110.0, 2000.0, degradation_percent=50.0)
        
        strategy = service.calculate_cooling_strategy(state, 2000.0)
        
        assert 0.0 <= strategy.cooling_intensity <= 100.0
        assert strategy.mode_recommendation in ['ECO', 'BALANCED', 'PERFORMANCE']

class TestTemperature:
    def test_high_cooling_decreases_temp(self):
        """High cooling should decrease temperature."""
        service = ThermalManagementService()
        
        new_temp = service.simulate_temperature(100.0, load=30.0, cooling=90.0)
        
        assert new_temp < 100.0
    
    def test_temp_above_ambient(self):
        """Temperature should not go below ambient."""
        service = ThermalManagementService()
        
        new_temp = service.simulate_temperature(30.0, 0.0, 100.0, 25.0, 300.0)
        
        assert new_temp >= 25.0

class TestRisk:
    def test_critical_degradation(self):
        """High degradation triggers CRITICAL risk."""
        service = ThermalManagementService()
        state = ComponentState('ICE', 100.0, 3800.0, degradation_percent=95.0)
        
        pred = service.predict_degradation(state, 10, 5.0)
        
        assert pred.risk_level == 'CRITICAL'
    
    def test_normal_condition_low_risk(self):
        """Normal conditions show LOW risk."""
        service = ThermalManagementService()
        state = ComponentState('BATTERY', 50.0, 500.0, degradation_percent=10.0)
        
        pred = service.predict_degradation(state, 10, 5.0)
        
        assert pred.risk_level == 'LOW'

class TestPerformance:
    def test_prediction_speed(self):
        """Predictions should be <10ms."""
        service = ThermalManagementService()
        state = ComponentState('ICE', 100.0, 2000.0)
        
        service.predict_degradation(state, 10, 5.0)  # Warm-up
        
        start = time.perf_counter()
        service.predict_degradation(state, 10, 5.0)
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.010, f"Too slow: {elapsed*1000:.2f}ms"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
