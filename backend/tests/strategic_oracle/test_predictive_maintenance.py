"""Unit Tests for PredictiveMaintenanceService - Phase 42"""
import pytest
import time
from strategic_oracle.predictive_maintenance_service import (
    PredictiveMaintenanceService, ComponentHealth, MaintenanceWindow,
    MaintenanceAlert
)

class TestHealthScoring:
    def test_new_component_high_health(self):
        """New component should have ~100% health."""
        service = PredictiveMaintenanceService()
        
        health = service.calculate_health_score('ICE', age_km=100, degradation_percent=0)
        
        assert health.health_score >= 98.0
        assert health.urgency == 'LOW'
    
    def test_aged_component_low_health(self):
        """Aged component should have lower health."""
        service = PredictiveMaintenanceService()
        
        health = service.calculate_health_score('ICE', age_km=7000, degradation_percent=80)
        
        assert health.health_score < 20.0
        assert health.urgency == 'CRITICAL'
    
    def test_anomaly_reduces_health(self):
        """Anomalies should reduce health score."""
        service = PredictiveMaintenanceService()
        
        health_normal = service.calculate_health_score('ICE', 3000, 40, anomaly_score=0.0)
        health_anomaly = service.calculate_health_score('ICE', 3000, 40, anomaly_score=0.3)
        
        assert health_anomaly.health_score < health_normal.health_score
    
    def test_health_score_bounds(self):
        """Health score should be in [0, 100] range."""
        service = PredictiveMaintenanceService()
        
        # Extreme case: very aged + high degradation
        health = service.calculate_health_score('ICE', 10000, 100, anomaly_score=1.0)
        
        assert 0 <= health.health_score <= 100


class TestFailurePrediction:
    def test_predict_failure_linear(self):
        """Should predict failure based on degradation rate."""
        service = PredictiveMaintenanceService()
        
        # 2% degradation per 100km
        distance = service.predict_failure_distance('ICE', current_health=50.0, degradation_rate=2.0)
        
        # 50% / 2% per 100km = 2500km
        assert 2400 <= distance <= 2600
    
    def test_zero_degradation_optimistic(self):
        """Zero degradation should return lifecycle estimate."""
        service = PredictiveMaintenanceService()
        
        distance = service.predict_failure_distance('ICE', 80.0, degradation_rate=0.0)
        
        assert distance >= 8000  # ICE lifecycle


class TestMaintenanceWindows:
    def test_critical_immediate_window(self):
        """Critical failure should recommend immediate window."""
        service = PredictiveMaintenanceService()
        
        windows = service.recommend_maintenance_windows('ICE', predicted_failure_km=30, current_lap=10)
        
        assert len(windows) > 0
        assert "CRITICAL" in windows[0].reason
        assert windows[0].window_start_lap == 10  # Immediate
    
    def test_mid_race_window(self):
        """Mid-range failure should recommend mid-race window."""
        service = PredictiveMaintenanceService()
        
        windows = service.recommend_maintenance_windows('ICE', predicted_failure_km=100, current_lap=10)
        
        assert len(windows) > 0
        assert "HIGH" in windows[0].reason
    
    def test_strategic_window(self):
        """Long-range failure should recommend strategic window."""
        service = PredictiveMaintenanceService()
        
        windows = service.recommend_maintenance_windows('ICE', predicted_failure_km=500, current_lap=10)
        
        assert len(windows) > 0
        assert "MEDIUM" in windows[0].reason


class TestAlertGeneration:
    def test_critical_alert_priority(self):
        """Low health should generate CRITICAL alerts."""
        service = PredictiveMaintenanceService()
        health = ComponentHealth('ICE', 25.0, 300, 'Replace ASAP', 'CRITICAL')
        
        alerts = service.generate_alerts([health])
        
        assert len(alerts) == 1
        assert alerts[0].priority == 'CRITICAL'
    
    def test_warning_alert_priority(self):
        """Medium health should generate WARNING alerts."""
        service = PredictiveMaintenanceService()
        health = ComponentHealth('MGU_K', 45.0, 800, 'Schedule maintenance', 'HIGH')
        
        alerts = service.generate_alerts([health])
        
        assert len(alerts) == 1
        assert alerts[0].priority == 'WARNING'
    
    def test_info_alert_priority(self):
        """Good health should generate INFO alerts."""
        service = PredictiveMaintenanceService()
        health = ComponentHealth('BATTERY', 75.0, 3000, 'Monitor', 'LOW')
        
        alerts = service.generate_alerts([health])
        
        assert len(alerts) == 1
        assert alerts[0].priority == 'INFO'
    
    def test_multiple_alerts_sorted(self):
        """Multiple alerts should be sorted by priority."""
        service = PredictiveMaintenanceService()
        healths = [
            ComponentHealth('BATTERY', 75.0, 3000, 'Monitor', 'LOW'),
            ComponentHealth('ICE', 25.0, 300, 'Replace', 'CRITICAL'),
            ComponentHealth('MGU_K', 45.0, 800, 'Schedule', 'HIGH')
        ]
        
        alerts = service.generate_alerts(healths)
        
        assert len(alerts) == 3
        assert alerts[0].priority == 'CRITICAL'  # ICE first
        assert alerts[1].priority == 'WARNING'    # MGU_K second
        assert alerts[2].priority == 'INFO'       # BATTERY last


class TestIntegration:
    def test_full_maintenance_workflow(self):
        """Complete workflow: health → alerts → windows."""
        service = PredictiveMaintenanceService()
        
        # Calculate health for aging ICE
        health = service.calculate_health_score('ICE', age_km=6000, degradation_percent=70)
        
        # Generate alerts
        alerts = service.generate_alerts([health])
        
        # Verify complete workflow
        assert len(alerts) == 1
        assert alerts[0].priority in ['WARNING', 'CRITICAL']
        assert len(alerts[0].recommended_windows) > 0


class TestPerformance:
    def test_health_calculation_speed(self):
        """Health calculation should be <50ms."""
        service = PredictiveMaintenanceService()
        
        service.calculate_health_score('ICE', 3000, 40)  # Warm-up
        
        start = time.perf_counter()
        service.calculate_health_score('ICE', 3000, 40)
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.050, f"Too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
