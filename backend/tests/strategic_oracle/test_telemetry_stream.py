"""Unit Tests for TelemetryStreamService - Phase 41"""
import pytest
import time
from strategic_oracle.telemetry_stream_service import (
    TelemetryStreamService, SensorReading, TelemetrySnapshot,
    AnomalyDetection, TelemetryAlert
)

class TestTelemetryAggregation:
    def test_aggregate_single_sensor(self):
        """Should aggregate single sensor reading."""
        service = TelemetryStreamService()
        reading = SensorReading('temp_1', 'ICE', 'temperature', 100, time.time(), '°C')
        
        snapshot = service.aggregate_readings([reading], lap=5)
        
        assert snapshot.lap == 5
        assert len(snapshot.readings) == 1
        assert snapshot.readings[0].value == 100
    
    def test_aggregate_multiple_sensors(self):
        """Should aggregate multiple sensor readings."""
        service = TelemetryStreamService()
        readings = [
            SensorReading('temp_1', 'ICE', 'temperature', 100, time.time(), '°C'),
            SensorReading('rpm_1', 'ICE', 'rpm', 12000, time.time(), 'rpm')
        ]
        
        snapshot = service.aggregate_readings(readings, lap=10)
        
        assert len(snapshot.readings) == 2
    
    def test_history_window_limit(self):
        """Should maintain history window limit."""
        service = TelemetryStreamService(history_window=3)
        
        for i in range(5):
            reading = SensorReading('temp_1', 'ICE', 'temperature', 100, time.time(), '°C')
            service.aggregate_readings([reading], lap=i)
        
        assert len(service.telemetry_history) == 3  # Only last 3


class TestAnomalyDetection:
    def test_detect_ice_overheating(self):
        """Should detect ICE overheating anomaly."""
        service = TelemetryStreamService()
        reading = SensorReading('temp_1', 'ICE', 'temperature', 130, time.time(), '°C')
        snapshot = service.aggregate_readings([reading], lap=5)
        
        anomalies = service.detect_anomalies(snapshot)
        
        assert len(anomalies) > 0
        assert anomalies[0].component == 'ICE'
        assert anomalies[0].severity in ['HIGH', 'CRITICAL']
    
    def test_normal_reading_no_anomaly(self):
        """Normal readings should not trigger anomalies."""
        service = TelemetryStreamService()
        reading = SensorReading('temp_1', 'ICE', 'temperature', 100, time.time(), '°C')
        snapshot = service.aggregate_readings([reading], lap=5)
        
        anomalies = service.detect_anomalies(snapshot)
        
        assert len(anomalies) == 0
    
    def test_battery_temperature_anomaly(self):
        """Should detect battery temperature anomaly."""
        service = TelemetryStreamService()
        reading = SensorReading('temp_bat', 'BATTERY', 'temperature', 75, time.time(), '°C')
        snapshot = service.aggregate_readings([reading], lap=5)
        
        anomalies = service.detect_anomalies(snapshot)
        
        assert len(anomalies) > 0
        assert anomalies[0].component == 'BATTERY'


class TestAlertGeneration:
    def test_critical_alert_priority(self):
        """Critical anomalies should generate CRITICAL alerts."""
        service = TelemetryStreamService()
        anomalies = [
            AnomalyDetection('ICE', 'temperature', 0.95, 'CRITICAL',
                           'ICE overheating', 'Reduce load')
        ]
        
        alerts = service.generate_alerts(anomalies)
        
        assert len(alerts) == 1
        assert alerts[0].priority == 'CRITICAL'
    
    def test_alert_grouping_by_component(self):
        """Should group anomalies by component."""
        service = TelemetryStreamService()
        anomalies = [
            AnomalyDetection('ICE', 'temperature', 0.7, 'HIGH', 'Hot', 'Monitor'),
            AnomalyDetection('ICE', 'rpm', 0.6, 'MEDIUM', 'High RPM', 'Monitor')
        ]
        
        alerts = service.generate_alerts(anomalies)
        
        assert len(alerts) == 1  # Grouped
        assert alerts[0].component == 'ICE'
        assert len(alerts[0].anomalies) == 2
    
    def test_no_anomalies_no_alerts(self):
        """Should not generate alerts when no anomalies."""
        service = TelemetryStreamService()
        
        alerts = service.generate_alerts([])
        
        assert len(alerts) == 0


class TestPredictiveMaintenance:
    def test_failure_risk_prediction(self):
        """Should predict component failure risk."""
        service = TelemetryStreamService()
        
        # Simulate degrading component
        for i in range(10):
            temp = 100 + i * 3  # Increasing temperature
            reading = SensorReading('temp_1', 'ICE', 'temperature', temp, time.time(), '°C')
            service.aggregate_readings([reading], lap=i)
        
        risk = service.predict_failure_risk('ICE', lookahead_laps=10)
        
        assert 0.0 <= risk <= 1.0
        assert risk > 0.0  # Should predict some risk
    
    def test_insufficient_data_zero_risk(self):
        """Should return zero risk with insufficient data."""
        service = TelemetryStreamService()
        
        risk = service.predict_failure_risk('ICE', lookahead_laps=10)
        
        assert risk == 0.0


class TestPerformance:
    def test_aggregation_speed(self):
        """Aggregation should be <10ms."""
        service = TelemetryStreamService()
        readings = [
            SensorReading(f'sensor_{i}', 'ICE', 'temperature', 100, time.time(), '°C')
            for i in range(50)
        ]
        
        start = time.perf_counter()
        service.aggregate_readings(readings, lap=5)
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.010, f"Too slow: {elapsed*1000:.2f}ms"
    
    def test_anomaly_detection_speed(self):
        """Anomaly detection should be <50ms."""
        service = TelemetryStreamService()
        readings = [
            SensorReading(f'sensor_{i}', 'ICE', 'temperature', 100 + i, time.time(), '°C')
            for i in range(20)
        ]
        snapshot = service.aggregate_readings(readings, lap=5)
        
        start = time.perf_counter()
        service.detect_anomalies(snapshot)
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.050, f"Too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
