"""
Strategic Oracle API Integration Tests

End-to-end tests for all Strategic Oracle API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from src.api.server import app
import time

client = TestClient(app)

class TestStrategicOracleHealth:
    def test_health_endpoint(self):
        """Test Strategic Oracle health check."""
        response = client.get("/api/strategic-oracle/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert len(data["services"]) == 9


class TestXAIEndpoints:
    def test_factor_mapping(self):
        """Test factor mapping endpoint."""
        observation = [0.5] * 76  # 76D observation
        response = client.post(
            "/api/strategic-oracle/xai/factor-mapping",
            json={"observation": observation}
        )
        assert response.status_code == 200
        data = response.json()
        assert "factors" in data
        assert "timestamp" in data
    
    def test_confidence_gaussian(self):
        """Test Gaussian confidence scoring."""
        response = client.post(
            "/api/strategic-oracle/xai/confidence",
            json={
                "policy_type": "gaussian",
                "mean": [0.5, 0.3],
                "std_dev": [0.1, 0.1]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["confidence_score"] <= 100
        assert data["entropy"] >= 0


class TestTrafficEndpoints:
    def test_predict_rejoin(self):
        """Test traffic prediction endpoint."""
        response = client.post(
            "/api/strategic-oracle/traffic/predict-rejoin",
            json={
                "current_positions": [1, 2, 3, 4, 5],
                "pit_loss_seconds": 22.5,
                "tire_delta_per_lap": 0.032,
                "laps_remaining": 20
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "rejoin_position" in data
        assert "confidence" in data


class TestWeatherEndpoints:
    def test_grip_coefficient(self):
        """Test weather grip calculation."""
        response = client.post(
            "/api/strategic-oracle/weather/grip-coefficient",
            json={
                "tire_compound": "SLICK",
                "water_depth_mm": 0.5,
                "track_temp_celsius": 30.0
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "grip_coefficient" in data
        assert 0 <= data["grip_coefficient"] <= 1.0


class TestThermalEndpoints:
    def test_predict_thermal_state(self):
        """Test thermal state prediction."""
        response = client.post(
            "/api/strategic-oracle/thermal/predict-state",
            json={
                "component_id": "ICE",
                "current_temp": 120.0,
                "ambient_temp": 30.0,
                "cooling_strategy": "BALANCED"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "predicted_temp" in data
        assert "degradation_rate" in data


class TestTelemetryEndpoints:
    def test_process_telemetry(self):
        """Test telemetry processing."""
        response = client.post(
            "/api/strategic-oracle/telemetry/process",
            json={
                "sensor_data": {
                    "ICE_temp": 125.0,
                    "MGU_K_temp": 110.0,
                    "BATTERY_temp": 55.0
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "anomalies_detected" in data
        assert "alerts" in data


class TestPredictiveEndpoints:
    def test_component_health(self):
        """Test component health assessment."""
        response = client.post(
            "/api/strategic-oracle/predictive/health",
            json={
                "component_id": "ICE",
                "age_km": 5000.0,
                "anomaly_score": 0.1
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["health_score"] <= 100
        assert "predicted_failure_km" in data


class TestRiskEndpoints:
    def test_risk_assessment(self):
        """Test multi-factor risk assessment."""
        response = client.post(
            "/api/strategic-oracle/risk/assess",
            json={
                "anomaly_scores": {"ICE": 0.1, "MGU_K": 0.05},
                "weather_risk": 25.0,
                "traffic_risk": 30.0,
                "thermal_risk": 20.0,
                "health_scores": {"ICE": 85.0, "MGU_K": 90.0}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert 0 <= data["total_risk_score"] <= 100
        assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class TestMultiAgentEndpoints:
    def test_coordinate_agents(self):
        """Test multi-agent coordination."""
        response = client.post(
            "/api/strategic-oracle/multi-agent/coordinate",
            json={
                "agents": [
                    {
                        "agent_id": "car_1",
                        "position": 1,
                        "tire_compound": "SOFT",
                        "tire_age_laps": 15,
                        "fuel_remaining": 50.0,
                        "last_lap_time": 78.5,
                        "health_scores": {"ICE": 95},
                        "current_strategy": "PLAN_A",
                        "championship_points": 250
                    }
                ],
                "race_context": {"current_lap": 20}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "decision_id" in data
        assert "actions" in data


class TestHumanOverrideEndpoints:
    def test_request_override(self):
        """Test human override request."""
        response = client.post(
            "/api/strategic-oracle/override/request",
            json={
                "recommendation_id": "REC_001",
                "source_service": "TRAFFIC",
                "action": "PIT_LAP_20",
                "confidence": 0.85,
                "rationale": "Optimal window",
                "risk_level": "MEDIUM",
                "operator_id": "strategist_1",
                "override_action": "ACCEPT",
                "current_state": {
                    "fuel_remaining": 50.0,
                    "tire_age_laps": 18,
                    "temperatures": {"ICE": 120.0, "BATTERY": 55.0},
                    "current_lap": 19
                }
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "override_id" in data
        assert data["action_taken"] == "ACCEPT"
        assert data["safety_validated"] == True
    
    def test_audit_trail(self):
        """Test audit trail retrieval."""
        response = client.get("/api/strategic-oracle/override/audit")
        assert response.status_code == 200
        data = response.json()
        assert "audit_trail" in data
        assert "count" in data


class TestEndToEndWorkflow:
    def test_complete_decision_workflow(self):
        """Test complete Strategic Oracle workflow."""
        # Step 1: Get telemetry
        telemetry_response = client.post(
            "/api/strategic-oracle/telemetry/process",
            json={"sensor_data": {"ICE_temp": 125.0}}
        )
        assert telemetry_response.status_code == 200
        
        # Step 2: Assess risk
        risk_response = client.post(
            "/api/strategic-oracle/risk/assess",
            json={
                "anomaly_scores": {"ICE": 0.1},
                "weather_risk": 25.0,
                "traffic_risk": 30.0,
                "thermal_risk": 20.0,
                "health_scores": {"ICE": 85.0}
            }
        )
        assert risk_response.status_code == 200
        risk_data = risk_response.json()
        
        # Step 3: Get AI recommendation (traffic prediction)
        traffic_response = client.post(
            "/api/strategic-oracle/traffic/predict-rejoin",
            json={
                "current_positions": [1, 2, 3, 4, 5],
                "pit_loss_seconds": 22.5,
                "tire_delta_per_lap": 0.032,
                "laps_remaining": 20
            }
        )
        assert traffic_response.status_code == 200
        
        # Step 4: Human override decision
        override_response = client.post(
            "/api/strategic-oracle/override/request",
            json={
                "recommendation_id": "REC_WORKFLOW",
                "source_service": "TRAFFIC",
                "action": "PIT_LAP_20",
                "confidence": 0.85,
                "rationale": "Workflow test",
                "risk_level": risk_data["risk_level"],
                "operator_id": "test_strategist",
                "override_action": "ACCEPT",
                "current_state": {
                    "fuel_remaining": 50.0,
                    "tire_age_laps": 18,
                    "temperatures": {"ICE": 120.0, "BATTERY": 55.0},
                    "current_lap": 19
                }
            }
        )
        assert override_response.status_code == 200
        override_data = override_response.json()
        assert override_data["safety_validated"] == True


class TestPerformance:
    def test_api_response_times(self):
        """Test API response times."""
        endpoints = [
            ("/api/strategic-oracle/health", "get", None),
            ("/api/strategic-oracle/xai/factor-mapping", "post", {"observation": [0.5] * 76}),
            ("/api/strategic-oracle/risk/assess", "post", {
                "anomaly_scores": {"ICE": 0.1},
                "weather_risk": 25.0,
                "traffic_risk": 30.0,
                "thermal_risk": 20.0,
                "health_scores": {"ICE": 85.0}
            })
        ]
        
        for endpoint, method, payload in endpoints:
            start = time.perf_counter()
            if method == "get":
                response = client.get(endpoint)
            else:
                response = client.post(endpoint, json=payload)
            elapsed = time.perf_counter() - start
            
            assert response.status_code == 200
            assert elapsed < 1.0, f"{endpoint} too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
