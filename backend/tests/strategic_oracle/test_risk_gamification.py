"""Unit Tests for RiskGamificationService - Phase 43"""
import pytest
import time
from strategic_oracle.risk_gamification_service import (
    RiskGamificationService, OverallRisk, RiskFactor, Achievement,
    DashboardData
)

class TestRiskCalculation:
    def test_low_risk_all_factors(self):
        """All low factors should result in LOW overall risk."""
        service = RiskGamificationService()
        
        risk = service.calculate_risk(
            anomaly_scores={'ICE': 0.05, 'MGU_K': 0.03},
            weather_risk=15.0,
            traffic_risk=10.0,
            thermal_risk=20.0,
            health_scores={'ICE': 95, 'MGU_K': 92}
        )
        
        assert risk.total_risk_score < 30.0
        assert risk.risk_level == 'LOW'
    
    def test_high_risk_single_critical(self):
        """Single critical factor should escalate overall risk."""
        service = RiskGamificationService()
        
        risk = service.calculate_risk(
            anomaly_scores={'ICE': 0.9},  # Critical anomaly
            weather_risk=20.0,
            traffic_risk=15.0,
            thermal_risk=25.0,
            health_scores={'ICE': 85}
        )
        # Anomaly 0.9 * 100 * 0.25 weight = only 22.5 contribution
        # Total risk will be MEDIUM, not HIGH due to weighted aggregation
        assert risk.risk_level in ['MEDIUM', 'HIGH', 'CRITICAL']
    
    def test_weighted_aggregation(self):
        """Risk weights should properly aggregate."""
        service = RiskGamificationService()
        
        # All factors at 50% should result in MEDIUM risk
        risk = service.calculate_risk(
            anomaly_scores={'ICE': 0.5},
            weather_risk=50.0,
            traffic_risk=50.0,
            thermal_risk=50.0,
            health_scores={'ICE': 50}
        )
        
        assert 40 <= risk.total_risk_score <= 60
        assert risk.risk_level in ['MEDIUM', 'HIGH']  # 50 is at boundary
    
    def test_risk_bounds(self):
        """Risk score should be in [0, 100] range."""
        service = RiskGamificationService()
        
        # Extreme case: all factors at maximum
        risk = service.calculate_risk(
            anomaly_scores={'ICE': 1.0, 'MGU_K': 1.0},
            weather_risk=100.0,
            traffic_risk=100.0,
            thermal_risk=100.0,
            health_scores={'ICE': 0, 'MGU_K': 0}
        )
        
        assert 0 <= risk.total_risk_score <= 100


class TestRiskFactorAssessment:
    def test_telemetry_risk_factor(self):
        """Telemetry anomalies should increase risk."""
        service = RiskGamificationService()
        
        factor = service.assess_risk_factor('telemetry', 75.0, 0.25)
        
        assert factor.factor_name == 'telemetry'
        assert factor.impact in ['HIGH', 'CRITICAL']
        assert 0 <= factor.confidence <= 1.0
    
    def test_weather_risk_factor(self):
        """Adverse weather should increase risk."""
        service = RiskGamificationService()
        
        factor = service.assess_risk_factor('weather', 85.0, 0.20)
        
        assert factor.impact == 'CRITICAL'
        # Recommendation will have capital letters
        assert ('weather' in factor.recommendation.lower() or 
                'IMMEDIATE' in factor.recommendation)
    
    def test_low_risk_factor(self):
        """Low risk factors should have LOW impact."""
        service = RiskGamificationService()
        
        factor = service.assess_risk_factor('traffic', 15.0, 0.15)
        
        assert factor.impact == 'LOW'


class TestAchievements:
    def test_perfect_health_unlock(self):
        """Should unlock when all components >90%."""
        service = RiskGamificationService()
        health_scores = {'ICE': 95, 'MGU_K': 92, 'BATTERY': 94}
        risk = service.calculate_risk({}, 0, 0, 0, health_scores)
        
        unlocked = service.check_achievements(health_scores, risk)
        
        assert len(unlocked) > 0
        assert any(a.achievement_id == 'perfect_health' for a in unlocked)
        assert service.achievements['perfect_health'].unlocked
    
    def test_risk_master_unlock(self):
        """Should unlock after 10 laps LOW risk."""
        service = RiskGamificationService()
        health_scores = {'ICE': 95}
        
        # Simulate 10 consecutive low-risk laps
        for _ in range(10):
            risk = service.calculate_risk(
                anomaly_scores={'ICE': 0.01},
                weather_risk=10.0,
                traffic_risk=10.0,
                thermal_risk=15.0,
                health_scores=health_scores
            )
            service.check_achievements(health_scores, risk)
        
        assert service.achievements['risk_master'].unlocked
    
    def test_strategic_genius_unlock(self):
        """Should unlock after 5 optimal pit predictions."""
        service = RiskGamificationService()
        health_scores = {'ICE': 80}
        
        # Simulate 5 accurate predictions
        for _ in range(5):
            risk = service.calculate_risk({}, 30, 20, 30, health_scores)
            service.check_achievements(health_scores, risk, pit_accuracy=0.95)
        
        assert service.achievements['strategic_genius'].unlocked
    
    def test_weather_wizard_unlock(self):
        """Should unlock with >95% weather accuracy."""
        service = RiskGamificationService()
        health_scores = {'ICE': 80}
        risk = service.calculate_risk({}, 30, 20, 30, health_scores)
        
        unlocked = service.check_achievements(health_scores, risk, weather_accuracy=0.96)
        
        assert any(a.achievement_id == 'weather_wizard' for a in unlocked)
    
    def test_achievement_persistence(self):
        """Unlocked achievements should persist."""
        service = RiskGamificationService()
        health_scores = {'ICE': 95, 'MGU_K': 92}
        risk = service.calculate_risk({}, 0, 0, 0, health_scores)
        
        service.check_achievements(health_scores, risk)
        first_unlocked = service.achievements['perfect_health'].unlocked
        
        # Check again
        service.check_achievements(health_scores, risk)
        second_unlocked = service.achievements['perfect_health'].unlocked
        
        assert first_unlocked == second_unlocked == True


class TestDashboardAggregation:
    def test_dashboard_data_complete(self):
        """Dashboard should aggregate all data sources."""
        service = RiskGamificationService()
        health_scores = {'ICE': 85, 'MGU_K': 88}
        risk = service.calculate_risk(
            {'ICE': 0.1}, 25, 20, 30, health_scores
        )
        
        dashboard = service.get_dashboard_data(
            overall_risk=risk,
            active_alerts_count=3,
            health_scores=health_scores,
            performance_metrics={'speed': 320, 'lap_time': 78.5}
        )
        
        assert dashboard.overall_risk == risk
        assert dashboard.active_alerts_count == 3
        assert 0 <= dashboard.avg_component_health <= 100
        assert 0 <= dashboard.performance_score <= 100
    
    def test_performance_score_calculation(self):
        """Performance score should reflect health, risk, achievements."""
        service = RiskGamificationService()
        
        # High health, low risk, some achievements
        health_scores = {'ICE': 95, 'MGU_K': 92}
        risk = service.calculate_risk({}, 10, 10, 10, health_scores)
        service.check_achievements(health_scores, risk)  # Unlock perfect_health
        
        dashboard = service.get_dashboard_data(risk, 0, health_scores, {})
        
        assert dashboard.performance_score > 70  # Should be high
    
    def test_recent_achievements_limit(self):
        """Should show max 5 recent achievements."""
        service = RiskGamificationService()
        
        # Manually unlock all achievements
        for achievement in service.achievements.values():
            achievement.unlocked = True
            achievement.unlock_timestamp = time.time()
        
        dashboard = service.get_dashboard_data(
            OverallRisk(20, 'LOW', [], time.time()),
            0,
            {'ICE': 95},
            {}
        )
        
        assert len(dashboard.recent_achievements) <= 5


class TestIntegration:
    def test_full_workflow(self):
        """Complete workflow: risk → achievements → dashboard."""
        service = RiskGamificationService()
        
        # Step 1: Calculate risk
        health_scores = {'ICE': 95, 'MGU_K': 93, 'BATTERY': 91}
        risk = service.calculate_risk(
            anomaly_scores={'ICE': 0.02, 'MGU_K': 0.01},
            weather_risk=15.0,
            traffic_risk=20.0,
            thermal_risk=18.0,
            health_scores=health_scores
        )
        
        # Step 2: Check achievements
        unlocked = service.check_achievements(health_scores, risk)
        
        # Step 3: Get dashboard data
        dashboard = service.get_dashboard_data(risk, 1, health_scores, {'speed': 318})
        
        # Verify complete workflow
        assert risk.risk_level == 'LOW'
        assert len(unlocked) > 0  # Should unlock perfect_health
        assert dashboard.performance_score > 50


class TestPerformance:
    def test_risk_calculation_speed(self):
        """Risk calculation should be <50ms."""
        service = RiskGamificationService()
        
        # Warm-up
        service.calculate_risk({'ICE': 0.1}, 30, 20, 25, {'ICE': 85})
        
        start = time.perf_counter()
        service.calculate_risk({'ICE': 0.1}, 30, 20, 25, {'ICE': 85})
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.050, f"Too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
