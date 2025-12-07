"""Unit Tests for HumanOverrideService - Phase 45"""
import pytest
import time
from strategic_oracle.human_override_service import (
    HumanOverrideService, AIRecommendation, HumanOverride,
    SafetyConstraint, UserPreference
)

class TestOverrideRequest:
    def test_accept_recommendation(self):
        """Should accept AI recommendation."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_001', 'TRAFFIC', 'PIT_LAP_20', 0.85,
            'Optimal pit window', 'MEDIUM', time.time()
        )
        
        override = service.request_override(rec, 'strategist_1', 'ACCEPT')
        
        assert override.action_taken == 'ACCEPT'
        assert override.operator_id == 'strategist_1'
        assert override.recommendation_id == 'REC_001'
    
    def test_reject_recommendation(self):
        """Should reject AI recommendation."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_002', 'WEATHER', 'INTER_TIRES', 0.60,
            'Rain forecast', 'LOW', time.time()
        )
        
        override = service.request_override(rec, 'strategist_1', 'REJECT', override_reason='Track conditions dry')
        
        assert override.action_taken == 'REJECT'
        assert 'dry' in override.override_reason.lower()
    
    def test_modify_action(self):
        """Should allow action modification."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_003', 'MULTI_AGENT', 'SWAP_POSITION', 0.75,
            'Team orders', 'HIGH', time.time()
        )
        
        override = service.request_override(
            rec, 'strategist_1', 'MODIFY',
            modified_action='HOLD_POSITION',
            override_reason='Maintain current strategy'
        )
        
        assert override.action_taken == 'MODIFY'
        assert override.modified_action == 'HOLD_POSITION'


class TestSafetyValidation:
    def test_fuel_constraint_violation(self):
        """Should block action violating fuel reserve."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_004', 'TRAFFIC', 'PUSH_MODE', 0.70,
            'Attack mode', 'MEDIUM', time.time()
        )
        current_state = {'fuel_remaining': 3.0}  # Below 5% minimum
        
        with pytest.raises(ValueError, match="Fuel below minimum"):
            service.request_override(rec, 'strategist_1', 'ACCEPT', current_state=current_state)
    
    def test_tire_age_constraint(self):
        """Should block action with tires >50 laps."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_005', 'TRAFFIC', 'EXTEND_STINT', 0.65,
            'Stay out longer', 'MEDIUM', time.time()
        )
        current_state = {'tire_age_laps': 55}  # Exceeds 50 lap limit
        
        with pytest.raises(ValueError, match="Tire age exceeds limit"):
            service.request_override(rec, 'strategist_1', 'ACCEPT', current_state=current_state)
    
    def test_temperature_safety(self):
        """Should enforce temperature limits."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_006', 'THERMAL', 'PERFORMANCE_MODE', 0.80,
            'Max attack', 'HIGH', time.time()
        )
        current_state = {'temperatures': {'ICE': 145.0}}  # Exceeds 140°C limit
        
        with pytest.raises(ValueError, match="ICE temp exceeds limit"):
            service.request_override(rec, 'strategist_1', 'ACCEPT', current_state=current_state)
    
    def test_pit_window_constraint(self):
        """Should block pit before minimum lap."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_007', 'TRAFFIC', 'PIT_LAP_2', 0.55,
            'Early stop', 'LOW', time.time()
        )
        current_state = {'current_lap': 2}
        
        with pytest.raises(ValueError, match="Pit before minimum lap"):
            service.request_override(rec, 'strategist_1', 'ACCEPT', current_state=current_state)
    
    def test_safe_action_passes(self):
        """Should allow safe action."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_008', 'TRAFFIC', 'PIT_LAP_20', 0.85,
            'Safe pit window', 'MEDIUM', time.time()
        )
        current_state = {
            'fuel_remaining': 50.0,
            'tire_age_laps': 18,
            'temperatures': {'ICE': 120.0, 'BATTERY': 55.0},
            'current_lap': 19
        }
        
        override = service.request_override(rec, 'strategist_1', 'ACCEPT', current_state=current_state)
        
        assert override.safety_validated == True


class TestConfirmationProtocol:
    def test_confirmation_high_confidence_reject(self):
        """High-confidence rejection requires confirmation."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_009', 'TRAFFIC', 'PIT_LAP_25', 0.85,  # >70% confidence
            'Optimal window', 'MEDIUM', time.time()
        )
        
        override = service.request_override(rec, 'strategist_1', 'REJECT')
        
        assert override.confirmation_required == True
    
    def test_confirmation_safety_critical(self):
        """Safety-critical actions require confirmation."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_010', 'RISK', 'EMERGENCY_STOP', 0.65,
            'Critical component failure', 'CRITICAL', time.time()
        )
        
        override = service.request_override(rec, 'strategist_1', 'ACCEPT')
        
        assert override.confirmation_required == True
    
    def test_no_confirmation_low_confidence_accept(self):
        """Low-confidence acceptance doesn't require confirmation."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_011', 'WEATHER', 'MONITOR_CONDITIONS', 0.50,
            'Watch forecast', 'LOW', time.time()
        )
        
        override = service.request_override(rec, 'strategist_1', 'ACCEPT')
        
        assert override.confirmation_required == False


class TestPreferenceLearning:
    def test_learn_from_override(self):
        """Should learn from operator patterns."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_012', 'TRAFFIC', 'PIT_LAP_20', 0.75,
            'Pit window', 'MEDIUM', time.time()
        )
        
        service.request_override(rec, 'strategist_1', 'REJECT', override_reason='Prefer longer stint')
        
        assert 'strategist_1' in service.user_preferences
        assert len(service.user_preferences['strategist_1']) > 0
    
    def test_preference_accumulation(self):
        """Should accumulate similar preferences."""
        service = HumanOverrideService()
        
        # Create multiple similar rejections
        for i in range(3):
            rec = AIRecommendation(
                f'REC_0{13+i}', 'TRAFFIC', f'PIT_LAP_{20+i}', 0.75,
                'Pit window', 'MEDIUM', time.time()
            )
            service.request_override(rec, 'strategist_1', 'REJECT')
        
        prefs = service.user_preferences['strategist_1']
        # Should have same preference with increased frequency
        assert any(p.frequency >= 2 for p in prefs)
    
    def test_preference_suggestion(self):
        """Should suggest based on learned preferences."""
        service = HumanOverrideService()
        
        # Build preference history
        for i in range(5):
            rec = AIRecommendation(
                f'REC_0{16+i}', 'TRAFFIC', f'PIT_LAP_{20+i}', 0.75,
                'Pit window', 'MEDIUM', time.time()
            )
            service.request_override(rec, 'strategist_1', 'REJECT')
        
        # Test suggestion
        new_rec = AIRecommendation(
            'REC_021', 'TRAFFIC', 'PIT_LAP_25', 0.75,
            'Pit window', 'MEDIUM', time.time()
        )
        suggestion = service.get_preference_suggestion('strategist_1', new_rec)
        
        assert suggestion == 'REJECT'


class TestAuditTrail:
    def test_complete_audit_log(self):
        """Should log all decisions."""
        service = HumanOverrideService()
        
        rec1 = AIRecommendation('REC_022', 'TRAFFIC', 'PIT_LAP_20', 0.85, 'Window', 'MEDIUM', time.time())
        rec2 = AIRecommendation('REC_023', 'WEATHER', 'INTER_TIRES', 0.70, 'Rain', 'LOW', time.time())
        
        service.request_override(rec1, 'strategist_1', 'ACCEPT')
        service.request_override(rec2, 'strategist_1', 'REJECT')
        
        trail = service.get_audit_trail()
        
        assert len(trail) == 2
        assert all('timestamp' in entry for entry in trail)
        assert all('recommendation_id' in entry for entry in trail)
    
    def test_filter_by_operator(self):
        """Should filter audit by operator."""
        service = HumanOverrideService()
        
        rec1 = AIRecommendation('REC_024', 'TRAFFIC', 'PIT_LAP_20', 0.85, 'Window', 'MEDIUM', time.time())
        rec2 = AIRecommendation('REC_025', 'WEATHER', 'SLICK_TIRES', 0.70, 'Dry', 'LOW', time.time())
        
        service.request_override(rec1, 'strategist_1', 'ACCEPT')
        service.request_override(rec2, 'strategist_2', 'ACCEPT')
        
        trail = service.get_audit_trail(operator_id='strategist_1')
        
        assert len(trail) == 1
        assert trail[0]['operator_id'] == 'strategist_1'
    
    def test_time_range_filter(self):
        """Should filter by time range."""
        service = HumanOverrideService()
        
        start_time = time.time()
        rec1 = AIRecommendation('REC_026', 'TRAFFIC', 'PIT_LAP_20', 0.85, 'Window', 'MEDIUM', start_time)
        service.request_override(rec1, 'strategist_1', 'ACCEPT')
        
        time.sleep(0.1)
        mid_time = time.time()
        
        rec2 = AIRecommendation('REC_027', 'WEATHER', 'MONITOR', 0.60, 'Watch', 'LOW', time.time())
        service.request_override(rec2, 'strategist_1', 'ACCEPT')
        
        trail = service.get_audit_trail(start_time=mid_time)
        
        assert len(trail) == 1


class TestOperatorStats:
    def test_operator_statistics(self):
        """Should calculate operator statistics."""
        service = HumanOverrideService()
        
        # Create varied overrides
        for i in range(10):
            rec = AIRecommendation(f'REC_{28+i}', 'TRAFFIC', 'ACTION', 0.75, 'Test', 'MEDIUM', time.time())
            action = 'ACCEPT' if i < 6 else ('REJECT' if i < 9 else 'MODIFY')
            service.request_override(rec, 'strategist_1', action)
        
        stats = service.get_operator_stats('strategist_1')
        
        assert stats['total_overrides'] == 10
        assert stats['accept_rate'] == 0.6
        assert stats['reject_rate'] == 0.3
        assert stats['modify_rate'] == 0.1


class TestIntegration:
    def test_full_override_workflow(self):
        """Complete workflow: recommend → validate → override → learn → audit."""
        service = HumanOverrideService()
        
        # AI recommendation
        rec = AIRecommendation(
            'REC_038', 'MULTI_AGENT', 'SWAP_POSITION', 0.80,
            'Championship priority', 'HIGH', time.time()
        )
        
        # Safe state
        current_state = {
            'fuel_remaining': 45.0,
            'tire_age_laps': 22,
            'temperatures': {'ICE': 125.0, 'BATTERY': 58.0},
            'current_lap': 25
        }
        
        # Human override
        override = service.request_override(
            rec, 'strategist_1', 'ACCEPT',
            override_reason='Championship critical',
            current_state=current_state
        )
        
        # Verify workflow
        assert override.safety_validated == True
        assert override.confirmation_required == True  # HIGH risk
        assert len(service.user_preferences['strategist_1']) > 0
        
        # Check audit
        trail = service.get_audit_trail()
        assert len(trail) == 1
        assert trail[0]['ai_confidence'] == 0.80


class TestPerformance:
    def test_override_processing_speed(self):
        """Override processing should be <50ms."""
        service = HumanOverrideService()
        rec = AIRecommendation(
            'REC_039', 'TRAFFIC', 'PIT_LAP_20', 0.85,
            'Optimal window', 'MEDIUM', time.time()
        )
        
        # Warm-up
        service.request_override(rec, 'strategist_1', 'ACCEPT')
        
        start = time.perf_counter()
        service.request_override(rec, 'strategist_1', 'ACCEPT')
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.050, f"Too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
