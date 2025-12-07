"""Unit Tests for MultiAgentCoordinationService - Phase 44"""
import pytest
import time
from strategic_oracle.multi_agent_coordination_service import (
    MultiAgentCoordinationService, AgentState, TeamOrder, StrategyConflict,
    CoordinatedDecision
)

class TestStrategyCoordination:
    def test_single_agent_no_conflict(self):
        """Single agent should have no conflicts."""
        service = MultiAgentCoordinationService()
        agent = AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250)
        
        decision = service.coordinate_strategy([agent], {'current_lap': 10})
        
        assert len(decision.affected_agents) == 1
        assert decision.affected_agents[0] == 'car_1'
    
    def test_multi_agent_coordination(self):
        """Multiple agents should be coordinated."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        
        decision = service.coordinate_strategy(agents, {'current_lap': 10})
        
        assert len(decision.affected_agents) == 2
        assert len(decision.actions) == 2
    
    def test_empty_agents_error(self):
        """Should error with empty agent list."""
        service = MultiAgentCoordinationService()
        
        with pytest.raises(ValueError, match="At least one agent required"):
            service.coordinate_strategy([], {'current_lap': 10})


class TestConflictDetection:
    def test_detect_pit_window_overlap(self):
        """Should detect overlapping pit windows."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A'),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B')
        ]
        proposed_actions = {'car_1': 'PIT_LAP_20', 'car_2': 'PIT_LAP_20'}
        
        conflicts = service.detect_conflicts(agents, proposed_actions)
        
        assert len(conflicts) > 0
        assert any(c.conflict_type == 'PIT_WINDOW' for c in conflicts)
    
    def test_detect_position_conflict(self):
        """Should detect position conflicts."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A'),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B')
        ]
        proposed_actions = {'car_1': 'MAINTAIN_POSITION_2', 'car_2': 'MAINTAIN_POSITION_2'}
        
        conflicts = service.detect_conflicts(agents, proposed_actions)
        
        assert len(conflicts) > 0
        assert any(c.conflict_type == 'POSITION' for c in conflicts)
    
    def test_no_conflict_different_actions(self):
        """No conflict when actions don't overlap."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A'),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B')
        ]
        proposed_actions = {'car_1': 'PIT_LAP_20', 'car_2': 'PIT_LAP_25'}
        
        conflicts = service.detect_conflicts(agents, proposed_actions)
        
        # Should have no conflicts or only low/medium severity
        assert all(c.severity != 'CRITICAL' for c in conflicts)
    
    def test_near_pit_overlap_detection(self):
        """Should detect near-overlaps within MIN_PIT_STAGGER."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A'),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B')
        ]
        # 1 lap apart, but MIN_PIT_STAGGER is 2
        proposed_actions = {'car_1': 'PIT_LAP_20', 'car_2': 'PIT_LAP_21'}
        
        conflicts = service.detect_conflicts(agents, proposed_actions)
        
        assert len(conflicts) > 0


class TestConflictResolution:
    def test_championship_priority(self):
        """Higher championship points should get priority."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', championship_points=250),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', championship_points=200)
        ]
        conflict = StrategyConflict('c1', ['car_1', 'car_2'], 'POSITION', 'HIGH')
        
        resolution = service.resolve_conflict(conflict, agents)
        
        assert 'car_1' in resolution  # Higher points agent
        assert 'championship' in resolution.lower() or 'priority' in resolution.lower()
    
    def test_stagger_pit_windows(self):
        """Pit windows should be staggered."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        conflict = StrategyConflict('c1', ['car_1', 'car_2'], 'PIT_WINDOW', 'HIGH')
        
        resolution = service.resolve_conflict(conflict, agents)
        
        assert 'stagger' in resolution.lower()
        assert str(service.MIN_PIT_STAGGER) in resolution
    
    def test_differentiate_tire_strategy(self):
        """Tire conflicts should differentiate strategies."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A'),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B')
        ]
        conflict = StrategyConflict('c1', ['car_1', 'car_2'], 'TIRE_CHOICE', 'MEDIUM')
        
        resolution = service.resolve_conflict(conflict, agents)
        
        assert 'differentiate' in resolution.lower() or 'soft' in resolution.lower()


class TestTeamOrders:
    def test_issue_position_swap_order(self):
        """Should issue position swap order."""
        service = MultiAgentCoordinationService()
        
        order = service.issue_team_order('TEAM', 'car_2', 'SWAP_POSITION', 'Championship priority', 'HIGH')
        
        assert order.from_agent == 'TEAM'
        assert order.to_agent == 'car_2'
        assert order.action == 'SWAP_POSITION'
        assert order.priority == 'HIGH'
        assert not order.executed
    
    def test_order_history_tracking(self):
        """Should track order history."""
        service = MultiAgentCoordinationService()
        
        service.issue_team_order('TEAM', 'car_1', 'HOLD_POSITION', 'Safety', 'MEDIUM')
        service.issue_team_order('TEAM', 'car_2', 'LET_PASS', 'Strategy', 'LOW')
        
        assert len(service.team_orders_history) == 2
        assert service.team_orders_history[0].order_id == 'ORDER_0001'
        assert service.team_orders_history[1].order_id == 'ORDER_0002'
    
    def test_order_priority_values(self):
        """Order priority should be valid."""
        service = MultiAgentCoordinationService()
        
        for priority in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']:
            order = service.issue_team_order('TEAM', 'car_1', 'MAINTAIN_GAP', 'Test', priority)
            assert order.priority == priority


class TestPitSynchronization:
    def test_synchronize_two_cars(self):
        """Should stagger pit stops for two cars."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        windows = {'car_1': [18, 19, 20], 'car_2': [18, 19, 20]}
        
        synced = service.synchronize_pit_stops(agents, windows)
        
        assert len(synced) == 2
        assert abs(synced['car_1'] - synced['car_2']) >= service.MIN_PIT_STAGGER
    
    def test_championship_priority_in_sync(self):
        """Higher championship points should pit first."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        windows = {'car_1': [20, 21, 22], 'car_2': [20, 21, 22]}
        
        synced = service.synchronize_pit_stops(agents, windows)
        
        # car_1 has more points, should get first choice (lower lap)
        assert synced['car_1'] <= synced['car_2']
    
    def test_empty_windows(self):
        """Should handle empty windows gracefully."""
        service = MultiAgentCoordinationService()
        agents = [AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A')]
        
        synced = service.synchronize_pit_stops(agents, {})
        
        assert synced == {}
    
    def test_optimal_window_selection(self):
        """Should select optimal window within constraints."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        windows = {'car_1': [18, 19, 20], 'car_2': [21, 22, 23]}  # Already staggered
        
        synced = service.synchronize_pit_stops(agents, windows)
        
        # Should select optimal laps from windows
        assert synced['car_1'] in windows['car_1']
        assert synced['car_2'] in windows['car_2']


class TestIntegration:
    def test_full_coordination_workflow(self):
        """Complete workflow: coordinate → detect → resolve → synchronize."""
        service = MultiAgentCoordinationService()
        
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        race_context = {'current_lap': 15, 'weather': 'dry'}
        
        # Coordinate strategy
        decision = service.coordinate_strategy(agents, race_context)
        
        # Verify complete workflow
        assert decision.decision_type == 'TEAM_STRATEGY'
        assert len(decision.affected_agents) == 2
        assert len(decision.actions) == 2
    
    def test_conflict_resolution_applied(self):
        """Resolved conflicts should be applied to final decision."""
        service = MultiAgentCoordinationService()
        
        agents = [
            AgentState('car_1', 1, 'SOFT', 16, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 16, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        
        decision = service.coordinate_strategy(agents, {'current_lap': 15})
        
        # If conflicts were detected and resolved, they should be in history
        if len(service.conflicts_resolved) > 0:
            assert all(c.resolution is not None for c in service.conflicts_resolved)


class TestPerformance:
    def test_coordination_speed(self):
        """Coordination should be <100ms."""
        service = MultiAgentCoordinationService()
        agents = [
            AgentState('car_1', 1, 'SOFT', 5, 100.0, 78.5, {'ICE': 95}, 'PLAN_A', 250),
            AgentState('car_2', 3, 'MEDIUM', 10, 95.0, 79.0, {'ICE': 90}, 'PLAN_B', 200)
        ]
        
        # Warm-up
        service.coordinate_strategy(agents, {'current_lap': 10})
        
        start = time.perf_counter()
        service.coordinate_strategy(agents, {'current_lap': 10})
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.100, f"Too slow: {elapsed*1000:.2f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
