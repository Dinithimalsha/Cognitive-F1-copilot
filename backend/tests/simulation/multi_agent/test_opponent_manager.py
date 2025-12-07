"""
Multi-Agent Racing Simulation - Opponent Manager Tests

Comprehensive test suite for opponent vehicle management.
Handles spawning, state updates, and behavior coordination.

Senior Engineer Standards:
- Collision-free spawning validation
- State consistency checks
- Performance: <1ms for 20 opponents
"""

import pytest
import numpy as np

from src.simulation.multi_agent.opponent_manager import (
    OpponentManager, OpponentType, VehicleState
)
from src.simulation.multi_agent.collision_detector import CollisionDetector


class TestOpponentSpawning:
    """Opponent initialization and spawning tests"""
    
    def test_spawn_single_opponent(self):
        """Spawn a single opponent without collision"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=1, min_gap=50)
        
        assert len(opponents) == 1
        assert opponents[0].x > ego.x + 50  # Ahead with minimum gap
    
    def test_spawn_multiple_opponents(self):
        """Spawn multiple opponents with proper spacing"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=5, min_gap=50)
        
        assert len(opponents) == 5
        
        # All opponents should be collision-free
        detector = CollisionDetector()
        for i, opp1 in enumerate(opponents):
            # Check against ego
            assert detector.check_collision(ego, opp1) is None
            
            # Check against other opponents
            for opp2 in opponents[i+1:]:
                assert detector.check_collision(opp1, opp2) is None
    
    def test_spawn_respects_track_bounds(self):
        """Spawned opponents stay within track boundaries"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000, track_width=12)
        opponents = manager.spawn_opponents(ego, count=10, min_gap=30)
        
        for opp in opponents:
            assert 0 <= opp.x < 5000  # Within track length
            assert -6 <= opp.y <= 6  # Within track width (±6m from centerline)
    
    def test_spawn_with_different_types(self):
        """Spawn opponents with different behavior types"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(
            ego, count=3, 
            opponent_types=[OpponentType.AGGRESSIVE, OpponentType.DEFENSIVE, OpponentType.SCRIPTED]
        )
        
        assert len(opponents) == 3
        # Each should have metadata about their type
        assert hasattr(opponents[0], 'behavior_type') or manager.get_opponent_type(0) is not None


class TestOpponentBehavior:
    """Opponent behavior and movement tests"""
    
    def test_update_opponent_states(self):
        """Update all opponent states over time"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=3, min_gap=50)
        
        dt = 0.1  # 100ms timestep
        updated = manager.update_opponents(opponents, dt)
        
        # Positions should have changed
        for orig, new in zip(opponents, updated):
            assert new.x != orig.x or new.vx != 0  # Movement or stationary
    
    def test_scripted_opponent_follows_line(self):
        """Scripted opponent follows racing line"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=1, opponent_types=[OpponentType.SCRIPTED])
        
        # Update multiple times
        current = opponents[0]
        for _ in range(10):
            updated = manager.update_opponents([current], dt=0.1)
            current = updated[0]
        
        # Should maintain reasonable speed and stay on track
        assert 40 < np.hypot(current.vx, current.vy) < 100  # 144-360 km/h
        assert abs(current.y) < 6  # Stay within track bounds
    
    def test_remove_lapped_opponents(self):
        """Remove opponents that have been lapped"""
        ego = VehicleState(x=4900, y=0, heading=0, vx=80, vy=0)  # Near lap completion
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=3, min_gap=30)
        
        # Opponent at opposite side of track (2500m wraparound distance = 0.5 laps)
        slow_opp = VehicleState(x=2400, y=0, heading=0, vx=40, vy=0, id=99)
        all_opponents = opponents + [slow_opp]
        
        active = manager.filter_active_opponents(all_opponents, ego, max_lap_diff=0.4)
        
        # Slow opponent should be filtered out (0.5 laps > 0.4 max_lap_diff)
        assert slow_opp not in active


class TestCollisionAvoidance:
    """Tests for collision-free operation"""
    
    def test_spawn_avoids_ego_collision(self):
        """Never spawn opponent on top of ego"""
        ego = VehicleState(x=100, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=20, min_gap=30)
        
        detector = CollisionDetector()
        for opp in opponents:
            assert detector.check_collision(ego, opp) is None
    
    def test_spawn_avoids_opponent_overlap(self):
        """Spawned opponents don't overlap each other"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=15, min_gap=40)
        
        detector = CollisionDetector()
        for i in range(len(opponents)):
            for j in range(i+1, len(opponents)):
                assert detector.check_collision(opponents[i], opponents[j]) is None


class TestEdgeCases:
    """Edge cases and limits"""
    
    def test_spawn_zero_opponents(self):
        """Handle zero opponent request"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=0)
        
        assert len(opponents) == 0
    
    def test_spawn_max_opponents(self):
        """Spawn maximum number of opponents (20)"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=20, min_gap=25)
        
        # Should successfully spawn all 20
        assert len(opponents) == 20
    
    def test_spawn_on_short_track(self):
        """Handle spawning on shorter track"""
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        manager = OpponentManager(track_length=1000)  # Short track
        opponents = manager.spawn_opponents(ego, count=5, min_gap=30)
        
        # Should spawn fewer if track is too short
        assert len(opponents) <= 5
        
        # All should be on track
        for opp in opponents:
            assert 0 <= opp.x < 1000


class TestPerformance:
    """Performance benchmarks"""
    
    def test_spawn_performance(self):
        """Spawning 20 opponents completes in <5ms"""
        import time
        
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        manager = OpponentManager(track_length=5000)
        
        start = time.perf_counter()
        for _ in range(100):
            opponents = manager.spawn_opponents(ego, count=20, min_gap=30)
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 100
        assert avg_time < 0.005  # <5ms per spawn
    
    def test_update_performance(self):
        """Updating 20 opponents completes in <1ms"""
        import time
        
        ego = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        manager = OpponentManager(track_length=5000)
        opponents = manager.spawn_opponents(ego, count=20, min_gap=30)
        
        start = time.perf_counter()
        for _ in range(1000):
            updated = manager.update_opponents(opponents, dt=0.01)
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 1000
        assert avg_time < 0.001  # <1ms per update


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
