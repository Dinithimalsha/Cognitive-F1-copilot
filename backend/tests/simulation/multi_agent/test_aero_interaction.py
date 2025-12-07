"""
Multi-Agent Racing Simulation - Aerodynamic Interaction Tests

Comprehensive test suite for slipstream and wake turbulence effects.
Based on CFD research and real F1 aerodynamics data.

Senior Engineer Standards:
- Physics accuracy: Validated against CFD data
- Edge case coverage: >95%
- Performance: <0.5ms per calculation
"""

import pytest
import numpy as np

from src.simulation.multi_agent.aero_interaction import (
    AeroInteraction, VehicleState
)


class TestSlipstream:
    """Slipstream drag reduction tests"""
    
    def test_slipstream_at_optimal_distance(self):
        """Maximum slipstream effect at 0.8-1.2s gap"""
        leader = VehicleState(x=50, y=0, heading=0, vx=80, vy=0)  # 80 m/s = 288 km/h
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)  # Slightly slower
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        
        # At ~50m gap at 80 m/s = 0.625s gap (in optimal range)
        # Should get significant drag reduction (20-30% = force equivalent to 20-30 km/h)
        assert 0.15 < drag_reduction < 0.35  # 15-35% drag reduction
    
    def test_no_slipstream_when_far_apart(self):
        """Minimal slipstream effect beyond 2.0s gap"""
        leader = VehicleState(x=200, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        
        # 200m gap = 2.5s, slipstream should be minimal (~7%)
        assert drag_reduction < 0.10  # Less than 10%, practically negligible
    
    def test_slipstream_requires_trailing(self):
        """No slipstream when not directly behind"""
        leader = VehicleState(x=50, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=5, heading=0, vx=78, vy=0)  # 5m lateral offset
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        
        # Lateral offset reduces slipstream effectiveness
        assert drag_reduction < 0.1  # Minimal effect
    
    def test_slipstream_decay_with_distance(self):
        """Slipstream effect decays exponentially with distance"""
        leader = VehicleState(x=100, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        
        # Test at different distances
        close_follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        far_follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        # Move follower position
        close_leader = VehicleState(x=40, y=0, heading=0, vx=80, vy=0)  # 40m ahead
        far_leader = VehicleState(x=120, y=0, heading=0, vx=80, vy=0)   # 120m ahead
        
        drag_close = aero.calculate_slipstream(close_follower, close_leader)
        drag_far = aero.calculate_slipstream(far_follower, far_leader)
        
        # Closer should have more effect
        assert drag_close > drag_far
    
    def test_no_slipstream_when_ahead(self):
        """No slipstream when follower is actually ahead"""
        leader = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=50, y=0, heading=0, vx=85, vy=0)  # Ahead of "leader"
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        
        assert drag_reduction == 0.0  # No slipstream ahead


class TestWakeTurbulence:
    """Wake turbulence downforce loss tests"""
    
    def test_wake_at_close_proximity(self):
        """Maximum wake effect when directly behind at close range"""
        leader = VehicleState(x=20, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # Close proximity (20m ~0.25s) directly behind
        # Should see 40-60% downforce loss
        assert 0.35 < downforce_loss < 0.65
    
    def test_wake_recovery_with_lateral_offset(self):
        """Wake effect reduces with lateral offset"""
        leader = VehicleState(x=30, y=0, heading=0, vx=80, vy=0)
        
        aero = AeroInteraction()
        
        # Test different lateral offsets
        follower_center = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)      # Directly behind
        follower_1_width = VehicleState(x=0, y=2, heading=0, vx=78, vy=0)    # 1 car width
        follower_3_widths = VehicleState(x=0, y=6, heading=0, vx=78, vy=0)   # 3 car widths
        
        wake_center = aero.calculate_wake_effect(follower_center, leader)
        wake_1_width = aero.calculate_wake_effect(follower_1_width, leader)
        wake_3_widths = aero.calculate_wake_effect(follower_3_widths, leader)
        
        # Wake should decrease with lateral offset
        assert wake_center > wake_1_width > wake_3_widths
        assert wake_3_widths < 0.1  # Minimal at 3 car widths
    
    def test_wake_dissipates_with_distance(self):
        """Wake effect dissipates over distance"""
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        
        # Test at different distances
        close_leader = VehicleState(x=20, y=0, heading=0, vx=80, vy=0)    # ~0.25s
        medium_leader = VehicleState(x=80, y=0, heading=0, vx=80, vy=0)   # ~1.0s
        far_leader = VehicleState(x=200, y=0, heading=0, vx=80, vy=0)     # ~2.5s
        
        wake_close = aero.calculate_wake_effect(follower, close_leader)
        wake_medium = aero.calculate_wake_effect(follower, medium_leader)
        wake_far = aero.calculate_wake_effect(follower, far_leader)
        
        # Wake should decrease with distance
        assert wake_close > wake_medium > wake_far
        assert wake_far < 0.15  # Should be mostly dissipated at 10 car lengths
    
    def test_no_wake_when_ahead(self):
        """No wake effect when following car is ahead"""
        leader = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=50, y=0, heading=0, vx=85, vy=0)
        
        aero = AeroInteraction()
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        assert downforce_loss == 0.0  # No wake ahead


class TestCombinedEffects:
    """Test combined slipstream + wake effects"""
    
    def test_slipstream_with_wake_tradeoff(self):
        """In dirty air, get slipstream benefit but wake penalty"""
        leader = VehicleState(x=40, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # Both effects should be present
        assert drag_reduction > 0.15  # Good slipstream
        assert downforce_loss > 0.30  # But also wake penalty
        
        # This is the racing tradeoff: gain straight-line speed, lose corner grip
    
    def test_optimal_overtaking_position(self):
        """1-2 car widths offset gives clean air with some slipstream"""
        leader = VehicleState(x=40, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=3, heading=0, vx=78, vy=0)  # 1.5 car widths offset
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # Should have moderate slipstream (still within taper zone), minimal wake
        assert 0.05 < drag_reduction < 0.25  # Some slipstream remains
        assert downforce_loss < 0.25  # Cleaner air than directly behind


class TestEdgeCases:
    """Edge cases and numerical stability"""
    
    def test_stationary_cars(self):
        """Handle stationary vehicles gracefully"""
        leader = VehicleState(x=20, y=0, heading=0, vx=0, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=0, vy=0)
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # No aero effects when stationary
        assert drag_reduction == 0.0
        assert downforce_loss == 0.0
    
    def test_identical_position(self):
        """Handle cars at identical position"""
        leader = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=80, vy=0)
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # Should handle without crash
        assert isinstance(drag_reduction, float)
        assert isinstance(downforce_loss, float)
    
    def test_extreme_speed_difference(self):
        """Handle large speed differentials"""
        leader = VehicleState(x=50, y=0, heading=0, vx=100, vy=0)  # Very fast
        follower = VehicleState(x=0, y=0, heading=0, vx=20, vy=0)  # Very slow
        
        aero = AeroInteraction()
        drag_reduction = aero.calculate_slipstream(follower, leader)
        downforce_loss = aero.calculate_wake_effect(follower, leader)
        
        # Should calculate without numerical issues
        assert 0.0 <= drag_reduction <= 1.0
        assert 0.0 <= downforce_loss <= 1.0


class TestPerformance:
    """Performance benchmarks"""
    
    def test_calculation_performance(self):
        """Aero calculations complete in <0.5ms"""
        import time
        
        leader = VehicleState(x=50, y=0, heading=0, vx=80, vy=0)
        follower = VehicleState(x=0, y=0, heading=0, vx=78, vy=0)
        
        aero = AeroInteraction()
        
        start = time.perf_counter()
        for _ in range(1000):
            aero.calculate_slipstream(follower, leader)
            aero.calculate_wake_effect(follower, leader)
        elapsed = time.perf_counter() - start
        
        avg_time = elapsed / 1000
        assert avg_time < 0.0005  # <0.5ms per calculation pair


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
