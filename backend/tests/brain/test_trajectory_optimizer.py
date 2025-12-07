"""
Unit tests for TrajectoryOptimizer.
"""

import pytest
import numpy as np
from src.brain.trajectory_optimizer import TrajectoryOptimizer
from src.simulation.track import ProceduralTrackGenerator

class TestTrajectoryOptimizer:
    
    @pytest.fixture
    def track(self):
        # Create a simple circular track
        return ProceduralTrackGenerator.generate_circular_track(radius=100.0)
        
    @pytest.fixture
    def optimizer(self, track):
        return TrajectoryOptimizer(track)
        
    def test_initialization(self, optimizer):
        """Test that optimizer initializes and calculates a line."""
        assert optimizer.track is not None
        assert len(optimizer.optimal_line) > 0
        
    def test_optimal_line_structure(self, optimizer):
        """Test that optimal line points have correct structure."""
        point = optimizer.get_optimal_point(0.0)
        assert 's' in point
        assert 'x' in point
        assert 'y' in point
        assert 'velocity' in point
        assert 'braking_zone' in point
        
    def test_velocity_profile(self, optimizer):
        """Test that velocity is calculated and reasonable."""
        # For a 100m radius circle:
        # k = 1/100 = 0.01
        # v = sqrt(mu * g / k) = sqrt(1.5 * 9.81 / 0.01) = sqrt(1471.5) ≈ 38.3 m/s ≈ 138 km/h
        # The optimizer might cut the corner slightly, so curvature might be lower -> higher speed
        
        point = optimizer.get_optimal_point(0.0)
        v_kmh = point['velocity']
        
        # Check range
        assert v_kmh > 100.0
        assert v_kmh < 350.0 # Should not exceed cap
        
    def test_get_optimal_point(self, optimizer):
        """Test retrieval of points."""
        # Test wrap around
        p1 = optimizer.get_optimal_point(0.0)
        p2 = optimizer.get_optimal_point(optimizer.track.total_length + 10.0)
        p3 = optimizer.get_optimal_point(10.0)
        
        # p2 and p3 should be close/same
        assert abs(p2['x'] - p3['x']) < 1.0
        assert abs(p2['y'] - p3['y']) < 1.0

if __name__ == "__main__":
    # Manual run
    track = ProceduralTrackGenerator.generate_circular_track(radius=100.0)
    opt = TrajectoryOptimizer(track)
    pt = opt.get_optimal_point(0.0)
    print(f"Optimal Point at s=0: {pt}")
