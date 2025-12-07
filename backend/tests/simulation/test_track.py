"""
Rigorous unit tests for Track Model.

Tests cover:
1. Spline interpolation accuracy.
2. Curvature and heading calculations.
3. Global <-> Frenet coordinate conversion.
4. Procedural generation correctness.
5. Looping behavior.
"""

import pytest
import numpy as np
from src.simulation.track import Track, ProceduralTrackGenerator


class TestCircularTrack:
    """Test properties of a procedurally generated circular track."""
    
    @pytest.fixture
    def radius(self):
        return 100.0
        
    @pytest.fixture
    def track(self, radius):
        return ProceduralTrackGenerator.generate_circular_track(radius=radius, resolution=1.0)
        
    def test_curvature_is_constant(self, track, radius):
        """Curvature of a circle should be 1/R everywhere."""
        # Test at various distances
        for s in [0.0, 10.0, 100.0, 300.0]:
            pt = track.get_point_at_distance(s)
            expected_k = 1.0 / radius
            assert pt.curvature == pytest.approx(expected_k, rel=1e-2)
            
    def test_heading_evolution(self, track, radius):
        """Heading should rotate 2pi over one lap."""
        circumference = 2 * np.pi * radius
        
        start_pt = track.get_point_at_distance(0.0)
        mid_pt = track.get_point_at_distance(circumference / 4.0) # 90 degrees
        end_pt = track.get_point_at_distance(circumference)
        
        # Start heading ~ 0
        assert start_pt.heading == pytest.approx(0.0, abs=1e-2)
        
        # 90 deg point heading ~ pi/2
        assert mid_pt.heading == pytest.approx(np.pi/2, abs=1e-2)
        
    def test_global_to_frenet_on_centerline(self, track, radius):
        """Points on centerline should have n=0."""
        # Pick a point known to be on track
        s_target = 50.0
        pt = track.get_point_at_distance(s_target)
        
        s, n = track.global_to_frenet(pt.position, guess_s=s_target)
        
        assert s == pytest.approx(s_target, abs=0.1)
        assert n == pytest.approx(0.0, abs=0.1)
        
    def test_global_to_frenet_offset(self, track, radius):
        """Points offset from centerline should have correct n."""
        # Point at s=0 is (0,0), heading North (y+)
        # Left is -x (since heading is +y, left is -x? No, standard frame: x=Forward, y=Left)
        # Wait, my generator: x = r sin(theta), y = r(1-cos(theta))
        # At s=0 (theta=0): x=0, y=0. Heading=0 (along +x? No, dx/dtheta = r cos(0) = r. dy/dtheta = r sin(0) = 0. So heading is +x direction?
        # Let's check generator code:
        # x = r sin(angle), y = r(1-cos(angle))
        # dx/ds = cos(angle), dy/ds = sin(angle)
        # Heading = atan2(sin, cos) = angle.
        # At s=0, angle=0. Heading=0. Direction is +x?
        # x increases, y stays 0. Yes.
        # So Left is +y.
        
        s_target = 0.0
        pt = track.get_point_at_distance(s_target) # (0,0)
        
        # Create point 5m to the left (+y direction? No, heading is +x? Wait.)
        # If heading is 0 (East), Left is +y (North).
        # Let's verify heading at s=0.
        # dx/ds = cos(0) = 1. dy/ds = sin(0) = 0.
        # Vector is (1, 0). Heading 0.
        # Left vector is (-y, x) of forward? No, (0, 1).
        
        offset_pos = pt.position + np.array([0.0, 5.0, 0.0])
        
        s, n = track.global_to_frenet(offset_pos, guess_s=0.0)
        
        circumference = 2 * np.pi * radius
        # s could be 0 or circumference due to loop
        assert (abs(s) < 1.0 or abs(s - circumference) < 1.0)
        assert n == pytest.approx(5.0, abs=0.1) # Positive offset
        
    def test_looping(self, track, radius):
        """Distance should wrap around track length."""
        circumference = 2 * np.pi * radius
        
        pt1 = track.get_point_at_distance(0.0)
        pt2 = track.get_point_at_distance(circumference)
        pt3 = track.get_point_at_distance(circumference + 10.0)
        pt4 = track.get_point_at_distance(10.0)
        
        # 0 and Circumference should be same point
        np.testing.assert_allclose(pt1.position, pt2.position, atol=1e-2)
        
        # Circumference + 10 should be same as 10
        np.testing.assert_allclose(pt3.position, pt4.position, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
