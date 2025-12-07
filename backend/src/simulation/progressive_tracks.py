"""
Phase 23: Progressive Track Generation

Creates 5-stage track progression from trivial to challenging.
"""
import numpy as np
from src.simulation.track import Track, ProceduralTrackGenerator
from src.simulation.models import TrackPoint


class ProgressiveTrackGenerator:
    """Generates tracks with progressive difficulty for curriculum learning."""
    
    @staticmethod
    def generate_straight_track(length: float = 5000.0) -> Track:
        """Stage 0: Straight line track (TRIVIALLY EASY)."""
        waypoints = []
        n_points = 10
        
        for i in range(n_points):
            s = (i / (n_points - 1)) * length
            waypoints.append(TrackPoint(
                distance=s,
                position=np.array([s, 0.0, 0.0]),
                heading=0.0,
                curvature=0.0,
                banking=0.0,
                elevation_change=0.0,
                grip_level=1.0,
                width_left=10.0,
                width_right=10.0
            ))
        
        return Track(waypoints, loop=False)
    
    @staticmethod
    def generate_gentle_curve_track(radius: float = 5000.0) -> Track:
        """Stage 1: Very gentle curve."""
        waypoints = []
        arc_angle = 90.0
        n_points = 20
        
        for i in range(n_points + 1):
            angle = np.radians(arc_angle * i / n_points)
            x = radius * np.sin(angle)
            y = radius * (1 - np.cos(angle))
            s = (i / n_points) * (radius * np.radians(arc_angle))
            
            waypoints.append(TrackPoint(
                distance=s,
                position=np.array([x, y, 0.0]),
                heading=angle,
                curvature=1.0/radius,
                banking=0.0,
                elevation_change=0.0,
                grip_level=1.0,
                width_left=10.0,
                width_right=10.0
            ))
        
        return Track(waypoints, loop=False)
    
    @staticmethod
    def generate_moderate_curve_track(radius: float = 2000.0) -> Track:
        """Stage 2: Moderate curve."""
        waypoints = []
        arc_angle = 180.0
        n_points = 30
        
        for i in range(n_points + 1):
            angle = np.radians(arc_angle * i / n_points)
            x = radius * np.sin(angle)
            y = radius * (1 - np.cos(angle))
            s = (i / n_points) * (radius * np.radians(arc_angle))
            
            waypoints.append(TrackPoint(
                distance=s,
                position=np.array([x, y, 0.0]),
                heading=angle,
                curvature=1.0/radius,
                banking=0.0,
                elevation_change=0.0,
                grip_level=1.0,
                width_left=10.0,
                width_right=10.0
            ))
        
        return Track(waypoints, loop=False)
    
    @staticmethod
    def generate_tight_curve_track(radius: float = 1000.0) -> Track:
        """Stage 3: Tight curve."""
        waypoints = []
        arc_angle = 270.0
        n_points = 40
        
        for i in range(n_points + 1):
            angle = np.radians(arc_angle * i / n_points)
            x = radius * np.sin(angle)
            y = radius * (1 - np.cos(angle))
            s = (i / n_points) * (radius * np.radians(arc_angle))
            
            waypoints.append(TrackPoint(
                distance=s,
                position=np.array([x, y, 0.0]),
                heading=angle,
                curvature=1.0/radius,
                banking=0.0,
                elevation_change=0.0,
                grip_level=1.0,
                width_left=10.0,
                width_right=10.0
            ))
        
        return Track(waypoints, loop=False)
    
    @staticmethod
    def generate_circular_track(radius: float = 1000.0) -> Track:
        """Stage 4: Full circular track."""
        return ProceduralTrackGenerator.generate_circular_track(radius=radius)
    
    @classmethod
    def get_track_for_stage(cls, stage: int) -> Track:
        """Get appropriate track for curriculum stage (0-4)."""
        if stage == 0:
            return cls.generate_straight_track(length=5000.0)
        elif stage == 1:
            return cls.generate_gentle_curve_track(radius=5000.0)
        elif stage == 2:
            return cls.generate_moderate_curve_track(radius=2000.0)
        elif stage == 3:
            return cls.generate_tight_curve_track(radius=1000.0)
        elif stage == 4:
            return cls.generate_circular_track(radius=1000.0)
        else:
            raise ValueError(f"Invalid stage: {stage}. Must be 0-4.")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PHASE 23: PROGRESSIVE TRACK GENERATION TEST")
    print("="*60 + "\n")
    
    for stage in range(5):
        track = ProgressiveTrackGenerator.get_track_for_stage(stage)
        track_type = ["straight", "gentle curve", "moderate curve", "tight curve", "circular"][stage]
        loop_type = "closed" if track.loop else "open"
        print(f"Stage {stage} ({track_type}): {track.total_length:.0f}m, {loop_type} loop")
    
    print("\n✅ All tracks generated successfully!\n")
