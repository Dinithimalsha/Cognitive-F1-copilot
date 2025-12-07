"""
Track Model and Generation for F1 2026 Simulation.

Implements:
- Spline-based track representation.
- Efficient spatial queries (Global to Frenet frame conversion).
- Procedural track generation (Circle, Oval).
- Track limit enforcement.

References:
- "Optimal Trajectory Planning for Race Cars" (Frenet Coordinates).
"""

import numpy as np
from typing import List, Tuple, Optional
from scipy.interpolate import CubicSpline
from dataclasses import replace

from .models import TrackPoint


class Track:
    """
    Represents a race track using a centerline spline.
    
    Provides methods to:
    - Get track properties at any distance (curvature, banking, etc.)
    - Convert World (x,y) <-> Frenet (s, n) coordinates.
    """
    
    def __init__(self, waypoints: List[TrackPoint], loop: bool = True):
        """
        Initialize track from ordered waypoints.
        
        Args:
            waypoints: List of TrackPoints defining the centerline.
            loop: Whether the track is a closed loop.
        """
        self.waypoints = waypoints
        self.loop = loop
        
        # Extract arrays for vectorized operations
        self.s_values = np.array([wp.distance for wp in waypoints])
        self.x_values = np.array([wp.position[0] for wp in waypoints])
        self.y_values = np.array([wp.position[1] for wp in waypoints])
        
        self.total_length = self.s_values[-1]
        
        # Create splines for smooth interpolation
        # Periodic boundary conditions if looping
        bc_type = 'periodic' if loop else 'not-a-knot'
        self.x_spline = CubicSpline(self.s_values, self.x_values, bc_type=bc_type)
        self.y_spline = CubicSpline(self.s_values, self.y_values, bc_type=bc_type)
        
        # Pre-calculate curvature from spline derivatives
        # k = (x'y'' - y'x'') / (x'^2 + y'^2)^(3/2)
        self._cache_curvature()
        
    def _cache_curvature(self):
        """Pre-calculate curvature along the track."""
        # We can sample at high resolution or use spline derivatives on demand
        # For efficiency, we'll use on-demand in get_point
        pass

    def get_point_at_distance(self, distance: float) -> TrackPoint:
        """
        Get interpolated track state at specific distance along centerline.
        
        Args:
            distance: Distance from start line (meters).
            
        Returns:
            TrackPoint with interpolated properties.
        """
        # Handle looping
        if self.loop:
            distance = distance % self.total_length
            
        # Interpolate position
        x = float(self.x_spline(distance))
        y = float(self.y_spline(distance))
        
        # Calculate derivatives for heading and curvature
        dx = float(self.x_spline(distance, 1))
        dy = float(self.y_spline(distance, 1))
        ddx = float(self.x_spline(distance, 2))
        ddy = float(self.y_spline(distance, 2))
        
        heading = np.arctan2(dy, dx)
        
        # Curvature formula
        denominator = (dx**2 + dy**2)**1.5
        curvature = (dx * ddy - dy * ddx) / (denominator + 1e-6)
        
        # Linear interpolation for other properties (width, banking, etc.)
        # Find indices
        idx = np.searchsorted(self.s_values, distance) - 1
        idx = max(0, min(idx, len(self.s_values) - 2))
        
        wp1 = self.waypoints[idx]
        wp2 = self.waypoints[idx + 1]
        
        alpha = (distance - wp1.distance) / (wp2.distance - wp1.distance)
        
        return TrackPoint(
            distance=distance,
            position=np.array([x, y, 0.0]), # Z ignored for now
            heading=heading,
            curvature=curvature,
            banking=wp1.banking + alpha * (wp2.banking - wp1.banking),
            elevation_change=0.0,
            grip_level=wp1.grip_level,
            width_left=wp1.width_left,
            width_right=wp1.width_right
        )

    def global_to_frenet(
        self, 
        position: np.ndarray, 
        guess_s: float
    ) -> Tuple[float, float]:
        """
        Convert global (x,y) to Frenet (s, n) coordinates.
        
        Args:
            position: [x, y, z] global position.
            guess_s: Previous distance along track (for optimization).
            
        Returns:
            Tuple of (s, n) where s is distance along track, n is lateral offset.
        """
        # Optimization: Search in a window around guess_s
        window_size = 100.0  # meters
        
        # Sample points around guess_s
        s_samples = np.linspace(guess_s - window_size/2, guess_s + window_size/2, 20)
        if self.loop:
            s_samples = s_samples % self.total_length
            
        # Find closest sample
        min_dist_sq = float('inf')
        best_s = guess_s
        
        for s in s_samples:
            px = self.x_spline(s)
            py = self.y_spline(s)
            dist_sq = (px - position[0])**2 + (py - position[1])**2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                best_s = s
                
        # Refine using gradient descent or simple fine search
        # For simulation speed, a fine grid search is often stable enough
        s_fine = np.linspace(best_s - 5.0, best_s + 5.0, 20)
        if self.loop:
            s_fine = s_fine % self.total_length
            
        for s in s_fine:
            px = self.x_spline(s)
            py = self.y_spline(s)
            dist_sq = (px - position[0])**2 + (py - position[1])**2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                best_s = s
                
        # Refine using gradient descent
        # Minimize distance^2 as a function of s
        s_opt = best_s
        learning_rate = 0.1
        for _ in range(10):  # Max 10 iterations
            px = self.x_spline(s_opt)
            py = self.y_spline(s_opt)
            dpx = self.x_spline(s_opt, 1)
            dpy = self.y_spline(s_opt, 1)
            
            # Gradient of distance^2 w.r.t. s
            # d/ds[(px-x)^2 + (py-y)^2] = 2(px-x)dpx + 2(py-y)dpy
            grad = 2 * ((px - position[0]) * dpx + (py - position[1]) * dpy)
            
            s_opt -= learning_rate * grad
            
            if self.loop:
                s_opt = s_opt % self.total_length
                
            # Check convergence
            if abs(grad) < 1e-6:
                break
                
        best_s = s_opt
        
        # Calculate lateral offset (n)
        track_pt = self.get_point_at_distance(best_s)
        dx = position[0] - track_pt.position[0]
        dy = position[1] - track_pt.position[1]
        
        # Cross product to determine side (left/right)
        tx = np.cos(track_pt.heading)
        ty = np.sin(track_pt.heading)
        
        cross = tx * dy - ty * dx
        n = np.sqrt(dx**2 + dy**2) * np.sign(cross)
        
        return best_s % self.total_length, n


class ProceduralTrackGenerator:
    """Generates simple tracks for training."""
    
    @staticmethod
    def generate_circular_track(radius: float = 100.0, resolution: float = 5.0) -> Track:
        """Generate a circular track."""
        circumference = 2 * np.pi * radius
        num_points = int(circumference / resolution)
        
        waypoints = []
        for i in range(num_points):
            s = i * resolution
            angle = s / radius
            
            x = radius * np.sin(angle)
            y = radius * (1 - np.cos(angle))
            heading = angle
            
            wp = TrackPoint(
                distance=s,
                position=np.array([x, y, 0.0]),
                heading=heading,
                curvature=1.0/radius,
                banking=0.0,
                elevation_change=0.0,
                grip_level=1.0,
                width_left=10.0,
                width_right=10.0
            )
            waypoints.append(wp)
            
        # Add closing point for periodic spline
        # Must match first point properties but at s=circumference
        first_wp = waypoints[0]
        last_wp = replace(first_wp)
        last_wp.distance = circumference
        # Ensure position is exactly same to avoid float errors
        last_wp.position = first_wp.position.copy()
        waypoints.append(last_wp)
            
        return Track(waypoints, loop=True)

    @staticmethod
    def generate_skidpad(radius: float = 50.0) -> Track:
        """Generate a constant radius skidpad."""
        return ProceduralTrackGenerator.generate_circular_track(radius)
