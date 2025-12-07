"""
Phase 25: Trajectory Optimizer
Calculates the optimal racing line and velocity profile.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from typing import List, Dict, Tuple
from src.simulation.track import Track
from src.simulation.models import TrackPoint

class TrajectoryOptimizer:
    """
    Calculates an optimal racing line using geometric heuristics.
    
    Approach:
    1. Identify corners (high curvature zones).
    2. Place 'key points':
       - Entry: Outside of track
       - Apex: Inside of track (clipping point)
       - Exit: Outside of track
    3. Fit a spline through these key points.
    4. Calculate optimal velocity profile based on curvature (v = sqrt(mu*g / k)).
    """

    def __init__(self, track: Track):
        self.track = track
        self.friction_coeff = 1.5  # mu for F1 car (simplified)
        self.gravity = 9.81
        
        # Cache the optimal line
        self.optimal_line: List[Dict] = []
        self._calculate_optimal_line()

    def _calculate_optimal_line(self):
        """Generate the optimal racing line."""
        # 1. Analyze Track Curvature
        s_values = np.linspace(0, self.track.total_length, 200)
        curvatures = [self.track.get_point_at_distance(s).curvature for s in s_values]
        
        # 2. Identify Apexes (Local Maxima in Curvature)
        # Simple peak detection
        peaks = []
        threshold = 0.01 # Minimum curvature to consider a corner
        
        for i in range(1, len(curvatures) - 1):
            if abs(curvatures[i]) > threshold and \
               abs(curvatures[i]) > abs(curvatures[i-1]) and \
               abs(curvatures[i]) > abs(curvatures[i+1]):
                peaks.append(i)
                
        # 3. Generate Key Points for Spline
        key_points_s = []
        key_points_n = [] # Lateral offset (-1 to 1 normalized width)
        
        # Add start point
        key_points_s.append(0.0)
        key_points_n.append(0.0) # Center
        
        track_width = 10.0 # Assuming constant for now, or get from track
        
        for idx in peaks:
            s_apex = s_values[idx]
            k_apex = curvatures[idx]
            
            # Apex: Shift to inside
            # If k > 0 (left turn), inside is Left (+width)
            # If k < 0 (right turn), inside is Right (-width)
            # Wait, standard Frenet: n > 0 is Left.
            # Curvature sign convention: usually k > 0 is Left turn.
            
            # Let's verify convention from Track class or assume standard.
            # Assuming k > 0 is Left Turn.
            # Inside of Left Turn is Left (+n)? No, inside of left turn is Left.
            # If I turn left, the center of curvature is to my left.
            # So I want to be on the Left side?
            # Wait. If I turn Left, the "inside" is the Left edge.
            # So n should be positive (if n is left).
            
            # Let's check Track.global_to_frenet cross product.
            # cross = tx*dy - ty*dx.
            # If track heads North (0,1), tx=0, ty=1.
            # Point is West (-1, 0). dx=-1, dy=0.
            # cross = 0 - 1*(-1) = 1. Sign is +1.
            # So Left is Positive n.
            
            # Apex (Inside):
            # Left Turn (k > 0) -> Apex is Left (n = +width)
            # Right Turn (k < 0) -> Apex is Right (n = -width)
            
            # However, we want to use the full width.
            # Let's say we use 80% of width to be safe.
            usage = 0.8
            
            if k_apex > 0: # Left Turn
                n_apex = track_width * usage
                n_entry = -track_width * usage # Outside (Right)
                n_exit = -track_width * usage # Outside (Right)
            else: # Right Turn
                n_apex = -track_width * usage
                n_entry = track_width * usage # Outside (Left)
                n_exit = track_width * usage # Outside (Left)
                
            # Entry/Exit points
            # Heuristic: 50m before/after? Or based on curvature decay?
            # Simple heuristic: 100m window
            s_entry = (s_apex - 50.0) % self.track.total_length
            s_exit = (s_apex + 50.0) % self.track.total_length
            
            # We need to handle wrapping carefully for sorting
            # For now, let's just add them and sort by s (handling wrap later if needed)
            # Simplified: Linear track logic for prototype
            
            key_points_s.extend([s_entry, s_apex, s_exit])
            key_points_n.extend([n_entry, n_apex, n_exit])
            
        # Sort by s
        # Combine and sort
        combined = sorted(zip(key_points_s, key_points_n), key=lambda x: x[0])
        key_points_s = [x[0] for x in combined]
        key_points_n = [x[1] for x in combined]
        
        # 4. Fit Spline for Lateral Offset n(s)
        # We use a periodic spline if track loops
        try:
            n_spline = CubicSpline(key_points_s, key_points_n, bc_type='periodic')
        except:
            # Fallback if not enough points or duplicate s
            n_spline = lambda s: 0.0
            
        # 5. Generate Dense Optimal Line
        self.optimal_line = []
        dense_s = np.linspace(0, self.track.total_length, 400)
        
        for s in dense_s:
            # Get track centerline point
            center_pt = self.track.get_point_at_distance(s)
            
            # Calculate optimal offset
            if isinstance(n_spline, CubicSpline):
                n_opt = float(n_spline(s))
            else:
                n_opt = 0.0
                
            # Calculate global position of optimal point
            # pos = center + n * normal_vector
            # normal is perpendicular to heading (-sin, cos)
            nx = -np.sin(center_pt.heading)
            ny = np.cos(center_pt.heading)
            
            opt_x = center_pt.position[0] + n_opt * nx
            opt_y = center_pt.position[1] + n_opt * ny
            
            # Calculate optimal velocity
            # Curvature of the NEW line would be better, but let's use track curvature 
            # modified by "corner cutting" factor.
            # Actually, the whole point of racing line is to reduce curvature.
            # k_opt approx k_center * (R / (R + width)) ?
            # Let's use a simplified physics model:
            # v_max = sqrt(mu * g / abs(k))
            # We clip k to avoid division by zero
            
            k_safe = max(abs(center_pt.curvature), 0.001)
            # Racing line reduces effective curvature by ~20-30% in apex
            k_effective = k_safe * 0.7 
            
            v_max = np.sqrt((self.friction_coeff * self.gravity) / k_effective)
            v_max = min(v_max, 340.0 / 3.6) # Cap at 340 km/h
            
            self.optimal_line.append({
                "s": float(s),
                "x": float(opt_x),
                "y": float(opt_y),
                "velocity": float(v_max * 3.6), # km/h
                "braking_zone": False # TODO: Implement braking logic
            })
            
        # Post-process for braking zones
        # If we need to slow down for a corner, we must brake BEFORE it.
        # Backward pass to enforce braking limits.
        max_decel = 4.0 * 9.81 # 4g braking
        
        for i in range(len(self.optimal_line) - 2, -1, -1):
            p_curr = self.optimal_line[i]
            p_next = self.optimal_line[i+1]
            
            ds = p_next['s'] - p_curr['s']
            if ds < 0: ds += self.track.total_length # Wrap around
            
            # v_curr^2 = v_next^2 + 2 * a * d
            # v_curr = sqrt(v_next^2 + 2 * a * d)
            v_next_ms = p_next['velocity'] / 3.6
            v_allowable = np.sqrt(v_next_ms**2 + 2 * max_decel * ds)
            
            current_v_ms = p_curr['velocity'] / 3.6
            
            if current_v_ms > v_allowable:
                p_curr['velocity'] = float(v_allowable * 3.6)
                p_curr['braking_zone'] = True

    def get_optimal_point(self, s: float) -> Dict:
        """Get optimal line point at specific distance."""
        # Simple nearest neighbor or interpolation
        # For visualization, just finding closest s is enough
        # We assume optimal_line is sorted by s
        
        # Binary search or interpolation
        # Since we have dense points, just finding index is fast
        idx = int((s / self.track.total_length) * len(self.optimal_line))
        idx = idx % len(self.optimal_line)
        return self.optimal_line[idx]

    def get_full_trajectory(self) -> List[Dict]:
        """Return the full pre-calculated trajectory."""
        return self.optimal_line
