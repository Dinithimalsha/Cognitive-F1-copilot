"""
Baseline controllers for F1 vehicle control.

Implements classical control algorithms for benchmarking the RL agent:
- PID Controller: Simple proportional-integral-derivative control
- Pure Pursuit Controller: Geometric path-following algorithm

These serve as baselines to measure RL agent performance improvements.
"""

import numpy as np
import numpy.typing as npt
from typing import Tuple, Optional
from dataclasses import dataclass

from src.simulation.models import VehicleState
from src.simulation.track import Track


@dataclass
class PIDGains:
    """PID controller gains."""
    kp: float  # Proportional gain
    ki: float  # Integral gain
    kd: float  # Derivative gain


class PIDController:
    """
    PID controller for F1 vehicle.
    
    Controls:
    - Steering: P-controller based on lateral offset error
    - Speed: PD-controller based on target speed error
    """
    
    def __init__(
        self,
        target_speed: float = 70.0,  # m/s (~250 km/h)
        steering_gains: Optional[PIDGains] = None,
        speed_gains: Optional[PIDGains] = None,
    ):
        """
        Initialize PID controller.
        
        Args:
            target_speed: Target speed in m/s
            steering_gains: PID gains for steering control
            speed_gains: PID gains for speed control
        """
        self.target_speed = target_speed
        
        # Default gains tuned for F1 vehicle
        self.steering_gains = steering_gains or PIDGains(
            kp=0.5,   # Proportional: react to current error
            ki=0.0,   # Integral: disabled for racing (causes overshoot)
            kd=0.2,   # Derivative: damping to prevent oscillation
        )
        
        self.speed_gains = speed_gains or PIDGains(
            kp=0.1,   # Proportional: moderate response
            ki=0.0,   # Integral: disabled
            kd=0.05,  # Derivative: smooth braking
        )
        
        # State for integral and derivative terms
        self.lateral_error_integral = 0.0
        self.last_lateral_error = 0.0
        self.speed_error_integral = 0.0
        self.last_speed_error = 0.0
        
    def reset(self) -> None:
        """Reset controller state."""
        self.lateral_error_integral = 0.0
        self.last_lateral_error = 0.0
        self.speed_error_integral = 0.0
        self.last_speed_error = 0.0
    
    def compute_action(
        self,
        state: VehicleState,
        track: Track,
        dt: float = 0.01
    ) -> npt.NDArray[np.float64]:
        """
        Compute control action.
        
        Args:
            state: Current vehicle state
            track: Track reference
            dt: Time step
            
        Returns:
            Action array [steering, throttle, brake, aero_mode, energy_deploy]
        """
        # Steering control based on lateral offset
        lateral_error = state.lateral_offset
        
        # PID terms for steering
        p_term = self.steering_gains.kp * lateral_error
        self.lateral_error_integral += lateral_error * dt
        i_term = self.steering_gains.ki * self.lateral_error_integral
        d_term = self.steering_gains.kd * (lateral_error - self.last_lateral_error) / dt
        
        steering = -(p_term + i_term + d_term)  # Negative because positive offset = right
        steering = np.clip(steering, -1.0, 1.0)
        
        self.last_lateral_error = lateral_error
        
        # Speed control
        current_speed = np.linalg.norm(state.velocity)
        speed_error = self.target_speed - current_speed
        
        # PD control for throttle/brake
        p_speed = self.speed_gains.kp * speed_error
        d_speed = self.speed_gains.kd * (speed_error - self.last_speed_error) / dt
        
        speed_control = p_speed + d_speed
        
        # Convert to throttle/brake
        if speed_control > 0:
            throttle = np.clip(speed_control, 0.0, 1.0)
            brake = 0.0
        else:
            throttle = 0.0
            brake = np.clip(-speed_control, 0.0, 1.0)
        
        # Convert throttle/brake to [-1, 1] range (as expected by environment)
        throttle_normalized = throttle * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        brake_normalized = brake * 2.0 - 1.0
        
        self.last_speed_error = speed_error
        
        # Simple heuristics for aero and energy
        # Use Z-mode (high downforce) always for stability
        aero_mode = -1.0  # Z-mode
        
        # Deploy energy when accelerating
        energy_deploy = 1.0 if throttle > 0.5 else -1.0
        
        return np.array([
            steering,
            throttle_normalized,
            brake_normalized,
            aero_mode,
            energy_deploy
        ])


class PurePursuitController:
    """
    Pure Pursuit controller for path following.
    
    Geometric algorithm that:
    1. Looks ahead on the centerline by a distance proportional to speed
    2. Calculates steering angle to reach that lookahead point
    3. Controls speed based on curvature
    """
    
    def __init__(
        self,
        lookahead_time: float = 0.5,  # seconds
        min_lookahead: float = 10.0,  # meters
        max_lookahead: float = 50.0,  # meters
        base_speed: float = 70.0,  # m/s
        curvature_speed_factor: float = 20.0,  # speed reduction factor
    ):
        """
        Initialize Pure Pursuit controller.
        
        Args:
            lookahead_time: Lookahead time (higher = smoother but less responsive)
            min_lookahead: Minimum lookahead distance
            max_lookahead: Maximum lookahead distance
            base_speed: Base target speed on straights
            curvature_speed_factor: How much to slow down in corners
        """
        self.lookahead_time = lookahead_time
        self.min_lookahead = min_lookahead
        self.max_lookahead = max_lookahead
        self.base_speed = base_speed
        self.curvature_speed_factor = curvature_speed_factor
        
    def reset(self) -> None:
        """Reset controller state (none for pure pursuit)."""
        pass
    
    def compute_action(
        self,
        state: VehicleState,
        track: Track,
        dt: float = 0.01
    ) -> npt.NDArray[np.float64]:
        """
        Compute control action using Pure Pursuit algorithm.
        
        Args:
            state: Current vehicle state
            track: Track reference
            dt: Time step
            
        Returns:
            Action array [steering, throttle, brake, aero_mode, energy_deploy]
        """
        # Calculate lookahead distance based on speed
        current_speed = np.linalg.norm(state.velocity)
        lookahead_dist = np.clip(
            current_speed * self.lookahead_time,
            self.min_lookahead,
            self.max_lookahead
        )
        
        # Get lookahead point on track
        lookahead_s = state.distance_along_track + lookahead_dist
        lookahead_point = track.get_point_at_distance(lookahead_s % track.total_length)
        
        # Calculate steering angle using pure pursuit geometry
        # Transform lookahead point to vehicle frame
        dx = lookahead_point.position[0] - state.position[0]
        dy = lookahead_point.position[1] - state.position[1]
        
        # Rotate to vehicle frame
        cos_h = np.cos(state.heading)
        sin_h = np.sin(state.heading)
        local_x = dx * cos_h + dy * sin_h
        local_y = -dx * sin_h + dy * cos_h
        
        # Pure pursuit formula: steering = atan(2 * L * sin(alpha) / lookahead_dist)
        # Simplified: steering ~ 2 * lateral_offset / lookahead_dist
        alpha = np.arctan2(local_y, local_x)
        steering = np.clip(2.0 * alpha, -1.0, 1.0)
        
        # Speed control based on upcoming curvature
        current_point = track.get_point_at_distance(state.distance_along_track)
        curvature = abs(current_point.curvature)
        
        # Reduce speed in corners (simplified friction circle model)
        target_speed = self.base_speed / (1.0 + curvature * self.curvature_speed_factor)
        
        speed_error = target_speed - current_speed
        
        # Simple proportional control for throttle/brake
        if speed_error > 2.0:
            throttle = 1.0
            brake = 0.0
        elif speed_error < -2.0:
            throttle = 0.0
            brake = min(abs(speed_error) / 10.0, 1.0)
        else:
            throttle = max(0.0, speed_error / 10.0)
            brake = 0.0
        
        # Convert to normalized range
        throttle_normalized = throttle * 2.0 - 1.0
        brake_normalized = brake * 2.0 - 1.0
        
        # Aero: use X-mode on straights, Z-mode in corners
        aero_mode = -1.0 if curvature > 0.01 else 1.0
        
        # Energy: deploy when accelerating out of corners
        energy_deploy = 1.0 if (throttle > 0.5 and curvature < 0.01) else -1.0
        
        return np.array([
            steering,
            throttle_normalized,
            brake_normalized,
            aero_mode,
            energy_deploy
        ])
