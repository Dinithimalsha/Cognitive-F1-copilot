"""
PID Controller for F1 Vehicle Control.

A baseline controller using Proportional-Integral-Derivative logic
for steering and throttle control.
"""

import numpy as np
from typing import Tuple, Dict

class PIDController:
    """
    PID Controller for lateral (steering) and longitudinal (speed) control.
    """
    
    def __init__(
        self,
        kp_steer: float = 0.8,
        ki_steer: float = 0.0,
        kd_steer: float = 0.1,
        kp_speed: float = 1.0,
        ki_speed: float = 0.1,
        kd_speed: float = 0.05
    ):
        self.kp_steer = kp_steer
        self.ki_steer = ki_steer
        self.kd_steer = kd_steer
        
        self.kp_speed = kp_speed
        self.ki_speed = ki_speed
        self.kd_speed = kd_speed
        
        # State
        self.prev_steer_error = 0.0
        self.int_steer_error = 0.0
        
        self.prev_speed_error = 0.0
        self.int_speed_error = 0.0
        
    def compute_action(
        self, 
        cte: float, 
        current_speed: float, 
        target_speed: float
    ) -> Tuple[float, float]:
        """
        Compute control action.
        
        Args:
            cte: Cross Track Error (normalized -1 to 1)
            current_speed: Current vehicle speed
            target_speed: Target vehicle speed
            
        Returns:
            Tuple of (steering, acceleration)
            - steering: [-1, 1]
            - acceleration: [-1, 1] (positive=throttle, negative=brake)
        """
        # --- Lateral Control (Steering) ---
        # Error is CTE. We want CTE -> 0.
        # If CTE is positive (car is to right of center), we steer left (negative).
        steer_error = cte
        self.int_steer_error += steer_error
        diff_steer_error = steer_error - self.prev_steer_error
        
        steering = -(
            self.kp_steer * steer_error + 
            self.ki_steer * self.int_steer_error + 
            self.kd_steer * diff_steer_error
        )
        self.prev_steer_error = steer_error
        
        # --- Longitudinal Control (Speed) ---
        speed_error = target_speed - current_speed
        self.int_speed_error += speed_error
        diff_speed_error = speed_error - self.prev_speed_error
        
        accel = (
            self.kp_speed * speed_error + 
            self.ki_speed * self.int_speed_error + 
            self.kd_speed * diff_speed_error
        )
        self.prev_speed_error = speed_error
        
        # Clip outputs
        steering = np.clip(steering, -1.0, 1.0)
        accel = np.clip(accel, -1.0, 1.0)
        
        return float(steering), float(accel)
        
    def reset(self):
        """Reset internal state."""
        self.prev_steer_error = 0.0
        self.int_steer_error = 0.0
        self.prev_speed_error = 0.0
        self.int_speed_error = 0.0
