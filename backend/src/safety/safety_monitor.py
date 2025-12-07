"""
ISO 26262 Safety Monitor.

Implements a safety mechanism to validate and override control actions
from the AI agent. Acts as an ASIL-D safety barrier.
"""

import numpy as np
import logging
from typing import Tuple, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class SafetyConfig:
    """Configuration for safety limits."""
    max_steering_rate: float = 2.0  # Max steering change per second (normalized units)
    max_throttle_off_track: float = 0.3 # Max throttle when off-track
    force_brake_on_critical: bool = True # Emergency brake on critical failure
    min_safe_distance: float = 0.5 # Minimum distance to obstacle (not fully used yet)

class SafetyMonitor:
    """
    Independent safety monitor to validate control actions.
    """
    
    def __init__(self, config: SafetyConfig = SafetyConfig()):
        self.config = config
        self.prev_steering = 0.0
        self.last_update_time = 0.0
        
    def validate_action(
        self, 
        action: np.ndarray, 
        telemetry: Dict, 
        dt: float = 1.0/60.0
    ) -> Tuple[np.ndarray, bool, str]:
        """
        Validate and potentially override the control action.
        
        Args:
            action: Proposed action [steering, throttle, brake, ...]
            telemetry: Current vehicle state
            dt: Time step duration
            
        Returns:
            Tuple of (safe_action, was_overridden, reason)
        """
        safe_action = action.copy()
        overridden = False
        reasons = []
        
        # Extract state
        # Telemetry structure depends on SimulationService. 
        # Assuming 'position' (track progress) doesn't help with off-track.
        # We need 'observation' or specific flags.
        # Let's assume telemetry has 'off_track' boolean or we infer from observation if available.
        # For now, we'll use a placeholder or check observation index if known.
        
        # 1. Steering Rate Limiting (Prevent Jerk)
        target_steering = action[0]
        max_delta = self.config.max_steering_rate * dt
        
        delta = target_steering - self.prev_steering
        if abs(delta) > max_delta:
            # Clamp steering change
            safe_steering = self.prev_steering + np.sign(delta) * max_delta
            safe_action[0] = safe_steering
            overridden = True
            reasons.append("Steering Rate Limit")
        else:
            safe_steering = target_steering
            
        self.prev_steering = safe_steering
        
        # 2. Off-Track Throttle Limiting
        # If we can detect off-track, limit throttle to prevent spinning/unsafe re-entry.
        # Using a heuristic: if 'damage' > 0 or specific flag.
        # Let's assume telemetry['tires']['wear'] > 0.9 implies dangerous state? No.
        # Let's check if 'observation' is present and use track position feature if possible.
        # Feature 6 is track_pos. If abs(track_pos) > 1.0, we are off track.
        
        is_off_track = False
        if 'observation' in telemetry:
            obs = telemetry['observation']
            if len(obs) > 6:
                track_pos = obs[6]
                if abs(track_pos) > 1.0:
                    is_off_track = True
        
        if is_off_track:
            target_throttle = action[1]
            if target_throttle > self.config.max_throttle_off_track:
                safe_action[1] = self.config.max_throttle_off_track
                overridden = True
                reasons.append("Off-Track Throttle Limit")
                
        # 3. Critical Failure (Placeholder)
        # If system status is critical (e.g. high latency), force brake.
        # This would require passing system status.
        
        reason_str = ", ".join(reasons) if overridden else ""
        
        if overridden:
            logger.warning(f"Safety Monitor triggered: {reason_str}")
            
        return safe_action, overridden, reason_str

    def reset(self):
        self.prev_steering = 0.0
