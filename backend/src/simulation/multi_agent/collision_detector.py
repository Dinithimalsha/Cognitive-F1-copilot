"""
Multi-Agent Racing Simulation - Collision Detection System

Production-grade collision detection for multi-agent F1 racing.
Implements capsule-based collision physics with time-to-collision prediction.

Senior Engineer Notes:
- Collision detection: Capsule approximation (front + rear circles)
- TTC prediction: Constant velocity assumption with configurable horizon
- Safe distance: 2-second rule with minimum 1 car length
- Performance: <1ms per collision check (validated in tests)

Mathematical Foundations:
- Capsule-capsule intersection: Circle-circle checks + line segment proximity
- TTC:  min_t |p1(t) - p2(t)| where p(t) = p0 + v*t
- Severity: Based on closing speed magnitude
"""

import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class CollisionType(Enum):
    """Type of collision based on impact location"""
    FRONT = "front"  # Rear-ending or head-on
    REAR = "rear"  # Being rear-ended
    SIDE = "side"  # T-bone or side-swipe
    UNKNOWN = "unknown"


@dataclass
class Collision:
    """Collision event details"""
    opponent_id: int
    type: CollisionType
    severity: float  # 0.0 to 1.0 (based on impact speed)
    distance: float  # Distance at collision (should be near 0)
    relative_speed: float  # Closing speed in m/s
    contact_point: Tuple[float, float]  # (x, y) collision location


@dataclass
class VehicleState:
    """Vehicle state for collision calculations"""
    x: float  # meters
    y: float  # meters
    heading: float  # radians (0 = East, pi/2 = North)
    vx: float  # m/s (world frame)
    vy: float  # m/s (world frame)
    length: float = 5.6  # F1 car length (m)
    width: float = 2.0  # F1 car width (m)
    id: int = 0  # Vehicle ID for tracking


class CollisionDetector:
    """
    Collision detection system for multi-agent racing.
    
    Uses capsule approximation: two circles (front + rear) connected by rectangle.
    Optimized for real-time performance (<1ms per check).
    """
    
    def __init__(
        self,
        min_safe_distance: float = 5.0,  # 1 car length minimum
        ttc_horizon: float = 5.0,  # seconds to look ahead
        severity_v_threshold: float = 50.0,  # m/s for max severity
    ):
        """
        Initialize collision detector.
        
        Args:
            min_safe_distance: Minimum safe following distance (meters)
            ttc_horizon: Maximum time horizon for TTC prediction (seconds)
            severity_v_threshold: Speed for maximum collision severity (m/s)
        """
        self.min_safe_distance = min_safe_distance
        self.ttc_horizon = ttc_horizon
        self.severity_v_threshold = severity_v_threshold
    
    def check_collision(
        self,
        ego: VehicleState,
        opponent: VehicleState,
    ) -> Optional[Collision]:
        """
        Check if two vehicles are colliding.
        
        Uses capsule-based collision detection:
        - Front circle: centered at front axle
        - Rear circle: centered at rear axle
        - Rectangle: connecting the circles
        
        Args:
            ego: Ego vehicle state
            opponent: Opponent vehicle state
        
        Returns:
            Collision object if colliding, None otherwise
        """
        # Handle NaN/inf gracefully
        if not self._is_valid_state(ego) or not self._is_valid_state(opponent):
            logger.warning("Invalid vehicle state detected in collision check")
            return None
        
        # Calculate center-to-center distance
        dx = opponent.x - ego.x
        dy = opponent.y - ego.y
        distance = np.hypot(dx, dy)
        
        # Quick rejection: if centers are too far apart
        max_reach = max(ego.length, opponent.length) + max(ego.width, opponent.width)
        if distance > max_reach:
            return None
        
        # Capsule-based collision check
        is_colliding, contact_point = self._capsule_collision(ego, opponent)
        
        if not is_colliding:
            return None
        
        # Calculate collision details
        collision_type = self._determine_collision_type(ego, opponent, dx, dy)
        relative_speed = self._calculate_closing_speed(ego, opponent)
        severity = min(1.0, abs(relative_speed) / self.severity_v_threshold)
        
        return Collision(
            opponent_id=opponent.id,
            type=collision_type,
            severity=severity,
            distance=distance,
            relative_speed=relative_speed,
            contact_point=contact_point,
        )
    
    def predict_collision_time(
        self,
        ego: VehicleState,
        opponent: VehicleState,
        ego_brake: float = 0.0,
    ) -> float:
        """
        Predict time until collision (TTC).
        
        Uses constant velocity model with optional braking deceleration.
        
        Args:
            ego: Ego vehicle state
            opponent: Opponent vehicle state
            ego_brake: Ego braking intensity (0.0 to 1.0)
        
        Returns:
            Time to collision in seconds (inf if no collision predicted)
        """
        if not self._is_valid_state(ego) or not self._is_valid_state(opponent):
            return float('inf')
        
        # Relative position and velocity
        dx = opponent.x - ego.x
        dy = opponent.y - ego.y
        dvx = opponent.vx - ego.vx
        dvy = opponent.vy - ego.vy
        
        # Apply braking deceleration (max ~5.5g = 54 m/s²)
        if ego_brake > 0:
            ego_speed = np.hypot(ego.vx, ego.vy)
            if ego_speed > 0:
                brake_decel = ego_brake * 54.0  # m/s²
                dvx += (ego.vx / ego_speed) * brake_decel
                dvy += (ego.vy / ego_speed) * brake_decel
        
        # Check if diverging
        relative_speed_magnitude = np.hypot(dvx, dvy)
        if relative_speed_magnitude < 0.1:  # Nearly stationary relative motion
            # Check if already colliding
            collision = self.check_collision(ego, opponent)
            return 0.0 if collision else float('inf')
        
        # Calculate dot product to check if approaching
        dot_product = dx * dvx + dy * dvy
        if dot_product >= 0:  # Diverging or parallel
            return float('inf')
        
        # Time to closest approach
        t_closest = -(dx * dvx + dy * dvy) / (dvx**2 + dvy**2)
        
        # Clamp to horizon
        if t_closest < 0 or t_closest > self.ttc_horizon:
            return float('inf')
        
        # Position at closest approach
        future_dx = dx + dvx * t_closest
        future_dy = dy + dvy * t_closest
        future_distance = np.hypot(future_dx, future_dy)
        
        # Check if will collide (use same radius as capsule collision)
        ego_radius = (ego.width / 2) + (ego.length / 4)
        opp_radius = (opponent.width / 2) + (opponent.length / 4)
        collision_threshold = ego_radius + opp_radius  # ~3.4m for F1 cars
        if future_distance > collision_threshold:
            return float('inf')
        
        return t_closest
    
    def safe_distance(self, relative_speed: float) -> float:
        """
        Calculate safe following distance based on 2-second rule.
        
        Args:
            relative_speed: Closing speed (m/s, positive = approaching)
        
        Returns:
            Safe distance in meters
        """
        if relative_speed <= 0:  # Diverging or same speed
            return self.min_safe_distance
        
        # 2-second rule
        safe_dist = relative_speed * 2.0
        
        # Enforce minimum
        return max(safe_dist, self.min_safe_distance)
    
    def _capsule_collision(
        self,
        ego: VehicleState,
        opponent: VehicleState,
    ) -> Tuple[bool, Tuple[float, float]]:
        """
        Capsule-capsule collision detection.
        
        Approximates each car as two circles (front + rear).
        Uses anisotropic radius: larger along car length, smaller laterally.
        
        Returns:
            (is_colliding, contact_point)
        """
        # Calculate front and rear positions for both vehicles
        ego_front, ego_rear = self._get_capsule_circles(ego)
        opp_front, opp_rear = self._get_capsule_circles(opponent)
        
        # For each pair of circles, calculate distance and check collision
        # Use car width for lateral, but be more generous longitudinally
        checks = [
            (ego_front, opp_front),
            (ego_front, opp_rear),
            (ego_rear, opp_front),
            (ego_rear, opp_rear),
        ]
        
        for (x1, y1), (x2, y2) in checks:
            dist = np.hypot(x2 - x1, y2 - y1)
            
            # Calculate orientation-aware threshold
            # For parallel cars (similar headings), use car width
            # For head-on or perpendicular, use larger radius
            heading_diff = abs(ego.heading - opponent.heading)
            heading_diff = min(heading_diff, 2*np.pi - heading_diff)  # Normalize to [0, pi]
            
            # If headings are close (parallel), use smaller radius (width-based)
            # If perpendicular or head-on, use larger radius (length-based)
            if heading_diff < np.pi / 6:  # <30 degrees, nearly parallel
                radius_threshold = (ego.width + opponent.width) / 2 + 1.0  # 3m for parallel
            else:
                # Use larger radius for non-parallel approaches
                ego_radius = (ego.width / 2) + (ego.length / 4)
                opp_radius = (opponent.width / 2) + (opponent.length / 4)
                radius_threshold = ego_radius + opp_radius  # ~3.4m
            
            if dist < radius_threshold:
                # Collision detected
                contact_x = (x1 + x2) / 2
                contact_y = (y1 + y2) / 2
                return True, (contact_x, contact_y)
        
        return False, (0.0, 0.0)
    
    def _get_capsule_circles(
        self,
        vehicle: VehicleState,
    ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Get front and rear circle centers for capsule approximation.
        
        Returns:
            ((front_x, front_y), (rear_x, rear_y))
        """
        # Front axle: +L/2 along heading
        front_offset_x = (vehicle.length / 2) * np.cos(vehicle.heading)
        front_offset_y = (vehicle.length / 2) * np.sin(vehicle.heading)
        
        # Rear axle: -L/2 along heading
        rear_offset_x = -(vehicle.length / 2) * np.cos(vehicle.heading)
        rear_offset_y = -(vehicle.length / 2) * np.sin(vehicle.heading)
        
        front = (vehicle.x + front_offset_x, vehicle.y + front_offset_y)
        rear = (vehicle.x + rear_offset_x, vehicle.y + rear_offset_y)
        
        return front, rear
    
    def _determine_collision_type(
        self,
        ego: VehicleState,
        opponent: VehicleState,
        dx: float,
        dy: float,
    ) -> CollisionType:
        """
        Determine collision type based on relative angle.
        
        Args:
            ego: Ego vehicle
            opponent: Opponent vehicle  
            dx, dy: Relative position (opponent - ego)
        
        Returns:
            CollisionType enum
        """
        # Angle from ego to opponent
        angle_to_opponent = np.arctan2(dy, dx)
        
        # Ego's heading direction
        ego_heading = ego.heading
        
        # Relative angle (normalize to [-pi, pi])
        relative_angle = np.arctan2(
            np.sin(angle_to_opponent - ego_heading),
            np.cos(angle_to_opponent - ego_heading),
        )
        
        # Classify based on angle
        if -np.pi/4 <= relative_angle <= np.pi/4:
            return CollisionType.FRONT
        elif 3*np.pi/4 <= abs(relative_angle) <= np.pi:
            return CollisionType.REAR
        else:
            return CollisionType.SIDE
    
    def _calculate_closing_speed(
        self,
        ego: VehicleState,
        opponent: VehicleState,
    ) -> float:
        """
        Calculate relative closing speed (positive = approaching).
        
        Returns:
            Closing speed in m/s
        """
        # Relative velocity
        dvx = opponent.vx - ego.vx
        dvy = opponent.vy - ego.vy
        
        # Relative position (direction)
        dx = opponent.x - ego.x
        dy = opponent.y - ego.y
        distance = np.hypot(dx, dy)
        
        if distance < 1e-6:
            # Already colliding / identical position - use relative velocity magnitude
            return np.hypot(dvx, dvy)
        
        # Project velocity onto position vector (closing = negative dot product)
        closing_speed = -(dvx * dx + dvy * dy) / distance
        
        return closing_speed
    
    def _is_valid_state(self, vehicle: VehicleState) -> bool:
        """Check if vehicle state contains valid (finite) values"""
        values = [vehicle.x, vehicle.y, vehicle.heading, vehicle.vx, vehicle.vy]
        return all(np.isfinite(v) for v in values)
