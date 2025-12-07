"""
Physics Engine for F1 2026 Simulation.

Coordinates all physics subsystems (Powertrain, Aero, Tires) and performs
numerically stable integration using Semi-Implicit (Symplectic) Euler method.

Responsibilities:
- Calculate slip ratios and slip angles from vehicle motion
- Sum forces from all sources
- Integrate vehicle dynamics (velocity, position, orientation)
- Update subsystem states (tire thermal/wear, battery SoC)

Integration Method: Semi-Implicit Euler
- Better energy conservation than Explicit Euler
- Stable for mechanical/oscillatory systems
- Fixed computational cost (critical for 100Hz)

References:
- Pacejka, H. B. "Tyre and Vehicle Dynamics" (slip calculations)
- Hairer, E. "Geometric Numerical Integration" (symplectic methods)
"""

import numpy as np
import numpy.typing as npt
from typing import Tuple, Dict

from .models import VehicleConfig, VehicleState, ControlInputs, TrackPoint
from .powertrain import PowertrainModel
from .aero import ActiveAeroModel
from .tires import TireModel
from .track import Track
from .weather import WeatherModel, WeatherCondition
from typing import Optional


class PhysicsEngine:
    """
    High-fidelity vehicle dynamics integration engine.
    
    Uses Semi-Implicit Euler for numerical stability:
    v_{n+1} = v_n + a_n * dt
    p_{n+1} = p_n + v_{n+1} * dt  # Uses NEW velocity
    """
    
    # Physical constants
    GRAVITY = 9.81  # m/s^2
    AIR_DENSITY = 1.225  # kg/m^3 at sea level
    
    def __init__(
        self,
        config: VehicleConfig,
        track: Track,
        dt: float = 0.01,
        weather_model: Optional[WeatherModel] = None
    ):
        """
        Initialize physics engine.
        
        Args:
            config: Vehicle configuration
            track: Track model
            dt: Time step (default 0.01s = 100Hz)
            weather_model: Optional weather simulation model
        """
        self.config = config
        self.track = track
        self.dt = dt
        
        # Subsystem models
        self.powertrain = PowertrainModel(config)
        self.aero = ActiveAeroModel(config)
        self.tires = TireModel(config)
        self.weather = weather_model or WeatherModel()
        
    def step(
        self,
        state: VehicleState,
        controls: ControlInputs,
        distance_to_car_ahead: float = float('inf')
    ) -> VehicleState:
        """
        Advance simulation by one timestep using Semi-Implicit Euler.
        
        Args:
            state: Current vehicle state (will be modified in-place)
            controls: Driver/AI control inputs
            distance_to_car_ahead: Distance to car ahead (for Manual Override)
            
        Returns:
            Updated vehicle state (same object as input)
        """
        # 0. Update track position (Global → Frenet)
        s, n = self.track.global_to_frenet(
            state.position,
            guess_s=state.distance_along_track
        )
        state.distance_along_track = s
        state.lateral_offset = n
        
        track_point = self.track.get_point_at_distance(s)
        
        # 1. Update Active Aero (mode switching with cooldown)
        self.aero.update(state, controls.requested_aero_mode, self.dt)
        
        # 2. Calculate Normal Loads (weight + downforce)
        drag, df_front, df_rear = self.aero.calculate_forces(state, self.AIR_DENSITY)
        
        total_downforce = df_front + df_rear
        static_load_per_wheel = (self.config.mass * self.GRAVITY) / 4.0
        
        # Simplified load distribution (assume 50/50 front/rear)
        # In reality, this depends on weight transfer during accel/brake
        normal_loads = np.array([
            static_load_per_wheel + df_front / 2,  # FL
            static_load_per_wheel + df_front / 2,  # FR
            static_load_per_wheel + df_rear / 2,   # RL
            static_load_per_wheel + df_rear / 2,   # RR
        ])
        
        # 3. Calculate Slip Ratios and Slip Angles
        slip_ratios, slip_angles = self._calculate_slip(state, controls, track_point)
        
        # 3.5. Update Weather & Get Grip Multiplier
        self.weather.step(self.dt)
        weather_grip = self.weather.get_grip_multiplier(state.tire_compound.value)
        
        # 4. Calculate Tire Forces (with weather modifier)
        fx_tires, fy_tires = self.tires.calculate_forces(
            state, slip_ratios, slip_angles, normal_loads
        )
        
        # Apply weather grip reduction
        fx_tires *= weather_grip
        fy_tires *= weather_grip
        
        # 5. Calculate Powertrain Force
        # CRITICAL: Update Engine State (RPM & Gear) based on current velocity
        # This ensures the powertrain model has the correct context
        velocity_mag = np.linalg.norm(state.velocity[:2])
        
        # Calculate Wheel RPM
        # RPM = (v / (2*pi*r)) * 60
        wheel_rpm = (velocity_mag / self.config.wheel_radius) * 60 / (2 * np.pi)
        
        # Automatic Gear Selection (if in auto mode, which we assume for now)
        # We pass the *current* RPM/Throttle, but the method primarily uses velocity
        best_gear = self.powertrain.select_optimal_gear(
            velocity_mag, state.rpm, controls.throttle
        )
        state.gear = best_gear
        
        # Calculate Engine RPM based on new gear
        # Engine RPM = Wheel RPM * Gear Ratio * Final Drive
        gear_ratio = self.powertrain._GEAR_RATIOS[state.gear - 1]
        state.rpm = wheel_rpm * gear_ratio * self.config.final_drive_ratio
        
        # Enforce RPM limits (Rev Limiter / Idle)
        state.rpm = np.clip(state.rpm, self.config.min_rpm, self.config.max_rpm)
        
        # Now calculate torque with the updated state
        wheel_torque, ice_power, mgu_k_power = self.powertrain.calculate_torque_and_power(
            state, controls, self.dt, distance_to_car_ahead
        )
        
        # Convert torque to force: F = T / r
        wheel_force = wheel_torque / self.config.wheel_radius
        
        # Update state with power outputs
        state.ice_power = ice_power
        state.mgu_k_power = mgu_k_power
        
        # 6. Sum Forces (Vehicle Frame)
        # RWD Implementation with Traction Control/Limit
        
        # Drive Force from Powertrain (Total)
        drive_force_total = wheel_torque / self.config.wheel_radius
        
        # Distribute to Rear Wheels (RWD)
        drive_force_per_wheel = drive_force_total / 2.0
        
        # Calculate Traction Limit for Rear Wheels
        # Limit = mu * Fz
        # We use the mu calculated in tire model (simplified access here)
        # For now, approximate using peak grip from config
        # TODO: Get exact mu from TireModel
        mu_rear = 1.6 # Realistic F1 slick grip
        traction_limit_rl = mu_rear * normal_loads[2]
        traction_limit_rr = mu_rear * normal_loads[3]
        
        # Apply Traction Limit (Burnout logic)
        fx_rl = min(drive_force_per_wheel, traction_limit_rl)
        fx_rr = min(drive_force_per_wheel, traction_limit_rr)
        
        # Check for wheelspin (if torque exceeds grip)
        if drive_force_per_wheel > traction_limit_rl:
            # Wheelspin! Increase tire temp/wear significantly
            # We can hack this by modifying slip ratios for next step
            pass
            
        # Braking Forces (from Tire Model)
        # If braking, use the negative Fx calculated by Pacejka
        if controls.brake > 0:
            # F1 braking: ~5G deceleration (combined tire + aero braking)
            # Max brake force = brake input * max_brake_torque / wheel_radius
            brake_force_per_wheel = (
                controls.brake * self.config.max_brake_torque / self.config.wheel_radius
            )
            
            # Apply to all 4 wheels (F1 has balanced braking)
            total_brake_force = brake_force_per_wheel * 4
            
            # Add aerodynamic braking (drag increases with speed)
            # At high speed, drag provides significant braking assistance
            total_brake_force += drag * 0.5  # Aero contributes 50% of its drag as brake assist
            
            F_long = -total_brake_force
        else:
            # Accelerating (RWD)
            # Front wheels drag slightly (rolling resistance - ignored for now)
            # Rear wheels push
            F_long = fx_rl + fx_rr - drag
        
        # Lateral: tire lateral forces
        F_lat = fy_tires.sum()
        
        # 7. Semi-Implicit Euler Integration
        # a = F / m
        # v_{n+1} = v_n + a * dt
        # p_{n+1} = p_n + v_{n+1} * dt  (uses NEW velocity)
        
        mass = self.config.mass
        
        # Acceleration (vehicle frame: forward, left)
        a_long = F_long / mass
        a_lat = F_lat / mass
        
        # Update velocity (in vehicle frame, then transform to world)
        # Simplified: assume heading is fixed for this timestep
        heading = state.heading
        
        # Current velocity components in world frame
        v_x = state.velocity[0]
        v_y = state.velocity[1]
        
        # Rotate acceleration to world frame
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        
        a_world_x = a_long * cos_h - a_lat * sin_h
        a_world_y = a_long * sin_h + a_lat * cos_h
        
        # Semi-Implicit Euler: velocity update
        state.velocity[0] += a_world_x * self.dt
        state.velocity[1] += a_world_y * self.dt
        
        # Position update (using NEW velocity)
        state.position[0] += state.velocity[0] * self.dt
        state.position[1] += state.velocity[1] * self.dt
        
        # Update heading based on yaw rate (simplified)
        # For full dynamics, we'd calculate yaw moment from lat forces
        # Simplified: assume car follows track curvature
        velocity_mag = np.linalg.norm(state.velocity[:2])
        if velocity_mag > 1.0:  # Avoid division by zero
            # Yaw rate from curvature: omega = v * kappa
            desired_yaw_rate = velocity_mag * track_point.curvature
            state.yaw_rate = desired_yaw_rate  # Simplified: instant convergence
        else:
            state.yaw_rate = 0.0
            
        state.heading += state.yaw_rate * self.dt
        state.heading = (state.heading + np.pi) % (2 * np.pi) - np.pi  # Wrap to [-pi, pi]
        
        # 8. Update subsystem states
        # Tire thermal and wear
        self.tires.update_state(
            state, fx_tires, fy_tires, slip_ratios, slip_angles, velocity_mag, self.dt
        )
        
        # Time tracking
        state.current_lap_time += self.dt
        
        return state
    
    def _calculate_slip(
        self,
        state: VehicleState,
        controls: ControlInputs,
        track_point: TrackPoint
    ) -> Tuple[npt.NDArray, npt.NDArray]:
        """
        Calculate tire slip ratios and slip angles.
        
        Slip Ratio (longitudinal):
        κ = (v_wheel - v_vehicle) / max(v_vehicle, v_min)
        
        Slip Angle (lateral):
        α = arctan(v_lateral / v_longitudinal)
        
        Args:
            state: Vehicle state
            controls: Control inputs
            track_point: Current track point
            
        Returns:
            Tuple of (slip_ratios [4], slip_angles [4]) in radians
        """
        # Vehicle velocity components
        velocity_mag = np.linalg.norm(state.velocity[:2])
        
        if velocity_mag < 0.1:
            # Stationary: no slip
            return np.zeros(4), np.zeros(4)
        
        # Wheel speeds (simplified: all wheels rotate at same speed)
        # In reality, differential would cause inner/outer wheel speed differences
        # Wheel RPM from vehicle speed
        wheel_rpm = (velocity_mag / self.config.wheel_radius) * 60 / (2 * np.pi)
        
        # Driven wheel speed based on throttle/brake
        # If throttle: wheels try to spin faster
        # If brake: wheels try to spin slower
        
        if controls.throttle > 0.1:
            # Acceleration: wheels spin faster than ground speed
            # Slip ratio positive
            effective_wheel_speed = velocity_mag * (1.0 + 0.2 * controls.throttle)
        elif controls.brake > 0.1:
            # Braking: wheels spin slower than ground speed
            # Slip ratio negative
            effective_wheel_speed = velocity_mag * (1.0 - 0.3 * controls.brake)
        else:
            # Coasting: minimal slip
            effective_wheel_speed = velocity_mag
        
        # Slip ratio: (v_wheel - v_vehicle) / v_vehicle
        slip_ratio = (effective_wheel_speed - velocity_mag) / max(velocity_mag, 0.1)
        slip_ratios = np.full(4, slip_ratio)
        
        # Slip angles (simplified: same for all wheels)
        # Real implementation would account for steering geometry (Ackermann)
        # α = arctan(v_y / v_x) - steering_angle
        
        # Lateral velocity relative to heading
        # For simplicity, assume slip angle ~0 when driving straight
        # In corners, slip angle depends on lateral accel and tire stiffness
        
        # Very simplified: slip angle proportional to steering input
        slip_angle = controls.steering * 0.1  # Max ~6 degrees at full steering
        slip_angles = np.full(4, slip_angle)
        
        return slip_ratios, slip_angles
