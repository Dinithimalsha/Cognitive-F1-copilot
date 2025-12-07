"""
Powertrain Model for F1 2026 Hybrid System.

Implements:
- ICE (Internal Combustion Engine): 400 kW max
- MGU-K (Motor Generator Unit - Kinetic): 350 kW max deploy/harvest
- Energy management with 4 MJ battery capacity
- Gear selection logic
- 2026 regulations compliance (Manual Override, energy limits)

References:
- FIA 2026 Technical Regulations
- "Race Car Vehicle Dynamics" by Milliken & Milliken
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from .models import VehicleConfig, VehicleState, ControlInputs


class PowertrainModel:
    """
    2026 F1 Hybrid Powertrain Model.
    
    Key Features:
    - 50/50 ICE/Electric power split (400kW ICE + 350kW MGU-K)
    - 4 MJ battery capacity
    - 8.5 MJ energy recovery per lap
    - Manual Override: +350kW boost when following within 1s
    """
    
    # ICE Torque Curve (RPM -> Nm) - Simplified realistic curve
    # F1 engines produce ~500 Nm peak torque around 12,000 RPM
    _ICE_TORQUE_CURVE_RPM = np.array([
        10_500, 11_000, 11_500, 12_000, 12_500, 13_000, 13_500, 14_000, 14_500, 15_000
    ])
    _ICE_TORQUE_CURVE_NM = np.array([
        380, 420, 460, 500, 510, 505, 490, 470, 440, 400
    ])
    
    # Gear Ratios (1st to 8th)
    _GEAR_RATIOS = np.array([3.50, 2.50, 1.90, 1.50, 1.20, 1.00, 0.85, 0.72])
    
    # Efficiency constants
    _ICE_EFFICIENCY = 0.50  # 50% thermal efficiency (cutting-edge F1)
    _MGU_K_EFFICIENCY_DEPLOY = 0.95  # Electric motor efficiency
    _MGU_K_EFFICIENCY_HARVEST = 0.80  # Regenerative braking efficiency
    
    # Energy limits per 2026 regulations
    _MAX_ENERGY_DEPLOY_PER_LAP = 8.5e6  # 8.5 MJ (doubled from current)
    _MAX_ENERGY_HARVEST_PER_LAP = 8.5e6  # 8.5 MJ
    
    # Manual Override parameters
    _MANUAL_OVERRIDE_DISTANCE_THRESHOLD = 1.0  # seconds of time gap
    _MANUAL_OVERRIDE_MAX_SPEED = 337_000.0 / 3600  # 337 km/h -> m/s
    
    def __init__(self, config: VehicleConfig):
        """
        Initialize powertrain model.
        
        Args:
            config: Vehicle configuration with powertrain parameters
        """
        self.config = config
        
        # Runtime state
        self._energy_deployed_this_lap = 0.0  # J
        self._energy_harvested_this_lap = 0.0  # J
        
    def calculate_torque_and_power(
        self,
        state: VehicleState,
        controls: ControlInputs,
        dt: float,
        distance_to_car_ahead: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """
        Calculate total wheel torque and power from ICE + MGU-K.
        
        Args:
            state: Current vehicle state
            controls: Driver inputs
            dt: Time step in seconds
            distance_to_car_ahead: Distance to car ahead in meters (for Manual Override)
            
        Returns:
            Tuple of (total_wheel_torque, ice_power, mgu_k_power) in Nm and Watts
        """
        # 1. Calculate ICE contribution
        ice_torque = self._calculate_ice_torque(state.rpm, controls.throttle)
        ice_power = ice_torque * (state.rpm * 2 * np.pi / 60)  # Convert RPM to rad/s
        ice_power = np.clip(ice_power, 0, self.config.ice_max_power)
        
        # 2. Calculate MGU-K contribution
        if controls.brake > 0.1:
            # Harvesting mode (regenerative braking)
            mgu_k_power, energy_harvested = self._calculate_mgu_k_harvest(
                state, controls.brake, dt
            )
            self._energy_harvested_this_lap += energy_harvested
        else:
            # Deployment mode (power boost)
            mgu_k_power, energy_deployed = self._calculate_mgu_k_deploy(
                state, controls.energy_deploy_request, dt, distance_to_car_ahead
            )
            self._energy_deployed_this_lap += energy_deployed
        
        # 3. Calculate wheel torque
        # MGU-K is coupled to crankshaft (P2 hybrid)
        # Torque at crankshaft = ICE Torque + MGU-K Torque
        # MGU-K Torque = Power / Engine Speed (rad/s)
        
        engine_speed_rad_s = state.rpm * 2 * np.pi / 60
        if engine_speed_rad_s > 10.0:
            mgu_k_torque_crank = mgu_k_power / engine_speed_rad_s
        else:
            mgu_k_torque_crank = 0.0  # Avoid div by zero at standstill
            
        total_crank_torque = (ice_torque if controls.throttle > 0 else 0) + mgu_k_torque_crank
        
        # Apply gear ratio and final drive
        gear_ratio = self._GEAR_RATIOS[state.gear - 1] if 1 <= state.gear <= 8 else 1.0
        total_ratio = gear_ratio * self.config.final_drive_ratio
        
        wheel_torque = total_crank_torque * total_ratio
        
        return wheel_torque, ice_power, mgu_k_power
    
    def _calculate_ice_torque(self, rpm: float, throttle: float) -> float:
        """
        Calculate ICE torque from RPM and throttle position.
        
        Uses interpolated torque curve based on realistic F1 engine characteristics.
        
        Args:
            rpm: Engine RPM
            throttle: Throttle position (0.0-1.0)
            
        Returns:
            Torque in Nm
        """
        # Clamp RPM to valid range
        rpm_clamped = np.clip(rpm, self.config.min_rpm, self.config.max_rpm)
        
        # Interpolate torque curve
        base_torque = np.interp(
            rpm_clamped,
            self._ICE_TORQUE_CURVE_RPM,
            self._ICE_TORQUE_CURVE_NM
        )
        
        # Apply throttle and efficiency
        effective_torque = base_torque * throttle * self._ICE_EFFICIENCY
        
        # Rev Limiter (Hard Cut)
        # If RPM exceeds max, cut fuel (torque = 0)
        # Add a small buffer for soft cut if desired, but F1 is usually hard cut
        if rpm > self.config.max_rpm:
            effective_torque = -50.0 # Engine braking effect when hitting limiter
            
        return effective_torque
    
    def _calculate_mgu_k_deploy(
        self,
        state: VehicleState,
        energy_request: float,
        dt: float,
        distance_to_car_ahead: Optional[float],
    ) -> Tuple[float, float]:
        """
        Calculate MGU-K power deployment.
        
        Implements 2026 Manual Override:
        - Normal: up to 350kW deployment
        - Manual Override: additional 350kW boost when within 1s of car ahead
        
        Args:
            state: Vehicle state
            energy_request: Requested energy deployment (0.0-1.0)
            dt: Time step
            distance_to_car_ahead: Distance to car ahead (meters)
            
        Returns:
            Tuple of (power_deployed_W, energy_used_J)
        """
        # Check battery charge
        available_energy = state.battery_soc * self.config.battery_capacity
        if available_energy < 1000:  # Less than 1kJ remaining
            return 0.0, 0.0
        
        # Base deployment power
        base_power = energy_request * self.config.mgu_k_max_power
        
        # Manual Override check (2026 regulation)
        manual_override_active = False
        if distance_to_car_ahead is not None:
            # Convert distance to time gap at current speed
            velocity = np.linalg.norm(state.velocity[:2])
            if velocity > 1.0:  # Avoid division by zero
                time_gap = distance_to_car_ahead / velocity
                
                # Check if eligible for Manual Override
                if (time_gap < self._MANUAL_OVERRIDE_DISTANCE_THRESHOLD and
                    velocity < self._MANUAL_OVERRIDE_MAX_SPEED):
                    manual_override_active = True
                    base_power = self.config.mgu_k_max_power  # Full 350kW
        
        # Limit by available energy
        max_power_from_energy = available_energy / dt
        actual_power = min(base_power, max_power_from_energy)
        actual_power *= self._MGU_K_EFFICIENCY_DEPLOY
        
        # Calculate energy consumed
        energy_used = actual_power * dt / self._MGU_K_EFFICIENCY_DEPLOY
        
        # Update battery SoC
        state.battery_soc -= energy_used / self.config.battery_capacity
        state.battery_soc = np.clip(state.battery_soc, 0.0, 1.0)
        
        # Update power output in state
        state.mgu_k_power = actual_power
        
        return actual_power, energy_used
    
    def _calculate_mgu_k_harvest(
        self,
        state: VehicleState,
        brake_input: float,
        dt: float,
    ) -> Tuple[float, float]:
        """
        Calculate energy harvesting during braking.
        
        MGU-K recovers kinetic energy during braking, limited by:
        1. Maximum harvest rate (350kW)
        2. Available battery capacity
        3. Vehicle kinetic energy
        
        Args:
            state: Vehicle state
            brake_input: Brake pedal position (0.0-1.0)
            dt: Time step
            
        Returns:
            Tuple of (power_harvested_W (negative), energy_recovered_J)
        """
        # Check if battery is already full
        if state.battery_soc >= 1.0:
            return 0.0, 0.0
        
        # Available battery capacity
        available_capacity = (1.0 - state.battery_soc) * self.config.battery_capacity
        
        # Estimate harvestable power from braking
        # Power = Torque * Omega = (BrakeTorque * Input) * (Velocity / Radius)
        velocity = np.linalg.norm(state.velocity[:2])
        wheel_omega = velocity / self.config.wheel_radius
        kinetic_power_available = (
            self.config.max_brake_torque * brake_input * wheel_omega
        )
        
        # Limit to MGU-K maximum harvest rate
        harvest_power = min(
            kinetic_power_available,
            self.config.mgu_k_max_power
        ) * self._MGU_K_EFFICIENCY_HARVEST
        
        # Limit by battery capacity
        max_power_from_capacity = available_capacity / dt
        harvest_power = min(harvest_power, max_power_from_capacity)
        
        # Calculate recovered energy
        energy_recovered = harvest_power * dt
        
        # Update battery SoC
        state.battery_soc += energy_recovered / self.config.battery_capacity
        state.battery_soc = np.clip(state.battery_soc, 0.0, 1.0)
        
        # Update power (negative for harvesting)
        state.mgu_k_power = -harvest_power
        
        return -harvest_power, energy_recovered
    
    def select_optimal_gear(
        self,
        velocity: float,
        rpm: float,
        throttle: float,
    ) -> int:
        """
        Automatic gear selection to keep engine in optimal power band.
        
        Strategy:
        - Find gear that puts RPM closest to peak power (13,000)
        - Respect RPM limits (10,500 - 15,000)
        - At low speeds, default to 1st gear
        
        Args:
            velocity: Vehicle velocity (m/s)
            rpm: Current engine RPM (unused in this stateless calculation, but kept for API)
            throttle: Throttle position (unused in simple logic, but kept for API)
            
        Returns:
            Optimal gear (1-8)
        """
        if velocity < 10.0:  # Low speed
            return 1
            
        wheel_rpm = velocity * 60 / (2 * np.pi * self.config.wheel_radius)
        target_rpm = 13_000.0
        
        best_gear = 1
        min_diff = float('inf')
        
        for i, ratio in enumerate(self._GEAR_RATIOS):
            gear_num = i + 1
            # Engine RPM = Wheel RPM * Gear Ratio * Final Drive
            engine_rpm = wheel_rpm * ratio * self.config.final_drive_ratio
            
            # Penalize over-revving heavily
            if engine_rpm > self.config.max_rpm:
                diff = (engine_rpm - target_rpm) * 10.0
            # Penalize under-revving (lugging)
            elif engine_rpm < self.config.min_rpm:
                diff = (target_rpm - engine_rpm) * 5.0
            else:
                diff = abs(engine_rpm - target_rpm)
                
            if diff < min_diff:
                min_diff = diff
                best_gear = gear_num
                
        return best_gear
    
    def reset_lap_counters(self) -> None:
        """Reset energy counters at start of new lap."""
        self._energy_deployed_this_lap = 0.0
        self._energy_harvested_this_lap = 0.0
    
    def get_energy_stats(self) -> dict:
        """Get current energy statistics."""
        return {
            "deployed_this_lap_MJ": self._energy_deployed_this_lap / 1e6,
            "harvested_this_lap_MJ": self._energy_harvested_this_lap / 1e6,
            "battery_soc": -1,  # Will be set from state
            "deployment_limit_remaining_MJ": (
                self._MAX_ENERGY_DEPLOY_PER_LAP - self._energy_deployed_this_lap
            ) / 1e6,
        }
