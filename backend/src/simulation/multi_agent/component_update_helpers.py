"""
Helper methods for component health updates and stress calculation.

To be added to MultiAgentF1Env class.
"""

def _update_components_from_action(self, action: np.ndarray, dt: float):
    """
    Update component health based on action taken.
    
    Args:
        action: [throttle/brake, steering]
        dt: Time step
    """
    throttle_brake, steering = action
    
    # Calculate power output (0-1 scale)
    if throttle_brake > 0:
        power_factor = throttle_brake  # 0-1
    else:
        power_factor = 0.0  # Braking doesn't use MGU-K power
    
    # Update MGU-K (electrical power deployment)
    mgu_power = power_factor * 350.0  # Scale to 350kW max (2026 spec)
    mgu_temp = 100.0 + (power_factor * 60.0 )  # 100-160°C range
    
    self.component_health['mgu_k'].update(
        power_output=mgu_power,
        temperature=mgu_temp,
        dt=dt
    )
    
    # Update Battery (discharge during acceleration)
    battery_temp = 70.0 + (power_factor * 25.0)  # 70-95°C range
    battery_discharge = power_factor * 100.0  # 0-100kW discharge rate
    
    self.component_health['battery'].update(
        temperature=battery_temp,
        charge_rate=0.0,  # Not charging during race
        discharge_rate=battery_discharge,
        dt=dt
    )
    
    # Update Aero (occasional DRS/mode switches)
    # Assume switching happens probabilistically based on speed
    speed = self.ego_state.vx
    if speed > 70.0 and self.np_random.rand() < 0.05:  # 5% chance per step at high speed
        aero_load = (speed / 100.0) ** 2 * 2000.0  # Aero load increases with speed²
        self.component_health['aero'].record_actuation(
            speed=speed,
            aero_load=aero_load
        )
    self.component_health['aero'].update(dt=dt)
    
    # Update ICE (engine)
    # RPM scales with speed and throttle
    rpm = 6000 + (speed / 100.0) * 6000  # 6000-12000 RPM range
    torque = power_factor * 300.0  # 0-300 N·m
    
    self.component_health['ice'].update(
        rpm=rpm,
        torque=torque,
        fuel_mix='normal',
        dt=dt
    )
    
    # Calculate current stress levels for reward calculation
    self._calculate_current_stress(power_factor, speed)


def _calculate_current_stress(self, power_factor: float, speed: float):
    """
    Calculate current component stress levels.
    
    Stress values in [0, 1] range where 1 = maximum stress.
    """
    # MGU-K stress (power + temperature)
    mgu_health = self.component_health['mgu_k'].state_of_health
    mgu_stress = power_factor * (1.0  - mgu_health / 100.0) * 0.5  # Higher stress when degraded
    
    # Battery stress (discharge rate + temperature)
    battery_capacity = self.component_health['battery'].capacity_percentage
    battery_stress = power_factor * (1.0 - battery_capacity / 100.0) * 0.3
    
    # Aero stress (actuation frequency - tracked internally)
    aero_stress = min(self.component_health['aero'].hydraulic_stress / 10.0, 1.0)
    
    # ICE stress (RPM + torque)
    ice_stress = (speed / 100.0) * power_factor
    
    self.current_stress = {
        'mgu_k': float(mgu_stress),
        'battery': float(battery_stress),
        'aero': float(aero_stress),
        'ice': float(ice_stress),
    }


def _calculate_stress_penalty(self) -> float:
    """
    Calculate stress penalty based on current component stress and health.
    
    Returns:
        Negative penalty value (0 to -1.0)
    """
    total_penalty = 0.0
    
    # MGU-K stress
    mgu_health = self.component_health['mgu_k'].state_of_health
    if mgu_health < 80:
        # Penalize high stress on degraded MGU-K
        mgu_penalty = self.current_stress['mgu_k'] * 0.2 * (100 - mgu_health) / 100
        total_penalty -= mgu_penalty
    
    # Battery stress
    battery_health = self.component_health['battery'].capacity_percentage
    if battery_health < 90:
        battery_penalty = self.current_stress['battery'] * 0.1
        total_penalty -= battery_penalty
    
    # Aero stress (high hydraulic stress)
    if self.current_stress['aero'] > 0.5:
        total_penalty -= 0.1
    
    # ICE stress (high RPM)
    if self.current_stress['ice'] > 0.8:
        total_penalty -= 0.15
    
    return float(total_penalty)


def _calculate_failure_penalty(self) -> float:
    """
    Calculate penalty for component failure (race-ending).
    
    Returns:
        Massive penalty if any component failed, 0 otherwise
    """
    # Check for component health reaching 0
    for comp_name, component in self.component_health.items():
        health = component.get_health_percentage()
        if health <= 0.0:
            return -100.0  # DNF penalty
    
    # Check for catastrophic aero failure
    stuck_prob = self.component_health['aero'].check_stuck_wing_probability()
    if stuck_prob > 0.5:  # High risk of stuck wing
        return -50.0  # Severe penalty
    
    return 0.0
