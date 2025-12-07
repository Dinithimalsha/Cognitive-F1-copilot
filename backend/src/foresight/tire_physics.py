"""
Physics-based tire degradation model with thermal dynamics.

This module implements a thermodynamically accurate tire model that tracks:
- Tire temperature evolution
- Energy dissipation through friction
- Wear accumulation
- Grip degradation

Based on industry-standard tire physics used in sim racing and motorsport engineering.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class TireCompound(Enum):
    """F1 tire compound types with different characteristics."""
    SOFT = "soft"
    MEDIUM = "medium"
    HARD = "hard"
    INTERMEDIATE = "intermediate"
    WET = "wet"


@dataclass
class TireParameters:
    """Physical parameters for tire model."""
    # Thermal properties
    thermal_mass: float  # J/K (heat capacity)
    thermal_conductivity: float  # W/(m·K)
    thermal_inertia: float  # Seconds to reach equilibrium
    optimal_temp: float  # °C
    optimal_temp_range: Tuple[float, float]  # °C
    
    # Wear properties
    base_wear_rate: float  # mm/km
    thermal_wear_factor: float  # Wear increase per °C above optimal
    energy_wear_factor: float  # Wear per unit of tire energy
    
    # Performance properties
    peak_grip: float  # Coefficient of friction at optimal condition
    grip_falloff_rate: float  # Grip loss per mm of wear
    
    @classmethod
    def from_compound(cls, compound: TireCompound) -> 'TireParameters':
        """Get parameters for a specific tire compound."""
        params = {
            TireCompound.SOFT: cls(
                thermal_mass=2500.0,
                thermal_conductivity=0.15,
                thermal_inertia=15.0,
                optimal_temp=95.0,
                optimal_temp_range=(85.0, 105.0),
                base_wear_rate=0.08,  # Wears fastest
                thermal_wear_factor=0.012,
                energy_wear_factor=0.00015,
                peak_grip=1.95,  # Highest grip
                grip_falloff_rate=0.025
            ),
            TireCompound.MEDIUM: cls(
                thermal_mass=2800.0,
                thermal_conductivity=0.13,
                thermal_inertia=20.0,
                optimal_temp=90.0,
                optimal_temp_range=(80.0, 100.0),
                base_wear_rate=0.055,  # Medium wear
                thermal_wear_factor=0.008,
                energy_wear_factor=0.0001,
                peak_grip=1.85,  # Medium grip
                grip_falloff_rate=0.018
            ),
            TireCompound.HARD: cls(
                thermal_mass=3100.0,
                thermal_conductivity=0.11,
                thermal_inertia=25.0,
                optimal_temp=85.0,
                optimal_temp_range=(75.0, 95.0),
                base_wear_rate=0.035,  # Wears slowest
                thermal_wear_factor=0.005,
                energy_wear_factor=0.00007,
                peak_grip=1.75,  # Lowest grip
                grip_falloff_rate=0.012
            )
        }
        return params.get(compound, params[TireCompound.MEDIUM])


class PhysicsTireModel:
    """
    Physics-based tire degradation model with thermodynamic simulation.
    
    Models the tire as a thermodynamic system where:
    1. Friction work generates heat (Q_in)
    2. Heat conducts to the environment (Q_out)
    3. Temperature affects wear rate and grip
    4. Wear accumulation reduces grip over time
    
    Energy conservation: dE/dt = Q_in - Q_out - W_wear
    """
    
    def __init__(
        self,
        compound: TireCompound = TireCompound.MEDIUM,
        initial_temp: float = 80.0,
        ambient_temp: float = 25.0,
        track_temp: float = 40.0
    ):
        """
        Initialize physics tire model.
        
        Args:
            compound: Tire compound type
            initial_temp: Initial tire temperature (°C)
            ambient_temp: Ambient air temperature (°C)
            track_temp: Track surface temperature (°C)
        """
        self.compound = compound
        self.params = TireParameters.from_compound(compound)
        
        # State variables
        self.tire_temp = initial_temp  # °C
        self.wear = 0.0  # mm of tread depth lost
        self.distance_traveled = 0.0  # km
        
        # Environmental conditions
        self.ambient_temp = ambient_temp
        self.track_temp = track_temp
        
        # Energy tracking (for testing conservation)
        self.total_energy_in = 0.0  # J
        self.total_energy_out = 0.0  # J
        self.total_wear_energy = 0.0  # J
    
    def step(
        self,
        speed: float,
        lateral_g: float,
        longitudinal_g: float,
        dt: float = 0.04
    ) -> Dict[str, float]:
        """
        Update tire state for one timestep.
        
        Args:
            speed: Vehicle speed (km/h)
            lateral_g: Lateral acceleration (g units)
            longitudinal_g: Longitudinal acceleration (g units)
            dt: Timestep duration (seconds)
        
        Returns:
            Dictionary with current state values
        """
        # Convert speed to m/s
        speed_ms = speed / 3.6
        
        # Calculate tire energy (sliding power)
        # E_tire = μ * N * v_slip
        # Simplified: proportional to speed and g-forces
        normal_force = 9.81 * (1.0 + abs(lateral_g))  # Approximate
        slip_velocity = speed_ms * (abs(lateral_g) + abs(longitudinal_g)) * 0.1
        tire_energy = self.current_grip() * normal_force * slip_velocity
        
        # Friction work (heat generated) - this is the power input
        friction_work = tire_energy * dt  # J
        self.total_energy_in += friction_work
        
        # Heat dissipation (Newton's law of cooling)
        # Q = h * A * (T_tire - T_ambient) * dt
        # Simplified with effective heat transfer coefficient
        temp_diff = self.tire_temp - self.ambient_temp
        
        # Heat dissipation needs to be stronger to allow cooling
        # Using a more realistic heat transfer model
        heat_transfer_coeff = self.params.thermal_conductivity * 100.0  # Effective h*A
        heat_dissipated = heat_transfer_coeff * temp_diff * dt
        self.total_energy_out += abs(heat_dissipated)  # Always positive for accounting
        
        # Update temperature
        net_heat = friction_work - heat_dissipated
        delta_temp = net_heat / self.params.thermal_mass
        self.tire_temp += delta_temp
        
        # Calculate wear
        # Wear increases with:
        # 1. Base wear rate (compound-dependent)
        # 2. Temperature above optimal
        # 3. Tire energy (sliding)
        
        distance_km = speed_ms * dt / 1000.0
        self.distance_traveled += distance_km
        
        temp_above_optimal = max(0, self.tire_temp - self.params.optimal_temp)
        thermal_wear_factor = 1.0 + self.params.thermal_wear_factor * temp_above_optimal
        energy_wear_factor = 1.0 + self.params.energy_wear_factor * tire_energy
        
        wear_delta = (
            self.params.base_wear_rate 
            * distance_km 
            * thermal_wear_factor 
            * energy_wear_factor
        )
        self.wear += wear_delta
        
        # Energy lost to wear (material removal)
        # Wear energy should be proportional to the actual mechanical work done
        # Use tire_energy as basis since that's the sliding that causes wear
        wear_energy = tire_energy * dt * 0.05  # 5% of friction work goes to wear
        self.total_wear_energy += wear_energy
        
        return {
            'tire_temp': self.tire_temp,
            'wear': self.wear,
            'grip': self.current_grip(),
            'performance': self.performance_factor(),
            'friction_work': friction_work,
            'heat_dissipated': heat_dissipated,
            'wear_energy': wear_energy,
            'tire_energy': tire_energy,
            'distance_traveled': self.distance_traveled
        }
    
    def current_grip(self) -> float:
        """
        Calculate current grip coefficient based on temperature and wear.
        
        Returns:
            Grip coefficient (0-2 typical range)
        """
        # Temperature factor (parabolic around optimal)
        temp_opt_min, temp_opt_max = self.params.optimal_temp_range
        if temp_opt_min <= self.tire_temp <= temp_opt_max:
            temp_factor = 1.0  # In optimal range
        elif self.tire_temp < temp_opt_min:
            # Cold tires: linear falloff
            temp_factor = 0.7 + 0.3 * (self.tire_temp / temp_opt_min)
        else:
            # Overheated tires: exponential falloff
            overheat = self.tire_temp - temp_opt_max
            temp_factor = np.exp(-overheat / 20.0)  # Rapid degradation
        
        # Wear factor (linear degradation)
        wear_factor = max(0, 1.0 - self.params.grip_falloff_rate * self.wear)
        
        return self.params.peak_grip * temp_factor * wear_factor
    
    def performance_factor(self) -> float:
        """
        Normalized performance factor (0-1).
        
        Returns:
            Performance factor where 1.0 = peak performance, 0.0 = no grip
        """
        return self.current_grip() / self.params.peak_grip
    
    def reset(self, initial_temp: Optional[float] = None):
        """Reset tire to fresh state."""
        self.tire_temp = initial_temp if initial_temp is not None else 80.0
        self.wear = 0.0
        self.distance_traveled = 0.0
        self.total_energy_in = 0.0
        self.total_energy_out = 0.0
        self.total_wear_energy = 0.0
    
    def energy_balance(self) -> Dict[str, float]:
        """
        Check energy conservation for validation.
        
        Energy balance: E_in = E_out + E_stored + E_wear
        Where:
        - E_in = Total friction work
        - E_out = Heat dissipated to environment  
        - E_stored = Internal energy (temperature change from initial)
        - E_wear = Energy lost to material removal
        
        Returns:
            Dictionary with energy balance components
        """
        # Calculate stored internal energy (change from initial temperature)
        # Assuming initial temp was set during initialization
        # E_stored = m * c_p * ΔT
        initial_temp = 80.0  # Hard-coded initial, could be parameter
        temp_change = self.tire_temp - initial_temp
        stored_energy = self.params.thermal_mass * temp_change
        
        total_out = self.total_energy_out + self.total_wear_energy + stored_energy
        imbalance = abs(self.total_energy_in - total_out)
        relative_error = imbalance / max(self.total_energy_in, 1.0)
        
        return {
            'energy_in': self.total_energy_in,
            'energy_out': self.total_energy_out,
            'wear_energy': self.total_wear_energy,
            'stored_energy': stored_energy,
            'total_out': total_out,
            'imbalance': imbalance,
            'relative_error': relative_error
        }
