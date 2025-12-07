"""
Phase 26: Tire Model
Simulates thermal and mechanical degradation for F1 tires.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class TireCompound:
    name: str
    base_grip: float
    degradation_rate: float # Grip loss per km
    optimal_temp_range: Tuple[float, float] # (min, max) Celsius
    thermal_sensitivity: float # Grip loss per degree outside optimal
    warmup_rate: float # Degrees per second under load
    cooldown_rate: float # Degrees per second coasting

# F1 2026 Compound Definitions (Simplified)
COMPOUNDS = {
    "SOFT": TireCompound(
        name="SOFT",
        base_grip=1.2,
        degradation_rate=0.005, # High deg
        optimal_temp_range=(90.0, 110.0),
        thermal_sensitivity=0.002,
        warmup_rate=2.0,
        cooldown_rate=0.5
    ),
    "MEDIUM": TireCompound(
        name="MEDIUM",
        base_grip=1.1,
        degradation_rate=0.003, # Medium deg
        optimal_temp_range=(95.0, 115.0),
        thermal_sensitivity=0.0015,
        warmup_rate=1.5,
        cooldown_rate=0.4
    ),
    "HARD": TireCompound(
        name="HARD",
        base_grip=1.0,
        degradation_rate=0.0015, # Low deg
        optimal_temp_range=(100.0, 120.0),
        thermal_sensitivity=0.001,
        warmup_rate=1.0,
        cooldown_rate=0.3
    )
}

class TireModel:
    """
    Simulates tire physics including wear and thermal dynamics.
    """
    
    def __init__(self, compound_name: str = "SOFT"):
        self.compound = COMPOUNDS.get(compound_name.upper(), COMPOUNDS["SOFT"])
        
        # State
        self.wear = 0.0 # 0.0 (New) to 1.0 (Dead)
        self.temperature = 85.0 # Starting temp (blankets)
        self.mileage = 0.0 # km
        
        # Performance
        self.current_grip = self.compound.base_grip
        
    def step(self, dt: float, speed_kmh: float, load: float, track_temp: float = 30.0):
        """
        Update tire state for one time step.
        
        Args:
            dt: Time step (s)
            speed_kmh: Vehicle speed
            load: Normalized load (0-1) representing cornering/braking force
            track_temp: Track surface temperature
        """
        # 1. Update Mileage & Mechanical Wear
        distance_km = (speed_kmh / 3600.0) * dt
        self.mileage += distance_km
        
        # Wear increases with mileage and load
        # High load = more scrubbing = more wear
        wear_increment = self.compound.degradation_rate * distance_km * (1.0 + load)
        self.wear = min(1.0, self.wear + wear_increment)
        
        # 2. Update Temperature (Thermal Model)
        # Heating: Friction (load * speed)
        # Cooling: Convection (speed) + Conduction (track temp)
        
        # Simplified thermal dynamics
        target_temp = track_temp + (load * speed_kmh * 0.5) # Equilibrium temp under load
        
        if target_temp > self.temperature:
            rate = self.compound.warmup_rate * load
        else:
            rate = self.compound.cooldown_rate
            
        # Move towards target
        delta_temp = (target_temp - self.temperature) * rate * dt
        self.temperature += delta_temp
        
        # 3. Calculate Grip
        # Base grip reduced by wear
        mechanical_grip = self.compound.base_grip * (1.0 - self.wear * 0.8) # Max 80% loss
        
        # Thermal modifier
        opt_min, opt_max = self.compound.optimal_temp_range
        if self.temperature < opt_min:
            thermal_loss = (opt_min - self.temperature) * self.compound.thermal_sensitivity
        elif self.temperature > opt_max:
            thermal_loss = (self.temperature - opt_max) * self.compound.thermal_sensitivity
        else:
            thermal_loss = 0.0
            
        self.current_grip = max(0.2, mechanical_grip - thermal_loss)

    def get_state(self) -> Dict:
        return {
            "compound": self.compound.name,
            "wear": float(self.wear),
            "temperature": float(self.temperature),
            "grip": float(self.current_grip),
            "mileage": float(self.mileage)
        }
