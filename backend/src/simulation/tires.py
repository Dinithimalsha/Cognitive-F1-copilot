"""
High-Fidelity Tire Model for F1 2026 Simulation.

Implements:
- Pacejka Magic Formula (5.2 Simplified) for longitudinal and lateral forces.
- Thermodynamic model (Heating/Cooling) for core and surface temperatures.
- Degradation model based on frictional work and thermal history.
- Compound-specific characteristics (Soft/Medium/Hard).

References:
- Pacejka, H. B. "Tyre and Vehicle Dynamics".
- F1 Technical Regulations (18-inch wheels).
"""

import numpy as np
from typing import Tuple, Dict

from .models import VehicleConfig, VehicleState, TireCompound, TireCompoundParams


class TireModel:
    """
    Physics-based Tire Model.
    
    Operates on all 4 wheels simultaneously using vectorized numpy operations
    for high-performance simulation (target >100Hz).
    """
    
    # Thermal constants
    _SPECIFIC_HEAT_RUBBER = 1200.0  # J/(kg*K)
    _TIRE_MASS = 10.0  # kg (approx for F1 front/rear avg)
    _CONVECTION_COEFF = 50.0  # W/(m^2*K) - simplified cooling
    _SURFACE_AREA = 1.0  # m^2 (approx effective cooling area)
    
    def __init__(self, config: VehicleConfig):
        self.config = config
        # Cache compound parameters
        self.compounds: Dict[TireCompound, TireCompoundParams] = {
            c: TireCompoundParams.get_compound_params(c) 
            for c in TireCompound
        }
        
    def calculate_forces(
        self,
        state: VehicleState,
        slip_ratios: np.ndarray,  # [FL, FR, RL, RR] longitudinal slip
        slip_angles: np.ndarray,  # [FL, FR, RL, RR] lateral slip (radians)
        normal_loads: np.ndarray, # [FL, FR, RL, RR] vertical load (N)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate longitudinal and lateral tire forces using Magic Formula.
        
        Args:
            state: Current vehicle state (for tire compound/wear/temp)
            slip_ratios: Longitudinal slip ratio (-1.0 to 1.0)
            slip_angles: Lateral slip angle (radians)
            normal_loads: Vertical load on each tire (N)
            
        Returns:
            Tuple of (Fx, Fy) arrays for all 4 wheels.
        """
        params = self.compounds[state.tire_compound]
        
        # 1. Calculate Grip Multipliers
        # Temperature effect (Parabolic: optimal at T_opt, drops off away)
        temp_diff = state.tire_temperature - params.optimal_temperature
        # Sensitivity: 0.0005 drop per degree squared (tuned for ~10% drop at +/- 15 deg)
        k_temp = 1.0 - 0.0005 * (temp_diff ** 2)
        k_temp = np.clip(k_temp, 0.6, 1.0)  # Min grip 60% even if cold/hot
        
        # Wear effect (Linear drop with wear)
        # Wear is 0.0 (new) to 1.0 (dead). Grip drops to 30% at 100% wear.
        k_wear = 1.0 - 0.7 * state.tire_wear
        k_wear = np.clip(k_wear, 0.3, 1.0)
        
        # Load sensitivity (Friction limits decrease with load)
        # mu = mu_0 / (1 + lambda * Fz)
        # Simplified: normalized load effect
        norm_load = normal_loads / self.config.nominal_tire_load
        k_load = 1.0 / (0.9 + 0.1 * norm_load)  # Slight sensitivity
        
        # Total peak friction coefficient
        mu_peak = params.peak_grip * k_temp * k_wear * k_load
        
        # 2. Magic Formula Calculation (Combined Slip)
        # Simplified: Calculate pure Fx and Fy, then apply friction circle
        
        # Longitudinal Force (Fx)
        # Fx = D * sin(C * arctan(B * kappa - E * (B * kappa - arctan(B * kappa))))
        # D = mu * Fz
        D_x = mu_peak * normal_loads
        B_x = params.pacejka_B
        C_x = params.pacejka_C
        E_x = params.pacejka_E
        
        alpha_x = B_x * slip_ratios
        Fx = D_x * np.sin(C_x * np.arctan(alpha_x - E_x * (alpha_x - np.arctan(alpha_x))))
        
        # Lateral Force (Fy)
        # Similar formula for alpha (slip angle)
        # Usually stiffness B is different for lateral, simplified here to be similar
        B_y = params.pacejka_B * 0.8  # Lateral stiffness usually lower
        C_y = params.pacejka_C
        E_y = params.pacejka_E
        
        alpha_y = B_y * slip_angles
        Fy = D_x * np.sin(C_y * np.arctan(alpha_y - E_y * (alpha_y - np.arctan(alpha_y))))
        
        # 3. Friction Circle (Combined Slip Limit)
        # Ensure sqrt(Fx^2 + Fy^2) <= mu * Fz
        total_force = np.sqrt(Fx**2 + Fy**2)
        max_force = mu_peak * normal_loads
        
        # Scale down if exceeding limit
        scale_factor = np.ones_like(total_force)
        mask = total_force > max_force
        scale_factor[mask] = max_force[mask] / (total_force[mask] + 1e-6)
        
        Fx *= scale_factor
        Fy *= scale_factor
        
        return Fx, Fy

    def update_state(
        self,
        state: VehicleState,
        fx: np.ndarray,
        fy: np.ndarray,
        slip_ratios: np.ndarray,
        slip_angles: np.ndarray,
        velocity: float,
        dt: float
    ) -> None:
        """
        Update tire thermal state and wear.
        
        Args:
            state: Vehicle state (modified in-place)
            fx, fy: Tire forces (N)
            slip_ratios, slip_angles: Slip values
            velocity: Vehicle speed (m/s)
            dt: Time step
        """
        params = self.compounds[state.tire_compound]
        
        # 1. Thermal Model
        # Heat Generation = Power = Force * Sliding Velocity
        # Sliding V ~ V * Slip
        sliding_v_x = np.abs(velocity * slip_ratios)
        # Lateral sliding is complex, simplified:
        sliding_v_y = np.abs(velocity * np.sin(slip_angles))
        
        heat_power = np.abs(fx * sliding_v_x) + np.abs(fy * sliding_v_y)
        
        # Cooling (Convection)
        # Power = h * A * (T_tire - T_air)
        # h increases with speed
        h_eff = self._CONVECTION_COEFF * (1.0 + 0.05 * velocity)
        cooling_power = h_eff * self._SURFACE_AREA * (state.tire_temperature - 25.0) # Assume 25C air
        
        # Net Energy
        net_energy = (heat_power - cooling_power) * dt
        
        # Temp Change = Energy / (Mass * Specific Heat)
        delta_temp = net_energy / (self._TIRE_MASS * self._SPECIFIC_HEAT_RUBBER)
        state.tire_temperature += delta_temp
        
        # 2. Wear Model
        # Wear is proportional to Frictional Work (Energy dissipated)
        # Work = Force * Sliding Distance = Power * dt
        work_done = heat_power * dt
        
        # Wear Rate factor (tuned)
        # Soft wears faster than Hard
        # params.wear_rate is "per lap", we need per Joule
        # Assume 1 lap ~ 5km, avg load, avg slip -> Total Energy ~ X Joules
        # Simplified: Scale params.wear_rate to per-Joule
        # Heuristic: 1% wear per MJ of work for Soft?
        wear_per_joule = params.wear_rate * 1e-7  # Tunable constant
        
        wear_increment = work_done * wear_per_joule
        state.tire_wear += wear_increment
        
        # Clamp values
        state.tire_wear = np.clip(state.tire_wear, 0.0, 1.0)
        state.tire_temperature = np.clip(state.tire_temperature, 20.0, 200.0) # Physics limits
