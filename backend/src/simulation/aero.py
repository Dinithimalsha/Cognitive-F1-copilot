"""
Active Aerodynamics Model for F1 2026.

Implements:
- X-Mode (Low Drag) for straights
- Z-Mode (High Downforce) for corners
- Mode switching logic with regulatory cooldowns
- Aerodynamic force calculations (Drag, Downforce)

References:
- FIA 2026 Technical Regulations (Active Aero)
"""

from typing import Tuple
import numpy as np

from .models import VehicleConfig, VehicleState, AeroMode


class ActiveAeroModel:
    """
    2026 Active Aerodynamics System.
    
    Manages transition between Z-Mode (Cornering) and X-Mode (Straight Line).
    Calculates aerodynamic forces based on current state.
    """
    
    # Regulatory constraints
    _MODE_SWITCH_COOLDOWN = 1.0  # seconds (simplified for simulation stability)
    
    def __init__(self, config: VehicleConfig):
        """
        Initialize active aero model.
        
        Args:
            config: Vehicle configuration
        """
        self.config = config
        
    def update(
        self,
        state: VehicleState,
        requested_mode: AeroMode,
        dt: float
    ) -> None:
        """
        Update aero state based on requests and constraints.
        
        Args:
            state: Vehicle state (modified in-place)
            requested_mode: Driver/AI requested mode
            dt: Time step
        """
        # Update cooldown timer
        if state.aero_mode_switch_cooldown > 0:
            state.aero_mode_switch_cooldown -= dt
            
        # Check if switch is allowed
        if requested_mode != state.aero_mode:
            if state.aero_mode_switch_cooldown <= 0:
                # Perform switch
                state.aero_mode = requested_mode
                state.aero_mode_switch_cooldown = self._MODE_SWITCH_COOLDOWN
                
                # Log switch (optional, could be event)
                # logger.debug(f"Switched aero mode to {requested_mode}")
            else:
                # Switch rejected due to cooldown
                pass
                
    def calculate_forces(
        self,
        state: VehicleState,
        air_density: float = 1.225
    ) -> Tuple[float, float, float]:
        """
        Calculate aerodynamic forces.
        
        Args:
            state: Current vehicle state
            air_density: Air density in kg/m^3
            
        Returns:
            Tuple of (drag_force, downforce_front, downforce_rear) in Newtons
        """
        # Get coefficients based on current mode
        if state.aero_mode == AeroMode.Z_MODE:
            cd = self.config.z_mode_drag_coefficient
            cl = self.config.z_mode_downforce_coefficient
        else:  # X_MODE
            cd = self.config.x_mode_drag_coefficient
            cl = self.config.x_mode_downforce_coefficient
            
        # Calculate dynamic pressure: q = 0.5 * rho * v^2
        velocity = np.linalg.norm(state.velocity)
        q = 0.5 * air_density * velocity**2
        
        # Calculate forces
        drag_force = q * self.config.frontal_area * cd
        total_downforce = q * self.config.frontal_area * cl
        
        # Distribute downforce
        downforce_front = total_downforce * self.config.aero_balance
        downforce_rear = total_downforce * (1.0 - self.config.aero_balance)
        
        return drag_force, downforce_front, downforce_rear
