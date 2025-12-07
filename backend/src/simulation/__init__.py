"""
F1 2026 Simulation Environment
===============================

Gymnasium-compatible environment implementing 2026 F1 technical regulations:
- 50/50 ICE/MGU-K power split
- Active aerodynamics (X-Mode/Z-Mode)
- Energy store management
- Multi-agent racing scenarios

Main Components:
- F1Environment2026: Primary Gymnasium environment
- VehicleDynamics: Physics model for vehicle behavior
- PowertrainModel: Hybrid powertrain simulation
- ActiveAeroModel: Dynamic aerodynamic configuration
"""

from typing import Optional

__all__ = [
    "F1Environment2026",
    "VehicleDynamics",
    "PowertrainModel",
    "ActiveAeroModel",
]

# Module implementations will be added in Phase 3
