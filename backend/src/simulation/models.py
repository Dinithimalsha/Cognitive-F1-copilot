"""
Data models for F1 2026 Simulation Environment.

This module defines type-safe dataclasses for all simulation state and configuration.
All models use Pydantic for runtime validation and type safety.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple, Optional
import numpy as np
import numpy.typing as npt


# ============================================================================
# Enumerations
# ============================================================================

class AeroMode(str, Enum):
    """Active aerodynamic modes per 2026 regulations."""
    Z_MODE = "Z_MODE"  # High downforce
    X_MODE = "X_MODE"  # Low drag


class TireCompound(str, Enum):
    """Available tire compounds."""
    SOFT = "SOFT"
    MEDIUM = "MEDIUM"
    HARD = "HARD"
    INTERMEDIATE = "INTERMEDIATE"
    WET = "WET"


class TrackPosition(str, Enum):
    """Vehicle position status."""
    ON_TRACK = "ON_TRACK"
    OFF_TRACK = "OFF_TRACK"
    PIT_LANE = "PIT_LANE"
    COLLISION = "COLLISION"


# ============================================================================
# Configuration Dataclasses
# ============================================================================

@dataclass(frozen=True)
class VehicleConfig:
    """Immutable vehicle configuration per 2026 regulations."""
    
    # Mass properties
    mass: float = 800.0  # kg (with driver, per 2026 regs)
    wheelbase: float = 3.6  # meters
    track_width: float = 2.0  # meters
    center_of_gravity_height: float = 0.28  # meters above ground
    
    # Powertrain
    ice_max_power: float = 400_000.0  # W (400 kW)
    mgu_k_max_power: float = 350_000.0  # W (350 kW)
    battery_capacity: float = 4_000_000.0  # J (4 MJ)
    max_rpm: float = 15_000.0
    min_rpm: float = 10_500.0
    final_drive_ratio: float = 6.0  # Differential ratio
    
    # Aerodynamics
    frontal_area: float = 1.5  # m^2
    z_mode_drag_coefficient: float = 0.85
    z_mode_downforce_coefficient: float = 4.2
    x_mode_drag_coefficient: float = 0.55
    x_mode_downforce_coefficient: float = 2.8
    aero_balance: float = 0.55  # Front downforce ratio
    
    # Tires
    wheel_radius: float = 0.34  # meters (18" wheels)
    nominal_tire_load: float = 3000.0  # N
    
    # Limits
    max_steering_angle: float = 0.52  # radians (~30 degrees)
    max_brake_torque: float = 10_000.0  # Nm
    
    def __post_init__(self):
        """Validate configuration constraints."""
        assert self.mass > 0, "Mass must be positive"
        assert 0 < self.aero_balance < 1, "Aero balance must be in (0, 1)"
        assert self.ice_max_power > 0, "ICE power must be positive"
        assert self.mgu_k_max_power > 0, "MGU-K power must be positive"


@dataclass(frozen=True)
class TireCompoundParams:
    """Tire compound characteristics."""
    
    compound: TireCompound
    peak_grip: float  # Peak friction coefficient
    wear_rate: float  # Degradation per lap under nominal conditions
    optimal_temperature: float  # Celsius
    optimal_pressure: float  # Bar
    
    # Pacejka parameters (simplified)
    pacejka_B: float  # Stiffness factor
    pacejka_C: float = 1.3  # Shape factor (typical for F1)
    pacejka_D: float = 1.0  # Peak value multiplier
    pacejka_E: float = -0.5  # Curvature factor (typical for F1)
    
    @staticmethod
    def get_compound_params(compound: TireCompound) -> "TireCompoundParams":
        """Factory method for standard compound parameters."""
        params_map = {
            TireCompound.SOFT: TireCompoundParams(
                compound=TireCompound.SOFT,
                peak_grip=1.6, # Realistic F1 slick grip
                wear_rate=0.030,
                optimal_temperature=90.0,
                optimal_pressure=22.0,
                pacejka_B=10.0,
            ),
            TireCompound.MEDIUM: TireCompoundParams(
                compound=TireCompound.MEDIUM,
                peak_grip=0.95,
                wear_rate=0.020,
                optimal_temperature=92.0,
                optimal_pressure=22.5,
                pacejka_B=9.5,
            ),
            TireCompound.HARD: TireCompoundParams(
                compound=TireCompound.HARD,
                peak_grip=0.90,
                wear_rate=0.015,
                optimal_temperature=95.0,
                optimal_pressure=23.0,
                pacejka_B=9.0,
            ),
            TireCompound.INTERMEDIATE: TireCompoundParams(
                compound=TireCompound.INTERMEDIATE,
                peak_grip=0.85,  # Lower on dry
                wear_rate=0.050,  # High wear on dry
                optimal_temperature=80.0,
                optimal_pressure=21.0,
                pacejka_B=8.0,
            ),
            TireCompound.WET: TireCompoundParams(
                compound=TireCompound.WET,
                peak_grip=0.75,  # Poor on dry
                wear_rate=0.080,  # Very high wear on dry
                optimal_temperature=70.0,
                optimal_pressure=20.0,
                pacejka_B=7.0,
            ),
        }
        return params_map[compound]


@dataclass
class SimulationConfig:
    """Simulation runtime configuration."""
    
    dt: float = 0.01  # Time step (100 Hz)
    max_episode_steps: int = 30_000  # 300 seconds @ 100Hz
    enable_telemetry: bool = True
    enable_rendering: bool = False
    seed: Optional[int] = None
    
    # Physics accuracy
    integration_substeps: int = 1  # RK4 substeps per step
    
    def validate(self) -> None:
        """Validate configuration."""
        assert 0 < self.dt <= 0.1, "dt must be in (0, 0.1]"
        assert self.max_episode_steps > 0, "Max steps must be positive"
        assert self.integration_substeps > 0, "Substeps must be positive"


# ============================================================================
# State Dataclasses
# ============================================================================

@dataclass
class VehicleState:
    """Mutable vehicle state at a point in time."""
    
    # Pose (position and orientation)
    position: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))  # [x, y, z] in meters
    velocity: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))  # [vx, vy, vz] in m/s
    acceleration: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(3))  # [ax, ay, az] in m/s^2
    
    heading: float = 0.0  # yaw angle in radians
    yaw_rate: float = 0.0  # rad/s
    
    # Track position
    distance_along_track: float = 0.0  # meters from start/finish
    lateral_offset: float = 0.0  # meters from centerline (+ is right)
    
    # Powertrain
    rpm: float = 10_500.0  # Engine RPM
    gear: int = 1  # Current gear (1-8)
    battery_soc: float = 1.0  # State of charge (0.0-1.0)
    ice_power: float = 0.0  # W, current ICE output
    mgu_k_power: float = 0.0  # W, current MGU-K output (+ deploy, - harvest)
    energy_deployed_this_lap: float = 0.0  # J, total energy deployed this lap
    
    # Aerodynamics
    aero_mode: AeroMode = AeroMode.Z_MODE
    aero_mode_switch_cooldown: float = 0.0  # seconds remaining
    
    # Tires (FL, FR, RL, RR)
    tire_compound: TireCompound = TireCompound.SOFT
    tire_age: int = 0  # laps on current set
    tire_wear: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(4))  # 0.0-1.0
    tire_temperature: npt.NDArray[np.float64] = field(default_factory=lambda: np.full(4, 20.0))  # Celsius
    tire_pressure: npt.NDArray[np.float64] = field(default_factory=lambda: np.full(4, 22.0))  # Bar
    
    # Performance metrics
    current_lap_time: float = 0.0  # seconds
    lap_number: int = 0
    sector_times: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    
    # Status
    track_position: TrackPosition = TrackPosition.ON_TRACK
    
    def copy(self) -> "VehicleState":
        """Create a deep copy of the state."""
        import copy
        return copy.deepcopy(self)


@dataclass
class TrackPoint:
    """Point along track centerline."""
    
    distance: float  # meters from start/finish
    position: npt.NDArray[np.float64]  # [x, y, z] world coordinates
    heading: float  # radians
    curvature: float  # 1/radius (1/meters)
    banking: float  # radians
    elevation_change: float  # meters/meter (slope)
    grip_level: float = 1.0  # Surface condition (0.0-1.0)
    width_left: float = 10.0  # meters to left limit
    width_right: float = 10.0  # meters to right limit
    
    @property
    def corner_radius(self) -> float:
        """Get corner radius (inverse of curvature)."""
        if abs(self.curvature) < 1e-6:
            return float('inf')  # Straight
        return 1.0 / abs(self.curvature)


@dataclass
class ControlInputs:
    """Driver/AI control inputs (normalized)."""
    
    throttle: float = 0.0  # 0.0 to 1.0
    brake: float = 0.0  # 0.0 to 1.0
    steering: float = 0.0  # -1.0 (left) to +1.0 (right)
    requested_aero_mode: AeroMode = AeroMode.Z_MODE
    energy_deploy_request: float = 0.0  # 0.0 to 1.0 (fraction of max MGU-K)
    
    def validate(self) -> None:
        """Ensure inputs are within valid ranges."""
        assert 0.0 <= self.throttle <= 1.0, f"Throttle must be in [0, 1], got {self.throttle}"
        assert 0.0 <= self.brake <= 1.0, f"Brake must be in [0, 1], got {self.brake}"
        assert -1.0 <= self.steering <= 1.0, f"Steering must be in [-1, 1], got {self.steering}"
        assert 0.0 <= self.energy_deploy_request <= 1.0, "Energy deploy must be in [0, 1]"
        
        # Throttle and brake are mutually exclusive (apply dominance rule)
        if self.throttle > 0 and self.brake > 0:
            # Brake takes priority
            self.throttle = 0.0


@dataclass
class TelemetryFrame:
    """Complete telemetry snapshot for a single timestep."""
    
    timestamp: float  # seconds since episode start
    vehicle_state: VehicleState
    control_inputs: ControlInputs
    track_point: TrackPoint
    
    # Computed forces
    drag_force: float = 0.0  # N
    downforce_front: float = 0.0  # N
    downforce_rear: float = 0.0  # N
    tire_forces_longitudinal: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(4))  # N
    tire_forces_lateral: npt.NDArray[np.float64] = field(default_factory=lambda: np.zeros(4))  # N
    
    # Performance
    speed_kmh: float = 0.0
    g_force_lateral: float = 0.0
    g_force_longitudinal: float = 0.0
    slip_angle: float = 0.0  # radians
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for logging."""
        return {
            "timestamp": self.timestamp,
            "speed_kmh": self.speed_kmh,
            "throttle": self.control_inputs.throttle,
            "brake": self.control_inputs.brake,
            "steering": self.control_inputs.steering,
            "battery_soc": self.vehicle_state.battery_soc,
            "aero_mode": self.vehicle_state.aero_mode.value,
            "lap_time": self.vehicle_state.current_lap_time,
            "distance": self.vehicle_state.distance_along_track,
        }


# ============================================================================
# Type Aliases
# ============================================================================

Vector3 = npt.NDArray[np.float64]  # 3D vector [x, y, z]
Vector4 = npt.NDArray[np.float64]  # 4D vector (e.g., tire values)
