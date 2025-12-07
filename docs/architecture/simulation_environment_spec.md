# F1 2026 Simulation Environment - Technical Specification

## Document Information

- **Version**: 1.0.0
- **Author**: Neuro Apex Research Team
- **Last Updated**: 2025-11-29
- **Status**: Draft for Implementation

---

## 1. Executive Summary

This document specifies the technical implementation of the **F1 2026 Physics Simulation Environment**, a Gymnasium-compatible reinforcement learning environment implementing FIA 2026 technical regulations. The environment will serve as the foundation for training the Multi-Scale Brain hierarchical RL agents.

### Key Features

- ✅ **2026 Regulations Compliance**: 50/50 ICE/MGU-K split, active aerodynamics (X/Z modes)  
- ✅ **High-Fidelity Physics**: Accurate vehicle dynamics, tire models, energy management
- ✅ **RL-Ready**: Gymnasium API with carefully designed observation/action/reward spaces
- ✅ **Performance**: 100Hz simulation rate with GPU-accelerated batch processing
- ✅ **Extensibility**: Modular design supporting multi-agent racing scenarios

---

## 2. Research-Based Design Decisions

### 2.1 Key Findings from Research

**2026 Regulations (Official FIA Sources):**
- ICE Power: ~400 kW (reduced from current)
- MGU-K Power: 350 kW (300% increase from current)
- Energy Recovery: 8.5 MJ per lap (doubled)
- Manual Override: +350 kW for overtaking (within 1s distance of car ahead)
- Active Aero: X-Mode (Cd=0.55, low drag) vs Z-Mode (Cd=0.85, high downforce)
- Downforce Reduction: 30% overall
- Drag Reduction: 55% overall

**Gymnasium Environment Best Practices:**
- **Observation Space**: Include only necessary information to avoid noise
- **Action Space**: Continuous actions for fine-grained control (steering, throttle, brake, energy deployment)
- **Reward Function**: Must directly align with objectives; avoid reward hacking
- **Termination**: Clear success/failure conditions plus time limits
- **Sim Fidelity**: Balance realism with computational efficiency

**F1 Physics Modeling Standards:**
- **Tire Model**: Pacejka "Magic Formula" (industry standard for motorsport)
- **Aerodynamics**: CFD-validated lookup tables for downforce/drag vs. velocity
- **Suspension**: Multi-body dynamics with camber, roll center, load transfer
- **Weight Transfer**: Critical for tire grip calculation during braking/acceleration

### 2.2 Design Philosophy

> **"Build for correctness first, optimize for speed second, ensure testability always."**

- **Modularity**: Separate physics models (powertrain, aero, tires) for independent testing
- **Type Safety**: Full type hints with MyPy strict mode
- **Observability**: Comprehensive logging and telemetry output
- **Reproducibility**: Deterministic simulation with seed control

---

## 3. System Architecture

### 3.1 Class Hierarchy

```
F1Environment2026 (gymnasium.Env)
├── VehicleDynamicsModel
│   ├── PowertrainModel (ICE + MGU-K)
│   ├── ActiveAeroModel (X-Mode / Z-Mode)
│   ├── TireModel (Pacejka Magic Formula)
│   └── SuspensionModel (Multi-body kinematics)
├── TrackModel (Circuit geometry and surface)
├── PhysicsEngine (Numerical integration)
└── TelemetryLogger (Data recording)
```

### 3.2 Data Flow

```
Action (agent) 
    ↓
Vehicle Controls (throttle, brake, steering, aero_mode, energy_deploy)
    ↓
Physics Engine (100Hz time-stepping)
    ↓
Vehicle State Update (position, velocity, energy, tire wear)
    ↓
Observation + Reward
    ↓
Agent
```

---

## 4. Gymnasium Environment Specification

### 4.1 Class: `F1Environment2026`

**Inherits**: `gymnasium.Env`

**Purpose**: Main simulation environment implementing 2026 F1 physics with Gymnasium API.

#### 4.1.1 Observation Space

**Type**: `gymnasium.spaces.Box`

**Shape**: `(64,)` continuous values

**Components**:

```python
observation = {
    # Vehicle State (10 values)
    "velocity_x": float,          # m/s, longitudinal velocity
    "velocity_y": float,          # m/s, lateral velocity (slip)
    "velocity_z": float,          # m/s, vertical velocity
    "yaw_rate": float,            # rad/s, rotation rate
    "position_x": float,          # m, world coordinates
    "position_y": float,          # m
    "heading": float,             # rad, vehicle orientation
    "distance_along_track": float,  # m, progress along centerline
    "lap_number": int,            # current lap
    "lap_time": float,            # s, elapsed lap time
    
    # Powertrain (8 values)
    "ice_power": float,           # kW, current ICE output
    "mgu_k_power": float,         # kW, current MGU-K output/harvest
    "battery_soc": float,         # 0.0-1.0, state of charge
    "energy_remaining": float,    # MJ, deployable energy
    "rpm": float,                 # Engine RPM
    "gear": int,                  # 0-8
    "throttle_position": float,   # 0.0-1.0
    "brake_pressure": float,      # 0.0-1.0
    
    # Active Aerodynamics (6 values)
    "aero_mode": int,             # 0=Z-MODE, 1=X-MODE
    "downforce_front": float,     # N, current front downforce
    "downforce_rear": float,      # N, current rear downforce
    "drag_force": float,          # N, current drag
    "can_switch_mode": bool,      # Regulatory constraint
    "mode_switch_cooldown": float,  # s, time until next switch allowed
    
    # Tires (16 values)
    "tire_compound": int,         # 0=SOFT, 1=MEDIUM, 2=HARD
    "tire_age": int,              # Laps on current tires
    "tire_temp_fl": float,        # °C
    "tire_temp_fr": float,
    "tire_temp_rl": float,
    "tire_temp_rr": float,
    "tire_wear_fl": float,        # 0.0-1.0
    "tire_wear_fr": float,
    "tire_wear_rl": float,
    "tire_wear_rr": float,
    "tire_grip_fl": float,        # 0.0-1.0, current available grip
    "tire_grip_fr": float,
    "tire_grip_rl": float,
    "tire_grip_rr": float,
    "is_tire_graining": bool,     # Degradation alert
    "is_tire_blistering": bool,   # Overheating alert
    
    # Track & Environment (6 values)
    "track_distance_to_next_corner": float,  # m
    "track_corner_radius": float,  # m, upcoming corner
    "track_elevation": float,      # m
    "track_banking_angle": float,  # rad
    "track_grip_level": float,     # 0.0-1.0, surface condition
    "track_temperature": float,    # °C
    
    # Racing Context (8 values)
    "distance_to_car_ahead": float,    # m
    "relative_speed_to_ahead": float,  # m/s
    "distance_to_car_behind": float,   # m
    "relative_speed_to_behind": float, # m/s
    "can_use_manual_override": bool,   # Within 1s of car ahead
    "drs_available": bool,             # Legacy (not in 2026)
    "fuel_remaining": float,           # kg
    "laps_remaining": int,
    
    # Performance Metrics (10 values)
    "current_lap_time_delta": float,   # s vs. target/best lap
    "sector_1_time": float,            # s
    "sector_2_time": float,
    "sector_3_time": float,
    "last_lap_time": float,
    "best_lap_time": float,
    "speed_trap_max": float,           # km/h, max speed recorded
    "g_force_lateral": float,          # g, current lateral accel
    "g_force_longitudinal": float,     # g, current long accel
    "slip_angle": float,               # rad, vehicle slip
}
```

**Normalization**: All values will be normalized to `[-1, 1]` or `[0, 1]` ranges for neural network processing.

#### 4.1.2 Action Space

**Type**: `gymnasium.spaces.Box`

**Shape**: `(5,)` continuous values, all in range `[-1, 1]`

```python
action = [
    steering,       # -1.0 (full left) to +1.0 (full right)
    throttle,       # 0.0 (none) to +1.0 (full)
    brake,          # 0.0 (none) to +1.0 (full)
    aero_mode,      # -1.0 (Z-MODE) to +1.0 (X-MODE), thresholded at 0
    energy_deploy,  # 0.0 (no MGU-K deploy) to +1.0 (max 350kW)
]
```

**Constraints**:
- `throttle` and `brake` are mutually exclusive (implemented in control logic)
- `aero_mode` switching has cooldown period (regulatory constraint)
- `energy_deploy` limited by `battery_soc` and power regulations

#### 4.1.3 Reward Function

**Design Philosophy**: Multi-objective reward balancing speed, efficiency, safety, and compliance.

```python
reward = (
    + w_progress * delta_distance        # Forward progress along track
    + w_time * time_gain                 # Lap time improvement
    + w_energy * energy_efficiency       # Energy deployment efficiency
    + w_tire * tire_preservation         # Minimize tire degradation
    - p_collision * collision_penalty    # Heavy penalty for crashes
    - p_track_limits * track_limit_violations
    - p_energy_waste * inefficient_energy_use
    - p_mode_switches * excessive_aero_mode_switching
)
```

**Weight Values** (tunable hyperparameters):
- `w_progress = 1.0` (primary objective)
- `w_time = 2.0` (lap time critical)
- `w_energy = 0.5` (efficiency matters but secondary)
- `w_tire = 0.3` (long-term race strategy)
- `p_collision = 100.0` (safety critical)
- `p_track_limits = 5.0` (regulatory compliance)
- `p_energy_waste = 2.0` (strategic efficiency)
- `p_mode_switches = 0.1` (discourage thrashing)

**Sparse Rewards** (episode completion):
- `+1000`: Complete lap within target time
- `-500`: DNF (collision, mechanical failure)
- `+500`: New personal best lap time

#### 4.1.4 Episode Termination

**Terminated** (episode ends, episode return counts):
1. ✅ Success: Lap completed successfully
2. ❌ Collision: Contact with barrier/another vehicle
3. ❌ Track Limits: 4 corner violations (FIA rule)
4. ❌ Energy Depletion: Battery fully depleted mid-lap

**Truncated** (episode ends, but not agent's fault):
1. ⏱️ Time Limit: 300 seconds elapsed (safety cutoff for outlaps)
2. 🔧 Simulation Error: Physics instability detected

#### 4.1.5 Info Dictionary

Additional metadata returned from `step()`:

```python
info = {
    "lap_time": float,
    "sector_times": [float, float, float],
    "energy_deployed": float,  # MJ used this step
    "energy_harvested": float,  # MJ recovered this step
    "tire_wear_delta": float,  # Wear added this step
    "track_position": str,  # "ON_TRACK", "OFF_TRACK", "PIT_LANE"
    "penalty_flags": List[str],  # ["TRACK_LIMITS", "UNSAFE_REJOIN"]
    "telemetry": Dict[str, float],  # Full telemetry snapshot
    "is_lap_valid": bool,  # Counts toward timing
}
```

---

## 5. Physics Models

### 5.1 Powertrain Model (`PowertrainModel`)

**Purpose**: Simulate 2026 hybrid powertrain with ICE + MGU-K.

#### 5.1.1 ICE (Internal Combustion Engine)

**Specification**:
- Max Power: 400 kW (~536 hp)
- RPM Range: 10,500 - 15,000 RPM (2026 regulations maintain current max)
- Torque Curve: Lookup table based on RPM

**Torque Calculation**:
```python
def calculate_ice_torque(rpm: float, throttle: float) -> float:
    """
    Calculate ICE torque using interpolated torque curve.
    
    Args:
        rpm: Engine RPM (10500-15000)
        throttle: Throttle position (0.0-1.0)
        
    Returns:
        Torque in Nm
    """
    base_torque = np.interp(rpm, RPM_CURVE, TORQUE_CURVE)
    return base_torque * throttle * ICE_EFFICIENCY
```

#### 5.1.2 MGU-K (Motor Generator Unit - Kinetic)

**Specification**:
- Max Power: 350 kW (deployment and harvest)
- Energy Capacity: 4.0 MJ
- Recovery per Lap: 8.5 MJ (doubled from current)
- Manual Override: +350 kW boost when within 1s of car ahead

**Energy Management**:
```python
class MGU_K_Model:
    def __init__(self):
        self.max_power_deploy = 350_000  # W
        self.max_power_harvest = 350_000  # W
        self.battery_capacity = 4_000_000  # J (4 MJ)
        self.battery_soc = 1.0  # State of Charge (0.0-1.0)
        
    def deploy_power(self, requested_power: float, dt: float) -> float:
        """Deploy electrical power from battery."""
        available_energy = self.battery_soc * self.battery_capacity
        max_deployable = min(
            self.max_power_deploy * dt,
            available_energy
        )
        actual_power = min(requested_power, max_deployable / dt)
        
        energy_used = actual_power * dt
        self.battery_soc -= energy_used / self.battery_capacity
        
        return actual_power
    
    def harvest_power(self, brake_force: float, velocity: float, dt: float) -> float:
        """Recover energy during braking."""
        available_capacity = (1.0 - self.battery_soc) * self.battery_capacity
        
        # Kinetic energy available from braking
        harvestable_power = min(
            brake_force * velocity * HARVEST_EFFICIENCY,
            self.max_power_harvest
        )
        
        energy_recovered = min(harvestable_power * dt, available_capacity)
        self.battery_soc += energy_recovered / self.battery_capacity
        
        return energy_recovered / dt
```

#### 5.1.3 Gear Model

**Specification**: 8-speed sequential gearbox

```python
GEAR_RATIOS = [3.5, 2.5, 1.9, 1.5, 1.2, 1.0, 0.85, 0.72]  # 1st to 8th

def select_optimal_gear(velocity: float, rpm: float) -> int:
    """
    Automatic gear selection based on velocity and RPM.
    Keep RPM in optimal power band (12,000-14,000).
    """
    for gear in range(8):
        required_rpm = velocity * GEAR_RATIOS[gear] * WHEEL_RADIUS_TO_RPM
        if MIN_RPM <= required_rpm <= MAX_RPM:
            # Check if in optimal power band
            if 12000 <= required_rpm <= 14000:
                return gear + 1
    return current_gear  # Maintain current if no optimal found
```

---

### 5.2 Active Aerodynamics Model (`ActiveAeroModel`)

**Purpose**: Model 2026 active aero system with X-Mode/Z-Mode switching.

**Specification**:
- **Z-Mode** (High Downforce): Cd = 0.85, Cl = 4.2
- **X-Mode** (Low Drag): Cd = 0.55, Cl = 2.8
- Mode switching constraints: Minimum 2 seconds between switches

**Implementation**:

```python
class ActiveAeroModel:
    """2026 Active Aerodynamics Model."""
    
    # Aerodynamic coefficients
    Z_MODE = {"drag": 0.85, "downforce": 4.2}  # High downforce
    X_MODE = {"drag": 0.55, "downforce": 2.8}  # Low drag
    
    FRONTAL_AREA = 1.5  # m^2
    MODE_SWITCH_COOLDOWN = 2.0  # seconds
    
    def __init__(self):
        self.current_mode = "Z_MODE"  # Start in high downforce
        self.time_since_last_switch = float('inf')
        
    def calculate_aero_forces(
        self,
        velocity: float,
        air_density: float = 1.225  # kg/m^3
    ) -> Tuple[float, float, float]:
        """
        Calculate drag and downforce.
        
        Returns:
            (drag_force, downforce_front, downforce_rear) in Newtons
        """
        mode = self.Z_MODE if self.current_mode == "Z_MODE" else self.X_MODE
        
        dynamic_pressure = 0.5 * air_density * velocity**2 * self.FRONTAL_AREA
        
        drag = mode["drag"] * dynamic_pressure
        total_downforce = mode["downforce"] * dynamic_pressure
        
        # 55/45 front/rear distribution (typical F1)
        downforce_front = total_downforce * 0.55
        downforce_rear = total_downforce * 0.45
        
        return drag, downforce_front, downforce_rear
    
    def request_mode_switch(self, requested_mode: str, dt: float) -> bool:
        """Attempt to switch aero mode with regulatory constraints."""
        self.time_since_last_switch += dt
        
        if requested_mode == self.current_mode:
            return True  # Already in requested mode
            
        if self.time_since_last_switch < self.MODE_SWITCH_COOLDOWN:
            return False  # Cooldown not elapsed
            
        self.current_mode = requested_mode
        self.time_since_last_switch = 0.0
        return True
```

---

### 5.3 Tire Model (`TireModel`)

**Purpose**: Implement Pacejka "Magic Formula" for tire forces.

**Specification**:
- Model: Simplified Pacejka MF 5.2
- Compounds: SOFT, MEDIUM, HARD (different wear/grip trade-offs)
- Temperature Range: Optimal 85-95°C
- Degradation: Per-lap wear model

**Simplified Pacejka Formula**:

```python
def pacejka_magic_formula(
    slip_ratio: float,
    normal_load: float,
    compound_params: Dict[str, float]
) -> float:
    """
    Calculate longitudinal tire force using simplified Pacejka model.
    
    F_x = D * sin(C * arctan(B * slip - E * (B * slip - arctan(B * slip))))
    
    Where:
        B: Stiffness factor
        C: Shape factor
        D: Peak value
        E: Curvature factor
    """
    # Extract parameters (compound-specific)
    B = compound_params["B"] * normal_load / NOMINAL_LOAD
    C = compound_params["C"]
    D = compound_params["D"] * normal_load
    E = compound_params["E"]
    
    # Compute force
    BX = B * slip_ratio
    force = D * np.sin(C * np.arctan(BX - E * (BX - np.arctan(BX))))
    
    return force
```

**Tire Degradation Model**:

```python
class TireModel:
    COMPOUNDS = {
        "SOFT": {"grip": 1.0, "wear_rate": 0.03, "optimal_temp": 90},
        "MEDIUM": {"grip": 0.95, "wear_rate": 0.02, "optimal_temp": 92},
        "HARD": {"grip": 0.90, "wear_rate": 0.015, "optimal_temp": 95},
    }
    
    def __init__(self, compound: str):
        self.compound_params = self.COMPOUNDS[compound]
        self.wear = [0.0, 0.0, 0.0, 0.0]  # FL, FR, RL, RR
        self.temperature = [20.0, 20.0, 20.0, 20.0]
        
    def update_wear(self, lateral_g: float, longitudinal_g: float, dt: float):
        """Update tire wear based on loading."""
        total_g_force = np.sqrt(lateral_g**2 + longitudinal_g**2)
        
        # Wear increases exponentially with g-force
        wear_increment = (
            self.compound_params["wear_rate"] * 
            (total_g_force / 4.0)**2 *  # Normalized to 4g peak
            dt / 90.0  # Normalized to 90s lap
        )
        
        # Distribute wear based on load transfer
        self.wear[0] += wear_increment * (1.0 + lateral_g * 0.2)  # FL
        self.wear[1] += wear_increment * (1.0 + lateral_g * 0.2)  # FR
        self.wear[2] += wear_increment * (1.0 - lateral_g * 0.1)  # RL
        self.wear[3] += wear_increment * (1.0 - lateral_g * 0.1)  # RR
        
    def get_grip_coefficient(self, tire_idx: int) -> float:
        """Calculate current grip based on wear and temperature."""
        base_grip = self.compound_params["grip"]
        
        # Temperature effect (parabolic, optimal at compound-specific temp)
        optimal_temp = self.compound_params["optimal_temp"]
        temp_factor = 1.0 - ((self.temperature[tire_idx] - optimal_temp) / 30)**2
        temp_factor = np.clip(temp_factor, 0.5, 1.0)
        
        # Wear effect (linear degradation)
        wear_factor = 1.0 - self.wear[tire_idx]
        wear_factor = np.clip(wear_factor, 0.3, 1.0)
        
        return base_grip * temp_factor * wear_factor
```

---

### 5.4 Track Model (`TrackModel`)

**Purpose**: Represent circuit geometry, elevation, and surface properties.

**Data Structure**:

```python
@dataclass
class TrackPoint:
    """Single point along track centerline."""
    distance: float  # m from start/finish line
    x: float  # m, world coordinates
    y: float
    z: float  # m, elevation
    heading: float  # rad
    curvature: float  # 1/m (inverse of corner radius)
    banking: float  # rad
    grip_level: float  # 0.0-1.0 surface condition
    width_left: float  # m to left track limit
    width_right: float  # m to right track limit

class TrackModel:
    """Circuit representation from spline-interpolated waypoints."""
    
    def __init__(self, waypoints: List[TrackPoint]):
        self.waypoints = waypoints
        self.total_length = waypoints[-1].distance
        
    def get_track_state(self, distance: float) -> TrackPoint:
        """Get track properties at given distance (interpolated)."""
        # Binary search + linear interpolation
        idx = np.searchsorted([wp.distance for wp in self.waypoints], distance)
        
        if idx == 0:
            return self.waypoints[0]
        if idx >= len(self.waypoints):
            return self.waypoints[-1]
            
        # Linear interpolation between points
        wp1, wp2 = self.waypoints[idx-1], self.waypoints[idx]
        alpha = (distance - wp1.distance) / (wp2.distance - wp1.distance)
        
        return TrackPoint(
            distance=distance,
            x=wp1.x + alpha * (wp2.x - wp1.x),
            y=wp1.y + alpha * (wp2.y - wp1.y),
            z=wp1.z + alpha * (wp2.z - wp1.z),
            heading=wp1.heading + alpha * (wp2.heading - wp1.heading),
            curvature=wp1.curvature + alpha * (wp2.curvature - wp1.curvature),
            banking=wp1.banking + alpha * (wp2.banking - wp1.banking),
            grip_level=wp1.grip_level,
            width_left=wp1.width_left,
            width_right=wp1.width_right,
        )
```

---

## 6. Integration & Testing Strategy

### 6.1 Unit Testing Requirements

Each physics component MUST have comprehensive unit tests:

1. **PowertrainModel**: 
   - Test ICE torque curve interpolation
   - Test MGU-K energy limits (cannot over-discharge/overcharge)
   - Test gear selection logic edge cases
   
2. **ActiveAeroModel**:
   - Test mode switching cooldown enforcement
   - Test drag/downforce calculations at various velocities
   - Test aerodynamic balance (front/rear distribution)
   
3. **TireModel**:
   - Test Pacejka formula output ranges
   - Test degradation accumulation over multiple laps
   - Test temperature-grip relationship (parabolic)
   - Property-based testing: grip always in [0, 1]
   
4. **TrackModel**:
   - Test waypoint interpolation accuracy
   - Test edge cases (start/finish line, track limits)

### 6.2 Integration Testing

**Scenario-Based Tests**:

1. **Full Lap Simulation**: Run complete lap with fixed inputs, verify consistency
2. **Energy Conservation**: Total energy in/out must balance
3. **Collision Detection**: Verify off-track detection works correctly
4. **Performance Benchmarks**: 100Hz simulation must run faster than real-time

### 6.3 Validation Against Real Data

**Comparison Metrics**:
- Lap times should be within 5% of real 2026 projected times (~80-85s for typical circuit)
- Energy deployment patterns should match optimal strategies
- Tire wear should result in realistic stint lengths (15-25 laps on softs)

---

## 7. Performance Requirements

| Metric | Target | Critical Threshold |
|--------|--------|-------------------|
| Simulation Frequency | 100 Hz | Must maintain |
| Real-time Factor | ≥1.5x | >1.0x minimum |
| Memory per Instance | <500 MB | <1 GB |
| Batch Size (GPU) | 16+ envs | 8+ envs |
| Episode Time | <2 min (full lap) | <5 min |

---

## 8. Implementation Phases

### Phase 3A: Core Physics (THIS PHASE)
- [ ] `VehicleDynamicsModel` base class
- [ ] `PowertrainModel` (ICE + MGU-K)
- [ ] `ActiveAeroModel` (X/Z modes)
- [ ] `TireModel` (Pacejka + degradation)
- [ ] Unit tests for all models (>90% coverage)

### Phase 3B: Environment Integration
- [ ] `F1Environment2026` Gymnasium wrapper
- [ ] `TrackModel` implementation (start with simple oval)
- [ ] Observation/Action space implementation
- [ ] Reward function implementation
- [ ] Integration tests

### Phase 3C: Validation & Optimization
- [ ] Performance profiling and optimization
- [ ] GPU batch processing support
- [ ] Real track data (Monza, Spa, etc.)
- [ ] Validation against F1 telemetry data

---

## 9. Acceptance Criteria

✅ **Phase 3A Complete When**:
1. All physics models pass unit tests (>90% coverage)
2. Models produce physically plausible outputs
3. Type checking passes (mypy strict mode)
4. Documentation complete (docstrings + examples)
5. Code review approved by senior engineer standards

✅ **Phase 3B Complete When**:
1. Gymnasium environment passes `gym.check_env()`
2. Can train a basic RL agent (random policy → learning)
3. Episode metrics match expected ranges
4. Integration tests pass

✅ **Phase 3C Complete When**:
1. Simulation runs at >1.0x real-time
2. Batch processing works on GPU
3. Lap times within 5% of projected 2026 times
4. Ready for Phase 4 (Multi-Scale Brain training)

---

## 10. References

- FIA 2026 Technical Regulations: https://www.fia.com/regulation/category/110
- Gymnasium Documentation: https://gymnasium.farama.org/
- Pacejka Tire Model: "Tyre and Vehicle Dynamics" (3rd Edition)
- F1 Vehicle Dynamics: School of Race Engineering resources

---

**Document Status**: Ready for Implementation ✅
