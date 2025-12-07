# Data Schema

## Core Data Structures

### 1. Telemetry (`TelemetryData`)
Represents the state of the vehicle and environment at a specific timestep.

| Field | Type | Unit | Description |
|-------|------|------|-------------|
| `timestamp` | float | s | Unix timestamp of the event. |
| `speed` | float | km/h | Vehicle speed. |
| `lap` | int | - | Current lap number (1-based). |
| `lap_time` | float | s | Current lap time. |
| `position` | float | 0-1 | Normalized track progress. |
| `tires.temp` | float | °C | Average tire surface temperature. |
| `tires.wear` | float | 0-1 | Tire wear fraction (0=New, 1=Dead). |
| `observation` | List[float] | - | 64-dim normalized observation vector for RL. |

### 2. Control Action (`ControlAction`)
Represents the driver's input to the vehicle.

| Field | Type | Range | Description |
|-------|------|-------|-------------|
| `steering` | float | [-1, 1] | Steering angle (normalized). -1=Left, 1=Right. |
| `throttle` | float | [0, 1] | Throttle pedal position. |
| `brake` | float | [0, 1] | Brake pedal position. |
| `drs` | bool | - | Drag Reduction System activation. |
| `ers` | int | [0-3] | Energy Recovery System mode. |

### 3. Strategic Plan (`StrategicPlan`)
Represents a high-level race strategy.

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | Plan identifier (e.g., "Plan A"). |
| `risk` | enum | Risk level (LOW, MEDIUM, HIGH). |
| `pit_stops` | List[PitStop] | List of planned stops. |
| `estimated_time` | float | Total estimated race time (s). |
| `confidence` | float | Confidence score (0-1). |

### 4. Pit Stop (`PitStop`)
Represents a single planned pit stop.

| Field | Type | Description |
|-------|------|-------------|
| `lap` | int | Lap number to pit. |
| `compound` | enum | Target tire compound (SOFT, MEDIUM, HARD). |
| `reason` | string | Reason for stop (strategic, damage, safety_car). |
