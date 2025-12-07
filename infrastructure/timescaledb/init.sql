-- ============================================================================
-- TimescaleDB Initialization Script for F1 Telemetry
-- ============================================================================
-- This script creates the database schema for high-frequency F1 telemetry data
-- using TimescaleDB's hypertables for efficient time-series storage.
-- ============================================================================

-- Enable TimescaleDB extension
CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;

-- ============================================================================
-- Main Telemetry Hypertable
-- ============================================================================

CREATE TABLE IF NOT EXISTS telemetry (
    time TIMESTAMPTZ NOT NULL,
    session_id VARCHAR(50) NOT NULL,
    lap_number INTEGER NOT NULL,
    
    -- Vehicle Dynamics
    speed REAL NOT NULL,                  -- km/h
    throttle REAL NOT NULL,               -- 0.0 - 1.0
    brake REAL NOT NULL,                  -- 0.0 - 1.0
    steering REAL NOT NULL,               -- -1.0 (left) to 1.0 (right)
    gear INTEGER NOT NULL,                -- 0-8
    rpm INTEGER NOT NULL,                 -- Engine RPM
    drs_active BOOLEAN DEFAULT FALSE,     -- DRS activation status
    
    -- Position & Track
    distance REAL NOT NULL,               -- Meters along track
    track_position REAL NOT NULL,         -- Normalized 0.0-1.0
    x_position REAL,                      -- World X coordinate
    y_position REAL,                      -- World Y coordinate
    z_position REAL,                      -- World Z coordinate
    
    -- Energy Management (2026 Regulations)
    battery_soc REAL NOT NULL,            -- State of Charge 0.0-1.0
    mgu_k_deployment REAL NOT NULL,       -- MGU-K power deployment (kW)
    mgu_k_harvest REAL NOT NULL,          -- MGU-K energy harvest (kW)
    ice_power REAL NOT NULL,              -- ICE power output (kW)
    total_power REAL NOT NULL,            -- Total power output (kW)
    energy_remaining REAL NOT NULL,       -- Energy remaining (MJ)
    
    -- Active Aerodynamics (2026 Regulations)
    aero_mode VARCHAR(10) NOT NULL,       -- 'X-MODE' (low drag) or 'Z-MODE' (high downforce)
    front_wing_angle REAL,                -- Degrees
    rear_wing_angle REAL,                 -- Degrees
    drag_coefficient REAL,                -- Cd
    downforce_front REAL,                 -- Newtons
    downforce_rear REAL,                  -- Newtons
    
    -- Tire Data
    tire_compound VARCHAR(20) NOT NULL,   -- SOFT, MEDIUM, HARD, INTERMEDIATE, WET
    tire_age INTEGER NOT NULL,            -- Laps on current tires
    tire_temp_fl REAL,                    -- Front-left tire temperature (°C)
    tire_temp_fr REAL,                    -- Front-right tire temperature (°C)
    tire_temp_rl REAL,                    -- Rear-left tire temperature (°C)
    tire_temp_rr REAL,                    -- Rear-right tire temperature (°C)
    tire_wear_fl REAL,                    -- Front-left wear (0.0-1.0)
    tire_wear_fr REAL,                    -- Front-right wear (0.0-1.0)
    tire_wear_rl REAL,                    -- Rear-left wear (0.0-1.0)
    tire_wear_rr REAL,                    -- Rear-right wear (0.0-1.0)
    
    -- Vehicle State
    fuel_remaining REAL,                  -- kg
    brake_temp_fl REAL,                   -- Front-left brake temp (°C)
    brake_temp_fr REAL,
    brake_temp_rl REAL,
    brake_temp_rr REAL
);

-- Convert to hypertable (partitioned by time)
SELECT create_hypertable('telemetry', 'time', if_not_exists => TRUE);

-- Create indexes for common queries
CREATE INDEX IF NOT EXISTS idx_telemetry_session ON telemetry (session_id, time DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_lap ON telemetry (session_id, lap_number, time DESC);

-- ============================================================================
-- Lap Times Table
-- ============================================================================

CREATE TABLE IF NOT EXISTS lap_times (
    time TIMESTAMPTZ NOT NULL,
    session_id VARCHAR(50) NOT NULL,
    lap_number INTEGER NOT NULL,
    
    -- Lap Time Data
    lap_time REAL NOT NULL,               -- Total lap time (seconds)
    sector_1_time REAL,                   -- Sector 1 time (seconds)
    sector_2_time REAL,
    sector_3_time REAL,
    
    -- Lap Classification
    is_valid BOOLEAN DEFAULT TRUE,        -- Track limits, incidents
    is_personal_best BOOLEAN DEFAULT FALSE,
    
    -- Energy/Aero Strategy Summary
    avg_battery_soc REAL,
    total_mgu_k_deployment REAL,          -- Total energy deployed (MJ)
    x_mode_percentage REAL,               -- % of lap in X-MODE
    z_mode_percentage REAL,               -- % of lap in Z-MODE
    
    -- Tire State at End of Lap
    tire_compound VARCHAR(20),
    tire_age INTEGER,
    avg_tire_temp REAL
);

SELECT create_hypertable('lap_times', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_lap_times_session ON lap_times (session_id, lap_number);

-- ============================================================================
-- Strategy Events Table
-- ============================================================================

CREATE TABLE IF NOT EXISTS strategy_events (
    time TIMESTAMPTZ NOT NULL,
    session_id VARCHAR(50) NOT NULL,
    lap_number INTEGER NOT NULL,
    
    -- Event Type
    event_type VARCHAR(50) NOT NULL,      -- PIT_STOP, OVERTAKE, DEFEND, SAFETY_CAR, etc.
    event_subtype VARCHAR(50),
    
    -- Event Details (JSON for flexibility)
    event_data JSONB,
    
    -- AI Decision Context
    ai_recommendation JSONB,              -- What the AI suggested
    actual_action JSONB,                  -- What actually happened
    compliance_status VARCHAR(20),        -- COMPLIANT, WARNING, VIOLATION
    
    -- Outcome
    time_gained_lost REAL,                -- Seconds gained/lost from event
    position_change INTEGER               -- Position change from event
);

SELECT create_hypertable('strategy_events', 'time', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_strategy_session ON strategy_events (session_id, time DESC);
CREATE INDEX IF NOT EXISTS idx_strategy_event_type ON strategy_events (event_type, time DESC);

-- ============================================================================
-- Simulation Experiments Table
-- ============================================================================

CREATE TABLE IF NOT EXISTS simulations (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    
    -- Simulation Metadata
    simulation_type VARCHAR(50) NOT NULL,  -- CFD, LAP_SIM, RACE_SIM
    experiment_id VARCHAR(100) NOT NULL,
    
    -- Input Parameters (stored as JSON)
    input_params JSONB NOT NULL,
    
    -- Results
    output_data JSONB,
    
    -- Bayesian Optimization Metadata
    expected_improvement REAL,            -- Predicted value from acquisition function
    actual_improvement REAL,              -- Actual performance gain
    computational_cost REAL,              -- Cost in simulator hours
    
    -- Status
    status VARCHAR(20) DEFAULT 'PENDING', -- PENDING, RUNNING, COMPLETED, FAILED
    duration_seconds REAL,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_simulations_type ON simulations (simulation_type, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_simulations_status ON simulations (status);

-- ============================================================================
-- Continuous Aggregates for Performance
-- ============================================================================

-- 1-second average telemetry (for visualization)
CREATE MATERIALIZED VIEW IF NOT EXISTS telemetry_1s_avg
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 second', time) AS bucket,
    session_id,
    lap_number,
    AVG(speed) AS avg_speed,
    AVG(throttle) AS avg_throttle,
    AVG(brake) AS avg_brake,
    AVG(battery_soc) AS avg_battery_soc,
    AVG(total_power) AS avg_power,
    MODE() WITHIN GROUP (ORDER BY aero_mode) AS dominant_aero_mode
FROM telemetry
GROUP BY bucket, session_id, lap_number;

-- Refresh policy: update every 10 seconds
SELECT add_continuous_aggregate_policy('telemetry_1s_avg',
    start_offset => INTERVAL '1 hour',
    end_offset => INTERVAL '10 seconds',
    schedule_interval => INTERVAL '10 seconds',
    if_not_exists => TRUE
);

-- ============================================================================
-- Data Retention Policies
-- ============================================================================

-- Keep raw telemetry for 30 days, aggregates for 1 year
SELECT add_retention_policy('telemetry', INTERVAL '30 days', if_not_exists => TRUE);
SELECT add_retention_policy('lap_times', INTERVAL '1 year', if_not_exists => TRUE);
SELECT add_retention_policy('strategy_events', INTERVAL '1 year', if_not_exists => TRUE);

-- ============================================================================
-- Sample Data Insertion (for testing)
-- ============================================================================

-- This will be removed in production; included for initial testing
INSERT INTO lap_times (time, session_id, lap_number, lap_time, sector_1_time, sector_2_time, sector_3_time, is_valid, tire_compound, tire_age)
VALUES
    (NOW(), 'TEST_SESSION_001', 1, 78.234, 25.123, 28.456, 24.655, TRUE, 'SOFT', 1),
    (NOW() - INTERVAL '1 minute', 'TEST_SESSION_001', 2, 77.891, 24.987, 28.234, 24.670, TRUE, 'SOFT', 2);

-- Grant permissions
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA public TO f1_user;
GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public TO f1_user;

-- Log completion
DO $$
BEGIN
    RAISE NOTICE 'F1 Telemetry database initialized successfully!';
    RAISE NOTICE 'TimescaleDB version: %', extversion FROM pg_extension WHERE extname = 'timescaledb';
END $$;
