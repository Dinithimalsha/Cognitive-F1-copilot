-- TimescaleDB Schema for Historical F1 Training Data
-- This schema stores normalized 25Hz telemetry with synthetic 2026 physics

-- Create the main training telemetry table
CREATE TABLE IF NOT EXISTS training_telemetry (
    timestamp TIMESTAMPTZ NOT NULL,
    session_id TEXT NOT NULL,
    driver_code VARCHAR(3) NOT NULL,
    
    -- Real telemetry channels (from FastF1)
    speed DOUBLE PRECISION,           -- km/h
    throttle DOUBLE PRECISION,        -- 0-100%
    brake DOUBLE PRECISION,           -- 0-100%
    rpm DOUBLE PRECISION,             -- Engine RPM
    gear INT,                         -- Current gear (0-8)
    
    -- Synthetic 2026 channels (calculated)
    calculated_soc DOUBLE PRECISION,  -- MGU-K State of Charge delta
    calculated_aero_mode INT,         -- 0=Z-Mode (High DF), 1=X-Mode (Low Drag)
    
    -- Track position metadata
    lap_number INT,
    rel_distance DOUBLE PRECISION     -- Relative distance along track
);

-- Convert to TimescaleDB hypertable for time-series optimization
SELECT create_hypertable(
    'training_telemetry',
    'timestamp',
    if_not_exists => TRUE
);

-- Create indexes for common query patterns
CREATE INDEX IF NOT EXISTS idx_session_driver_time 
    ON training_telemetry (session_id, driver_code, timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_driver_time 
    ON training_telemetry (driver_code, timestamp DESC);

-- Create a continuous aggregate for downsampled data (hourly averages)
-- This is useful for visualizations and quick analysis
CREATE MATERIALIZED VIEW IF NOT EXISTS training_telemetry_hourly
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', timestamp) AS bucket,
    session_id,
    driver_code,
    AVG(speed) as avg_speed,
    AVG(throttle) as avg_throttle,
    AVG(brake) as avg_brake,
    AVG(calculated_soc) as avg_soc,
    COUNT(*) as sample_count
FROM training_telemetry
GROUP BY bucket, session_id, driver_code
WITH NO DATA;

-- Add a refresh policy to keep the continuous aggregate up to date
SELECT add_continuous_aggregate_policy(
    'training_telemetry_hourly',
    start_offset => INTERVAL '3 hours',
    end_offset => INTERVAL '1 hour',
    schedule_interval => INTERVAL '1 hour',
    if_not_exists => TRUE
);

-- Create a retention policy (optional - keeps last 2 years of raw data)
-- Uncomment if you want automatic data pruning
-- SELECT add_retention_policy(
--     'training_telemetry',
--     INTERVAL '2 years',
--     if_not_exists => TRUE
-- );

-- Grant permissions (adjust as needed for your setup)
-- GRANT SELECT, INSERT ON training_telemetry TO f1_copilot_user;
-- GRANT SELECT ON training_telemetry_hourly TO f1_copilot_user;
