# Historical F1 Data Ingestion Pipeline

## Overview
This module fetches historical F1 telemetry data (2023-2025) via the FastF1 API and injects synthetic 2026 regulation parameters to create training data for the RL agent.

## Key Features
- **25Hz Timeline Normalization**: Resamples asynchronous F1 timing data to uniform 25Hz
- **Synthetic 2026 Physics**: Calculates MGU-K State of Charge and Active Aero modes
- **TimescaleDB Integration**: Bulk ingestion with hypertable optimization
- **Batch Processing**: Full season ingestion with error recovery

## Architecture

```
FastF1 API 
    ↓
f1_data_2026.py (Normalization + Synthetic Physics)
    ↓
bridge_to_db.py (Orchestration)
    ↓
TimescaleDB (training_telemetry hypertable)
```

## Synthetic 2026 Heuristics

### MGU-K State of Charge
- **Harvesting**: `brake > 50%` → `soc_delta = +0.05` (charging)
- **Deployment**: `throttle > 90% AND speed > 200kph` → `soc_delta = -0.08` (discharging)

### Active Aerodynamics
- **X-Mode (Low Drag)**: `throttle > 95% AND speed > 240kph` → `aero_mode = 1`
- **Z-Mode (High Downforce)**: Default → `aero_mode = 0`

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up TimescaleDB
Ensure TimescaleDB is installed and running. Then execute the schema:
```bash
psql -U postgres -d f1_copilot -f src/ingestor/schema.sql
```

### 3. Configure Database Connection
Set the environment variable:
```bash
export TIMESCALE_DB_URI="postgresql://user:password@localhost:5432/f1_copilot"
```

Or create a `.env` file in the backend directory:
```
TIMESCALE_DB_URI=postgresql://user:password@localhost:5432/f1_copilot
```

## Usage

### Test Database Connection
```bash
python -m src.ingestor.bridge_to_db --year 2024 --test-connection
```

### Ingest Single Race
```bash
python -m src.ingestor.bridge_to_db --year 2024 --rounds 1
```

### Ingest Multiple Rounds
```bash
# First 3 races
python -m src.ingestor.bridge_to_db --year 2024 --rounds 1-3

# Specific races
python -m src.ingestor.bridge_to_db --year 2024 --rounds 1,5,10
```

### Ingest Full Season
```bash
# All races (default)
python -m src.ingestor.bridge_to_db --year 2024

# Include qualifying sessions
python -m src.ingestor.bridge_to_db --year 2024 --session-types R,Q
```

## Data Validation

### Check Ingestion
```sql
SELECT 
    session_id,
    driver_code,
    COUNT(*) as sample_count,
    MIN(timestamp) as first_timestamp,
    MAX(timestamp) as last_timestamp
FROM training_telemetry
GROUP BY session_id, driver_code
ORDER BY session_id, driver_code;
```

### Verify 25Hz Sampling
```sql
SELECT 
    timestamp,
    LAG(timestamp) OVER (ORDER BY timestamp) as prev_timestamp,
    EXTRACT(MILLISECOND FROM (timestamp - LAG(timestamp) OVER (ORDER BY timestamp))) as delta_ms
FROM training_telemetry
WHERE driver_code = 'VER' AND session_id = '2024_R1_R'
LIMIT 100;
```
Expected: `delta_ms ≈ 40ms` (25Hz)

### Inspect Synthetic Data
```sql
SELECT 
    driver_code,
    AVG(calculated_soc) as avg_soc,
    AVG(calculated_aero_mode) as avg_aero_mode,
    COUNT(*) as samples
FROM training_telemetry
WHERE session_id = '2024_R1_R'
GROUP BY driver_code;
```

## Performance Considerations

### Expected Ingestion Times
- **Single Race**: ~10-15 minutes
- **Full Season (22 races)**: ~4-6 hours

### Storage Estimates
- **Single Race**: ~500MB
- **Full Season**: ~10-12GB (compressed in TimescaleDB)

### Optimization Tips
1. **Parallel Ingestion**: Run multiple years/sessions concurrently
2. **FastF1 Cache**: Persisted in `.fastf1-cache` directory (speeds up re-runs)
3. **Batch Size**: Default chunksize=10000 rows per SQL insert

## Troubleshooting

### FastF1 API Rate Limits
If ingestion fails with HTTP 429 errors, add delays:
```python
import time
time.sleep(5)  # Between rounds
```

### TimescaleDB Connection Issues
Verify connection string format:
```
postgresql://username:password@host:port/database
```

### Missing Telemetry Data
Some sessions (pre-2018) may have incomplete telemetry. The script will log warnings and continue.

## Integration with RL Training

Once ingested, the data can be used for:
1. **Imitation Learning**: Train agent to mimic real F1 drivers
2. **Reward Shaping**: Use real lap times as baselines
3. **Transfer Learning**: Pre-train on historical data, fine-tune on 2026 simulation

Example query for training batch:
```sql
SELECT * FROM training_telemetry
WHERE session_id LIKE '2024%'
AND driver_code IN ('VER', 'HAM', 'LEC')
ORDER BY timestamp
LIMIT 100000;
```
