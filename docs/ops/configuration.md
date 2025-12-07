# Configuration Guide

## Environment Variables (`.env`)
Create a `.env` file in the `backend/` directory.

| Variable | Default | Description |
|----------|---------|-------------|
| `LOG_LEVEL` | INFO | Logging verbosity (DEBUG, INFO, WARNING, ERROR). |
| `SIMULATION_FREQ` | 60 | Physics simulation frequency in Hz. |
| `ENABLE_RENDER` | False | Enable PyGame window for simulation (local only). |
| `MODEL_PATH` | models/ppo_latest | Path to the RL agent model file. |
| `TRACK_CONFIG` | monza | Default track configuration to load. |

## Feature Flags
Configuration for enabling/disabling specific modules.

```yaml
# config.yaml
features:
  enable_foresight: true
  enable_cost_cap: true
  enable_training_mode: false

foresight:
  update_interval: 1.0 # Seconds
  prediction_horizon: 20 # Laps

cost_cap:
  daily_budget: 1000.00
  currency: "USD"
```
