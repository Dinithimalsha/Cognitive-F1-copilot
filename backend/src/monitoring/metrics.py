"""
Prometheus Metrics Integration.

Exposes application metrics for monitoring and alerting.
"""

from prometheus_client import Counter, Histogram, Gauge, start_http_server, generate_latest
from prometheus_client import CONTENT_TYPE_LATEST
import time
import logging

logger = logging.getLogger(__name__)

# Define Metrics
# Counters
telemetry_events_total = Counter(
    'telemetry_events_total',
    'Total number of telemetry events processed',
    ['service']
)

strategy_updates_total = Counter(
    'strategy_updates_total',
    'Total number of strategy updates generated',
    ['plan_type']
)

control_actions_total = Counter(
    'control_actions_total',
    'Total number of control actions sent',
    ['source']
)

safety_overrides_total = Counter(
    'safety_overrides_total',
    'Total number of safety monitor overrides',
    ['reason']
)

# Histograms
inference_duration_seconds = Histogram(
    'inference_duration_seconds',
    'Time spent in AI inference',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

telemetry_processing_duration_seconds = Histogram(
    'telemetry_processing_duration_seconds',
    'Time to process telemetry event',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1]
)

strategy_computation_duration_seconds = Histogram(
    'strategy_computation_duration_seconds',
    'Time to compute strategy update',
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
)

# Gauges
active_simulation_sessions = Gauge(
    'active_simulation_sessions',
    'Number of active simulation sessions'
)

current_lap = Gauge(
    'current_lap',
    'Current lap number'
)

tire_wear_percentage = Gauge(
    'tire_wear_percentage',
    'Current tire wear percentage'
)

vehicle_speed_kmh = Gauge(
    'vehicle_speed_kmh',
    'Current vehicle speed in km/h'
)

budget_spent_usd = Gauge(
    'budget_spent_usd',
    'Total budget spent in USD'
)

def start_metrics_server(port: int = 9091):
    """Start Prometheus metrics HTTP server."""
    try:
        start_http_server(port)
        logger.info(f"Prometheus metrics server started on port {port}")
    except Exception as e:
        logger.error(f"Failed to start metrics server: {e}")

def get_metrics_content():
    """Get metrics content for manual serving (e.g., via FastAPI)."""
    return generate_latest()
