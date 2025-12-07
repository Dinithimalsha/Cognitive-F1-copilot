"""
Common Utilities - Shared Infrastructure
=========================================

Shared utilities, data models, and infrastructure components used
across all modules.

Components:
- TelemetrySchema: Pydantic models for telemetry data validation
- KafkaProducer/Consumer: High-level Kafka messaging abstractions
- ConfigManager: Centralized configuration management
- Logger: Structured logging with race context
- TimeSeriesDB: TimescaleDB interface for telemetry storage

Design Principles:
- Type-safe data models (Pydantic)
- Async-first for I/O operations
- Comprehensive logging with correlation IDs
- Configuration validation at startup
"""

from typing import Optional
import logging

__all__ = [
    "TelemetrySchema",
    "KafkaProducer",
    "KafkaConsumer",
    "ConfigManager",
    "get_logger",
]

def get_logger(name: str) -> logging.Logger:
    """Get a configured logger instance."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

# Additional implementations will be added throughout development
