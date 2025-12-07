"""
Foresight Service Wrapper.

Wraps the Foresight Module in an async service.
Consumes telemetry to update predictions and strategy.
Publishes strategic updates to the dashboard.
"""

import asyncio
import logging
import time
from typing import Optional

from src.integration.event_bus import EventBus, EventTopic, Event
from src.foresight.foresight_module import ForesightModule, TelemetrySnapshot
from src.foresight.pit_strategy import RaceConfig, TireCompound
from src.foresight.overtake_probability import TrackConfig
from src.cost_cap.decorators import track_cost, ResourceType

logger = logging.getLogger(__name__)

class ForesightService:
    """
    Async wrapper for the Foresight Module (Strategy Engine).
    """
    
    def __init__(self, event_bus: EventBus):
        self.bus = event_bus
        self.module: Optional[ForesightModule] = None
        self._running = False
        self._last_update_time = 0.0
        self._update_interval = 1.0 # 1Hz update rate
        
        # Track tire state
        self._tire_age = 0  # Laps since last pit stop
        self._current_compound = TireCompound.MEDIUM

    async def start(self):
        """Initialize module and start listening."""
        logger.info("Starting Foresight Service...")
        
        # Initialize Foresight Module with default configs
        # In production, load from config file
        race_config = RaceConfig(
            track_name="default_circuit",
            total_laps=50,
            pit_loss_time=20.0,
            lap_time_base=90.0
        )
        track_config = TrackConfig(
            track_name="default_circuit",
            drs_zones=2,
            drs_speed_advantage=15.0,
            drs_zone_length=600.0,
            main_straight_length=1000.0,
            corner_difficulty=0.5
        )
        
        self.module = ForesightModule(race_config, track_config)
        
        # Subscribe to telemetry
        self.bus.subscribe(EventTopic.TELEMETRY_RAW, self._handle_telemetry)
        
        self._running = True
        logger.info("Foresight Service started")

    async def stop(self):
        """Stop service."""
        self._running = False
        logger.info("Foresight Service stopped")

    @track_cost(ResourceType.COMPUTE_MS, amount=5.0) # Heavier compute
    async def _handle_telemetry(self, event: Event):
        """Process telemetry and update strategy."""
        if not self._running or not self.module:
            return
            
        # Rate limiting: Update strategy at 1Hz max
        now = time.time()
        if now - self._last_update_time < self._update_interval:
            return
            
        self._last_update_time = now
        data = event.payload
        
        # Update tire age on lap change
        current_lap = data.get('lap', 0)
        if hasattr(self, '_last_lap') and current_lap > self._last_lap:
            self._tire_age += 1
        self._last_lap = current_lap
        
        # Convert raw telemetry to Snapshot
        snapshot = TelemetrySnapshot(
            lap=current_lap,
            tire_age=self._tire_age,  # Now properly tracked
            tire_compound=self._current_compound,
            position=1,
            gap_to_ahead=2.0,
            gap_to_behind=2.0,
            lap_times=[],
            track_temp=data.get('tires', {}).get('temp', 30.0)
        )
        
        # Update module
        result = self.module.update_telemetry(snapshot)
        
        # Publish strategy update
        await self.bus.publish(
            EventTopic.STRATEGY_UPDATE,
            result,
            source="foresight"
        )
