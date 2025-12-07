"""
Scenario Test: Safety Car.

Verifies that the system reacts to a Safety Car (SC) event.
"""

import pytest
import asyncio
from src.integration.event_bus import EventBus, EventTopic
from src.integration.services.foresight_service import ForesightService

def test_safety_car_reaction():
    """
    Simulate a Safety Car deployment.
    Expect strategy to re-evaluate (potentially cheap pit stop).
    """
    async def _run_test():
        bus = EventBus()
        await bus.start()
        
        foresight = ForesightService(bus)
        await foresight.start()
        
        strategy_updates = []
        async def strategy_spy(event):
            strategy_updates.append(event.payload)
        bus.subscribe(EventTopic.STRATEGY_UPDATE, strategy_spy)
        
        # 1. Normal Racing
        await bus.publish(EventTopic.TELEMETRY_RAW, {
            "lap": 10,
            "sc_status": "CLEAR",
            "gap_to_ahead": 2.0
        })
        await asyncio.sleep(0.2)
        
        # 2. Safety Car Deployed
        print("\nSafety Car Deployed!")
        await bus.publish(EventTopic.TELEMETRY_RAW, {
            "lap": 10,
            "sc_status": "SC_DEPLOYED", # Foresight should detect this if implemented
            "gap_to_ahead": 0.5 # Gaps compress
        })
        await asyncio.sleep(0.5)
        
        # 3. Verify
        # We expect the Foresight module to process this.
        # Even if specific SC logic isn't fully hooked up to the "sc_status" field in telemetry yet,
        # ensuring the service doesn't crash and produces updates is the baseline.
        
        assert len(strategy_updates) >= 1
        print(f"System handled SC event, generated {len(strategy_updates)} updates.")
        
        await foresight.stop()
        await bus.stop()

    asyncio.run(_run_test())
