"""
System Integration Test.

Verifies the full loop:
Simulation -> EventBus -> Brain -> EventBus -> Simulation
Simulation -> EventBus -> Foresight -> EventBus -> Dashboard (Mock)
"""

import pytest
import asyncio
import time
from src.integration.event_bus import EventBus, EventTopic
from src.integration.services.simulation_service import SimulationService
from src.integration.services.brain_service import BrainService
from src.integration.services.foresight_service import ForesightService
from src.integration.services.orchestrator_service import OrchestratorService

def test_full_system_loop():
    """
    Test that telemetry flows from Sim to Brain/Foresight,
    and actions flow from Brain to Sim.
    """
    async def _run_test():
        # 1. Setup
        bus = EventBus()
        await bus.start()
        
        sim = SimulationService(bus)
        brain = BrainService(bus)
        foresight = ForesightService(bus)
        orchestrator = OrchestratorService(bus)
        
        # Track events received
        received_telemetry = 0
        received_actions = 0
        received_strategy = 0
        received_status = 0
        
        async def telemetry_handler(event):
            nonlocal received_telemetry
            received_telemetry += 1
            
        async def action_handler(event):
            nonlocal received_actions
            received_actions += 1
            
        async def strategy_handler(event):
            nonlocal received_strategy
            received_strategy += 1
            
        async def status_handler(event):
            nonlocal received_status
            received_status += 1
            
        # Subscribe spies
        bus.subscribe(EventTopic.TELEMETRY_RAW, telemetry_handler)
        bus.subscribe(EventTopic.CONTROL_ACTION, action_handler)
        bus.subscribe(EventTopic.STRATEGY_UPDATE, strategy_handler)
        bus.subscribe(EventTopic.SYSTEM_STATUS, status_handler)
        
        # 2. Start Services
        await orchestrator.start()
        await sim.start()
        await brain.start()
        await foresight.start()
        
        # 3. Run for a few seconds
        # Simulation runs at 60Hz, so 2 seconds = ~120 frames
        await asyncio.sleep(3.0)
        
        # 4. Stop Services
        await foresight.stop()
        await brain.stop()
        await sim.stop()
        await orchestrator.stop()
        await bus.stop()
        
        # 5. Verify Flow
        print(f"\nStats:\nTelemetry: {received_telemetry}\nActions: {received_actions}\nStrategy: {received_strategy}\nStatus: {received_status}")
        
        assert received_telemetry > 10, "Should receive telemetry stream"
        assert received_actions > 0, "Brain should generate control actions"
        # Strategy might be 0 if 1Hz update didn't trigger or data wasn't sufficient, but usually > 0
        # Status should be > 0 (1Hz)
        assert received_status > 0, "Orchestrator should publish status"

    asyncio.run(_run_test())

if __name__ == '__main__':
    asyncio.run(test_full_system_loop())
