import pytest
import asyncio
import numpy as np
from src.integration.services.simulation_service import SimulationService
from src.simulation.environment import F1Environment2026

from unittest.mock import MagicMock, AsyncMock

def test_telemetry_sync_and_dynamics_sync():
    """Synchronous wrapper for async test."""
    asyncio.run(_test_telemetry_sync_and_dynamics())

async def _test_telemetry_sync_and_dynamics():
    """
    Verify that telemetry fields are synchronized and dynamic.
    Specifically checks:
    1. Position logic (Ghost Rival)
    2. Gear/RPM physics
    3. Telemetry structure
    """
    mock_bus = AsyncMock()
    service = SimulationService(mock_bus)
    await service.start()
    
    try:
        # Run for a few steps to generate data
        for _ in range(60): # 1 second
            await asyncio.sleep(0.01)
        
        # Access internal environment state
        state = service.env.state
        
        # Check Telemetry Structure via internal method (mocking bus publish)
        # We can't easily intercept the bus here without a mock, 
        # so we'll check the source of truth: the environment state and service logic.
        
        # 1. Check Rival Gap Logic
        assert hasattr(service.env, 'rival_gap'), "Rival gap not initialized"
        initial_gap = service.env.rival_gap
        print(f"Initial Gap: {initial_gap}")
        
        # Force a slow speed to trigger gap loss
        service.env.state.velocity = np.array([10.0, 0.0, 0.0]) # 36 km/h
        
        # Step manually to trigger logic
        # We need to call the loop logic or simulate it. 
        # The logic is in _simulation_loop, which is hard to test directly without mocking.
        # However, we can check if the loop is running and updating.
        
        await asyncio.sleep(0.5)
        
        current_gap = service.env.rival_gap
        print(f"Current Gap: {current_gap}")
        
        # Gap should have changed (decreased due to slow speed)
        # Logic: if speed < 100, gap -= 0.01 per tick.
        # We waited 0.5s ~ 30 ticks. Gap should decrease by ~0.3.
        assert current_gap != initial_gap, "Rival gap is static"
        
        # 2. Check Position Logic
        # Force gap to negative
        service.env.rival_gap = -1.0
        await asyncio.sleep(0.1) # Wait for loop to update position
        
        # Position should be 2
        # Note: We can't easily check 'service.env.race_position' if it's updated in the loop 
        # and not part of the env class definition (it was added dynamically).
        # But we added it to self.env in the loop.
        assert service.env.race_position == 2, f"Position should be 2, got {service.env.race_position}"
        
        # 3. Check Physics Data
        assert state.rpm > 0, "RPM should be positive"
        assert state.gear >= 1, "Gear should be >= 1"
        
    finally:
        await service.stop()
