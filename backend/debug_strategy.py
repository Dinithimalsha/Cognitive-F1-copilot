import asyncio
import logging
from src.integration.services.simulation_service import SimulationService
from src.integration.event_bus import EventBus

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def debug_strategy():
    """Debug strategy generation in SimulationService."""
    bus = EventBus()
    service = SimulationService(bus)
    
    logger.info("Starting Service...")
    await service.start()
    
    # Run for 10 seconds (enough for > 5.0s interval)
    logger.info("Running simulation loop...")
    for i in range(60 * 10): # 10 seconds at 60Hz
        # Manually step physics to avoid async loop complexity for this test
        service._step_physics()
        
        # Manually trigger the loop logic that handles strategy
        # We can't easily call _simulation_loop because it's an infinite loop.
        # So we'll replicate the strategy check block here.
        
        import time
        current_time = time.time()
        state = service.env.state
        
        if service.pit_strategist and service.tire_model and (current_time - service.last_strategy_update > 5.0):
            service.last_strategy_update = current_time
            logger.info(f"Triggering Strategy Update at t={current_time}")
            strategies = service.pit_strategist.solve_strategy(
                current_lap=int(state.lap_number),
                current_compound=service.tire_model.compound.name,
                current_wear=service.tire_model.wear
            )
            logger.info(f"Strategies found: {len(strategies)}")
            if len(strategies) > 0:
                logger.info(f"Top Strategy: {strategies[0]}")
                
            service.env.strategy_data = [
                {
                    "start_compound": s.start_compound,
                    "pit_lap": s.pit_lap,
                    "next_compound": s.next_compound,
                    "total_time": s.total_race_time,
                    "stops": s.stops
                }
                for s in strategies
            ]
            
        # Check if env has data
        if hasattr(service.env, 'strategy_data') and service.env.strategy_data:
            logger.info("SUCCESS: Strategy Data exists in Env!")
            logger.info(service.env.strategy_data[0])
            break
            
        await asyncio.sleep(0.01)

    await service.stop()

if __name__ == "__main__":
    asyncio.run(debug_strategy())
