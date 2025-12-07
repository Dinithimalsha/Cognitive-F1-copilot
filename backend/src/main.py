"""
Main Entry Point.

Launches the Cognitive F1 Co-Pilot Backend System.
Initializes Event Bus and all Microservices.
"""

import asyncio
import logging
import signal
import sys

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

from src.integration.event_bus import EventBus
from src.integration.services.simulation_service import SimulationService
from src.integration.services.brain_service import BrainService
from src.integration.services.foresight_service import ForesightService
from src.integration.services.orchestrator_service import OrchestratorService

class SystemRunner:
    def __init__(self):
        self.bus = EventBus()
        self.sim_service = SimulationService(self.bus)
        self.brain_service = BrainService(self.bus)
        self.foresight_service = ForesightService(self.bus)
        self.orchestrator_service = OrchestratorService(self.bus)
        self._running = False

    async def start(self):
        """Start all services."""
        logger.info("Initializing System...")
        
        await self.bus.start()
        await self.orchestrator_service.start()
        await self.sim_service.start()
        await self.brain_service.start()
        await self.foresight_service.start()
        
        self._running = True
        logger.info("System Fully Operational 🚀")
        
        # Don't block here - let the FastAPI lifespan manager handle the lifecycle
        # The services will run in the background via their own async tasks

    async def stop(self):
        """Graceful shutdown."""
        logger.info("Shutting down system...")
        self._running = False
        
        await self.foresight_service.stop()
        await self.brain_service.stop()
        await self.sim_service.stop()
        await self.orchestrator_service.stop()
        await self.bus.stop()
        
        logger.info("System Shutdown Complete")

async def main():
    runner = SystemRunner()
    
    # Handle signals
    def signal_handler():
        asyncio.create_task(runner.stop())
        
    # Windows doesn't support add_signal_handler for SIGINT in the same way as Unix
    # but asyncio.run handles it mostly. For robustness in dev:
    try:
        await runner.start()
    except asyncio.CancelledError:
        await runner.stop()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
