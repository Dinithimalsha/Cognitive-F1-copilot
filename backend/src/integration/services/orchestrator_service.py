"""
Orchestrator Service Wrapper.

Central manager for the system.
- Manages Budget/Cost-Cap.
- Aggregates system status.
- Handles session lifecycle.
"""

import asyncio
import logging
import time

from src.integration.event_bus import EventBus, EventTopic, Event
from src.cost_cap.budget_manager import BudgetManager, BudgetConfig
from src.cost_cap.throttler import ServiceThrottler

logger = logging.getLogger(__name__)

class OrchestratorService:
    """
    Central Orchestrator.
    """
    
    def __init__(self, event_bus: EventBus):
        self.bus = event_bus
        self.budget_manager = BudgetManager(BudgetConfig(daily_budget_usd=10.0))
        self.throttler = ServiceThrottler(self.budget_manager)
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start orchestrator."""
        logger.info("Starting Orchestrator Service...")
        self._running = True
        self._monitor_task = asyncio.create_task(self._status_loop())
        logger.info("Orchestrator Service started")

    async def stop(self):
        """Stop orchestrator."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
        logger.info("Orchestrator Service stopped")

    async def _status_loop(self):
        """Periodically publish system status."""
        while self._running:
            # 1. Check Budget
            spend = self.budget_manager.get_total_spend()
            burn_rate = self.budget_manager.get_burn_rate()
            service_level = self.throttler.get_current_service_level()
            
            status = {
                "timestamp": time.time(),
                "cost_cap": {
                    "total_spend_usd": spend,
                    "burn_rate_usd_min": burn_rate,
                    "service_level": service_level.value,
                    "remaining_budget": self.budget_manager.get_remaining_budget()
                },
                "system_health": "nominal" # Placeholder
            }
            
            # Publish status
            await self.bus.publish(EventTopic.SYSTEM_STATUS, status, source="orchestrator")
            
            await asyncio.sleep(1.0) # 1Hz update
