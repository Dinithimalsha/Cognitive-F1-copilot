"""
Brain Service Wrapper.

Wraps the RL Agent (PPO) in an async service that consumes telemetry
and publishes control actions.
"""

import asyncio
import logging
import numpy as np
from typing import Optional

from src.integration.event_bus import EventBus, EventTopic, Event
from src.brain.agent import F1Agent
from src.cost_cap.decorators import track_cost, ResourceType

logger = logging.getLogger(__name__)

class BrainService:
    """
    Async wrapper for the RL Agent.
    """
    
    def __init__(self, event_bus: EventBus, model_path: Optional[str] = None):
        self.bus = event_bus
        self.agent: Optional[F1Agent] = None
        self.model_path = model_path
        self._running = False

    async def start(self):
        """Initialize agent and start listening."""
        logger.info("Starting Brain Service...")
        
        # Initialize Agent
        # We need a dummy env for initialization if not loading
        # For inference only, we might not need a full env if we handle normalization manually
        # But F1Agent expects an env.
        # For integration test, we can pass None if F1Agent handles it, or a dummy.
        # Looking at F1Agent.__init__, it takes env.
        # Let's use a dummy env or mock.
        # For now, we'll try passing None and see if it explodes, or create a dummy.
        
        # Actually, F1Agent wraps PPO which needs env for dimensions.
        # We should probably instantiate the environment here or pass a dummy vec env.
        # For simplicity in this service wrapper, let's assume we can load without env for inference
        # if we are careful, OR we instantiate a lightweight env.
        
        # Let's try to instantiate F1Agent with a dummy env if needed.
        # But wait, SimulationService HAS the env. BrainService shouldn't create another one ideally.
        # However, SB3 PPO needs env to know spaces.
        
        # Let's import the env class to create a dummy for the agent
        from src.simulation.environment import F1Environment2026
        dummy_env = F1Environment2026(render_mode=None)
        
        self.agent = F1Agent(
            env=dummy_env,
            verbose=1
        )
        
        if self.model_path:
            try:
                self.agent.load(self.model_path)
                logger.info(f"Loaded model from {self.model_path}")
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
        
        # Subscribe to telemetry
        self.bus.subscribe(EventTopic.TELEMETRY_RAW, self._handle_telemetry)
        
        self._running = True
        logger.info("Brain Service started")

    async def stop(self):
        """Stop service."""
        self._running = False
        logger.info("Brain Service stopped")

    @track_cost(ResourceType.COMPUTE_MS, amount=1.0) # Approximate cost tracking
    async def _handle_telemetry(self, event: Event):
        """Process telemetry and generate action."""
        if not self._running or not self.agent:
            return
            
        telemetry = event.payload
        
        if 'observation' in telemetry:
            obs = np.array(telemetry['observation'])
            
            # Use predict method
            action, _ = self.agent.predict(obs, deterministic=True)
            
            # Publish action
            # Action is [steering, throttle, brake, drs, ers]
            # We simplify to [steering, accel] for the current SimService interface
            # Steering = action[0], Accel = action[1] - action[2]
            
            steering = float(action[0])
            accel = float(action[1] - action[2])
            
            await self.bus.publish(
                EventTopic.CONTROL_ACTION,
                {"action": [steering, accel]},
                source="brain"
            )
