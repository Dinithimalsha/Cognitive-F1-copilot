"""
Event Bus for Microservices Communication.

Implements a simple asynchronous Pub/Sub mechanism to decouple system components.
Designed to mimic Kafka's topic-based routing for easy future migration.
"""

import asyncio
import logging
import time
from typing import Dict, List, Callable, Any, Awaitable, Optional
from dataclasses import dataclass, field
from enum import Enum
import uuid

# Configure logging
logger = logging.getLogger(__name__)

class EventTopic(Enum):
    """Topics for event routing."""
    TELEMETRY_RAW = "telemetry.raw"         # High-freq physics data (60Hz)
    TELEMETRY_LOW_FREQ = "telemetry.low_freq" # Downsampled for UI/Strategy (1-5Hz)
    CONTROL_ACTION = "control.action"       # Driver inputs (Steering, Throttle)
    STRATEGY_UPDATE = "strategy.update"     # Foresight predictions & plans
    SYSTEM_STATUS = "system.status"         # Health checks, Budget alerts
    SESSION_CONTROL = "session.control"     # Start/Stop/Reset commands

@dataclass
class Event:
    """Standard event envelope."""
    topic: str
    payload: Dict[str, Any]
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "topic": self.topic,
            "timestamp": self.timestamp,
            "source": self.source,
            "payload": self.payload
        }

# Type definition for async event handlers
EventHandler = Callable[[Event], Awaitable[None]]

class EventBus:
    """
    Asynchronous In-Memory Event Bus.
    
    Features:
    - Topic-based subscription
    - Async/Await support
    - Error isolation (handler failure doesn't crash bus)
    """
    
    def __init__(self):
        self._subscribers: Dict[str, List[EventHandler]] = {}
        self._running = False
        self._queue: Optional[asyncio.Queue] = None
        self._worker_task: Optional[asyncio.Task] = None

    async def start(self):
        """Start the event processing loop."""
        if self._running:
            return
            
        self._running = True
        self._queue = asyncio.Queue()
        self._worker_task = asyncio.create_task(self._process_queue())
        logger.info("Event Bus started")

    async def stop(self):
        """Stop the event processing loop."""
        if not self._running:
            return
            
        self._running = False
        if self._queue:
            await self._queue.join() # Wait for pending events
        
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Event Bus stopped")

    def subscribe(self, topic: EventTopic, handler: EventHandler):
        """Subscribe to a topic."""
        topic_str = topic.value
        if topic_str not in self._subscribers:
            self._subscribers[topic_str] = []
        self._subscribers[topic_str].append(handler)
        logger.debug(f"Subscribed to {topic_str}")

    async def publish(self, topic: EventTopic, payload: Dict[str, Any], source: str = "system"):
        """Publish an event to a topic."""
        if not self._running or not self._queue:
            logger.warning("Attempted to publish to stopped Event Bus")
            return

        event = Event(topic=topic.value, payload=payload, source=source)
        
        # If queue is full, we might drop events in a real system
        # For now, unbounded queue (careful with memory)
        await self._queue.put(event)

    async def _process_queue(self):
        """Main worker loop."""
        while self._running and self._queue:
            try:
                event = await self._queue.get()
                await self._dispatch(event)
                self._queue.task_done()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in Event Bus worker: {e}")

    async def _dispatch(self, event: Event):
        """Dispatch event to subscribers."""
        if event.topic not in self._subscribers:
            return

        handlers = self._subscribers[event.topic]
        
        # Execute handlers concurrently
        tasks = []
        for handler in handlers:
            tasks.append(self._safe_execute(handler, event))
        
        if tasks:
            await asyncio.gather(*tasks)

    async def _safe_execute(self, handler: EventHandler, event: Event):
        """Execute handler with error isolation."""
        try:
            await handler(event)
        except Exception as e:
            logger.error(f"Error in event handler for {event.topic}: {e}")
            # Don't re-raise, keep bus alive
