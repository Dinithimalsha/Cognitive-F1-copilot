"""
API Gateway and WebSocket Server.

Exposes the Cognitive F1 Co-Pilot system to the frontend.
- WebSocket: Real-time telemetry and status streaming.
- REST: Session control (start/stop/reset).
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from src.main import SystemRunner
from src.integration.event_bus import EventTopic
from src.monitoring.metrics import start_metrics_server, get_metrics_content
from src.monitoring.logging_config import configure_logging
from prometheus_client import CONTENT_TYPE_LATEST

# Configure structured logging
configure_logging(level='INFO', json_logs=True)

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global System Runner Instance
runner = SystemRunner()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage system lifecycle."""
    # Startup
    logger.info("Starting System Runner...")
    
    # Start Prometheus metrics server
    start_metrics_server(port=9091)
    
    await runner.start()
    
    # Start a background task to bridge EventBus -> WebSockets
    bridge_task = asyncio.create_task(bridge_events_to_websockets())
    
    yield
    
    # Shutdown
    logger.info("Stopping System Runner...")
    bridge_task.cancel()
    await runner.stop()

app = FastAPI(title="Cognitive F1 Co-Pilot API", lifespan=lifespan)

# Phase 24: Glass Brain - AI Model Management
from src.api.ai_routes import router as ai_router
app.include_router(ai_router)

# Phase 27: Voice of the Strategist - Race Engineer
from src.api.routes.engineer import router as engineer_router
app.include_router(engineer_router)

# Phase 34: Reliability Oracle - Component Health Telemetry
from src.api.routes.telemetry import router as telemetry_router
app.include_router(telemetry_router)

# Phases 37-45: Strategic Oracle - Complete AI Strategic Intelligence
from src.api.strategic_oracle_router import router as strategic_oracle_router
app.include_router(strategic_oracle_router)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket Connection Manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
        logger.info(f"Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception as e:
                logger.error(f"Error sending to client: {e}")
                # Could remove connection here if broken

manager = ConnectionManager()

async def bridge_events_to_websockets():
    """Forward internal events to WebSocket clients."""
    
    async def forward_telemetry(event):
        await manager.broadcast({
            "type": "telemetry",
            "data": event.payload
        })
        
    async def forward_strategy(event):
        await manager.broadcast({
            "type": "strategy",
            "data": event.payload
        })
        
    async def forward_status(event):
        await manager.broadcast({
            "type": "status",
            "data": event.payload
        })

    # Subscribe to topics we want to stream
    runner.bus.subscribe(EventTopic.TELEMETRY_RAW, forward_telemetry)
    runner.bus.subscribe(EventTopic.STRATEGY_UPDATE, forward_strategy)
    runner.bus.subscribe(EventTopic.SYSTEM_STATUS, forward_status)
    
    # Keep task alive
    while True:
        await asyncio.sleep(1)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Keep connection open and listen for client commands if any
            data = await websocket.receive_text()
            # Handle client commands (e.g. "reset")
            if data == "reset":
                await runner.bus.publish(EventTopic.SESSION_CONTROL, {"command": "reset"}, source="api")
    except WebSocketDisconnect:
        manager.disconnect(websocket)

@app.post("/api/control/reset")
async def reset_simulation():
    """Reset the simulation."""
    await runner.bus.publish(EventTopic.SESSION_CONTROL, {"command": "reset"}, source="api")
    return {"status": "reset_triggered"}

@app.get("/api/health")
async def health_check():
    return {"status": "online"}

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=get_metrics_content(), media_type=CONTENT_TYPE_LATEST)

if __name__ == "__main__":
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)
