"""
Real-time telemetry server for F1 simulation.

Provides WebSocket streaming of telemetry data and REST API for episode history.
Use this to monitor training runs and visualize agent behavior in real-time.
"""

from typing import List, Dict, Any, Optional
import asyncio
import json
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="F1 Telemetry Server")

# Storage for telemetry data
telemetry_buffer: List[Dict[str, Any]] = []
episode_history: List[Dict[str, Any]] = []
MAX_BUFFER_SIZE = 1000

# Connected WebSocket clients
connected_clients: List[WebSocket] = []


@app.get("/")
async def root():
    """Serve the main dashboard."""
    return {"message": "F1 Telemetry Server", "endpoints": {
        "/ws/telemetry": "WebSocket for real-time telemetry",
        "/api/episodes": "Get episode history",
        "/api/metrics": "Get aggregate metrics",
        "/dashboard": "HTML dashboard"
    }}


@app.websocket("/ws/telemetry")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time telemetry streaming.
    
    Clients connect here to receive real-time updates about vehicle state,
    reward, and other metrics during training or evaluation.
    """
    await websocket.accept()
    connected_clients.append(websocket)
    
    try:
        # Send initial connection message
        await websocket.send_json({
            "type": "connection",
            "message": "Connected to F1 Telemetry Server",
            "timestamp": datetime.now().isoformat()
        })
        
        # Keep connection alive and handle incoming messages
        while True:
            data = await websocket.receive_text()
            # Echo back for now (could handle commands)
            await websocket.send_text(f"Received: {data}")
    
    except WebSocketDisconnect:
        connected_clients.remove(websocket)
        print(f"Client disconnected. Active clients: {len(connected_clients)}")


@app.websocket("/ws/chat")
async def chat_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for Race Engineer chat.
    Streams responses token-by-token.
    """
    await websocket.accept()
    
    try:
        # Import here to avoid circular dependencies if any, or just for safety
        from src.api.llm_service import llm_client
        
        await websocket.send_json({
            "type": "connection",
            "message": "Race Engineer Online. Channel Secure.",
            "timestamp": datetime.now().isoformat()
        })
        
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            user_message = message_data.get("message", "")
            
            # Stream response
            response_text = ""
            await websocket.send_json({"type": "start", "timestamp": datetime.now().isoformat()})
            
            async for chunk in llm_client.stream_chat(user_message):
                response_text += chunk
                await websocket.send_json({
                    "type": "chunk",
                    "chunk": chunk
                })
                
            await websocket.send_json({"type": "end", "full_text": response_text})
            
    except WebSocketDisconnect:
        print("Chat client disconnected")
    except Exception as e:
        print(f"Chat error: {e}")
        try:
            await websocket.close()
        except:
            pass


@app.post("/api/telemetry")
async def post_telemetry(data: Dict[str, Any]):
    """
    Receive telemetry data point (called by environment).
    
    Expected format:
    {
        "timestamp": float,
        "episode": int,
        "step": int,
        "position": [x, y, z],
        "velocity": [vx, vy, vz],
        "speed": float,
        "steering": float,
        "throttle": float,
        "brake": float,
        "reward": float,
        "distance_along_track": float,
        "lateral_offset": float,
        ...
    }
    """
    # Add to buffer
    telemetry_buffer.append(data)
    
    # Trim buffer if too large
    if len(telemetry_buffer) > MAX_BUFFER_SIZE:
        telemetry_buffer.pop(0)
    
    # Broadcast to all connected WebSocket clients
    if connected_clients:
        message = json.dumps({
            "type": "telemetry",
            "data": data
        })
        
        disconnected = []
        for client in connected_clients:
            try:
                await client.send_text(message)
            except:
                disconnected.append(client)
        
        # Remove disconnected clients
        for client in disconnected:
            connected_clients.remove(client)
    
    return {"status": "ok", "active_clients": len(connected_clients)}


@app.post("/api/episode_end")
async def episode_end(data: Dict[str, Any]):
    """
    Record end of episode.
    
    Expected format:
    {
        "episode": int,
        "total_reward": float,
        "steps": int,
        "violations": int,
        "final_distance": float,
        "timestamp": str
    }
    """
    episode_history.append(data)
    
    # Broadcast to clients
    if connected_clients:
        message = json.dumps({
            "type": "episode_end",
            "data": data
        })
        
        for client in connected_clients:
            try:
                await client.send_text(message)
            except:
                pass
    
    return {"status": "ok"}


@app.get("/api/episodes")
async def get_episodes(limit: int = 100):
    """Get recent episode history."""
    return {
        "episodes": episode_history[-limit:],
        "total": len(episode_history)
    }


@app.get("/api/metrics")
async def get_metrics():
    """Get aggregate metrics from episode history."""
    if not episode_history:
        return {"message": "No episodes recorded yet"}
    
    rewards = [ep["total_reward"] for ep in episode_history]
    lengths = [ep["steps"] for ep in episode_history]
    
    return {
        "total_episodes": len(episode_history),
        "mean_reward": sum(rewards) / len(rewards),
        "mean_episode_length": sum(lengths) / len(lengths),
        "last_10_mean_reward": sum(rewards[-10:]) / min(10, len(rewards)),
    }


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard():
    """Serve HTML dashboard."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>F1 Telemetry Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                margin: 0;
                padding: 20px;
                background: #1a1a1a;
                color: #ffffff;
            }
            .header {
                text-align: center;
                padding: 20px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 10px;
                margin-bottom: 20px;
            }
            h1 {
                margin: 0;
                font-size: 2.5em;
            }
            .status {
                display: flex;
                gap: 20px;
                margin-bottom: 20px;
            }
            .stat-card {
                flex: 1;
                background: #2a2a2a;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
            }
            .stat-label {
                color: #888;
                font-size: 0.9em;
                margin-bottom: 5px;
            }
            .stat-value {
                font-size: 2em;
                font-weight: bold;
                color: #667eea;
            }
            .charts {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 20px;
                margin-bottom: 20px;
            }
            .chart-container {
                background: #2a2a2a;
                padding: 20px;
                border-radius: 10px;
            }
            canvas {
                max-height: 300px;
            }
            .connection-status {
                padding: 10px;
                border-radius: 5px;
                text-align: center;
                font-weight: bold;
            }
            .connected {
                background: #10b981;
            }
            .disconnected {
                background: #ef4444;
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🏎️ F1 2026 Telemetry Dashboard</h1>
            <div id="connection-status" class="connection-status disconnected">Disconnected</div>
        </div>
        
        <div class="status">
            <div class="stat-card">
                <div class="stat-label">Current Speed</div>
                <div class="stat-value" id="speed">0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Current Reward</div>
                <div class="stat-value" id="reward">0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Episode</div>
                <div class="stat-value" id="episode">0</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Total Episodes</div>
                <div class="stat-value" id="total-episodes">0</div>
            </div>
        </div>
        
        <div class="charts">
            <div class="chart-container">
                <canvas id="speedChart"></canvas>
            </div>
            <div class="chart-container">
                <canvas id="rewardChart"></canvas>
            </div>
            <div class="chart-container">
                <canvas id="positionChart"></canvas>
            </div>
            <div class="chart-container">
                <canvas id="episodeRewardChart"></canvas>
            </div>
        </div>
        
        <script>
            // WebSocket connection
            const ws = new WebSocket('ws://localhost:8000/ws/telemetry');
            const statusEl = document.getElementById('connection-status');
            
            // Real-time data storage
            const speedData = [];
            const rewardData = [];
            const positionData = [];
            const episodeRewards = [];
            const MAX_POINTS = 100;
            
            ws.onopen = () => {
                statusEl.textContent = 'Connected';
                statusEl.className = 'connection-status connected';
            };
            
            ws.onclose = () => {
                statusEl.textContent = 'Disconnected';
                statusEl.className = 'connection-status disconnected';
            };
            
            ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                
                if (msg.type === 'telemetry') {
                    updateTelemetry(msg.data);
                } else if (msg.type === 'episode_end') {
                    updateEpisode(msg.data);
                }
            };
            
            function updateTelemetry(data) {
                document.getElementById('speed').textContent = data.speed?.toFixed(1) || '0';
                document.getElementById('reward').textContent = data.reward?.toFixed(2) || '0';
                document.getElementById('episode').textContent = data.episode || '0';
                
                speedData.push(data.speed || 0);
                rewardData.push(data.reward || 0);
                
                if (data.position) {
                    positionData.push({x: data.position[0], y: data.position[1]});
                }
                
                if (speedData.length > MAX_POINTS) {
                    speedData.shift();
                    rewardData.shift();
                    if (positionData.length > MAX_POINTS) positionData.shift();
                }
                
                updateCharts();
            }
            
            function updateEpisode(data) {
                episodeRewards.push(data.total_reward);
                if (episodeRewards.length > 50) episodeRewards.shift();
                document.getElementById('total-episodes').textContent = data.episode;
                updateCharts();
            }
            
            // Initialize charts
            const speedChart = new Chart(document.getElementById('speedChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        label: 'Speed (m/s)',
                        data: speedData,
                        borderColor: '#667eea',
                        tension: 0.4
                    }]
                },
                options: {responsive: true, maintainAspectRatio: false}
            });
            
            const rewardChart = new Chart(document.getElementById('rewardChart'), {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [{
                        label: 'Reward',
                        data: rewardData,
                        borderColor: '#10b981',
                        tension: 0.4
                    }]
                },
                options: {responsive: true, maintainAspectRatio: false}
            });
            
            const positionChart = new Chart(document.getElementById('positionChart'), {
                type: 'scatter',
                data: {
                    datasets: [{
                        label: 'Position (X,Y)',
                        data: positionData,
                        backgroundColor: '#764ba2'
                    }]
                },
                options: {responsive: true, maintainAspectRatio: false}
            });
            
            const episodeRewardChart = new Chart(document.getElementById('episodeRewardChart'), {
                type: 'bar',
                data: {
                    labels: [],
                    datasets: [{
                        label: 'Episode Reward',
                        data: episodeRewards,
                        backgroundColor: '#f59e0b'
                    }]
                },
                options: {responsive: true, maintainAspectRatio: false}
            });
            
            function updateCharts() {
                speedChart.data.labels = Array.from({length: speedData.length}, (_, i) => i);
                speedChart.data.datasets[0].data = speedData;
                speedChart.update();
                
                rewardChart.data.labels = Array.from({length: rewardData.length}, (_, i) => i);
                rewardChart.data.datasets[0].data = rewardData;
                rewardChart.update();
                
                positionChart.data.datasets[0].data = positionData;
                positionChart.update();
                
                episodeRewardChart.data.labels = Array.from({length: episodeRewards.length}, (_, i) => i+1);
                episodeRewardChart.data.datasets[0].data = episodeRewards;
                episodeRewardChart.update();
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start the telemetry server."""
    print(f"🚀 Starting F1 Telemetry Server on http://{host}:{port}")
    print(f"📊 Dashboard: http://{host}:{port}/dashboard")
    print(f"🔌 WebSocket: ws://{host}:{port}/ws/telemetry")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
