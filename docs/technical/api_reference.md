# API Reference

## Overview
The Cognitive F1 Co-Pilot exposes a **WebSocket API** for real-time streaming and a **REST API** for session control.

**Base URL**: `http://localhost:8000`
**WebSocket URL**: `ws://localhost:8000/ws`

---

## WebSocket API

### Connection
Connect to `/ws`. The server will immediately start streaming events based on the active simulation.

### Incoming Messages (Server -> Client)

#### 1. Telemetry Event
*   **Type**: `telemetry`
*   **Frequency**: 60Hz
*   **Payload**:
    ```json
    {
      "type": "telemetry",
      "data": {
        "timestamp": 1715000000.0,
        "speed": 245.5,
        "lap": 5,
        "lap_time": 82.4,
        "position": 0.45,
        "tires": {
          "temp": 98.2,
          "wear": 0.15
        },
        "observation": [...] // 64-dim vector
      }
    }
    ```

#### 2. Strategy Update
*   **Type**: `strategy`
*   **Frequency**: 1Hz (or on change)
*   **Payload**:
    ```json
    {
      "type": "strategy",
      "data": {
        "active_plan": "Plan A",
        "plans": [
          {
            "name": "Plan A",
            "risk": "medium",
            "stops": 1,
            "confidence": 0.92
          },
          ...
        ],
        "recommendation": "BOX BOX" // Optional
      }
    }
    ```

#### 3. System Status
*   **Type**: `status`
*   **Frequency**: 1Hz
*   **Payload**:
    ```json
    {
      "type": "status",
      "data": {
        "cpu_usage": 15.2,
        "memory_usage": 450.0,
        "budget_spent": 1250.00,
        "burn_rate": 5.50
      }
    }
    ```

### Outgoing Messages (Client -> Server)

#### 1. Session Control
*   **Command**: `reset`
*   **Description**: Resets the simulation episode.
*   **Format**: Text string `"reset"`

---

## REST API

### Health Check
*   **Endpoint**: `GET /api/health`
*   **Response**:
    ```json
    {
      "status": "online"
    }
    ```

### Reset Simulation
*   **Endpoint**: `POST /api/control/reset`
*   **Response**:
    ```json
    {
      "status": "reset_triggered"
    }
    ```
