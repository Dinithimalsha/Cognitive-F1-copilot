# System Architecture

## Overview
The **Cognitive F1 Co-Pilot** is a real-time, event-driven system designed to simulate F1 2026 racing dynamics, optimize race strategy, and control an autonomous vehicle using Reinforcement Learning.

## High-Level Architecture

```mermaid
graph TD
    subgraph "Frontend (Next.js)"
        Dashboard[Cognitive Cockpit]
        Charts[Telemetry Charts]
        Controls[User Controls]
    end

    subgraph "Backend (Python)"
        API[API Gateway (FastAPI)]
        EventBus[Event Bus (AsyncIO)]
        
        subgraph "Microservices"
            Sim[Simulation Service]
            Brain[Brain Service (RL Agent)]
            Foresight[Foresight Service (Strategy)]
            Orch[Orchestrator Service (Cost/Health)]
        end
        
        subgraph "Core Modules"
            Physics[F1 Physics Engine]
            PPO[PPO Agent (Stable Baselines3)]
            Strat[Strategy Solver (DP)]
        end
    end

    Dashboard <-->|WebSocket| API
    API <-->|Events| EventBus
    
    EventBus <-->|Telemetry| Sim
    EventBus <-->|Actions| Brain
    EventBus <-->|Strategy| Foresight
    EventBus <-->|Status| Orch
    
    Sim --> Physics
    Brain --> PPO
    Foresight --> Strat
```

## Component Descriptions

### 1. Simulation Service
*   **Role**: Wraps the `F1Environment2026`.
*   **Input**: Control Actions (Steering, Throttle, Brake).
*   **Output**: Telemetry (Speed, Position, Tire Wear).
*   **Frequency**: 60Hz.

### 2. Brain Service
*   **Role**: Autonomous Driver.
*   **Model**: Proximal Policy Optimization (PPO).
*   **Input**: Observation Vector (64-dim).
*   **Output**: Continuous Control Action.
*   **Latency**: < 5ms inference.

### 3. Foresight Service
*   **Role**: Strategic Planner.
*   **Logic**: Hybrid Tire Model + Dynamic Programming.
*   **Input**: Telemetry, Track Config.
*   **Output**: Strategic Plans (A, B, C), Pit Recommendations.
*   **Frequency**: 1Hz.

### 4. Orchestrator Service
*   **Role**: System Manager.
*   **Logic**: Budget Tracking, Service Throttling.
*   **Output**: System Health, Cost Metrics.

## Data Flow

### Control Loop (Fast Path)
1.  **Sim** generates physics state -> Publishes `TELEMETRY_RAW`.
2.  **Brain** receives telemetry -> Infers Action -> Publishes `CONTROL_ACTION`.
3.  **Sim** receives action -> Steps Physics.
4.  **Latency Target**: < 20ms.

### Strategy Loop (Slow Path)
1.  **Foresight** aggregates telemetry (1s window).
2.  **Foresight** runs prediction models (Tire Wear, Pit Window).
3.  **Foresight** publishes `STRATEGY_UPDATE`.
4.  **API Gateway** pushes update to Dashboard.
