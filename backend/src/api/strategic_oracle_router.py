"""
Strategic Oracle API Router

FastAPI endpoints for all Strategic Oracle services (Phases 37-45).

Endpoints:
- XAI: Explainability and confidence scoring
- Traffic: Pit window prediction and undercut calculation
- Weather: Tire strategy and crossover detection
- Thermal: Component health and cooling optimization
- Telemetry: Anomaly detection and alerts
- Predictive: Maintenance alerts and health scoring
- Risk: Multi-factor risk assessment and gamification
- Multi-Agent: Team coordination and conflict resolution
- Human Override: Manual intervention and safety validation
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import time

# Import Strategic Oracle services
from src.strategic_oracle.factor_mapper import FactorMapper
from src.strategic_oracle.confidence_scorer import DecisionConfidenceScorer
from src.strategic_oracle.traffic_prediction_service import TrafficPredictionService
from src.strategic_oracle.weather_modeling_service import WeatherModelingService
from src.strategic_oracle.thermal_management_service import ThermalManagementService, CoolingStrategy
from src.strategic_oracle.telemetry_stream_service import TelemetryStreamService
from src.strategic_oracle.predictive_maintenance_service import PredictiveMaintenanceService
from src.strategic_oracle.risk_gamification_service import RiskGamificationService
from src.strategic_oracle.multi_agent_coordination_service import (
    MultiAgentCoordinationService, AgentState
)
from src.strategic_oracle.human_override_service import (
    HumanOverrideService, AIRecommendation
)

# Initialize router
router = APIRouter(prefix="/api/strategic-oracle", tags=["Strategic Oracle"])

# Initialize services (singleton pattern)
factor_mapper = FactorMapper()
confidence_scorer = DecisionConfidenceScorer()
traffic_service = TrafficPredictionService()
weather_service = WeatherModelingService()
thermal_service = ThermalManagementService()
telemetry_service = TelemetryStreamService()
predictive_service = PredictiveMaintenanceService()
risk_service = RiskGamificationService()
multi_agent_service = MultiAgentCoordinationService()
override_service = HumanOverrideService()

# ============================================================================
# Request/Response Models
# ============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    services: Dict[str, str]
    timestamp: float

class FactorMappingRequest(BaseModel):
    """Request for factor mapping."""
    observation: List[float] = Field(..., description="76D observation vector")

class FactorMappingResponse(BaseModel):
    """Response with semantic factors."""
    factors: Dict[str, Dict[str, Any]]  # Changed from Dict[str, float] to Any to accept both weight and description
    timestamp: float

class ConfidenceRequest(BaseModel):
    """Request for confidence scoring."""
    policy_type: str = Field(..., description="'gaussian' or 'discrete'")
    mean: Optional[List[float]] = None
    std_dev: Optional[List[float]] = None
    probabilities: Optional[List[float]] = None

class ConfidenceResponse(BaseModel):
    """Response with confidence score."""
    confidence_score: float
    entropy: float
    timestamp: float

class TrafficPredictionRequest(BaseModel):
    """Request for traffic prediction."""
    current_positions: List[int]
    pit_loss_seconds: float = 22.5
    tire_delta_per_lap: float = 0.032
    laps_remaining: int

class TrafficPredictionResponse(BaseModel):
    """Response with traffic prediction."""
    rejoin_position: int
    confidence: float
    position_probabilities: Dict[int, float]
    timestamp: float

class WeatherGripRequest(BaseModel):
    """Request for weather grip calculation."""
    tire_compound: str = Field(..., description="'SLICK', 'INTERMEDIATE', 'WET'")
    water_depth_mm: float
    track_temp_celsius: float = 30.0

class WeatherGripResponse(BaseModel):
    """Response with grip coefficient."""
    grip_coefficient: float
    crossover_detected: bool
    recommended_compound: str
    timestamp: float

class ThermalStateRequest(BaseModel):
    """Request for thermal management."""
    component_id: str
    current_temp: float
    ambient_temp: float
    cooling_strategy: str = "BALANCED"

class ThermalStateResponse(BaseModel):
    """Response with thermal state."""
    predicted_temp: float
    degradation_rate: float
    recommended_strategy: str
    timestamp: float

class TelemetryDataRequest(BaseModel):
    """Request for telemetry processing."""
    sensor_data: Dict[str, float]

class TelemetryDataResponse(BaseModel):
    """Response with anomalies."""
    anomalies_detected: List[Dict[str, Any]]
    alerts: List[Dict[str, str]]
    timestamp: float

class ComponentHealthRequest(BaseModel):
    """Request for component health."""
    component_id: str
    age_km: float
    anomaly_score: float = 0.0

class ComponentHealthResponse(BaseModel):
    """Response with health assessment."""
    health_score: float
    predicted_failure_km: float
    recommended_action: str
    urgency: str
    timestamp: float

class RiskAssessmentRequest(BaseModel):
    """Request for risk assessment."""
    anomaly_scores: Dict[str, float]
    weather_risk: float
    traffic_risk: float
    thermal_risk: float
    health_scores: Dict[str, float]

class RiskAssessmentResponse(BaseModel):
    """Response with risk assessment."""
    total_risk_score: float
    risk_level: str
    risk_factors: List[Dict[str, Any]]
    timestamp: float

class CoordinationRequest(BaseModel):
    """Request for multi-agent coordination."""
    agents: List[Dict[str, Any]]
    race_context: Dict[str, Any]

class CoordinationResponse(BaseModel):
    """Response with coordinated decision."""
    decision_id: str
    affected_agents: List[str]
    actions: Dict[str, str]
    rationale: str
    timestamp: float

class OverrideRequest(BaseModel):
    """Request for human override."""
    recommendation_id: str
    source_service: str
    action: str
    confidence: float
    rationale: str
    risk_level: str
    operator_id: str
    override_action: str = "ACCEPT"
    modified_action: Optional[str] = None
    override_reason: Optional[str] = None
    current_state: Optional[Dict[str, Any]] = None

class OverrideResponse(BaseModel):
    """Response with override decision."""
    override_id: str
    action_taken: str
    safety_validated: bool
    confirmation_required: bool
    timestamp: float

# ============================================================================
# Health & Status Endpoints
# ============================================================================

@router.get("/health", response_model=HealthResponse)
async def get_health():
    """Get Strategic Oracle health status."""
    return HealthResponse(
        status="healthy",
        services={
            "xai": "operational",
            "traffic": "operational",
            "weather": "operational",
            "thermal": "operational",
            "telemetry": "operational",
            "predictive": "operational",
            "risk": "operational",
            "multi_agent": "operational",
            "human_override": "operational"
        },
        timestamp=time.time()
    )

# ============================================================================
# Phase 37: XAI Endpoints
# ============================================================================

@router.post("/xai/factor-mapping", response_model=FactorMappingResponse)
async def map_factors(request: FactorMappingRequest):
    """Map 76D observation to semantic factors."""
    try:
        factors = factor_mapper.map_observation_to_factors(request.observation)
        return FactorMappingResponse(
            factors=factors,
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/xai/confidence", response_model=ConfidenceResponse)
async def calculate_confidence(request: ConfidenceRequest):
    """Calculate decision confidence score."""
    try:
        import numpy as np
        
        if request.policy_type == "gaussian":
            if not request.mean or not request.std_dev:
                raise ValueError("Gaussian policy requires mean and std_dev")
            policy_output = {'mean': np.array(request.mean), 'std': np.array(request.std_dev)}
            metrics = confidence_scorer.calculate_confidence(policy_output)
        elif request.policy_type == "discrete":
            policy_output = {'probabilities': np.array(request.probabilities)}
            metrics = confidence_scorer.calculate_confidence(policy_output)
        else:
            raise ValueError(f"Unknown policy type: {request.policy_type}")
        
        return ConfidenceResponse(
            confidence_score=metrics.confidence,
            entropy=abs(metrics.entropy),
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 38: Traffic Prediction Endpoints
# ============================================================================

@router.post("/traffic/predict-rejoin", response_model=TrafficPredictionResponse)
async def predict_rejoin_position(request: TrafficPredictionRequest):
    """Predict pit stop rejoin position."""
    try:
        result = traffic_service.predict_rejoin_simple(
            request.current_positions,
            request.pit_loss_seconds,
            request.tire_delta_per_lap,
            request.laps_remaining
        )
        return TrafficPredictionResponse(
            rejoin_position=result['rejoin_position'],
            confidence=result['confidence'],
            position_probabilities=result['position_probabilities'],
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 39: Weather Modeling Endpoints  
# ============================================================================

@router.post("/weather/grip-coefficient", response_model=WeatherGripResponse)
async def calculate_grip(request: WeatherGripRequest):
    """Calculate tire grip coefficient."""
    try:
        from src.strategic_oracle.weather_modeling_service import TrackCondition
        
        conditions = TrackCondition(
            water_depth=request.water_depth_mm,
            track_temperature=request.track_temp_celsius
        )
        
        grip_metrics = weather_service.calculate_grip(request.tire_compound, conditions)
        crossover = weather_service.detect_crossover(request.tire_compound, 90.0, conditions)
        
        return WeatherGripResponse(
            grip_coefficient=grip_metrics.grip_coefficient,
            crossover_detected=crossover is not None,
            recommended_compound=crossover.recommended_compound if crossover else request.tire_compound,
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 40: Thermal Management Endpoints
# ============================================================================

@router.post("/thermal/predict-state", response_model=ThermalStateResponse)
async def predict_thermal_state(request: ThermalStateRequest):
    """Predict component thermal state."""
    try:
        # Use simulate_temperature for prediction
        future_temp = thermal_service.simulate_temperature(
            request.current_temp,
            load=70.0,  # Typical race load
            cooling=50.0,  # Medium cooling
            ambient_temp=request.ambient_temp,
            time_seconds=60.0
        )
        
        # Get degradation rate (simplified - using component state)
        from src.strategic_oracle.thermal_management_service import ComponentState
        state = ComponentState(
            component_type=request.component_id,
            temperature=request.current_temp,
            age_km=1000.0  # Placeholder
        )
        prediction = thermal_service.predict_degradation(state, laps=10)
        degradation = prediction.degradation_rate
        
        return ThermalStateResponse(
            predicted_temp=future_temp,
            degradation_rate=degradation,
            recommended_strategy=prediction.cooling_recommendation,
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 41: Telemetry Streaming Endpoints
# ============================================================================

@router.post("/telemetry/process", response_model=TelemetryDataResponse)
async def process_telemetry(request: TelemetryDataRequest):
    """Process telemetry data for anomalies."""
    try:
        from src.strategic_oracle.telemetry_stream_service import SensorReading, TelemetrySnapshot
        
        readings = []
        for sensor_name, value in request.sensor_data.items():
            parts = sensor_name.split('_')
            component = parts[0] if parts else sensor_name
            parameter = parts[1] if len(parts) > 1 else 'value'
            readings.append(SensorReading(
                sensor_id=sensor_name, component=component, parameter=parameter,
                value=float(value), timestamp=time.time(), unit='units'
            ))
        
        snapshot = TelemetrySnapshot(lap=1, timestamp=time.time(), readings=readings)
        anomalies = telemetry_service.detect_anomalies(snapshot)
        alerts = telemetry_service.generate_alerts(anomalies)
        
        return TelemetryDataResponse(
            anomalies_detected=[
                {
                    "sensor": a.component + '_' + a.parameter,
                    "score": a.anomaly_score,
                    "severity": a.severity
                } for a in anomalies
            ],
            alerts=[
                {
                    "message": alert.message,
                    "priority": alert.priority
                } for alert in alerts
            ],
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 42: Predictive Maintenance Endpoints
# ============================================================================

@router.post("/predictive/health", response_model=ComponentHealthResponse)
async def assess_component_health(request: ComponentHealthRequest):
    """Assess component health."""
    try:
        health = predictive_service.calculate_health_score(
            request.component_id,
            request.age_km,
            0.0,  # degradation placeholder
            request.anomaly_score
        )
        
        failure_km = predictive_service.predict_failure_distance(
            request.component_id,
            request.age_km,
            health.health_score
        )
        
        return ComponentHealthResponse(
            health_score=health.health_score,
            predicted_failure_km=failure_km,
            recommended_action=health.recommended_action,
            urgency=health.urgency,
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 43: Risk Gamification Endpoints
# ============================================================================

@router.post("/risk/assess", response_model=RiskAssessmentResponse)
async def assess_risk(request: RiskAssessmentRequest):
    """Assess multi-factor risk."""
    try:
        risk = risk_service.calculate_risk(
            request.anomaly_scores,
            request.weather_risk,
            request.traffic_risk,
            request.thermal_risk,
            request.health_scores
        )
        
        return RiskAssessmentResponse(
            total_risk_score=risk.total_risk_score,
            risk_level=risk.risk_level,
            risk_factors=[
                {
                    "name": f.factor_name,
                    "score": f.risk_score,
                    "confidence": f.confidence,
                    "impact": f.impact
                } for f in risk.risk_factors
            ],
            timestamp=time.time()
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 44: Multi-Agent Coordination Endpoints
# ============================================================================

@router.post("/multi-agent/coordinate", response_model=CoordinationResponse)
async def coordinate_agents(request: CoordinationRequest):
    """Coordinate multi-agent strategy."""
    try:
        agents = [
            AgentState(**agent_data) for agent_data in request.agents
        ]
        
        decision = multi_agent_service.coordinate_strategy(
            agents, request.race_context
        )
        
        return CoordinationResponse(
            decision_id=decision.decision_id,
            affected_agents=decision.affected_agents,
            actions=decision.actions,
            rationale=decision.rationale,
            timestamp=decision.timestamp
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# ============================================================================
# Phase 45: Human Override Endpoints
# ============================================================================

@router.post("/override/request", response_model=OverrideResponse)
async def request_override(request: OverrideRequest):
    """Process human override request."""
    try:
        recommendation = AIRecommendation(
            request.recommendation_id,
            request.source_service,
            request.action,
            request.confidence,
            request.rationale,
            request.risk_level,
            time.time()
        )
        
        override = override_service.request_override(
            recommendation,
            request.operator_id,
            request.override_action,
            request.modified_action,
            request.override_reason,
            request.current_state
        )
        
        return OverrideResponse(
            override_id=override.override_id,
            action_taken=override.action_taken,
            safety_validated=override.safety_validated,
            confirmation_required=override.confirmation_required,
            timestamp=override.timestamp
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/override/audit")
async def get_audit_trail(
    operator_id: Optional[str] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None
):
    """Get human override audit trail."""
    try:
        trail = override_service.get_audit_trail(start_time, end_time, operator_id)
        return {"audit_trail": trail, "count": len(trail)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
