"""
Foresight Module - Main Entry Point.

Integrates all predictive and strategic components into a single unified system.
Acts as the high-level interface for the Race Engineer AI and Simulation Environment.
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from src.foresight.tire_degradation import HybridTirePredictor, EnsembleConfig
from src.foresight.tire_physics import PhysicsTireModel
from src.foresight.pit_strategy import DynamicProgrammingSolver, RaceConfig, Strategy, TireCompound
from src.foresight.overtake_probability import OvertakeProbabilityEstimator, TrackConfig
from src.foresight.strategy_orchestrator import StrategyOrchestrator, StrategicPlan

@dataclass
class TelemetrySnapshot:
    """Snapshot of race telemetry for prediction."""
    lap: int
    tire_age: int
    tire_compound: TireCompound
    position: int
    gap_to_ahead: float
    gap_to_behind: float
    lap_times: List[float]
    track_temp: float = 30.0
    air_temp: float = 25.0

class ForesightModule:
    """
    The Foresight Module integrates prediction, optimization, and strategy.
    
    Responsibilities:
    1. Predict tire degradation
    2. Optimize pit stop strategy
    3. Estimate overtake probabilities
    4. Orchestrate overall race strategy (Plan A/B/C)
    """
    
    def __init__(
        self,
        race_config: RaceConfig,
        track_config: TrackConfig,
        ensemble_config: Optional[EnsembleConfig] = None
    ):
        """
        Initialize the Foresight Module.
        
        Args:
            race_config: Race parameters (laps, pit loss, etc.)
            track_config: Track parameters (DRS, layout, etc.)
            ensemble_config: Configuration for hybrid predictor (optional)
        """
        self.race_config = race_config
        self.track_config = track_config
        
        # 1. Tire Degradation Predictor
        # Initialize default physics model
        physics_model = PhysicsTireModel()
        self.tire_predictor = HybridTirePredictor(
            physics_model=physics_model,
            config=ensemble_config or EnsembleConfig()
        )
        
        # 2. Pit Stop Optimizer (DP Solver)
        # We initialize it, but it will be used primarily by the Orchestrator
        self.pit_solver = DynamicProgrammingSolver(race_config)
        
        # 3. Overtake Probability Estimator
        self.overtake_estimator = OvertakeProbabilityEstimator(track_config)
        
        # 4. Strategy Orchestrator
        self.orchestrator = StrategyOrchestrator(race_config, track_config)
        
        # State
        self.current_strategy: Optional[StrategicPlan] = None
    
    def update_telemetry(self, telemetry: TelemetrySnapshot) -> Dict[str, Any]:
        """
        Process new telemetry and update predictions/strategy.
        
        Args:
            telemetry: Current race state
            
        Returns:
            Dictionary containing current predictions and recommendations
        """
        # 1. Predict Tire Degradation
        # Sync physics model state with telemetry (Simplified for integration)
        # In production, this would be a Kalman Filter or similar observer
        if self.tire_predictor.physics_model:
            # Approximate wear based on age (0.05mm per lap approx)
            self.tire_predictor.physics_model.wear = telemetry.tire_age * 0.05
            self.tire_predictor.physics_model.tire_temp = telemetry.track_temp + 40.0 # Warm tires
            
        # Get prediction (0-1 performance factor)
        tire_life_pred = self.tire_predictor.predict(
            state={}, # Physics model uses internal state
            sequence=None # ML model optional
        )
        
        # 2. Estimate Overtake Probability (if relevant)
        overtake_prob = 0.0
        if telemetry.gap_to_ahead < 2.0:
            # Estimate probability against car ahead
            # Assuming we have a speed delta (simplified for now)
            est_speed_delta = 10.0 # Placeholder
            ov_result = self.overtake_estimator.estimate(
                speed_delta=est_speed_delta,
                gap_seconds=telemetry.gap_to_ahead,
                drs_active=(telemetry.gap_to_ahead < 1.0),
                corner_proximity=0.0 # Average
            )
            overtake_prob = ov_result['probability']
            
        # 3. Update Strategy
        # Generate plans based on current state
        plans = self.orchestrator.generate_strategies(
            current_lap=telemetry.lap,
            current_tire_age=telemetry.tire_age,
            current_compound=telemetry.tire_compound
        )
        
        # Select best plan based on traffic (simplified traffic metric)
        traffic_metric = 0.8 if telemetry.position > 10 else 0.2
        best_plan = self.orchestrator.select_best_strategy(traffic_conditions=traffic_metric)
        self.current_strategy = best_plan
        
        # 4. Determine Immediate Action
        action = "hold"
        pit_window_open = False
        
        # Check if we should pit according to the active strategy
        # Simplified logic: check if current lap matches any pit stop lap in strategy
        if best_plan and best_plan.strategy:
            for stop in best_plan.strategy.pit_stops:
                if stop.lap == telemetry.lap:
                    action = "pit"
                    pit_window_open = True
                    break
                    
        return {
            "lap": telemetry.lap,
            "tire_remaining_life": tire_life_pred,
            "overtake_probability": overtake_prob,
            "current_strategy": best_plan.name if best_plan else "None",
            "recommended_action": action,
            "pit_window_open": pit_window_open,
            "plans": [p.name for p in plans]
        }

    def get_full_strategy_report(self) -> str:
        """Generate a human-readable report of the current strategy."""
        if not self.current_strategy:
            return "No strategy generated yet."
            
        plan = self.current_strategy
        report = f"Current Strategy: {plan.name} ({plan.risk_level.value.upper()} Risk)\n"
        report += f"Description: {plan.description}\n"
        report += f"Est. Race Time: {plan.estimated_race_time:.2f}s\n"
        report += "Stops:\n"
        for stop in plan.strategy.pit_stops:
            report += f"  - Lap {stop.lap}: {stop.compound.value}\n"
        return report
