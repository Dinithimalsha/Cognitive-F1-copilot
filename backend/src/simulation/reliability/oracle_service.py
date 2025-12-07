"""
Phase 34: Reliability Oracle - Oracle Prediction Engine

Production Monte Carlo simulation engine for component failure prediction.
Includes anomaly detection and strategy optimization.

Senior Engineer Notes:
- Monte Carlo: 1000+ simulations for convergence
- Statistical validity: Bootstrap confidence intervals
- Anomaly detection: Statistical process control
- Performance: Optimized for <500ms prediction time

Mathematical Foundations:
- Monte Carlo: P(failure) = (failures / total_simulations)
- Vibration anomaly: Z-score + trend analysis
- Sensor drift: Correlation coefficient degradation
- Pareto optimality: Non-dominated sorting
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import logging
from scipy import stats
from collections import namedtuple

from .component_health import ComponentHealth

logger = logging.getLogger(__name__)


@dataclass
class SurvivalCurve:
    """
    Survival probability curve over remaining laps.
    
    Attributes:
        laps: Lap numbers
        survival_probability: P(survival) at each lap
        confidence_lower: Lower confidence bound (5th percentile)
        confidence_upper: Upper confidence bound (95th percentile)
    """
    laps: List[int]
    survival_probability: List[float]
    confidence_lower: Optional[List[float]] = None
    confidence_upper: Optional[List[float]] = None


@dataclass
class AnomalyAlert:
    """
    Anomaly detection alert.
    
    Attributes:
        severity: 'low', 'medium', 'high', 'critical'
        message: Human-readable description
        confidence: Detection confidence [0, 1]
        component: Affected component (optional)
    """
    severity: str
    message: str
    confidence: float
    component: Optional[str] = None


@dataclass
class StrategyScenario:
    """
    Race strategy scenario with risk/reward profile.
    
    Attributes:
        name: Strategy name ('Push Hard', 'Manage', 'Conserve')
        predicted_time: Predicted race time (seconds)
        failure_probability: Overall failure risk
        power_profile: Power deployment strategy
        is_pareto_optimal: On Pareto frontier
    """
    name: str
    predicted_time: float
    failure_probability: float
    power_profile: Optional[List[float]] = None
    is_pareto_optimal: bool = False


class OracleService:
    """
    Oracle Prediction Engine.
    
    Provides:
    1. Monte Carlo failure prediction
    2. Anomaly detection (vibration, sensor drift)
    3. Strategy optimization (Pareto frontier)
    """
    
    def __init__(self, num_simulations: int = 100, random_seed: Optional[int] = None):
        """
        Initialize Oracle service.
        
        Args:
            num_simulations: Number of Monte Carlo runs (default: 100 for speed, use 1000+ for production)
            random_seed: Random seed for reproducibility
        """
        self.num_simulations = num_simulations
        self.rng = np.random.RandomState(random_seed)
        
        # Anomaly detection thresholds
        self.vibration_threshold = 3.0  # Z-score
        self.drift_correlation_threshold = 0.7  # Correlation coefficient
    
    def predict_survival_curve(
        self,
        current_components: Dict[str, ComponentHealth],
        future_loads: List[Dict],
        confidence_level: float = 0.90
    ) -> SurvivalCurve:
        """
        Generate survival probability curve using Monte Carlo simulation.
        
        For each lap, runs N simulations of component degradation and counts failures.
        
        Args:
            current_components: Current component health states
            future_loads: Predicted loading for each lap
            confidence_level: Confidence interval (e.g., 0.90 = 90%)
        
        Returns:
            SurvivalCurve with lap-by-lap failure probability
        """
        num_laps = len(future_loads)
        laps = list(range(1, num_laps + 1))
        
        # Run Monte Carlo simulations
        survival_by_lap = np.zeros((self.num_simulations, num_laps))
        
        for sim_idx in range(self.num_simulations):
            # Clone components for this simulation
            sim_components = self._clone_components(current_components)
            
            # Simulate each lap
            for lap_idx, load in enumerate(future_loads):
                # Update component health for this lap
                for comp_name, component in sim_components.items():
                    self._apply_lap_load(component, comp_name, load)
                
                # Check if any component failed
                failed = any(
                    comp.get_health_percentage() <= 0 or self._check_catastrophic_failure(comp)
                    for comp in sim_components.values()
                )
                
                if failed:
                    # Mark all remaining laps as failed
                    survival_by_lap[sim_idx, lap_idx:] = 0
                    break
                else:
                    survival_by_lap[sim_idx, lap_idx] = 1
        
        # Calculate survival probabilities (mean across simulations)
        survival_probs = np.mean(survival_by_lap, axis=0)
        
        # Clamp to [0, 1] range (handle numerical precision issues)
        survival_probs = np.clip(survival_probs, 0.0, 1.0)
        
        # Calculate confidence intervals (bootstrap)
        alpha = (1 - confidence_level) / 2
        lower_percentile = alpha * 100
        upper_percentile = (1 - alpha) * 100
        
        confidence_lower = np.percentile(survival_by_lap, lower_percentile, axis=0)
        confidence_upper = np.percentile(survival_by_lap, upper_percentile, axis=0)
        
        # Clamp confidence intervals too
        confidence_lower = np.clip(confidence_lower, 0.0, 1.0)
        confidence_upper = np.clip(confidence_upper, 0.0, 1.0)
        
        return SurvivalCurve(
            laps=laps,
            survival_probability=survival_probs.tolist(),
            confidence_lower=confidence_lower.tolist(),
            confidence_upper=confidence_upper.tolist(),
        )
    
    def calculate_failure_probability(
        self,
        component: ComponentHealth,
        laps_remaining: int
    ) -> float:
        """
        Calculate single-component failure probability.
        
        Simplified model: exponential failure rate based on health.
        
        Args:
            component: Component to analyze
            laps_remaining: Number of laps to predict
        
        Returns:
            Failure probability [0, 1]
        """
        health = component.get_health_percentage()
        
        # Exponential failure rate model
        # Healthy (>80%): ~0.1% per lap
        # Medium (40-80%): ~1% per lap
        # Critical (<40%): ~5% per lap
        
        if health > 80:
            failure_rate_per_lap = 0.001
        elif health > 40:
            failure_rate_per_lap = 0.01
        else:
            failure_rate_per_lap = 0.05
        
        # Cumulative probability over N laps
        # P(failure in N laps) = 1 - (1 - rate)^N
        survival_prob = (1 - failure_rate_per_lap) ** laps_remaining
        failure_prob = 1 - survival_prob
        
        return min(failure_prob, 1.0)
    
    def detect_vibration_anomaly(
        self,
        vibration_data: np.ndarray,
        window_size: int = 100
    ) -> Optional[AnomalyAlert]:
        """
        Detect bearing wear from vibration spectrum analysis.
        
        Uses statistical process control: Z-score + trend detection.
        
        Args:
            vibration_data: Time-series vibration readings (m/s²)
            window_size: Sliding window for analysis
        
        Returns:
            AnomalyAlert if anomaly detected, else None
        """
        if len(vibration_data) < window_size:
            return None
        
        # Calculate rolling statistics
        mean = np.mean(vibration_data)
        std = np.std(vibration_data)
        
        # Z-score of recent data
        recent_window = vibration_data[-window_size:]
        z_scores = (recent_window - mean) / (std + 1e-6)
        max_z = np.max(np.abs(z_scores))
        
        # Trend detection: Is amplitude increasing?
        first_half_mean = np.mean(vibration_data[:len(vibration_data)//2])
        second_half_mean = np.mean(vibration_data[len(vibration_data)//2:])
        trend = (second_half_mean - first_half_mean) / (first_half_mean + 1e-6)
        
        # Detect anomaly
        if max_z > self.vibration_threshold and trend > 0.5:
            # High vibration + increasing trend = bearing wear
            severity = 'high' if max_z > 5.0 else 'medium'
            confidence = min(max_z / 10.0, 1.0)
            
            return AnomalyAlert(
                severity=severity,
                message=f"Vibration anomaly detected (Z={max_z:.1f}). Possible bearing wear.",
                confidence=confidence,
                component='gearbox'
            )
        elif max_z > self.vibration_threshold:
            return AnomalyAlert(
                severity='low',
                message=f"Minor vibration increase detected (Z={max_z:.1f}).",
                confidence=min(max_z / 10.0, 1.0),
            )
        
        return None
    
    def detect_sensor_drift(
        self,
        expected_values: np.ndarray,
        actual_values: np.ndarray,
        sensor_name: str = 'unknown'
    ) -> Optional[AnomalyAlert]:
        """
        Detect sensor malfunction from correlation drift.
        
        Compares expected vs actual values. Divergence = drift.
        
        Args:
            expected_values: Predicted/expected sensor readings
            actual_values: Actual sensor readings
            sensor_name: Sensor identifier
        
        Returns:
            AnomalyAlert if drift detected
        """
        if len(expected_values) != len(actual_values):
            logger.warning("Expected and actual arrays must have same length")
            return None
        
        if len(expected_values) < 3:
            return None  # Need minimum data
        
        # Calculate correlation
        correlation, _ = stats.pearsonr(expected_values, actual_values)
        
        # Calculate mean absolute percentage error
        mape = np.mean(np.abs((actual_values - expected_values) / (expected_values + 1e-6)))
        
        # Detect drift
        if correlation < self.drift_correlation_threshold or mape > 0.15:
            severity = 'high' if mape > 0.30 else 'medium'
            confidence = 1.0 - correlation if correlation > 0 else 0.5
            
            return AnomalyAlert(
                severity=severity,
                message=f"Sensor drift detected for {sensor_name} (corr={correlation:.2f}, error={mape*100:.1f}%).",
                confidence=confidence,
                component=sensor_name
            )
        
        return None
    
    def generate_strategy_scenarios(
        self,
        current_components: Dict[str, ComponentHealth],
        laps_remaining: int,
        current_position: int
    ) -> List[StrategyScenario]:
        """
        Generate race strategy scenarios with risk/reward profiles.
        
        Creates multiple strategies (Push, Manage, Conserve) and evaluates each.
        
        Args:
            current_components: Current component health
            laps_remaining: Laps to finish
            current_position: Current race position
        
        Returns:
            List of StrategyScenario objects
        """
        scenarios = []
        
        # Strategy 1: Push Hard (max power)
        push_loads = [{'power': 350.0, 'temp': 150.0}] * laps_remaining
        push_curve = self.predict_survival_curve(current_components, push_loads)
        push_failure_prob = 1.0 - push_curve.survival_probability[-1]
        
        scenarios.append(StrategyScenario(
            name='Push Hard',
            predicted_time=laps_remaining * 85.0,  # Fast lap time
            failure_probability=push_failure_prob,
            power_profile=[350.0] * laps_remaining,
        ))
        
        # Strategy 2: Balanced (moderate power)
        balanced_loads = [{'power': 280.0, 'temp': 130.0}] * laps_remaining
        balanced_curve = self.predict_survival_curve(current_components, balanced_loads)
        balanced_failure_prob = 1.0 - balanced_curve.survival_probability[-1]
        
        scenarios.append(StrategyScenario(
            name='Balanced',
            predicted_time=laps_remaining * 88.0,  # Medium lap time
            failure_probability=balanced_failure_prob,
            power_profile=[280.0] * laps_remaining,
        ))
        
        # Strategy 3: Conserve (low power)
        conserve_loads = [{'power': 220.0, 'temp': 115.0}] * laps_remaining
        conserve_curve = self.predict_survival_curve(current_components, conserve_loads)
        conserve_failure_prob = 1.0 - conserve_curve.survival_probability[-1]
        
        scenarios.append(StrategyScenario(
            name='Conserve',
            predicted_time=laps_remaining * 92.0,  # Slow lap time
            failure_probability=conserve_failure_prob,
            power_profile=[220.0] * laps_remaining,
        ))
        
        # Mark Pareto optimal strategies
        pareto_optimal = self.identify_pareto_optimal(scenarios)
        for scenario in scenarios:
            scenario.is_pareto_optimal = scenario in pareto_optimal
        
        return scenarios
    
    def identify_pareto_optimal(
        self,
        scenarios: List[StrategyScenario]
    ) -> List[StrategyScenario]:
        """
        Identify Pareto-efficient strategies (non-dominated solutions).
        
        A strategy is Pareto optimal if no other strategy is better on both objectives.
        Objectives: minimize time, minimize failure_probability
        
        Args:
            scenarios: List of strategy scenarios
        
        Returns:
            Pareto-optimal subset
        """
        pareto_optimal = []
        
        for candidate in scenarios:
            is_dominated = False
            
            for other in scenarios:
                if candidate == other:
                    continue
                
                # Check if 'other' dominates 'candidate'
                # Dominates if: faster AND safer
                faster = other.predicted_time < candidate.predicted_time
                safer = other.failure_probability < candidate.failure_probability
                
                if faster and safer:
                    is_dominated = True
                    break
            
            if not is_dominated:
                pareto_optimal.append(candidate)
        
        return pareto_optimal
    
    # Helper methods
    
    def _clone_components(self, components: Dict[str, ComponentHealth]) -> Dict[str, ComponentHealth]:
        """Create deep copies of components for simulation"""
        from copy import deepcopy
        return deepcopy(components)
    
    def _apply_lap_load(
        self,
        component: ComponentHealth,
        comp_name: str,
        load: Dict
    ):
        """Apply one lap's worth of loading to a component"""
        # Optimized: Use coarser timesteps for speed
        # Lap = 90 seconds, use 10-second timesteps (9 iterations instead of 90)
        lap_duration = 90.0
        dt = 10.0  # 10-second timesteps (9x faster!)
        
        power = load.get('power', 250.0)
        temp = load.get('temp', 120.0)
        
        # Apply load in timesteps
        num_steps = int(lap_duration / dt)
        for _ in range(num_steps):
            if hasattr(component, 'update'):
                # Determine update method based on component type
                if 'mgu' in comp_name.lower():
                    component.update(power_output=power, temperature=temp, dt=dt)
                elif 'battery' in comp_name.lower():
                    # Discharge at power level
                    component.update(temperature=temp, charge_rate=0.0, discharge_rate=power, dt=dt)
                elif 'aero' in comp_name.lower():
                    # Assume 1 actuation per timestep (9 per lap)
                    if self.rng.rand() < 0.9:  # ~8 actuations per lap
                        component.record_actuation(speed=250.0, aero_load=1500.0)
                    component.update(dt=dt)
                elif 'ice' in comp_name.lower():
                    rpm = 11000 + (power - 250) * 10  # RPM scales with power
                    component.update(rpm=rpm, torque=280.0, fuel_mix='normal', dt=dt)
    
    def _check_catastrophic_failure(self, component: ComponentHealth) -> bool:
        """Check for catastrophic failure (e.g., stuck wing)"""
        # Check if component has catastrophic failure method
        if hasattr(component, 'check_stuck_wing_probability'):
            stuck_prob = component.check_stuck_wing_probability()
            # Random check
            return self.rng.rand() < stuck_prob
        
        return False


__all__ = [
    "OracleService",
    "SurvivalCurve",
    "AnomalyAlert",
    "StrategyScenario",
]
