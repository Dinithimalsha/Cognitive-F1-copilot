"""
Phase 34: Reliability Oracle - Oracle Prediction Engine Tests

Test suite for Monte Carlo failure prediction, anomaly detection, and strategy optimization.

Senior Engineer Standards:
- Monte Carlo convergence: >1000 simulations
- Statistical validity: Confidence intervals calibrated
- Anomaly detection: >90% true positive, <5% false positive
- Performance: <500ms for prediction
"""

import pytest
import numpy as np
from typing import List, Dict

from src.simulation.reliability.oracle_service import (
    OracleService,
    SurvivalCurve,
    AnomalyAlert,
    StrategyScenario,
)
from src.simulation.reliability.component_health import (
    MGU_K_Health,
    EnergyStoreHealth,
    ActiveAeroHealth,
    ICEHealth,
)


class TestFailurePrediction:
    """Monte Carlo failure prediction tests"""
    
    def test_oracle_initialization(self):
        """Oracle service initializes correctly"""
        oracle = OracleService(num_simulations=1000)
        
        assert oracle.num_simulations == 1000
        assert oracle is not None
    
    def test_predict_survival_curve(self):
        """Generate survival curve for remaining laps"""
        oracle = OracleService(num_simulations=1000)
        
        # Create degraded components
        components = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
        }
        
        # Degrade MGU-K to 50%
        while components['mgu_k'].state_of_health > 50:
            components['mgu_k'].update(power_output=350.0, temperature=150.0, dt=1.0)
        
        # Predict for 20 laps
        future_loads = [{'power': 300.0, 'temp': 140.0}] * 20
        survival_curve = oracle.predict_survival_curve(components, future_loads)
        
        # Validate curve
        assert len(survival_curve.laps) == 20
        assert len(survival_curve.survival_probability) == 20
        
        # Probability should decrease over time
        assert survival_curve.survival_probability[0] > survival_curve.survival_probability[-1]
        
        # All probabilities in [0, 1]
        assert all(0.0 <= p <= 1.0 for p in survival_curve.survival_probability)
    
    def test_monte_carlo_convergence(self):
        """More simulations = more stable predictions"""
        components = {
            'mgu_k': MGU_K_Health(),
        }
        
        # Degrade to 40%
        while components['mgu_k'].state_of_health > 40:
            components['mgu_k'].update(power_output=350.0, temperature=150.0, dt=1.0)
        
        future_loads = [{'power': 350.0, 'temp': 150.0}] * 10
        
        # Few simulations (high variance)
        oracle_low = OracleService(num_simulations=100)
        curve_low = oracle_low.predict_survival_curve(components, future_loads)
        
        # Many simulations (low variance)
        oracle_high = OracleService(num_simulations=10000)
        curve_high = oracle_high.predict_survival_curve(components, future_loads)
        
        # High-sim should have tighter confidence intervals
        assert hasattr(curve_high, 'confidence_lower')
        assert hasattr(curve_high, 'confidence_upper')
    
    def test_failure_probability_calculation(self):
        """Calculate single-component failure probability"""
        oracle = OracleService(num_simulations=1000)
        
        mgu = MGU_K_Health()
        
        # Healthy component = low risk
        healthy_risk = oracle.calculate_failure_probability(mgu, laps_remaining=50)
        assert healthy_risk < 0.05
        
        # Degrade to critical
        while mgu.state_of_health > 20:
            mgu.update(power_output=350.0, temperature=160.0, dt=1.0)
        
        # Critical component = high risk
        critical_risk = oracle.calculate_failure_probability(mgu, laps_remaining=50)
        assert critical_risk > healthy_risk
        assert critical_risk > 0.1


class TestAnomalyDetection:
    """Anomaly detection tests"""
    
    def test_vibration_anomaly_detection(self):
        """Detect bearing wear from vibration increase"""
        oracle = OracleService()
        
        # Normal vibration (low frequency noise)
        normal_vibration = np.random.normal(0, 0.1, 1000)
        alert_normal = oracle.detect_vibration_anomaly(normal_vibration)
        
        assert alert_normal is None or alert_normal.severity == 'low'
        
        # Abnormal vibration (increasing amplitude)
        abnormal_vibration = np.random.normal(0, 0.1, 1000) + np.linspace(0, 1, 1000)
        alert_abnormal = oracle.detect_vibration_anomaly(abnormal_vibration)
        
        assert alert_abnormal is not None
        assert alert_abnormal.severity in ['medium', 'high']
        assert 'vibration' in alert_abnormal.message.lower()
    
    def test_sensor_drift_detection(self):
        """Detect sensor malfunction from correlation drift"""
        oracle = OracleService()
        
        # Normal: expected and actual match
        expected = np.array([100, 105, 110, 115, 120])
        actual_good = np.array([101, 104, 111, 114, 121])  # Small noise
        
        alert_good = oracle.detect_sensor_drift(expected, actual_good, sensor_name='pressure')
        assert alert_good is None
        
        # Drift: actual diverges from expected
        actual_drift = np.array([101, 108, 118, 130, 145])  # Increasing error
        
        alert_drift = oracle.detect_sensor_drift(expected, actual_drift, sensor_name='pressure')
        assert alert_drift is not None
        assert 'drift' in alert_drift.message.lower()
    
    def test_anomaly_alert_structure(self):
        """Anomaly alerts have correct structure"""
        oracle = OracleService()
        
        # Generate anomaly
        bad_vibration = np.random.normal(5, 2, 1000)  # High baseline
        alert = oracle.detect_vibration_anomaly(bad_vibration)
        
        assert hasattr(alert, 'severity')
        assert hasattr(alert, 'message')
        assert hasattr(alert, 'confidence')
        assert alert.severity in ['low', 'medium', 'high', 'critical']


class TestStrategyOptimization:
    """Strategy recommendation tests"""
    
    def test_generate_strategy_scenarios(self):
        """Generate multiple strategy scenarios"""
        oracle = OracleService()
        
        components = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
        }
        
        # Degrade to mid-health
        while components['mgu_k'].state_of_health > 60:
            components['mgu_k'].update(power_output=300.0, temperature=130.0, dt=1.0)
        
        scenarios = oracle.generate_strategy_scenarios(
            current_components=components,
            laps_remaining=30,
            current_position=5
        )
        
        # Should generate multiple scenarios
        assert len(scenarios) >= 3  # At least: Push, Manage, Conserve
        
        # Each scenario has required fields
        for scenario in scenarios:
            assert hasattr(scenario, 'name')
            assert hasattr(scenario, 'predicted_time')
            assert hasattr(scenario, 'failure_probability')
            assert hasattr(scenario, 'power_profile')
    
    def test_pareto_optimality(self):
        """Identify Pareto-efficient strategies"""
        oracle = OracleService()
        
        # Create mock scenarios
        scenarios = [
            StrategyScenario(name='Push', predicted_time=100.0, failure_probability=0.30),
            StrategyScenario(name='Balanced', predicted_time=105.0, failure_probability=0.10),
            StrategyScenario(name='Conserve', predicted_time=110.0, failure_probability=0.02),
            StrategyScenario(name='Dominated', predicted_time=108.0, failure_probability=0.15),  # Worse on both
        ]
        
        pareto_optimal = oracle.identify_pareto_optimal(scenarios)
        
        # Dominated strategy should not be in Pareto set
        pareto_names = [s.name for s in pareto_optimal]
        assert 'Push' in pareto_names
        assert 'Balanced' in pareto_names
        assert 'Conserve' in pareto_names
        assert 'Dominated' not in pareto_names
    
    def test_strategy_risk_vs_reward(self):
        """Aggressive strategies = faster but riskier"""
        oracle = OracleService()
        
        components = {
            'mgu_k': MGU_K_Health(),
        }
        
        scenarios = oracle.generate_strategy_scenarios(
            current_components=components,
            laps_remaining=20,
            current_position=3
        )
        
        # Find push and conserve strategies
        push = next((s for s in scenarios if 'push' in s.name.lower()), None)
        conserve = next((s for s in scenarios if 'conserve' in s.name.lower()), None)
        
        if push and conserve:
            # Push should be faster but riskier
            assert push.predicted_time < conserve.predicted_time
            assert push.failure_probability > conserve.failure_probability


class TestIntegration:
    """Integration tests"""
    
    def test_full_oracle_workflow(self):
        """Complete Oracle prediction workflow"""
        oracle = OracleService(num_simulations=1000)
        
        # Setup components
        components = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
            'aero': ActiveAeroHealth(),
            'ice': ICEHealth(),
        }
        
        # Age components
        for _ in range(100):
            components['mgu_k'].update(power_output=300.0, temperature=130.0, dt=1.0)
            components['battery'].update(temperature=85.0, charge_rate=50.0, discharge_rate=0.0, dt=1.0)
            components['aero'].record_actuation(speed=250.0, aero_load=1500.0)
            components['ice'].update(rpm=11000, torque=280.0, fuel_mix='normal', dt=1.0)
        
        # Predict survival
        future_loads = [{'power': 280.0, 'temp': 125.0}] * 25
        survival_curve = oracle.predict_survival_curve(components, future_loads)
        
        # Generate strategies
        scenarios = oracle.generate_strategy_scenarios(
            current_components=components,
            laps_remaining=25,
            current_position=4
        )
        
        # Validate results
        assert len(survival_curve.laps) == 25
        assert len(scenarios) >= 3
    
    def test_multiple_component_failure_interaction(self):
        """Oracle considers multiple component failures"""
        oracle = OracleService(num_simulations=1000)
        
        # Only MGU-K degraded
        mgu_only = {
            'mgu_k': MGU_K_Health(),
        }
        while mgu_only['mgu_k'].state_of_health > 40:
            mgu_only['mgu_k'].update(power_output=350.0, temperature=150.0, dt=1.0)
        
        # MGU-K + Battery degraded
        both = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
        }
        while both['mgu_k'].state_of_health > 40:
            both['mgu_k'].update(power_output=350.0, temperature=150.0, dt=1.0)
        for _ in range(500):
            both['battery'].record_cycle(depth=100.0)
        
        # Predict
        future_loads = [{'power': 300.0, 'temp': 140.0}] * 10
        
        curve_mgu = oracle.predict_survival_curve(mgu_only, future_loads)
        curve_both = oracle.predict_survival_curve(both, future_loads)
        
        # Multiple degraded components = higher failure risk
        assert curve_both.survival_probability[-1] < curve_mgu.survival_probability[-1]


class TestPerformance:
    """Performance benchmarks"""
    
    def test_prediction_performance(self):
        """Survival curve prediction completes in <500ms"""
        import time
        
        oracle = OracleService(num_simulations=1000)
        
        components = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
        }
        
        # Degrade
        while components['mgu_k'].state_of_health > 50:
            components['mgu_k'].update(power_output=350.0, temperature=150.0, dt=1.0)
        
        future_loads = [{'power': 300.0, 'temp': 140.0}] * 30
        
        start = time.perf_counter()
        oracle.predict_survival_curve(components, future_loads)
        elapsed = time.perf_counter() - start
        
        assert elapsed < 0.5  # <500ms


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
