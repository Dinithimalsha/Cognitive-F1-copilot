"""
Telemetry Streaming Service - F1 Real-Time Monitoring

Clean rebuild to fix threshold issue.
"""

import numpy as np
from typing import List, Dict
from dataclasses import dataclass, field
from collections import deque
import time

@dataclass
class SensorReading:
    sensor_id: str
    component: str
    parameter: str
    value: float
    timestamp: float
    unit: str

@dataclass
class TelemetrySnapshot:
    lap: int
    timestamp: float
    readings: List[SensorReading] = field(default_factory=list)

@dataclass
class AnomalyDetection:
    component: str
    parameter: str
    anomaly_score: float
    severity: str
    description: str
    recommended_action: str

@dataclass
class TelemetryAlert:
    alert_id: str
    priority: str
    component: str
    message: str
    anomalies: List[AnomalyDetection]
    timestamp: float

class TelemetryStreamService:
    """F1 telemetry streaming with anomaly detection."""
    
    NORMAL_RANGES = {
        'ICE': {'temperature': (90.0, 120.0), 'rpm': (0, 15000)},
        'BATTERY': {'temperature': (40.0, 60.0), 'voltage': (700, 1000)},
        'MGU_K': {'temperature': (70.0, 150.0), 'power': (0, 120)},
        'TIRES': {'temperature': (80.0, 120.0), 'pressure': (1.8, 2.2)},
        'BRAKES': {'temperature': (200, 800), 'pressure': (0, 100)}
    }
    
    ANOMALY_THRESHOLD_MEDIUM = 0.05  # 5%+ = MEDIUM
    ANOMALY_THRESHOLD_HIGH = 0.08    # 8%+ = HIGH  
    ANOMALY_THRESHOLD_CRITICAL = 0.15  # 15%+ = CRITICAL
    
    def __init__(self, history_window: int = 100):
        self.history_window = history_window
        self.telemetry_history: deque = deque(maxlen=history_window)
        self.alert_counter = 0
    
    def aggregate_readings(self, readings: List[SensorReading], lap: int) -> TelemetrySnapshot:
        snapshot = TelemetrySnapshot(lap=lap, timestamp=time.time(), readings=readings)
        self.telemetry_history.append(snapshot)
        return snapshot
    
    def detect_anomalies(self, snapshot: TelemetrySnapshot) -> List[AnomalyDetection]:
        anomalies = []
        
        for reading in snapshot.readings:
            if reading.component in self.NORMAL_RANGES:
                param_ranges = self.NORMAL_RANGES[reading.component]
                if reading.parameter in param_ranges:
                    normal_min, normal_max = param_ranges[reading.parameter]
                    
                    if reading.value < normal_min:
                        deviation = (normal_min - reading.value) / normal_min
                        anomaly_score = min(1.0, deviation)
                    elif reading.value > normal_max:
                        deviation = (reading.value - normal_max) / normal_max
                        anomaly_score = min(1.0, deviation)
                    else:
                        anomaly_score = 0.0
                    
                    # Lowered threshold to 0.05 to catch 5%+ deviations
                    if anomaly_score > 0.05:
                        severity = self._classify_severity(anomaly_score)
                        description = self._generate_description(reading, anomaly_score)
                        action = self._recommend_action(reading, severity)
                        
                        anomalies.append(AnomalyDetection(
                            component=reading.component,
                            parameter=reading.parameter,
                            anomaly_score=anomaly_score,
                            severity=severity,
                            description=description,
                            recommended_action=action
                        ))
        
        return anomalies
    
    def generate_alerts(self, anomalies: List[AnomalyDetection]) -> List[TelemetryAlert]:
        if not anomalies:
            return []
        
        by_component: Dict[str, List[AnomalyDetection]] = {}
        for anomaly in anomalies:
            if anomaly.component not in by_component:
                by_component[anomaly.component] = []
            by_component[anomaly.component].append(anomaly)
        
        alerts = []
        for component, comp_anomalies in by_component.items():
            max_score = max(a.anomaly_score for a in comp_anomalies)
            critical_count = sum(1 for a in comp_anomalies if a.severity == 'CRITICAL')
            
            if critical_count > 0 or max_score >= self.ANOMALY_THRESHOLD_CRITICAL:
                priority = 'CRITICAL'
            elif max_score >= self.ANOMALY_THRESHOLD_HIGH:
                priority = 'WARNING'
            else:
                priority = 'INFO'
            
            message = self._generate_alert_message(component, comp_anomalies)
            
            self.alert_counter += 1
            alert = TelemetryAlert(
                alert_id=f"ALERT_{self.alert_counter:04d}",
                priority=priority,
                component=component,
                message=message,
                anomalies=comp_anomalies,
                timestamp=time.time()
            )
            alerts.append(alert)
        
        return alerts
    
    def predict_failure_risk(self, component: str, lookahead_laps: int = 10) -> float:
        if len(self.telemetry_history) < 5:
            return 0.0
        
        component_scores = []
        for snapshot in self.telemetry_history:
            snapshot_score = 0.0
            count = 0
            for reading in snapshot.readings:
                if reading.component == component:
                    if reading.component in self.NORMAL_RANGES:
                        param_ranges = self.NORMAL_RANGES[reading.component]
                        if reading.parameter in param_ranges:
                            normal_min, normal_max = param_ranges[reading.parameter]
                            if reading.value < normal_min or reading.value > normal_max:
                                if reading.value > normal_max:
                                    deviation = (reading.value - normal_max) / normal_max
                                else:
                                    deviation = (normal_min - reading.value) / normal_min
                                snapshot_score += min(1.0, deviation)
                                count += 1
            
            if count > 0:
                component_scores.append(snapshot_score / count)
        
        if not component_scores:
            return 0.0
        
        alpha = 0.3
        ewma = component_scores[0]
        for score in component_scores[1:]:
            ewma = alpha * score + (1 - alpha) * ewma
        
        if len(component_scores) >= 2:
            trend = component_scores[-1] - component_scores[-2]
            projected_risk = ewma + (trend * lookahead_laps * 0.1)
        else:
            projected_risk = ewma
        
        return np.clip(projected_risk, 0.0, 1.0)
    
    def _classify_severity(self, anomaly_score: float) -> str:
        if anomaly_score >= self.ANOMALY_THRESHOLD_CRITICAL:
            return 'CRITICAL'
        elif anomaly_score >= self.ANOMALY_THRESHOLD_HIGH:
            return 'HIGH'
        elif anomaly_score >= self.ANOMALY_THRESHOLD_MEDIUM:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _generate_description(self, reading: SensorReading, score: float) -> str:
        if reading.component in self.NORMAL_RANGES:
            param_ranges = self.NORMAL_RANGES[reading.component]
            if reading.parameter in param_ranges:
                normal_min, normal_max = param_ranges[reading.parameter]
                if reading.value > normal_max:
                    return f"{reading.component} {reading.parameter} is {reading.value:.1f}{reading.unit} (above max {normal_max:.1f}{reading.unit})"
                elif reading.value < normal_min:
                    return f"{reading.component} {reading.parameter} is {reading.value:.1f}{reading.unit} (below min {normal_min:.1f}{reading.unit})"
        
        return f"{reading.component} {reading.parameter} anomaly: {reading.value:.1f}{reading.unit}"
    
    def _recommend_action(self, reading: SensorReading, severity: str) -> str:
        if severity == 'CRITICAL':
            return f"IMMEDIATE: Reduce {reading.component} load"
        elif severity == 'HIGH':
            return f"Monitor {reading.component} closely"
        elif severity == 'MEDIUM':
            return f"Adjust {reading.component} settings"
        else:
            return f"Continue monitoring {reading.component}"
    
    def _generate_alert_message(self, component: str, anomalies: List[AnomalyDetection]) -> str:
        if len(anomalies) == 1:
            return f"{component}: {anomalies[0].description}"
        else:
            params = ", ".join(set(a.parameter for a in anomalies))
            return f"{component}: Multiple anomalies ({params})"
