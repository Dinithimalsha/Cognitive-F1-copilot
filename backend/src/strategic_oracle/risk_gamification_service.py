"""
Risk Gamification Service - F1 Strategic Decision Intelligence

Multi-factor risk assessment with gamification and dashboard aggregation.

Research Foundation:
- F1 teams: 1000+ data points/second for real-time risk monitoring
- Multi-factor risk scoring: telemetry, weather, traffic, thermal, health
- Performance-based achievement system for strategic milestones
- Interactive dashboards with AI-driven recommendations

Senior Engineer Notes:
- Weighted risk aggregation from 6 Strategic Oracle phases
- Achievement system for performance milestones
- Real-time dashboard data consolidation
- Sub-50ms performance for decision-critical operations
"""

import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import time

class RiskLevel(Enum):
    """Risk severity levels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

class Impact(Enum):
    """Risk impact levels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

@dataclass
class RiskFactor:
    """Individual risk factor assessment."""
    factor_name: str
    risk_score: float  # 0-100 (higher = riskier)
    confidence: float  # 0-1
    impact: str
    recommendation: str

@dataclass
class OverallRisk:
    """Aggregated risk assessment."""
    total_risk_score: float  # 0-100
    risk_level: str
    risk_factors: List[RiskFactor]
    timestamp: float

@dataclass
class Achievement:
    """Gamification achievement/milestone."""
    achievement_id: str
    name: str
    description: str
    points: int
    unlocked: bool
    unlock_timestamp: Optional[float] = None

@dataclass
class DashboardData:
    """Aggregated dashboard metrics."""
    overall_risk: OverallRisk
    active_alerts_count: int
    avg_component_health: float
    recent_achievements: List[Achievement]
    performance_score: float
    timestamp: float

class RiskGamificationService:
    """
    F1 risk assessment with gamification and dashboard aggregation.
    
    Implements research-backed algorithms for:
    - Multi-factor risk scoring (weighted aggregation)
    - Real-time risk assessment
    - Performance-based achievements
    - Strategic dashboard data aggregation
    
    Performance: <50ms for risk calculation
    
    Example:
        >>> service = RiskGamificationService()
        >>> risk = service.calculate_risk(anomaly_scores,weather_risk,traffic_risk,thermal_risk,health_scores)
        >>> dashboard = service.get_dashboard_data(risk, alerts, health, metrics)
    """
    
    # Risk weight factors (from F1 research - 1000+ data points/sec)
    RISK_WEIGHTS = {
        'telemetry': 0.25,    # Anomaly score impact (Phase 41)
        'weather': 0.20,      # Track conditions (Phase 39)
        'traffic': 0.15,      # Pit window timing (Phase 38)
        'thermal': 0.20,      # Component degradation (Phase 40)
        'maintenance': 0.20   # Component health (Phase 42)
    }
    
    # Risk level thresholds
    RISK_LOW = 30.0      # <30 = LOW risk
    RISK_MEDIUM = 50.0   # 30-50 = MEDIUM
    RISK_HIGH = 70.0     # 50-70 = HIGH
    # >70 = CRITICAL
    
    # Achievement definitions
    ACHIEVEMENTS = {
        'perfect_health': {
            'name': 'Perfect Health',
            'description': 'All components maintaining >90% health',
            'points': 100
        },
        'risk_master': {
            'name': 'Risk Master',
            'description': 'Maintained LOW risk for 10 consecutive laps',
            'points': 150
        },
        'strategic_genius': {
            'name': 'Strategic Genius',
            'description': 'Optimal pit window predictions 5 times',
            'points': 200
        },
        'weather_wizard': {
            'name': 'Weather Wizard',
            'description': 'Crossover prediction accuracy >95%',
            'points': 250
        }
    }
    
    def __init__(self):
        self.achievements: Dict[str, Achievement] = {}
        self.achievement_history: List[Achievement] = []
        self.performance_history: List[float] = []
        self.low_risk_streak = 0
        self.optimal_pit_count = 0
        self._initialize_achievements()
    
    def _initialize_achievements(self):
        """Initialize all achievements as locked."""
        for achievement_id, data in self.ACHIEVEMENTS.items():
            self.achievements[achievement_id] = Achievement(
                achievement_id=achievement_id,
                name=data['name'],
                description=data['description'],
                points=data['points'],
                unlocked=False
            )
    
    def calculate_risk(
        self,
        anomaly_scores: Dict[str, float],
        weather_risk: float,
        traffic_risk: float,
        thermal_risk: float,
        health_scores: Dict[str, float]
    ) -> OverallRisk:
        """
        Calculate overall risk from multiple factors.
        
        Algorithm:
        1. Convert anomaly scores to risk scores (0-100)
        2. Calculate maintenance risk from health scores
        3. Weighted aggregation of all risk factors
        4. Individual factor assessment
        5. Overall risk classification
        
        Args:
            anomaly_scores: Component anomaly scores (0-1) from Phase 41
            weather_risk: Weather condition risk (0-100) from Phase 39
            traffic_risk: Traffic/pit window risk (0-100) from Phase 38
            thermal_risk: Thermal degradation risk (0-100) from Phase 40
            health_scores: Component health scores (0-100) from Phase 42
            
        Returns:
            OverallRisk with aggregated assessment
            
        Example:
            >>> risk = service.calculate_risk({'ICE': 0.1}, 30, 20, 40, {'ICE': 80})
            >>> assert 0 <= risk.total_risk_score <= 100
        """
        risk_factors = []
        
        # 1. Telemetry risk from anomaly scores
        telemetry_risk = np.mean(list(anomaly_scores.values())) * 100 if anomaly_scores else 0
        risk_factors.append(self.assess_risk_factor(
            'telemetry', telemetry_risk, self.RISK_WEIGHTS['telemetry']
        ))
        
        # 2. Weather risk
        risk_factors.append(self.assess_risk_factor(
            'weather', weather_risk, self.RISK_WEIGHTS['weather']
        ))
        
        # 3. Traffic risk
        risk_factors.append(self.assess_risk_factor(
            'traffic', traffic_risk, self.RISK_WEIGHTS['traffic']
        ))
        
        # 4. Thermal risk
        risk_factors.append(self.assess_risk_factor(
            'thermal', thermal_risk, self.RISK_WEIGHTS['thermal']
        ))
        
        # 5. Maintenance risk (inverse of health - lower health = higher risk)
        maintenance_risk = 100 - np.mean(list(health_scores.values())) if health_scores else 50
        risk_factors.append(self.assess_risk_factor(
            'maintenance', maintenance_risk, self.RISK_WEIGHTS['maintenance']
        ))
        
        # 6. Weighted aggregation
        total_risk = sum(factor.risk_score * self.RISK_WEIGHTS[factor.factor_name] 
                        for factor in risk_factors)
        
        # 7. Classify overall risk level
        risk_level = self._classify_risk_level(total_risk)
        
        # 8. Track low risk streak for achievements
        if risk_level == 'LOW':
            self.low_risk_streak += 1
        else:
            self.low_risk_streak = 0
        
        return OverallRisk(
            total_risk_score=total_risk,
            risk_level=risk_level,
            risk_factors=risk_factors,
            timestamp=time.time()
        )
    
    def assess_risk_factor(
        self,
        factor_name: str,
        score: float,
        weight: float
    ) -> RiskFactor:
        """
        Assess individual risk factor.
        
        Args:
            factor_name: Risk factor identifier
            score: Factor score (0-100)
            weight: Importance weight (0-1)
            
        Returns:
            RiskFactor assessment
            
        Example:
            >>> factor = service.assess_risk_factor('telemetry', 40, 0.25)
            >>> assert factor.impact in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
        """
        # Determine impact level
        if score < 30:
            impact = 'LOW'
        elif score < 50:
            impact = 'MEDIUM'
        elif score < 70:
            impact = 'HIGH'
        else:
            impact = 'CRITICAL'
        
        # Generate recommendation
        recommendation = self._generate_recommendation(factor_name, impact)
        
        # Confidence based on weight and score consistency
        confidence = min(1.0, weight + (1 - abs(score - 50) / 50) * 0.3)
        
        return RiskFactor(
            factor_name=factor_name,
            risk_score=score,
            confidence=confidence,
            impact=impact,
            recommendation=recommendation
        )
    
    def check_achievements(
        self,
        health_scores: Dict[str, float],
        overall_risk: OverallRisk,
        pit_accuracy: Optional[float] = None,
        weather_accuracy: Optional[float] = None
    ) -> List[Achievement]:
        """
        Check and unlock achievements based on performance.
        
        Args:
            health_scores: Component health scores
            overall_risk: Current risk assessment
            pit_accuracy: Pit window prediction accuracy (0-1)
            weather_accuracy: Weather crossover prediction accuracy (0-1)
            
        Returns:
            List of newly unlocked achievements
            
        Example:
            >>> unlocked = service.check_achievements({'ICE': 95, 'MGU_K': 92}, risk)
            >>> assert all(a.unlocked for a in unlocked)
        """
        newly_unlocked = []
        
        # 1. Perfect Health: All components >90%
        if health_scores and all(h > 90 for h in health_scores.values()):
            if not self.achievements['perfect_health'].unlocked:
                self.achievements['perfect_health'].unlocked = True
                self.achievements['perfect_health'].unlock_timestamp = time.time()
                newly_unlocked.append(self.achievements['perfect_health'])
        
        # 2. Risk Master: 10 consecutive LOW risk laps
        if self.low_risk_streak >= 10:
            if not self.achievements['risk_master'].unlocked:
                self.achievements['risk_master'].unlocked = True
                self.achievements['risk_master'].unlock_timestamp = time.time()
                newly_unlocked.append(self.achievements['risk_master'])
        
        # 3. Strategic Genius: 5 optimal pit predictions
        if pit_accuracy and pit_accuracy > 0.9:
            self.optimal_pit_count += 1
            if self.optimal_pit_count >= 5:
                if not self.achievements['strategic_genius'].unlocked:
                    self.achievements['strategic_genius'].unlocked = True
                    self.achievements['strategic_genius'].unlock_timestamp = time.time()
                    newly_unlocked.append(self.achievements['strategic_genius'])
        
        # 4. Weather Wizard: >95% crossover accuracy
        if weather_accuracy and weather_accuracy > 0.95:
            if not self.achievements['weather_wizard'].unlocked:
                self.achievements['weather_wizard'].unlocked = True
                self.achievements['weather_wizard'].unlock_timestamp = time.time()
                newly_unlocked.append(self.achievements['weather_wizard'])
        
        # Add to history
        self.achievement_history.extend(newly_unlocked)
        
        return newly_unlocked
    
    def get_dashboard_data(
        self,
        overall_risk: OverallRisk,
        active_alerts_count: int,
        health_scores: Dict[str, float],
        performance_metrics: Dict[str, float]
    ) -> DashboardData:
        """
        Aggregate all data for dashboard display.
        
        Consolidates data from all Strategic Oracle phases:
        - Phase 41: Telemetry anomalies
        - Phase 42: Predictive maintenance alerts
        - Phase 40: Component health
        - Performance metrics
        
        Args:
            overall_risk: Current risk assessment
            active_alerts_count: Number of active maintenance alerts
            health_scores: Component health scores
            performance_metrics: Latest performance data
           
        Returns:
            DashboardData for visualization
            
        Example:
            >>> dashboard = service.get_dashboard_data(risk, 2, {'ICE': 80}, {'speed': 320})
            >>> assert dashboard.overall_risk.risk_level in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
        """
        # Calculate average health
        avg_health = np.mean(list(health_scores.values())) if health_scores else 0
        
        # Calculate performance score (0-100)
        # Combine multiple factors: health, risk, achievements
        unlocked_count = sum(1 for a in self.achievements.values() if a.unlocked)
        total_points = sum(a.points for a in self.achievements.values() if a.unlocked)
        
        performance_score = (
            avg_health * 0.4 +  # 40% weight on component health
            (100 - overall_risk.total_risk_score) * 0.3 +  # 30% on low risk
            (unlocked_count / len(self.achievements)) * 100 * 0.3  # 30% on achievements
        )
        
        # Track performance history
        self.performance_history.append(performance_score)
        
        # Get recently unlocked achievements (last 5)
        recent_achievements = sorted(
            [a for a in self.achievements.values() if a.unlocked],
            key=lambda a: a.unlock_timestamp or 0,
            reverse=True
        )[:5]
        
        return DashboardData(
            overall_risk=overall_risk,
            active_alerts_count=active_alerts_count,
            avg_component_health=avg_health,
            recent_achievements=recent_achievements,
            performance_score=performance_score,
            timestamp=time.time()
        )
    
    def _classify_risk_level(self, risk_score: float) -> str:
        """Classify risk level based on score."""
        if risk_score < self.RISK_LOW:
            return 'LOW'
        elif risk_score < self.RISK_MEDIUM:
            return 'MEDIUM'
        elif risk_score < self.RISK_HIGH:
            return 'HIGH'
        else:
            return 'CRITICAL'
    
    def _generate_recommendation(self, factor_name: str, impact: str) -> str:
        """Generate recommendation based on risk factor and impact."""
        recommendations = {
            ('telemetry', 'CRITICAL'): "IMMEDIATE: Address sensor anomalies, reduce component load",
            ('telemetry', 'HIGH'): "Monitor telemetry closely, prepare for intervention",
            ('weather', 'CRITICAL'): "IMMEDIATE: Consider safety measures, adjust strategy for conditions",
            ('weather', 'HIGH'): "Prepare tire strategy, monitor weather evolution",
            ('traffic', 'CRITICAL'): "URGENT: Reassess pit window, avoid traffic congestion",
            ('traffic', 'HIGH'): "Optimize pit timing to minimize traffic impact",
            ('thermal', 'CRITICAL'): "IMMEDIATE: Activate cooling protocols, reduce power unit stress",
            ('thermal', 'HIGH'): "Monitor component temperatures, adjust cooling strategy",
            ('maintenance', 'CRITICAL'): "URGENT: Schedule component replacement, assess failure risk",
            ('maintenance', 'HIGH'): "Plan proactive maintenance, monitor component degradation"
        }
        
        recommendation = recommendations.get((factor_name, impact))
        if recommendation:
            return recommendation
        
        # Default recommendations
        if impact in ['MEDIUM', 'LOW']:
            return f"Monitor {factor_name} conditions, maintain current strategy"
        else:
            return f"Assess {factor_name} risk factors, consider strategic adjustments"
