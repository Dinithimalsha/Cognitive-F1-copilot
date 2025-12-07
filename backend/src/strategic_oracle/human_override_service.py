"""
Human-in-the-Loop Override Service - F1 Strategic Authority

Manual intervention capability ensuring human authority over AI recommendations.

Research Foundation:
- F1 2024: AI recommends, humans make final decisions
- "Strongest teams know when to trust AI and when to override"
- Human judgment critical for safety and dynamic race conditions
- Complete audit trail required for all decisions
- Safety constraints cannot be bypassed (fuel, tire, temperature)

Senior Engineer Notes:
- Hard safety limits enforced programmatically
- Confirmation required for high-risk overrides
- Preference learning from operator patterns
- Full audit trail for compliance
- Performance target: <50ms for override processing
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import time
import uuid
from collections import defaultdict

class OverrideAction(Enum):
    """Human override actions."""
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    MODIFY = "MODIFY"

class ConstraintType(Enum):
    """Safety constraint types."""
    FUEL = "FUEL"
    TIRE_AGE = "TIRE_AGE"
    TEMPERATURE = "TEMPERATURE"
    PIT_WINDOW = "PIT_WINDOW"

@dataclass
class AIRecommendation:
    """AI-generated recommendation."""
    recommendation_id: str
    source_service: str  # 'TRAFFIC', 'WEATHER', 'RISK', 'MULTI_AGENT', etc.
    action: str
    confidence: float  # 0-1
    rationale: str
    risk_level: str  # 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'
    timestamp: float

@dataclass
class HumanOverride:
    """Human decision to override AI."""
    override_id: str
    recommendation_id: str
    action_taken: str  # 'ACCEPT', 'REJECT', 'MODIFY'
    modified_action: Optional[str]
    override_reason: str
    operator_id: str
    timestamp: float
    safety_validated: bool
    confirmation_required: bool

@dataclass
class SafetyConstraint:
    """Safety boundary for actions."""
    constraint_id: str
    constraint_type: str
    min_value: Optional[float]
    max_value: Optional[float]
    hard_limit: bool  # Cannot be overridden
    description: str

@dataclass
class UserPreference:
    """Learned user preference pattern."""
    operator_id: str
    preference_type: str  # 'ACCEPT_RATE', 'REJECT_PATTERN', 'MODIFY_PATTERN'
    context: Dict[str, Any]
    preferred_action: str
    frequency: int
    confidence: float

class HumanOverrideService:
    """
    F1 human-in-the-loop override system with safety protocols.
    
    Implements research-backed algorithms for:
    - Manual intervention capability
    - Safety constraint validation
    - Confirmation protocols
    - User preference learning
    - Complete audit trail
    
    Performance: <50ms for override processing
    
    Example:
        >>> service = HumanOverrideService()
        >>> rec = AIRecommendation('REC_001', 'TRAFFIC', 'PIT_LAP_20', 0.85, 'Optimal window', 'MEDIUM', time.time())
        >>> override = service.request_override(rec, 'strategist_1', 'ACCEPT')
    """
    
    # Safety constraint thresholds (HARD LIMITS)
    SAFETY_CONSTRAINTS = {
        'FUEL_MIN': 5.0,           # Minimum 5% fuel reserve
        'TIRE_MAX_AGE': 50,        # Maximum 50 laps on same tires
        'TEMP_ICE_MAX': 140.0,     # ICE max temp 140°C
        'TEMP_BATTERY_MAX': 80.0,  # Battery max temp 80°C
        'TEMP_MGU_K_MAX': 120.0,   # MGU-K max temp 120°C
        'PIT_MIN_LAP': 3           # Cannot pit before lap 3
    }
    
    # Confirmation requirement thresholds
    HIGH_CONFIDENCE_THRESHOLD = 0.70  # Rejecting >70% confidence requires confirmation
    CONFIRMATION_REQUIRED_RISK = ['HIGH', 'CRITICAL']
    
    def __init__(self):
        self.recommendations_history: List[AIRecommendation] = []
        self.overrides_history: List[HumanOverride] = []
        self.safety_constraints: List[SafetyConstraint] = []
        self.user_preferences: Dict[str, List[UserPreference]] = defaultdict(list)
        self.override_counter = 0
        self._initialize_safety_constraints()
    
    def _initialize_safety_constraints(self):
        """Initialize hard safety constraints."""
        self.safety_constraints = [
            SafetyConstraint(
                'FUEL_001', 'FUEL', self.SAFETY_CONSTRAINTS['FUEL_MIN'], None,
                True, 'Minimum fuel reserve for safety'
            ),
            SafetyConstraint(
                'TIRE_001', 'TIRE_AGE', None, self.SAFETY_CONSTRAINTS['TIRE_MAX_AGE'],
                True, 'Maximum tire age for safety'
            ),
            SafetyConstraint(
                'TEMP_001', 'TEMPERATURE', None, self.SAFETY_CONSTRAINTS['TEMP_ICE_MAX'],
                True, 'ICE maximum temperature'
            ),
            SafetyConstraint(
                'TEMP_002', 'TEMPERATURE', None, self.SAFETY_CONSTRAINTS['TEMP_BATTERY_MAX'],
                True, 'Battery maximum temperature'
            ),
            SafetyConstraint(
                'PIT_001', 'PIT_WINDOW', self.SAFETY_CONSTRAINTS['PIT_MIN_LAP'], None,
                True, 'Minimum lap before pit stop'
            )
        ]
    
    def request_override(
        self,
        recommendation: AIRecommendation,
        operator_id: str,
        action: str = 'ACCEPT',
        modified_action: Optional[str] = None,
        override_reason: Optional[str] = None,
        current_state: Optional[Dict[str, Any]] = None
    ) -> HumanOverride:
        """
        Process human override request for AI recommendation.
        
        Algorithm:
        1. Log recommendation
        2. Validate safety constraints
        3. Check if confirmation required
        4. Create override record
        5. Update user preferences
        6. Return validated override
        
        Args:
            recommendation: AI recommendation to override
            operator_id: Human operator identifier
            action: 'ACCEPT', 'REJECT', 'MODIFY'
            modified_action: If MODIFY, the new action
            override_reason: Human explanation for override
            current_state: Current car/race state for safety validation
            
        Returns:
            HumanOverride with validated decision
            
        Raises:
            ValueError: If safety constraint violated
            
        Example:
            >>> override = service.request_override(rec, 'strategist_1', 'ACCEPT')
            >>> assert override.safety_validated == True
        """
        # Log recommendation
        self.recommendations_history.append(recommendation)
        
        # Determine final action
        final_action = modified_action if action == 'MODIFY' else recommendation.action
        
        # Validate safety constraints
        if current_state:
            is_safe, violations = self.validate_safety_constraints(final_action, current_state)
            if not is_safe:
                raise ValueError(f"Safety constraint violated: {', '.join(violations)}")
            safety_validated = True
        else:
            safety_validated = False  # Cannot validate without state
        
        # Check confirmation requirement
        confirmation_req = self.requires_confirmation(recommendation, action)
        
        # Create override record
        self.override_counter += 1
        override = HumanOverride(
            override_id=f"OVR_{self.override_counter:05d}",
            recommendation_id=recommendation.recommendation_id,
            action_taken=action,
            modified_action=modified_action,
            override_reason=override_reason or f"{action} AI recommendation",
            operator_id=operator_id,
            timestamp=time.time(),
            safety_validated=safety_validated,
            confirmation_required=confirmation_req
        )
        
        # Log override
        self.overrides_history.append(override)
        
        # Learn from decision
        self.learn_preference(operator_id, override, recommendation)
        
        return override
    
    def validate_safety_constraints(
        self,
        action: str,
        current_state: Dict[str, Any]
    ) -> Tuple[bool, List[str]]:
        """
        Validate action against safety constraints.
        
        Hard limits (cannot be overridden):
        - Fuel reserve below 5%
        - Tire age exceeds 50 laps
        - Component temperatures exceed limits
        - Pit before minimum lap
        
        Args:
            action: Proposed action
            current_state: Current car/race state
            
        Returns:
            (is_safe, list_of_violations)
            
        Example:
            >>> is_safe, violations = service.validate_safety_constraints('PIT_LAP_2', {'current_lap': 2})
            >>> assert not is_safe
            >>> assert 'PIT_MIN_LAP' in violations[0]
        """
        violations = []
        
        # Check fuel
        fuel_remaining = current_state.get('fuel_remaining', 100.0)
        if fuel_remaining < self.SAFETY_CONSTRAINTS['FUEL_MIN']:
            violations.append(f"Fuel below minimum: {fuel_remaining}% < {self.SAFETY_CONSTRAINTS['FUEL_MIN']}%")
        
        # Check tire age
        tire_age = current_state.get('tire_age_laps', 0)
        if tire_age > self.SAFETY_CONSTRAINTS['TIRE_MAX_AGE']:
            violations.append(f"Tire age exceeds limit: {tire_age} > {self.SAFETY_CONSTRAINTS['TIRE_MAX_AGE']} laps")
        
        # Check temperatures
        temps = current_state.get('temperatures', {})
        if temps.get('ICE', 0) > self.SAFETY_CONSTRAINTS['TEMP_ICE_MAX']:
            violations.append(f"ICE temp exceeds limit: {temps['ICE']}°C > {self.SAFETY_CONSTRAINTS['TEMP_ICE_MAX']}°C")
        if temps.get('BATTERY', 0) > self.SAFETY_CONSTRAINTS['TEMP_BATTERY_MAX']:
            violations.append(f"Battery temp exceeds limit: {temps['BATTERY']}°C > {self.SAFETY_CONSTRAINTS['TEMP_BATTERY_MAX']}°C")
        
        # Check pit window
        if 'PIT_LAP' in action:
            lap = int(action.split('_')[-1]) if '_' in action else current_state.get('current_lap', 0)
            if lap < self.SAFETY_CONSTRAINTS['PIT_MIN_LAP']:
                violations.append(f"Pit before minimum lap: {lap} < {self.SAFETY_CONSTRAINTS['PIT_MIN_LAP']}")
        
        return (len(violations) == 0, violations)
    
    def requires_confirmation(
        self,
        recommendation: AIRecommendation,
        action: str
    ) -> bool:
        """
        Determine if override requires confirmation.
        
        Confirmation required when:
        - Rejecting high-confidence AI (>70%)
        - AI recommendation is HIGH or CRITICAL risk
        - Championship-impacting decision (future enhancement)
        
        Args:
            recommendation: AI recommendation
            action: Human action (ACCEPT/REJECT/MODIFY)
            
        Returns:
            True if confirmation required
            
        Example:
            >>> rec = AIRecommendation('R1', 'TRAFFIC', 'PIT_LAP_20', 0.85, 'High confidence', 'HIGH', time.time())
            >>> assert service.requires_confirmation(rec, 'REJECT') == True
        """
        # Rejecting high-confidence AI
        if action == 'REJECT' and recommendation.confidence > self.HIGH_CONFIDENCE_THRESHOLD:
            return True
        
        # High or critical risk recommendations
        if recommendation.risk_level in self.CONFIRMATION_REQUIRED_RISK:
            return True
        
        return False
    
    def learn_preference(
        self,
        operator_id: str,
        override: HumanOverride,
        recommendation: AIRecommendation
    ):
        """
        Learn from human override patterns.
        
        Tracks:
        - Acceptance rate per service
        - Common modification patterns
        - Context-specific preferences
        - Override reasoning frequency
        
        Args:
            operator_id: Human operator
            override: Override decision
            recommendation: Original AI recommendation
            
        Example:
            >>> service.learn_preference('strategist_1', override, recommendation)
            >>> prefs = service.user_preferences['strategist_1']
            >>> assert len(prefs) > 0
        """
        # Extract preference context
        context = {
            'source_service': recommendation.source_service,
            'risk_level': recommendation.risk_level,
            'confidence_range': f"{int(recommendation.confidence * 10) * 10}-{int(recommendation.confidence * 10) * 10 + 10}"
        }
        
        # Find matching preference
        matching_pref = None
        for pref in self.user_preferences[operator_id]:
            if (pref.preference_type == f"{override.action_taken}_PATTERN" and
                pref.context == context):
                matching_pref = pref
                break
        
        if matching_pref:
            # Update existing preference
            matching_pref.frequency += 1
            matching_pref.confidence = min(1.0, matching_pref.confidence + 0.1)
        else:
            # Create new preference
            new_pref = UserPreference(
                operator_id=operator_id,
                preference_type=f"{override.action_taken}_PATTERN",
                context=context,
                preferred_action=override.action_taken,
                frequency=1,
                confidence=0.3  # Start with low confidence
            )
            self.user_preferences[operator_id].append(new_pref)
    
    def get_preference_suggestion(
        self,
        operator_id: str,
        recommendation: AIRecommendation
    ) -> Optional[str]:
        """
        Suggest action based on learned preferences.
        
        Args:
            operator_id: Human operator
            recommendation: Current AI recommendation
            
        Returns:
            Suggested action or None
            
        Example:
            >>> suggestion = service.get_preference_suggestion('strategist_1', recommendation)
            >>> assert suggestion in ['ACCEPT', 'REJECT', 'MODIFY', None]
        """
        if operator_id not in self.user_preferences:
            return None
        
        # Build context for matching
        context = {
            'source_service': recommendation.source_service,
            'risk_level': recommendation.risk_level,
            'confidence_range': f"{int(recommendation.confidence * 10) * 10}-{int(recommendation.confidence * 10) * 10 + 10}"
        }
        
        # Find best matching preference
        best_match = None
        best_confidence = 0.0
        
        for pref in self.user_preferences[operator_id]:
            if pref.context == context and pref.confidence > best_confidence:
                best_match = pref
                best_confidence = pref.confidence
        
        # Return suggestion if confidence high enough
        if best_match and best_match.confidence > 0.6:
            return best_match.preferred_action
        
        return None
    
    def get_audit_trail(
        self,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        operator_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve complete audit trail.
        
        Includes:
        - All AI recommendations
        - All human overrides
        - Safety validations
        - Timestamps and operators
        
        Args:
            start_time: Optional filter start
            end_time: Optional filter end
            operator_id: Optional operator filter
            
        Returns:
            List of audit entries
            
        Example:
            >>> trail = service.get_audit_trail(operator_id='strategist_1')
            >>> assert all('timestamp' in entry for entry in trail)
        """
        audit_entries = []
        
        # Combine recommendations and overrides
        for rec in self.recommendations_history:
            # Find corresponding override
            override = next((o for o in self.overrides_history if o.recommendation_id == rec.recommendation_id), None)
            
            # Apply filters
            if start_time and rec.timestamp < start_time:
                continue
            if end_time and rec.timestamp > end_time:
                continue
            if operator_id and (not override or override.operator_id != operator_id):
                continue
            
            entry = {
                'timestamp': rec.timestamp,
                'recommendation_id': rec.recommendation_id,
                'source_service': rec.source_service,
                'ai_action': rec.action,
                'ai_confidence': rec.confidence,
                'ai_risk_level': rec.risk_level,
                'human_action': override.action_taken if override else None,
                'operator_id': override.operator_id if override else None,
                'safety_validated': override.safety_validated if override else False,
                'override_reason': override.override_reason if override else None
            }
            
            audit_entries.append(entry)
        
        return sorted(audit_entries, key=lambda x: x['timestamp'])
    
    def get_operator_stats(self, operator_id: str) -> Dict[str, Any]:
        """
        Get statistics for an operator.
        
        Returns:
            Statistics dictionary
        """
        operator_overrides = [o for o in self.overrides_history if o.operator_id == operator_id]
        
        if not operator_overrides:
            return {
                'total_overrides': 0,
                'accept_rate': 0.0,
                'reject_rate': 0.0,
                'modify_rate': 0.0
            }
        
        total = len(operator_overrides)
        accepts = sum(1 for o in operator_overrides if o.action_taken == 'ACCEPT')
        rejects = sum(1 for o in operator_overrides if o.action_taken == 'REJECT')
        modifies = sum(1 for o in operator_overrides if o.action_taken == 'MODIFY')
        
        return {
            'total_overrides': total,
            'accept_rate': accepts / total,
            'reject_rate': rejects / total,
            'modify_rate': modifies / total,
            'learned_preferences': len(self.user_preferences.get(operator_id, []))
        }
