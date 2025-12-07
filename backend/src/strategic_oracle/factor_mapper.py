"""
Factor Mapper - Maps Raw Observations to Human-Readable Factors

Transforms 76+ dimensional observation space into 5-7 interpretable factors
for explainable AI decision-making in F1 racing strategy.

Senior Engineer Notes:
- Observation dimensions are grouped semantically
- SHAP values are aggregated within factor groups
- Normalization ensures factors sum to ~1.0 for interpretability
- Performance: O(n) linear scan, <1ms for typical observations

Design Philosophy:
- Semantic grouping over arbitrary clustering
- Domain knowledge embedded in factor definitions
- Extensible for additional factors
- Zero external dependencies for simplicity
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class FactorDefinition:
    """
    Definition of a human-readable factor.
    
    Attributes:
        name: Human-readable factor name (e.g., "Tire Life")
        indices: Observation indices that contribute to this factor
        description: Detailed explanation of what this factor represents
    """
    name: str
    indices: List[int]
    description: str


class FactorMapper:
    """
    Maps raw RL observations to interpretable strategic factors.
    
    Converts 76+ dimensional observation space into 5-7 factors:
    - Tire Life: Tire temperatures, wear, degradation
    - Traffic Ahead: Opponent distances, gaps, collision risks
    - Rain Risk: Weather conditions, track wetness
    - Fuel Saving: Fuel level, ERS state, energy management
    - Rival Covering: Position, overtake probability, competitiveness
    - Component Health: MGU-K, Battery, Aero, ICE status
    - Track Position: Track progress, sector times, lap completion
    
    Example:
        >>> mapper = FactorMapper()
        >>> observation = np.random.rand(80)  # 76 ego + 4 component health
        >>> shap_values = np.random.rand(80)  # From SHAP explainer
        >>> factors = mapper.map_to_factors(observation, shap_values)
        >>> print(factors)
        {'Tire Life': 0.35, 'Traffic Ahead': 0.25, ...}
    """
    
    # Observation space structure (from MultiAgentF1Env)
    # Ego observations: 76 dimensions (indices 0-75)
    # Component health: 4 dimensions (indices 76-79)
    # Opponent observations: N * 12 dimensions (indices 80+)
    
    FACTOR_DEFINITIONS: Dict[str, FactorDefinition] = {
        'Tire Life': FactorDefinition(
            name='Tire Life',
            indices=[
                # Tire temperatures (FL, FR, RL, RR surface + carcass = 8)
                8, 9, 10, 11, 12, 13, 14, 15,
                # Tire wear (FL, FR, RL, RR = 4)
                16, 17, 18, 19,
            ],
            description="Tire temperature and wear state, critical for pit timing decisions"
        ),
        'Traffic Ahead': FactorDefinition(
            name='Traffic Ahead',
            indices=[
                # Nearest opponent distance (1)
                20,
                # Gap to car ahead (1)
                21,
                # DRS availability (1)
                22,
            ],
            description="Proximity to other cars, affects overtaking and racing line choices"
        ),
        'Rain Risk': FactorDefinition(
            name='Rain Risk',
            indices=[
                # Weather condition (1)
                60,
                # Track wetness (1)
                61,
            ],
            description="Weather conditions affecting tire compound and strategy decisions"
        ),
        'Fuel Saving': FactorDefinition(
            name='Fuel Saving',
            indices=[
                # Fuel level (1)
                23,
                # ERS level (1)
                24,
            ],
            description="Energy management state, influences lift-and-coast strategies"
        ),
        'Rival Covering': FactorDefinition(
            name='Rival Covering',
            indices=[
                # Current position (1)
                25,
                # Lap progress (1)
                26,
                # Overtake probability (1)
                62,
            ],
            description="Competitive position and tactical decision-making factors"
        ),
        'Component Health': FactorDefinition(
            name='Component Health',
            indices=[
                # MGU-K health (1)
                76,
                # Battery health (1)
                77,
                # Aero health (1)
                78,
                # ICE health (1)
                79,
            ],
            description="Reliability status affecting conservative vs aggressive strategies"
        ),
        'Track Position': FactorDefinition(
            name='Track Position',
            indices=[
                # Track location s-coordinate (1)
                0,
                # Velocity (1)
                1,
                # Track curvature (1)
                2,
            ],
            description="Current position on track affecting turn-specific strategies"
        ),
    }
    
    def __init__(self):
        """Initialize factor mapper with predefined factor definitions."""
        self.factors = self.FACTOR_DEFINITIONS
        
    def map_to_factors(
        self,
        observation: np.ndarray,
        shap_values: np.ndarray,
        normalize: bool = True
    ) -> Dict[str, float]:
        """
        Map observation and SHAP values to interpretable factors.
        
        Args:
            observation: Raw observation vector (76+ dimensions)
            shap_values: SHAP importance values for each observation dimension
            normalize: If True, normalize factor weights to sum to 1.0
            
        Returns:
            Dictionary mapping factor names to importance weights
            
        Raises:
            ValueError: If observation and shap_values have mismatched shapes
            ValueError: If observation length < 76 (minimum required)
            
        Example:
            >>> mapper = FactorMapper()
            >>> obs = np.random.rand(80)
            >>> shap = np.abs(np.random.randn(80))  # Absolute importance
            >>> factors = mapper.map_to_factors(obs, shap)
            >>> assert abs(sum(factors.values()) - 1.0) < 0.01  # Sum to ~1.0
        """
        # Validation
        if observation.shape != shap_values.shape:
            raise ValueError(
                f"Observation shape {observation.shape} != SHAP shape {shap_values.shape}"
            )
        
        if len(observation) < 76:
            raise ValueError(
                f"Observation length {len(observation)} < 76 (minimum required)"
            )
        
        # Aggregate SHAP values by factor
        factor_weights: Dict[str, float] = {}
        
        for factor_name, factor_def in self.factors.items():
            # Sum absolute SHAP values for indices in this factor
            # Use absolute values because we care about importance, not direction
            factor_importance = 0.0
            
            for idx in factor_def.indices:
                if idx < len(shap_values):  # Handle variable-length observations
                    factor_importance += abs(shap_values[idx])
            
            factor_weights[factor_name] = factor_importance
        
        # Normalize to sum to 1.0 for interpretability
        if normalize:
            total_weight = sum(factor_weights.values())
            if total_weight > 0:
                factor_weights = {
                    name: weight / total_weight
                    for name, weight in factor_weights.items()
                }
            else:
                # Edge case: all SHAP values are zero
                # Distribute equally across factors
                n_factors = len(factor_weights)
                factor_weights = {name: 1.0 / n_factors for name in factor_weights}
        
        return factor_weights
    
    def get_dominant_factor(self, factors: Dict[str, float]) -> str:
        """
        Identify the most important factor.
        
        Args:
            factors: Factor weights from map_to_factors()
            
        Returns:
            Name of the dominant factor
            
        Example:
            >>> mapper = FactorMapper()
            >>> factors = {'Tire Life': 0.45, 'Traffic Ahead': 0.30, ...}
            >>> dominant = mapper.get_dominant_factor(factors)
            >>> assert dominant == 'Tire Life'
        """
        return max(factors.items(), key=lambda x: x[1])[0]
    
    def get_factor_description(self, factor_name: str) -> str:
        """
        Get human-readable description of a factor.
        
        Args:
            factor_name: Name of the factor
            
        Returns:
            Detailed description string
            
        Raises:
            KeyError: If factor_name is not defined
        """
        if factor_name not in self.factors:
            raise KeyError(f"Unknown factor: {factor_name}")
        
        return self.factors[factor_name].description
    
    def validate_observation(self, observation: np.ndarray) -> bool:
        """
        Check if observation is valid for factor mapping.
        
        Args:
            observation: Observation to validate
            
        Returns:
            True if valid, False otherwise
        """
        # Check minimum length
        if len(observation) < 76:
            return False
        
        # Check for NaN/Inf
        if not np.isfinite(observation).all():
            return False
        
        return True
    
    def map_observation_to_factors(self, observation: List[float]) -> Dict[str, Dict[str, float]]:
        """
        Simplified API-friendly factor mapping.
        
        Maps observation to factors with uniform SHAP values (equal importance).
        For production, use map_to_factors() with actual SHAP values.
        
        Args:
            observation: List of observation values (76+ dimensions)
            
        Returns:
            Dictionary with factor structure for API response
        """
        obs_array = np.array(observation)
        
        # Use uniform SHAP values (equal importance assumption)
        shap_values = np.ones_like(obs_array) / len(obs_array)
        
        # Get factors
        factors = self.map_to_factors(obs_array, shap_values, normalize=True)
        
        # Convert to API format with detailed breakdown
        result = {}
        for factor_name, weight in factors.items():
            result[factor_name] = {
                "weight": float(weight),
                "description": self.get_factor_description(factor_name)
            }
        
        return result
