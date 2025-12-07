"""
Hybrid ensemble predictor combining physics-based and ML tire models.

Implements adaptive weighted ensemble with uncertainty quantification,
leveraging the complementary strengths of physics and data-driven approaches.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

# Import our component models
from .tire_physics import PhysicsTireModel, TireCompound
from .tire_lstm import LSTMTireDegradationModel, LSTMConfig


@dataclass
class EnsembleConfig:
    """Configuration for hybrid ensemble predictor."""
    # Weighting strategy
    use_adaptive_weights: bool = True  # Adaptive vs fixed weights
    physics_weight: float = 0.5  # Fixed weight if not adaptive
    ml_weight: float = 0.5
    
    # Uncertainty quantification
    compute_uncertainty: bool = True
    confidence_level: float = 0.95  # For confidence intervals
    
    # Adaptive weighting parameters
    min_weight: float = 0.1  # Minimum weight for any model
    max_weight: float = 0.9  # Maximum weight for any model
    
    # Model confidence thresholds
    physics_confidence_threshold: float = 0.7  # When to trust physics more
    ml_confidence_threshold: float = 0.7  # When to trust ML more


class HybridTirePredictor:
    """
    Hybrid ensemble combining physics and ML tire degradation models.
    
    Features:
    - Adaptive weighted ensemble based on model confidence
    - Uncertainty quantification (aleatory + epistemic)
    - Confidence intervals for predictions
    - Fallback to physics when ML unavailable
    
    Approach:
    - Physics model: Best for first-principles scenarios, low data regions
    - ML model: Best for learned patterns from historical data
    - Ensemble: Combines strengths, quantifies uncertainty
    """
    
    def __init__(
        self,
        physics_model: Optional[PhysicsTireModel] = None,
        ml_model: Optional[LSTMTireDegradationModel] = None,
        config: Optional[EnsembleConfig] = None
    ):
        """
        Initialize hybrid predictor.
        
        Args:
            physics_model: Physics-based tire model
            ml_model: LSTM tire degradation model
            config: Ensemble configuration
        """
        self.physics_model = physics_model
        self.ml_model = ml_model
        self.config = config or EnsembleConfig()
        
        # Validate at least one model available
        if physics_model is None and ml_model is None:
            raise ValueError("At least one model (physics or ML) must be provided")
    
    def predict(
        self,
        state: Dict[str, float],
        sequence: Optional[np.ndarray] = None
    ) -> float:
        """
        Make a single prediction using the ensemble.
        
        Args:
            state: Current state dict for physics model
            sequence: Historical sequence for LSTM (if available)
        
        Returns:
            Predicted tire performance [0, 1]
        """
        result = self.predict_with_uncertainty(state, sequence)
        return result['mean']
    
    def predict_with_uncertainty(
        self,
        state: Dict[str, float],
        sequence: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Predict with full uncertainty quantification.
        
        Args:
            state: Current state for physics model
            sequence: Historical sequence for LSTM
        
        Returns:
            Dictionary with:
            - 'mean': Ensemble prediction
            - 'std': Standard deviation
            - 'confidence_interval': (lower, upper)
            - 'physics_pred': Physics model prediction
            - 'ml_pred': ML model prediction (if available)
            - 'physics_weight': Weight assigned to physics
            - 'ml_weight': Weight assigned to ML
        """
        # Get individual predictions
        physics_pred = self._get_physics_prediction(state)
        ml_pred = self._get_ml_prediction(sequence) if sequence is not None else None
        
        # Compute adaptive weights
        if self.config.use_adaptive_weights:
            w_physics, w_ml = self._compute_adaptive_weights(
                physics_pred, ml_pred, state, sequence
            )
        else:
            w_physics = self.config.physics_weight
            w_ml = self.config.ml_weight
        
        # Ensemble prediction
        if ml_pred is not None:
            ensemble_pred = w_physics * physics_pred + w_ml * ml_pred
        else:
            # Fallback to physics only
            ensemble_pred = physics_pred
            w_physics, w_ml = 1.0, 0.0
        
        # Uncertainty quantification
        if self.config.compute_uncertainty:
            std, ci = self._compute_uncertainty(
                physics_pred, ml_pred, w_physics, w_ml
            )
        else:
            std = 0.0
            ci = (ensemble_pred, ensemble_pred)
        
        return {
            'mean': float(ensemble_pred),
            'std': float(std),
            'confidence_interval': ci,
            'physics_pred': float(physics_pred),
            'ml_pred': float(ml_pred) if ml_pred is not None else None,
            'physics_weight': float(w_physics),
            'ml_weight': float(w_ml)
        }
    
    def _get_physics_prediction(self, state: Dict[str, float]) -> float:
        """Get prediction from physics model."""
        if self.physics_model is None:
            raise ValueError("Physics model not available")
        
        # Physics model returns performance factor directly
        return self.physics_model.performance_factor()
    
    def _get_ml_prediction(self, sequence: np.ndarray) -> Optional[float]:
        """Get prediction from ML model."""
        if self.ml_model is None:
            return None
        
        try:
            return self.ml_model.predict(sequence)
        except Exception as e:
            # Graceful fallback if ML fails
            print(f"Warning: ML prediction failed - {e}")
            return None
    
    def _compute_adaptive_weights(
        self,
        physics_pred: float,
        ml_pred: Optional[float],
        state: Dict[str, float],
        sequence: Optional[np.ndarray]
    ) -> Tuple[float, float]:
        """
        Compute adaptive weights based on model confidence.
        
        Strategy:
        - Physics model: More confident when in well-defined regions (normal operating temp, moderate wear)
        - ML model: More confident when similar to training data
        - Inverse variance weighting when both available
        
        Args:
            physics_pred: Physics prediction
            ml_pred: ML prediction (can be None)
            state: Current state
            sequence: LSTM sequence
        
        Returns:
            Tuple of (physics_weight, ml_weight)
        """
        if ml_pred is None:
            return 1.0, 0.0
        
        # Estimate confidence for each model
        physics_confidence = self._estimate_physics_confidence(state)
        ml_confidence = self._estimate_ml_confidence(sequence)
        
        # Inverse variance weighting (higher confidence = higher weight)
        # Using confidence as proxy for 1/variance
        total_confidence = physics_confidence + ml_confidence
        
        if total_confidence > 0:
            w_physics = physics_confidence / total_confidence
            w_ml = ml_confidence / total_confidence
        else:
            # Equal weights if no confidence info
            w_physics, w_ml = 0.5, 0.5
        
        # Apply min/max constraints
        w_physics = np.clip(w_physics, self.config.min_weight, self.config.max_weight)
        w_ml = 1.0 - w_physics  # Ensure they sum to 1
        
        return w_physics, w_ml
    
    def _estimate_physics_confidence(self, state: Dict[str, float]) -> float:
        """
        Estimate physics model confidence based on operating conditions.
        
        Physics is most confident when:
        - Temperature in optimal range
        - Moderate wear (not brand new or completely worn)
        - Normal g-forces (not extreme conditions)
        
        Returns:
            Confidence score [0, 1]
        """
        if self.physics_model is None:
            return 0.0
        
        confidence = 1.0
        
        # Temperature confidence (highest at optimal, drops outside)
        temp = self.physics_model.tire_temp
        temp_opt_min, temp_opt_max = self.physics_model.params.optimal_temp_range
        
        if temp_opt_min <= temp <= temp_opt_max:
            temp_confidence = 1.0
        else:
            # Linear decay outside optimal range
            distance_from_optimal = min(
                abs(temp - temp_opt_min),
                abs(temp - temp_opt_max)
            )
            temp_confidence = max(0.3, 1.0 - distance_from_optimal / 40.0)
        
        confidence *= temp_confidence
        
        # Wear confidence (most confident in middle wear range)
        wear = self.physics_model.wear
        if 0.5 <= wear <= 3.0:  # mm - typical operating range
            wear_confidence = 1.0
        elif wear < 0.5:
            # Brand new tires - less data
            wear_confidence = 0.7
        else:
            # High wear - model may be less accurate
            wear_confidence = max(0.4, 1.0 - (wear - 3.0) / 5.0)
        
        confidence *= wear_confidence
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def _estimate_ml_confidence(self, sequence: Optional[np.ndarray]) -> float:
        """
        Estimate ML model confidence.
        
        ML is most confident when:
        - Input similar to training distribution
        - Not extrapolating beyond seen data
        
        For now, use a simplified heuristic.
        In production, could use:
        - Dropout-based uncertainty (MC Dropout)
        - Ensemble of LSTM models
        - Distance to training data
        
        Returns:
            Confidence score [0, 1]
        """
        if self.ml_model is None or sequence is None:
            return 0.0
        
        # Simplified: Check if values are in reasonable ranges
        # In practice, would compute distance to training distribution
        
        confidence = 1.0
        
        # Check feature ranges (assuming features are normalized)
        feature_in_range = np.all((sequence >= -3) & (sequence <= 3))
        if not feature_in_range:
            confidence *= 0.5  # Reduce confidence for outliers
        
        # Could add more sophisticated checks:
        # - Mahalanobis distance to training data
        # - Prediction variance from dropout
        # - Ensemble disagreement
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def _compute_uncertainty(
        self,
        physics_pred: float,
        ml_pred: Optional[float],
        w_physics: float,
        w_ml: float
    ) -> Tuple[float, Tuple[float, float]]:
        """
        Compute uncertainty metrics for ensemble.
        
        Uncertainty sources:
        - Aleatory: Inherent noise/randomness
        - Epistemic: Model uncertainty (disagreement between models)
        
        Args:
            physics_pred: Physics prediction
            ml_pred: ML prediction
            w_physics: Physics weight
            w_ml: ML weight
        
        Returns:
            Tuple of (std, confidence_interval)
        """
        if ml_pred is None:
            # Only physics - use physics model uncertainty
            # Simplified: assume 5% uncertainty
            std = 0.05
            mean = physics_pred
        else:
            # Epistemic uncertainty from model disagreement
            disagreement = abs(physics_pred - ml_pred)
            epistemic_uncertainty = disagreement * min(w_physics, w_ml)
            
            # Aleatory uncertainty (baseline noise)
            aleatory_uncertainty = 0.02  # 2% baseline noise
            
            # Total uncertainty
            std = np.sqrt(epistemic_uncertainty**2 + aleatory_uncertainty**2)
            mean = w_physics * physics_pred + w_ml * ml_pred
        
        # Confidence interval (Gaussian assumption)
        # 95% CI: mean ± 1.96 * std
        z_score = 1.96 if self.config.confidence_level == 0.95 else 2.58  # 99%
        ci_lower = max(0.0, mean - z_score * std)
        ci_upper = min(1.0, mean + z_score * std)
        
        return std, (float(ci_lower), float(ci_upper))
