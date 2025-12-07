"""
Strategic Oracle Package - Explainable AI for F1 Racing Strategy

This package provides transparency and trust layer for the RL agent's decisions.

Components:
- InferenceExplanationService: SHAP-based decision explanation
- FactorMapper: Maps raw observations to human-readable factors
- DecisionConfidenceScorer: Calculates decision confidence scores

Author: Neuro Apex Research Team
Version: 1.0.0 (Phase 37)
"""

__version__ = "1.0.0"
__all__ = [
    "InferenceExplanationService",
    "FactorMapper",
    "DecisionConfidenceScorer",
]
