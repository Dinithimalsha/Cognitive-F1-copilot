"""
Unit Tests for InferenceExplanationService

Simplified to focus on core functionality without complex PyTorch mocking.
Full integration tests with actual trained models in separate test file.
"""

import pytest
import numpy as np
from unittest.mock import Mock
from strategic_oracle.inference_explanation_service import DecisionExplanation


class TestBasicFunctionality:
    """Test basic functionality using simplified mocks."""
    
    def test_decision_explanation_structure(self):
        """Verify DecisionExplanation dataclass has required fields."""
        explanation = DecisionExplanation(
            confidence=85.5,
            factors={'Tire Life': 0.4, 'Traffic Ahead': 0.3},
            dominant_factor='Tire Life'
        )
        
        assert explanation.confidence == 85.5
        assert explanation.dominant_factor == 'Tire Life'
        assert 'Tire Life' in explanation.factors
    
    def test_decision_explanation_with_alternatives(self):
        """Should support optional alternatives field."""
        alternatives = [
            {'name': 'Option A', 'description': 'Conservative'}
        ]
        
        explanation = DecisionExplanation(
            confidence=70.0,
            factors={'Tire Life': 0.5},
            dominant_factor='Tire Life',
            alternatives=alternatives
        )
        
        assert explanation.alternatives is not None
        assert len(explanation.alternatives) == 1


# Note: Full integration tests with actual SB3 models and SHAP
# are in tests/integration/test_xai_pipeline.py (requires trained model)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

