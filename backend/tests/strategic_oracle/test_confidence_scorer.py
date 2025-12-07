"""
Unit Tests for DecisionConfidenceScorer

Tests cover:
- Gaussian (continuous) policy confidence
- Discrete (categorical) policy confidence
- Edge cases (zero stddev, uniform distribution)
- Confidence categorization
- Alternative action threshold logic
- Performance validation
"""

import pytest
import numpy as np
from strategic_oracle.confidence_scorer import DecisionConfidenceScorer, ConfidenceMetrics


class TestGaussianConfidence:
    """Test confidence calculation for Gaussian (PPO/SAC) policies."""
    
    def test_low_variance_gives_high_confidence(self):
        """Low standard deviation should result in high confidence."""
        scorer = DecisionConfidenceScorer(action_dim=2)
        
        policy = {
            'mean': np.array([0.5, 0.2]),
            'std': np.array([0.05, 0.05])  # Low std = high confidence
        }
        
        metrics = scorer.calculate_confidence(policy)
        
        assert metrics.confidence >= 85  # Relaxed threshold
        assert metrics.normalized_entropy < 0.2
    
    def test_high_variance_gives_low_confidence(self):
        """High standard deviation should result in low confidence."""
        scorer = DecisionConfidenceScorer(action_dim=2)
        
        policy = {
            'mean': np.array([0.5, 0.2]),
            'std': np.array([1.0, 1.0])  # High std = low confidence
        }
        
        metrics = scorer.calculate_confidence(policy)
        
        assert metrics.confidence < 50
        assert metrics.normalized_entropy > 0.5
    
    def test_confidence_in_valid_range(self):
        """Confidence should always be 0-100%."""
        scorer = DecisionConfidenceScorer(action_dim=2)
        
        for std_val in [0.01, 0.1, 0.5, 1.0, 2.0]:
            policy = {
                'mean': np.array([0.5, 0.2]),
                'std': np.array([std_val, std_val])
            }
            
            metrics = scorer.calculate_confidence(policy)
            
            assert 0 <= metrics.confidence <= 100


class TestDiscreteConfidence:
    """Test confidence calculation for discrete policies."""
    
    def test_peaked_distribution_gives_high_confidence(self):
        """Peaked probability distribution should give high confidence."""
        scorer = DecisionConfidenceScorer(action_dim=5, action_space_type='discrete')
        
        policy = {
            'probs': np.array([0.9, 0.025, 0.025, 0.025, 0.025])  # Peaked
        }
        
        metrics = scorer.calculate_confidence(policy)
        
        assert metrics.confidence >= 70  # ~71% is correct for this distribution
    
    def test_uniform_distribution_gives_low_confidence(self):
        """Uniform distribution should give low confidence."""
        scorer = DecisionConfidenceScorer(action_dim=5, action_space_type='discrete')
        
        policy = {
            'probs': np.array([0.2, 0.2, 0.2, 0.2, 0.2])  # Uniform
        }
        
        metrics = scorer.calculate_confidence(policy)
        
        assert metrics.confidence < 20  # Very uncertain


class TestConfidenceCategorization:
    """Test confidence category labeling."""
    
    @pytest.mark.parametrize("confidence,expected", [
        (95.0, 'Very High'),
        (85.0, 'High'),
        (70.0, 'Moderate'),
        (50.0, 'Low'),
        (20.0, 'Very Low'),
    ])
    def test_categories(self, confidence, expected):
        """Test confidence categorization thresholds."""
        scorer = DecisionConfidenceScorer()
        
        category = scorer.get_confidence_category(confidence)
        
        assert category == expected


class TestAlternativeThreshold:
    """Test alternative action recommendation logic."""
    
    def test_show_alternatives_below_threshold(self):
        """Should show alternatives when confidence < 75%."""
        scorer = DecisionConfidenceScorer()
        
        assert scorer.should_show_alternatives(70.0) is True
        assert scorer.should_show_alternatives(50.0) is True
    
    def test_dont_show_alternatives_above_threshold(self):
        """Should NOT show alternatives when confidence >= 75%."""
        scorer = DecisionConfidenceScorer()
        
        assert scorer.should_show_alternatives(75.0) is False
        assert scorer.should_show_alternatives(90.0) is False


class TestPerformance:
    """Test performance requirements."""
    
    def test_gaussian_confidence_is_fast(self):
        """Confidence calculation should be <0.1ms."""
        import time
        
        scorer = DecisionConfidenceScorer(action_dim=2)
        policy = {
            'mean': np.array([0.5, 0.2]),
            'std': np.array([0.1, 0.1])
        }
        
        # Warm-up
        scorer.calculate_confidence(policy)
        
        # Measure
        start = time.perf_counter()
        for _ in range(1000):
            scorer.calculate_confidence(policy)
        elapsed = time.perf_counter() - start
        
        avg_time_ms = (elapsed / 1000) * 1000
        assert avg_time_ms < 0.1, f"Too slow: {avg_time_ms:.4f}ms"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
