"""
Comprehensive unit tests for RunningNormalizer.

Tests cover:
1. Welford's algorithm correctness (vs numpy batch computation)
2. Numerical stability with large N and extreme values
3. Save/load persistence
4. Edge cases (single sample, zero variance)
5. Clipping behavior
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from src.simulation.normalizer import RunningNormalizer


class TestWelfordAlgorithm:
    """Test correctness of Welford's online algorithm."""
    
    def test_mean_matches_numpy(self):
        """Running mean should match numpy.mean for batch data."""
        # Arrange
        normalizer = RunningNormalizer(shape=(5,))
        data = np.random.randn(100, 5)
        
        # Act - Update online
        for x in data:
            normalizer.update(x)
        
        # Assert
        expected_mean = np.mean(data, axis=0)
        np.testing.assert_allclose(normalizer.mean, expected_mean, rtol=1e-5)
        
    def test_std_matches_numpy(self):
        """Running std should match numpy.std (with Bessel correction)."""
        # Arrange
        normalizer = RunningNormalizer(shape=(5,))
        data = np.random.randn(100, 5)
        
        # Act
        for x in data:
            normalizer.update(x)
        
        # Assert
        expected_std = np.std(data, axis=0, ddof=1)  # Sample std
        np.testing.assert_allclose(normalizer.std, expected_std, rtol=1e-5)
    
    def test_normalization_produces_zero_mean_unit_std(self):
        """Normalized data should have ~0 mean and ~1 std."""
        # Arrange
        normalizer = RunningNormalizer(shape=(3,), clip_range=10.0)
        data = np.random.randn(1000, 3) * 5 + 10  # Mean=10, std=5
        
        # Act - Update stats
        for x in data:
            normalizer.update(x)
        
        # Normalize
        normalized = np.array([normalizer.normalize(x) for x in data])
        
        # Assert
        assert np.abs(np.mean(normalized)) < 0.1, "Mean should be close to 0"
        assert np.abs(np.std(normalized) - 1.0) < 0.1, "Std should be close to 1"


class TestNumericalStability:
    """Test stability with large N and extreme values."""
    
    def test_large_sample_count(self):
        """Algorithm should remain stable with millions of samples."""
        # Arrange
        normalizer = RunningNormalizer(shape=(2,))
        
        # Act - 1 million updates
        np.random.seed(42)
        for i in range(1_000_000):
            x = np.random.randn(2)
            normalizer.update(x)
        
        # Assert - Should still be reasonable
        assert normalizer.count == 1_000_000
        assert np.all(np.abs(normalizer.mean) < 1.0)  # Should be near 0
        assert np.all(np.abs(normalizer.std - 1.0) < 0.1)  # Should be near 1
    
    def test_large_magnitude_values(self):
        """Should handle values with large magnitudes correctly."""
        # Arrange
        normalizer = RunningNormalizer(shape=(2,))
        data = np.random.randn(100, 2) * 1e6 + 1e7  # Large values
        
        # Act
        for x in data:
            normalizer.update(x)
        
        # Assert - Stats should still be accurate
        expected_mean = np.mean(data, axis=0)
        expected_std = np.std(data, axis=0, ddof=1)
        
        np.testing.assert_allclose(normalizer.mean, expected_mean, rtol=1e-4)
        np.testing.assert_allclose(normalizer.std, expected_std, rtol=1e-4)


class TestEdgeCases:
    """Test boundary conditions and edge cases."""
    
    def test_single_sample(self):
        """With N=1, std should be 0."""
        # Arrange
        normalizer = RunningNormalizer(shape=(3,))
        x = np.array([1.0, 2.0, 3.0])
        
        # Act
        normalizer.update(x)
        
        # Assert
        np.testing.assert_equal(normalizer.mean, x)
        assert normalizer.count == 1
        np.testing.assert_equal(normalizer.std, np.zeros(3))  # Std is 0 with N=1
    
    def test_zero_variance_data(self):
        """Constant data should have zero variance."""
        # Arrange
        normalizer = RunningNormalizer(shape=(2,))
        constant = np.array([5.0, 10.0])
        
        # Act - All samples identical
        for _ in range(100):
            normalizer.update(constant)
        
        # Assert
        np.testing.assert_allclose(normalizer.mean, constant)
        np.testing.assert_allclose(normalizer.std, np.zeros(2), atol=1e-10)
        
    def test_normalize_before_updates(self):
        """Normalizing with no data should just clip."""
        # Arrange
        normalizer = RunningNormalizer(shape=(2,), clip_range=3.0)
        x = np.array([10.0, -10.0])
        
        # Act
        normalized = normalizer.normalize(x)
        
        # Assert - Should be clipped to [-3, 3]
        np.testing.assert_equal(normalized, np.array([3.0, -3.0]))


class TestClipping:
    """Test outlier clipping behavior."""
    
    def test_clips_outliers(self):
        """Extreme values should be clipped to clip_range."""
        # Arrange
        normalizer = RunningNormalizer(shape=(1,), clip_range=2.0)
        
        # Create distribution with mean=0, std=1
        data = np.random.randn(1000, 1)
        for x in data:
            normalizer.update(x)
        
        # Act - Normalize extreme outlier (10 sigma)
        outlier = np.array([10.0])
        normalized = normalizer.normalize(outlier)
        
        # Assert - Should be clipped to 2.0
        assert np.abs(normalized[0]) <= 2.0


class TestPersistence:
    """Test save/load functionality."""
    
    def test_save_and_load(self):
        """Saved statistics should load identically."""
        # Arrange
        normalizer = RunningNormalizer(shape=(4,))
        data = np.random.randn(50, 4)
        for x in data:
            normalizer.update(x)
        
        # Act - Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "stats.pkl"
            normalizer.save(path)
            loaded = RunningNormalizer.load(path)
        
        # Assert - All state should match
        assert loaded.count == normalizer.count
        np.testing.assert_equal(loaded.mean, normalizer.mean)
        np.testing.assert_equal(loaded.M2, normalizer.M2)
        assert loaded.clip_range == normalizer.clip_range
        assert loaded.epsilon == normalizer.epsilon
    
    def test_loaded_normalizer_works(self):
        """Loaded normalizer should produce same results."""
        # Arrange
        normalizer = RunningNormalizer(shape=(3,))
        data = np.random.randn(100, 3)
        for x in data:
            normalizer.update(x)
        
        # Save/load
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "stats.pkl"
            normalizer.save(path)
            loaded = RunningNormalizer.load(path)
        
        # Act - Normalize same data
        test_x = np.random.randn(3)
        norm1 = normalizer.normalize(test_x)
        norm2 = loaded.normalize(test_x)
        
        # Assert
        np.testing.assert_equal(norm1, norm2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
