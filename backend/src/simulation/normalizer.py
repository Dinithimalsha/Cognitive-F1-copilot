"""
Running Normalization for RL Observations.

Implements Welford's Online Algorithm for numerically stable computation
of running mean and standard deviation. Critical for normalizing observations
in online RL where data distribution is non-stationary.

References:
- Welford, B. P. (1962). "Note on a method for calculating corrected sums of squares and products"
- Knuth, TAOCP Vol 2, 3rd edition, page 232
"""

import numpy as np
import numpy.typing as npt
from typing import Optional, Dict, Any
import pickle
from pathlib import Path


class RunningNormalizer:
    """
    Numerically stable running normalization using Welford's algorithm.
    
    Maintains running statistics (mean, variance, std) for online normalization
    of RL observations. Handles multi-dimensional observations efficiently.
    
    Features:
    - Numerically stable for large N (avoids catastrophic cancellation)
    - Online updates (no need to store all data)
    - Persists statistics for deployment
    - Clip support to handle outliers
    """
    
    def __init__(
        self,
        shape: tuple,
        clip_range: float = 5.0,
        epsilon: float = 1e-8
    ):
        """
        Initialize normalizer.
        
        Args:
            shape: Shape of observations to normalize (e.g., (64,))
            clip_range: Clip normalized values to [-clip_range, +clip_range]
            epsilon: Small constant to avoid division by zero
        """
        self.shape = shape
        self.clip_range = clip_range
        self.epsilon = epsilon
        
        # Welford's algorithm state
        self.count = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self.M2 = np.zeros(shape, dtype=np.float64)  # Sum of squared differences from mean
        
    def update(self, x: npt.NDArray[np.float64]) -> None:
        """
        Update running statistics with new observation.
        
        Uses Welford's algorithm for numerical stability:
        delta = x - mean
        mean += delta / count
        M2 += delta * (x - mean)  # Note: uses NEW mean
        
        Args:
            x: New observation (shape must match self.shape)
        """
        assert x.shape == self.shape, f"Shape mismatch: expected {self.shape}, got {x.shape}"
        
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean  # Delta using NEW mean
        self.M2 += delta * delta2
        
    def normalize(self, x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """
        Normalize observation using current statistics.
        
        normalized = (x - mean) / (std + epsilon)
        clipped = clip(normalized, -clip_range, +clip_range)
        
        Args:
            x: Observation to normalize
            
        Returns:
            Normalized and clipped observation
        """
        if self.count == 0:
            # No statistics yet, return as-is
            return np.clip(x, -self.clip_range, self.clip_range)
        
        std = self.std
        normalized = (x - self.mean) / (std + self.epsilon)
        return np.clip(normalized, -self.clip_range, self.clip_range)
    
    @property
    def variance(self) -> npt.NDArray[np.float64]:
        """Compute variance from M2."""
        if self.count < 2:
            return np.zeros_like(self.M2)
        return self.M2 / (self.count - 1)  # Sample variance (Bessel's correction)
    
    @property
    def std(self) -> npt.NDArray[np.float64]:
        """Compute standard deviation."""
        return np.sqrt(self.variance)
    
    def reset(self) -> None:
        """Reset statistics (for debugging or new episodes)."""
        self.count = 0
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.M2 = np.zeros(self.shape, dtype=np.float64)
        
    def save(self, path: Path) -> None:
        """
        Save statistics to disk for deployment.
        
        Args:
            path: File path to save to (.pkl)
        """
        state = {
            'shape': self.shape,
            'clip_range': self.clip_range,
            'epsilon': self.epsilon,
            'count': self.count,
            'mean': self.mean,
            'M2': self.M2,
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
            
    @classmethod
    def load(cls, path: Path) -> "RunningNormalizer":
        """
        Load statistics from disk.
        
        Args:
            path: File path to load from (.pkl)
            
        Returns:
            RunningNormalizer instance with loaded statistics
        """
        with open(path, 'rb') as f:
            state = pickle.load(f)
            
        normalizer = cls(
            shape=state['shape'],
            clip_range=state['clip_range'],
            epsilon=state['epsilon']
        )
        normalizer.count = state['count']
        normalizer.mean = state['mean']
        normalizer.M2 = state['M2']
        
        return normalizer
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics for logging/debugging."""
        return {
            'count': self.count,
            'mean': self.mean.copy(),
            'std': self.std.copy(),
            'variance': self.variance.copy(),
        }
