"""
Tests for Performance Profiling.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock
from src.validation.profile_performance import (
    PerformanceProfiler,
    benchmark_inference_latency
)

def test_performance_profiler_context_manager():
    """Test profiler can be used as context manager."""
    with PerformanceProfiler() as profiler:
        # Simulate some work
        result = sum(i**2 for i in range(1000))
    
    # Should not raise any errors
    profiler.print_stats(top_n=5)

def test_benchmark_inference_latency():
    """Test inference latency benchmarking."""
    # Create mock agent and env
    mock_agent = Mock()
    mock_agent.predict = Mock(return_value=(np.array([0.0, 1.0, 0.0]), None))
    
    mock_env = Mock()
    mock_env.reset = Mock(return_value=(np.zeros(64), {}))
    
    # Run benchmark
    metrics = benchmark_inference_latency(mock_agent, mock_env, num_samples=100)
    
    # Verify metrics returned
    assert 'mean_ms' in metrics
    assert 'p95_ms' in metrics
    assert 'p99_ms' in metrics
    
    # Inference should be called 100 times + 10 warmup
    assert mock_agent.predict.call_count == 110

def test_benchmark_latency_target():
    """Test that inference meets latency target."""
    # Mock with guaranteed fast inference
    mock_agent = Mock()
    mock_agent.predict = Mock(return_value=(np.array([0.0, 1.0, 0.0]), None))
    
    mock_env = Mock()
    mock_env.reset = Mock(return_value=(np.zeros(64), {}))
    
    metrics = benchmark_inference_latency(mock_agent, mock_env, num_samples=100)
    
    # P95 latency should be under 10ms (very generous for mocked function)
    assert metrics['p95_ms'] < 10.0, f"P95 latency {metrics['p95_ms']:.2f}ms too high"
