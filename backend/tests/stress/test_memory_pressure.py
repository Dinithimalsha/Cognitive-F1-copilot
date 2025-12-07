"""
Memory Leak Detection and Resource Monitoring.

Tests for memory leaks and resource exhaustion scenarios.
"""

import pytest
import gc
import asyncio
import numpy as np

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    pytest.skip("psutil not installed", allow_module_level=True)

from src.simulation.environment import F1Environment2026

class TestMemoryAndResources:
    """Memory leak and resource exhaustion tests."""
    
    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        """Force garbage collection before and after tests."""
        gc.collect()
        yield
        gc.collect()
    
    def test_environment_no_memory_leak_short(self):
        """Environment should not leak memory over 100 episodes."""
        if not PSUTIL_AVAILABLE:
            pytest.skip("psutil required")
        
        process = psutil.Process()
        
        # Baseline
        gc.collect()
        baseline_mb = process.memory_info().rss / 1024 / 1024
        
        # Run episodes
        env = F1Environment2026(render_mode=None)
        for episode in range(100):
            obs, _ = env.reset()
            for step in range(50):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
            
            # Periodic GC
            if episode % 10 == 0:
                gc.collect()
        
        env.close()
        
        # Final measurement
        gc.collect()
        final_mb = process.memory_info().rss / 1024 / 1024
        growth_mb = final_mb - baseline_mb
        
        print(f"Memory: baseline={baseline_mb:.1f}MB, final={final_mb:.1f}MB, growth={growth_mb:.1f}MB")
        
        # Allow 20MB growth for 100 episodes (conservative)
        assert growth_mb < 20.0, f"Potential memory leak: {growth_mb:.1f}MB growth"
    
    def test_rapid_object_creation_cleanup(self):
        """Test that objects are properly garbage collected."""
        if not PSUTIL_AVAILABLE:
            pytest.skip("psutil required")
        
        process = psutil.Process()
        
        gc.collect()
        baseline_mb = process.memory_info().rss / 1024 / 1024
        
        # Create and destroy many environments
        for _ in range(50):
            env = F1Environment2026(render_mode=None)
            env.reset()
            env.close()
            del env
        
        gc.collect()
        final_mb = process.memory_info().rss / 1024 / 1024
        growth_mb = final_mb - baseline_mb
        
        print(f"Object creation test: growth={growth_mb:.1f}MB")
        
        # Should cleanup properly
        assert growth_mb < 10.0, f"Objects not properly cleaned: {growth_mb:.1f}MB growth"
    
    def test_large_observation_no_leak(self):
        """Test that large observation arrays don't accumulate."""
        if not PSUTIL_AVAILABLE:
            pytest.skip("psutil required")
        
        process = psutil.Process()
        
        gc.collect()
        baseline_mb = process.memory_info().rss / 1024 / 1024
        
        env = F1Environment2026(render_mode=None)
        
        # Collect many observations
        observations = []
        for _ in range(1000):
            obs, _ = env.reset()
            observations.append(obs.copy())
        
        # Clear references
        observations.clear()
        env.close()
        
        gc.collect()
        final_mb = process.memory_info().rss / 1024 / 1024
        growth_mb = final_mb - baseline_mb
        
        print(f"Large observation test: growth={growth_mb:.1f}MB")
        
        # After clearing, memory should be released
        assert growth_mb < 15.0, f"Observations not released: {growth_mb:.1f}MB growth"
    
    def test_cpu_usage_reasonable(self):
        """Test that CPU usage stays reasonable during simulation."""
        if not PSUTIL_AVAILABLE:
            pytest.skip("psutil required")
        
        process = psutil.Process()
        
        env = F1Environment2026(render_mode=None)
        env.reset()
        
        # Run for a bit and measure CPU
        cpu_samples = []
        for _ in range(100):
            action = env.action_space.sample()
            env.step(action)
            
            if _ % 10 == 0:
                cpu_samples.append(process.cpu_percent(interval=0.1))
        
        env.close()
        
        avg_cpu = np.mean(cpu_samples)
        max_cpu = np.max(cpu_samples)
        
        print(f"CPU usage: avg={avg_cpu:.1f}%, max={max_cpu:.1f}%")
        
        # Should not peg CPU (allow up to 80% average)
        assert avg_cpu < 80.0, f"High CPU usage: {avg_cpu:.1f}%"
