"""Quick smoke test for validation infrastructure."""

import pytest
import numpy as np
from pathlib import Path
import tempfile

from src.simulation.environment import F1Environment2026
from src.validation.baseline_controllers import PIDController, PurePursuitController
from src.validation.benchmark import run_episodes


class TestBenchmarkIntegration:
    """Test benchmarking infrastructure."""
    
    def test_benchmark_run_episodes(self):
        """Test running episodes with baseline controller."""
        env = F1Environment2026(
            normalize_observations=False,
            max_episode_steps=100,
        )
        
        controller = PIDController(target_speed=40.0)
        
        # Run 2 short episodes
        results = run_episodes(
            controller,
            env,
            n_episodes=2,
            controller_name="Test PID"
        )
        
        # Verify results structure
        assert "rewards" in results
        assert "lengths" in results
        assert "violations" in results
        assert "final_distances" in results
        
        assert len(results["rewards"]) == 2
        assert all(isinstance(r, (int, float)) for r in results["rewards"])
        
        env.close()
    
    def test_compare_baselines(self):
        """Test comparing two baseline controllers."""
        env = F1Environment2026(
            normalize_observations=False,
            max_episode_steps=100,
        )
        
        pid = PIDController(target_speed=40.0)
        pp = PurePursuitController(base_speed=40.0)
        
        results_pid = run_episodes(pid, env, n_episodes=2, controller_name="PID")
        results_pp = run_episodes(pp, env, n_episodes=2, controller_name="PP")
        
        # Both should complete episodes
        assert len(results_pid["rewards"]) == 2
        assert len(results_pp["rewards"]) == 2
        
        # All metrics should be finite
        assert all(np.isfinite(r) for r in results_pid["rewards"])
        assert all(np.isfinite(r) for r in results_pp["rewards"])
        
        env.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
