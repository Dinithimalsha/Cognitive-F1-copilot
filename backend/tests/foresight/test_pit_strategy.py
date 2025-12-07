"""
Test suite for pit stop strategy optimization.

Comprehensive testing of Dynamic Programming solver, undercut/overcut analysis,
and race strategy calculations.
"""

import pytest
import numpy as np
from typing import Dict, Any

# Will implement after creating the actual modules
# from src.foresight.pit_strategy import (
#     DynamicProgrammingSolver,
#     RaceConfig,
#     TireCompound,
#     Strategy
# )


class TestDynamicProgrammingSolver:
    """Test DP solver for pit stop optimization."""
    
    def test_optimal_policy_monaco(self):
        """
        Test DP solver finds optimal strategy for Monaco (known solution).
        Monaco typically requires 1-2 stops with medium/hard tires.
        """
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        # Monaco configuration (simplified)
        config = RaceConfig(
            track_name="monaco",
            total_laps=78,
            pit_loss_time=22.0,  # Monaco has slow pit lane
            lap_time_base=74.0,  # ~1:14 lap time
            soft_deg_rate=0.12,  # High degradation on Monaco
            medium_deg_rate=0.07,
            hard_deg_rate=0.04
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Monaco should be 1 or 2 stops
        assert 1 <= strategy.num_stops <= 2, \
            f"Expected 1-2 stops, got {strategy.num_stops}"
        
        # Should prefer medium or hard (not soft on Monaco)
        for stop in strategy.pit_stops:
            assert stop.compound in [TireCompound.MEDIUM, TireCompound.HARD], \
                "Monaco strategy should use medium/hard tires"
    
    def test_optimal_policy_monza(self):
        """
        Test DP solver for Monza (low degradation, typically 1-stop).
        """
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        # Monza configuration
        config = RaceConfig(
            track_name="monza",
            total_laps=53,
            pit_loss_time=15.5,  # Fast pit lane
            lap_time_base=82.0,  # ~1:22 lap time
            soft_deg_rate=0.06,  # Lower degradation
            medium_deg_rate=0.04,
            hard_deg_rate=0.025
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Monza should typically be 1-stop
        assert strategy.num_stops == 1, \
            f"Expected 1-stop strategy for Monza, got {strategy.num_stops}"
    
    def test_cost_consistency(self):
        """Total race time should equal track time + pit time."""
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        config = RaceConfig(
            track_name="silverstone",
            total_laps=52,
            pit_loss_time=18.0,
            lap_time_base=88.0
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Check cost consistency
        expected_total = strategy.track_time + strategy.pit_time
        assert abs(strategy.total_time - expected_total) < 0.1, \
            f"Cost inconsistency: total={strategy.total_time:.2f}, " \
            f"track+pit={expected_total:.2f}"
    
    def test_no_stop_strategy(self):
        """
        Test edge case: Very short race where no stop is optimal.
        """
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        # Very short race (10 laps) with high pit loss
        config = RaceConfig(
            track_name="sprint",
            total_laps=10,
            pit_loss_time=20.0,  # High pit loss
            lap_time_base=90.0,
            soft_deg_rate=0.05,
            medium_deg_rate=0.03,
            hard_deg_rate=0.02
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Should have 0 stops (pit loss too expensive for short race)
        assert strategy.num_stops == 0, \
            f"Expected no-stop strategy for sprint race, got {strategy.num_stops} stops"
    
    def test_strategy_improvement_over_zero_stop(self):
        """DP solution should be better than baseline (zero-stop)."""
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        config = RaceConfig(
            track_name="barcelona",
            total_laps=66,
            pit_loss_time=18.0,
            lap_time_base=78.0,
            soft_deg_rate=0.10,
            medium_deg_rate=0.06,
            hard_deg_rate=0.04
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Calculate baseline (no-stop) time
        baseline_time = 0.0
        for lap in range(config.total_laps):
            baseline_time += config.lap_time_base + config.medium_deg_rate * lap
        
        # DP strategy should be better than no-stop
        assert strategy.total_time < baseline_time, \
            f"DP strategy ({strategy.total_time:.2f}s) should beat " \
            f"no-stop baseline ({baseline_time:.2f}s)"
    
    def test_pit_stop_timing_reasonable(self):
        """Pit stops should occur at reasonable laps (not lap 1 or final lap)."""
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        config = RaceConfig(
            track_name="spa",
            total_laps=44,
            pit_loss_time=17.0,
            lap_time_base=106.0
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.SOFT)
        
        for stop in strategy.pit_stops:
            assert 2 <= stop.lap < config.total_laps, \
                f"Pit stop on lap {stop.lap} is unreasonable " \
                f"(should be between 2 and {config.total_laps - 1})"
    
    def test_compound_selection_logic(self):
        """
        Test that compound selection makes sense.
        With equal degradation, soft should be preferred (faster base time).
        """
        from src.foresight.pit_strategy import (
            DynamicProgrammingSolver,
            RaceConfig,
            TireCompound
        )
        
        # Configure with similar degradation but different offsets
        config = RaceConfig(
            track_name="test",
            total_laps=30,
            pit_loss_time=18.0,
            lap_time_base=90.0,
            soft_deg_rate=0.05,  # Same degradation
            medium_deg_rate=0.05,
            hard_deg_rate=0.05,
            soft_offset=-0.5,  # Soft is faster
            medium_offset=0.0,
            hard_offset=0.3  # Hard is slower
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # With equal degradation, should prefer soft (faster)
        if strategy.num_stops > 0:
            # At least one stop should be to soft tires
            has_soft = any(stop.compound == TireCompound.SOFT for stop in strategy.pit_stops)
            assert has_soft, "Should include soft tires when degradation is equal"


class TestPitStopTimingCalculations:
    """Test pit stop window and undercut/overcut calculations."""
    
    def test_lap_time_calculation(self):
        """Test lap time calculation with tire aging."""
        from src.foresight.pit_strategy import DynamicProgrammingSolver, RaceConfig, TireCompound
        
        config = RaceConfig(
            track_name="test",
            total_laps=50,
            pit_loss_time=18.0,
            lap_time_base=90.0,
            medium_deg_rate=0.05,
            medium_offset=0.0
        )
        
        solver = DynamicProgrammingSolver(config)
        
        # Fresh tires (age 0)
        lap_time_fresh = solver._lap_time(0, TireCompound.MEDIUM)
        assert lap_time_fresh == 90.0, "Fresh medium tires should = base time"
        
        # Aged tires (age 10)
        lap_time_aged = solver._lap_time(10, TireCompound.MEDIUM)
        expected = 90.0 + (0.05 * 10)  # base + deg_rate * age
        assert abs(lap_time_aged - expected) < 0.01, \
            f"Expected {expected:.2f}, got {lap_time_aged:.2f}"
    
    def test_pit_loss_impact(self):
        """Pit loss should directly add to lap time."""
        from src.foresight.pit_strategy import DynamicProgrammingSolver, RaceConfig, TireCompound
        
        config = RaceConfig(
            track_name="test",
            total_laps=20,
            pit_loss_time=20.0,  # 20 second pit loss
            lap_time_base=90.0
        )
        
        solver = DynamicProgrammingSolver(config)
        strategy = solver.solve(start_compound=TireCompound.MEDIUM)
        
        # Pit time should equal num_stops * pit_loss_time
        expected_pit_time = strategy.num_stops * config.pit_loss_time
        assert abs(strategy.pit_time - expected_pit_time) < 0.1, \
            f"Expected pit time {expected_pit_time:.1f}s, got {strategy.pit_time:.1f}s"


if __name__ == '__main__':
    # Run tests with: pytest tests/foresight/test_pit_strategy.py -v
    pytest.main([__file__, '-v', '--tb=short'])
