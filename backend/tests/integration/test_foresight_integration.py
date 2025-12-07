"""
Integration tests for Foresight Module.

Simulates a full race scenario to verify end-to-end functionality of the
prediction and strategy pipeline.
"""

import pytest
from src.foresight.foresight_module import ForesightModule, TelemetrySnapshot
from src.foresight.pit_strategy import RaceConfig, TireCompound
from src.foresight.overtake_probability import TrackConfig

class TestForesightIntegration:
    
    @pytest.fixture
    def setup_module(self):
        race_config = RaceConfig(
            track_name="integration_circuit",
            total_laps=50,
            pit_loss_time=20.0,
            lap_time_base=90.0
        )
        track_config = TrackConfig(
            track_name="integration_circuit",
            drs_zones=2,
            drs_speed_advantage=15.0,
            drs_zone_length=600.0,
            main_straight_length=800.0,
            corner_difficulty=0.5
        )
        return ForesightModule(race_config, track_config)

    def test_full_race_simulation(self, setup_module):
        """
        Simulate a 50-lap race and verify the module provides consistent
        recommendations and updates throughout.
        """
        foresight = setup_module
        
        # Track state
        current_compound = TireCompound.MEDIUM
        tire_age = 0
        pit_stops_made = 0
        
        print("\n--- Starting Race Simulation ---")
        
        for lap in range(1, 51):
            # Create telemetry snapshot
            telemetry = TelemetrySnapshot(
                lap=lap,
                tire_age=tire_age,
                tire_compound=current_compound,
                position=3,
                gap_to_ahead=1.5,
                gap_to_behind=2.0,
                lap_times=[90.0] * lap
            )
            
            # Update foresight
            result = foresight.update_telemetry(telemetry)
            
            # Verify output structure
            assert "tire_remaining_life" in result
            assert "current_strategy" in result
            assert "recommended_action" in result
            
            # Execute action
            if result["recommended_action"] == "pit":
                print(f"Lap {lap}: PITTING! (Strategy: {result['current_strategy']})")
                pit_stops_made += 1
                tire_age = 0
                # Ideally we'd switch compound based on strategy, 
                # for simplicity we just reset age here or toggle
                if current_compound == TireCompound.MEDIUM:
                    current_compound = TireCompound.HARD
                else:
                    current_compound = TireCompound.MEDIUM
            else:
                tire_age += 1
                
            # Basic sanity checks
            assert result["tire_remaining_life"] is not None
            
        print(f"--- Race Finished. Total Stops: {pit_stops_made} ---")
        
        # Verify we made at least one stop (50 laps usually requires it)
        assert pit_stops_made >= 1, "Strategy should have recommended at least one pit stop"
        
        # Verify final report generation
        report = foresight.get_full_strategy_report()
        assert "Current Strategy" in report
        assert "Stops:" in report

if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
