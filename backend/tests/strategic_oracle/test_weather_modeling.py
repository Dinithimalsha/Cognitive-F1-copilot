"""Unit Tests for WeatherModelingService - Phase 39"""
import pytest
import numpy as np
import time
from strategic_oracle.weather_modeling_service import (
    WeatherModelingService, TrackCondition, TireGripMetrics,
    CrossoverRecommendation, TireCompound
)

class TestGripCalculation:
    def test_slick_dry_max_grip(self):
        service = WeatherModelingService()
        grip = service.calculate_grip('SLICK', TrackCondition(water_depth=0.0))
        assert grip.grip_coefficient >= 0.95
    
    def test_intermediate_moderate_water(self):
        service = WeatherModelingService()
        grip = service.calculate_grip('INTERMEDIATE', TrackCondition(water_depth=2.5))
        assert 0.70 <= grip.grip_coefficient <= 0.90

class TestCrossoverDetection:
    def test_slick_to_inter_light_rain(self):
        service = WeatherModelingService(baseline_dry_lap_time=90.0)
        rec = service.detect_crossover('SLICK', 110.0, TrackCondition(water_depth=2.0))
        assert rec.recommended_compound == 'INTERMEDIATE'

class TestWaterDepthSimulation:
    def test_rainfall_increases_depth(self):
        service = WeatherModelingService()
        new_depth = service.simulate_water_depth(2.0, 30.0, 0.0, 6.0)
        assert abs(new_depth - 5.0) < 0.1

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
