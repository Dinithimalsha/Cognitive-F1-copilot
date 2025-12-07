"""
Comprehensive tests for WeatherModel.

Tests cover:
- Grip multipliers for all conditions and compounds.
- Weather transitions (drying, wetting).
- Compound-wetness interactions.
- Visibility calculations.
"""

import pytest
import numpy as np
from src.simulation.weather import WeatherModel, WeatherCondition, WeatherState


class TestWeatherConditions:
    """Tests for weather condition classification."""
    
    def test_dry_condition(self):
        """Verify DRY is initial condition by default."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        assert weather.state.condition == WeatherCondition.DRY
        assert weather.state.rain_intensity == 0.0
        assert weather.state.track_wetness == 0.0
        
    def test_wet_condition_initialization(self):
        """Verify WET condition sets appropriate state."""
        weather = WeatherModel(initial_condition=WeatherCondition.WET)
        assert weather.state.condition == WeatherCondition.WET
        assert weather.state.rain_intensity > 0.0
        assert weather.state.track_wetness > WeatherModel.WET_THRESHOLD
        
    def test_monsoon_condition_initialization(self):
        """Verify MONSOON condition sets extreme wetness."""
        weather = WeatherModel(initial_condition=WeatherCondition.MONSOON)
        assert weather.state.condition == WeatherCondition.MONSOON
        assert weather.state.rain_intensity >= 0.8
        assert weather.state.track_wetness >= WeatherModel.MONSOON_THRESHOLD


class TestGripMultipliers:
    """Tests for grip multiplier calculations."""
    
    def test_slick_grip_dry(self):
        """Slicks on dry = 1.0 grip."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            grip = weather.get_grip_multiplier(compound)
            assert grip >= 0.95, f"{compound} on DRY should have ~1.0 grip"
            
    def test_slick_grip_wet(self):
        """Slicks on wet < 0.5 grip (aquaplaning)."""
        weather = WeatherModel(initial_condition=WeatherCondition.WET)
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            grip = weather.get_grip_multiplier(compound)
            assert grip < 0.7, f"{compound} on WET should have severely reduced grip"
            
    def test_slick_grip_monsoon(self):
        """Slicks on monsoon = very low grip."""
        weather = WeatherModel(initial_condition=WeatherCondition.MONSOON)
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            grip = weather.get_grip_multiplier(compound)
            assert grip <= 0.3, f"{compound} on MONSOON should be nearly undriveable"
            
    def test_intermediate_grip_damp(self):
        """Intermediates optimal in damp conditions."""
        weather = WeatherModel(initial_condition=WeatherCondition.DAMP)
        grip = weather.get_grip_multiplier("INTERMEDIATE")
        assert grip >= 0.90, "INTERMEDIATE on DAMP should be optimal"
        
    def test_intermediate_grip_dry(self):
        """Intermediates on dry = reduced grip."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        grip = weather.get_grip_multiplier("INTERMEDIATE")
        assert grip < 0.85, "INTERMEDIATE on DRY should overheat"
        
    def test_wet_compound_grip_monsoon(self):
        """Full wets optimal in monsoon."""
        weather = WeatherModel(initial_condition=WeatherCondition.MONSOON)
        grip = weather.get_grip_multiplier("WET")
        assert grip >= 0.95, "WET on MONSOON should be optimal"
        
    def test_wet_compound_grip_dry(self):
        """Full wets on dry = poor grip."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        grip = weather.get_grip_multiplier("WET")
        assert grip < 0.7, "WET on DRY should be very poor"


class TestWeatherTransitions:
    """Tests for weather state changes over time."""
    
    def test_track_dries_without_rain(self):
        """Track should dry when rain stops."""
        weather = WeatherModel(initial_condition=WeatherCondition.WET)
        initial_wetness = weather.state.track_wetness
        
        # Stop rain
        weather.state.rain_intensity = 0.0
        
        # Step for 60 seconds
        for _ in range(6000):  # 60s at 100Hz
            weather.step(0.01)
            
        assert weather.state.track_wetness < initial_wetness, "Track should dry"
        
    def test_track_wets_with_rain(self):
        """Track should get wetter with rain."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        initial_wetness = weather.state.track_wetness
        
        # Start rain
        weather.state.rain_intensity = 0.8
        
        # Step for 30 seconds
        for _ in range(3000):
            weather.step(0.01)
            
        assert weather.state.track_wetness > initial_wetness, "Track should wet"
        
    def test_condition_updates_with_wetness(self):
        """Weather condition should update based on track wetness."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        
        # Manually set high wetness
        weather.state.track_wetness = 0.75
        weather.step(0.01)
        
        assert weather.state.condition == WeatherCondition.MONSOON


class TestVisibility:
    """Tests for visibility calculations."""
    
    def test_visibility_dry(self):
        """Full visibility in dry conditions."""
        weather = WeatherModel(initial_condition=WeatherCondition.DRY)
        assert weather.get_visibility() >= 0.95
        
    def test_visibility_monsoon(self):
        """Reduced visibility in monsoon."""
        weather = WeatherModel(initial_condition=WeatherCondition.MONSOON)
        assert weather.get_visibility() < 0.7


class TestTelemetryExport:
    """Tests for telemetry dictionary export."""
    
    def test_to_dict_structure(self):
        """Verify to_dict returns all required fields."""
        weather = WeatherModel()
        data = weather.to_dict()
        
        assert "condition" in data
        assert "rain_intensity" in data
        assert "track_wetness" in data
        assert "air_temperature" in data
        assert "track_temperature" in data
        assert "humidity" in data
        assert "visibility" in data
        
    def test_to_dict_values_are_floats(self):
        """Verify numeric values are floats for JSON serialization."""
        weather = WeatherModel()
        data = weather.to_dict()
        
        assert isinstance(data["rain_intensity"], float)
        assert isinstance(data["track_wetness"], float)
        assert isinstance(data["visibility"], float)


class TestRandomWeather:
    """Tests for random weather mode."""
    
    def test_random_weather_reproducible(self):
        """Random weather with seed should be reproducible."""
        weather1 = WeatherModel(random_weather=True, seed=42)
        weather2 = WeatherModel(random_weather=True, seed=42)
        
        for _ in range(1000):
            weather1.step(0.1)
            weather2.step(0.1)
            
        assert weather1.state.rain_intensity == weather2.state.rain_intensity
        assert weather1.state.track_wetness == weather2.state.track_wetness
