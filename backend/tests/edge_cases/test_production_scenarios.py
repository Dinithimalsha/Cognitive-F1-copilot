"""
Edge Case Scenarios for Production Validation.

Tests unusual and extreme scenarios to ensure graceful degradation.
"""

import pytest
import numpy as np
import asyncio
from unittest.mock import Mock, MagicMock

from src.simulation.environment import F1Environment2026
from src.integration.event_bus import EventBus, EventTopic

class TestEdgeCases:
    """Production edge case validation."""
    
    def test_corrupted_telemetry_nan_values(self):
        """System should handle NaN values gracefully."""
        bus = EventBus()
        
        # Corrupted telemetry with NaN
        corrupted_data = {
            'speed': float('nan'),
            'position': np.array([float('nan'), float('nan')]),
            'acceleration': float('inf'),
            'lap': 5
        }
        
        # Should not crash
        try:
            asyncio.run(bus.publish(EventTopic.TELEMETRY_RAW, corrupted_data, source="test"))
            assert True, "System handled NaN values gracefully"
        except Exception as e:
            pytest.fail(f"System crashed on NaN values: {e}")
    
    def test_corrupted_telemetry_missing_fields(self):
        """System should handle missing required fields."""
        bus = EventBus()
        
        # Missing critical fields
        incomplete_data = {
            'lap': 10
            # Missing: speed, position, etc.
        }
        
        try:
            asyncio.run(bus.publish(EventTopic.TELEMETRY_RAW, incomplete_data, source="test"))
            assert True, "System handled missing fields gracefully"
        except Exception as e:
            pytest.fail(f"System crashed on missing fields: {e}")
    
    def test_extreme_action_values(self):
        """Test with extreme but technically valid action values."""
        env = F1Environment2026(render_mode=None)
        env.reset()
        
        # Extreme actions
        extreme_actions = [
            np.array([1.0, 1.0, 1.0, 1.0, 1.0]),   # All max
            np.array([-1.0, 0.0, 0.0, 0.0, 0.0]),  # Max left steering
            np.array([1.0, 0.0, 1.0, 0.0, 0.0]),   # Throttle + brake (conflicting)
        ]
        
        for action in extreme_actions:
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Observations should be valid (no NaN)
            assert not np.any(np.isnan(obs)), f"NaN in observation for action {action}"
            assert not np.isnan(reward), f"NaN reward for action {action}"
            assert isinstance(terminated, bool), "terminated should be bool"
            assert isinstance(truncated, bool), "truncated should be bool"
    
    def test_rapid_reset_cycles(self):
        """Test rapid environment reset (stress test reset logic)."""
        env = F1Environment2026(render_mode=None)
        
        # Rapidly reset 100 times
        for i in range(100):
            obs, info = env.reset()
            assert obs is not None, f"Reset {i} failed"
            assert len(obs) == 64, f"Invalid observation shape on reset {i}"
    
    def test_zero_timestep_episode(self):
        """Test immediate episode termination."""
        env = F1Environment2026(render_mode=None)
        env.reset()
        
        # Action that causes immediate termination
        # (e.g., extreme steering might cause instant off-track)
        dangerous_action = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
        
        obs, reward, terminated, truncated, info = env.step(dangerous_action)
        
        # Should handle gracefully even if episode ends immediately
        assert obs is not None
        assert not np.any(np.isnan(obs))
    
    def test_negative_values_where_invalid(self):
        """Test that negative values in inappropriate fields are handled."""
        bus = EventBus()
        
        invalid_data = {
            'lap': -1,  # Negative lap number
            'speed': -50.0,  # Negative speed (backwards?)
            'fuel': -10.0,  # Negative fuel (impossible)
            'tire_temp': -273.0  # Below absolute zero
        }
        
        try:
            asyncio.run(bus.publish(EventTopic.TELEMETRY_RAW, invalid_data, source="test"))
            assert True, "Handled impossible negative values"
        except Exception as e:
            pytest.fail(f"System crashed on invalid negative values: {e}")
    
    def test_very_large_values(self):
        """Test with unrealistically large values."""
        bus = EventBus()
        
        huge_data = {
            'speed': 1e10,  # 10 billion km/h
            'lap': 999999,
            'distance': 1e15,
            'tire_temp': 10000.0  # 10K degrees
        }
        
        try:
            asyncio.run(bus.publish(EventTopic.TELEMETRY_RAW, huge_data, source="test"))
            assert True, "Handled unrealistic large values"
        except Exception as e:
            pytest.fail(f"System crashed on large values: {e}")
    
    def test_unicode_and_special_characters(self):
        """Test handling of unexpected string data."""
        bus = EventBus()
        
        weird_data = {
            'driver_name': '🏎️ Max Émojistappen 中文',
            'team': "Spëçîål_Çhårs™",
            'notes': "NULL'; DROP TABLE races;--"  # SQL injection attempt
        }
        
        try:
            asyncio.run(bus.publish(EventTopic.TELEMETRY_RAW, weird_data, source="test"))
            assert True, "Handled special characters safely"
        except Exception as e:
            pytest.fail(f"System crashed on special characters: {e}")

    def test_concurrent_event_publishing(self):
        """Test thread safety with concurrent event publishing."""
        bus = EventBus()
        
        async def publish_many():
            tasks = []
            for i in range(100):
                task = bus.publish(
                    EventTopic.TELEMETRY_RAW,
                    {'lap': i, 'speed': 200.0},
                    source=f"worker_{i}"
                )
                tasks.append(task)
            await asyncio.gather(*tasks)
        
        # Should complete without deadlocks or races
        try:
            asyncio.run(publish_many())
            assert True, "Concurrent publishing succeeded"
        except Exception as e:
            pytest.fail(f"Concurrent publishing failed: {e}")
