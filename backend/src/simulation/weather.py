"""
Weather Model for F1 2026 Simulation.

Implements:
- Dynamic weather conditions (DRY, DAMP, WET, MONSOON).
- Track surface wetness simulation (0.0 = bone dry, 1.0 = flooded).
- Rain intensity simulation with realistic transitions.
- Grip multipliers based on weather and tire compound interaction.

References:
- F1 Technical Regulations (Tire Compounds).
- Pirelli rain tire specifications.
"""

import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class WeatherCondition(Enum):
    """Weather condition classification."""
    DRY = "dry"           # Optimal for slicks
    DAMP = "damp"         # Borderline, risky for slicks
    WET = "wet"           # Intermediates or Wets required
    MONSOON = "monsoon"   # Full Wets mandatory


@dataclass
class WeatherState:
    """Current weather state."""
    condition: WeatherCondition = WeatherCondition.DRY
    rain_intensity: float = 0.0    # 0.0 = no rain, 1.0 = maximum rain
    track_wetness: float = 0.0     # 0.0 = bone dry, 1.0 = flooded
    air_temperature: float = 25.0  # Celsius
    track_temperature: float = 35.0  # Celsius (usually 10C higher than air)
    humidity: float = 0.5          # 0.0 - 1.0
    

class WeatherModel:
    """
    Dynamic Weather Simulation.
    
    Simulates realistic weather transitions including:
    - Gradual track drying after rain stops.
    - Sudden rain onset.
    - Temperature changes affecting tire performance.
    """
    
    # Physics constants
    DRYING_RATE = 0.01      # Track dries by 1% per second in dry conditions
    WETTING_RATE = 0.05     # Track wets 5% per second at max rain
    TEMP_CHANGE_RATE = 0.1  # Temperature changes by 0.1C per second
    
    # Weather thresholds
    DAMP_THRESHOLD = 0.15   # Track wetness above this = DAMP
    WET_THRESHOLD = 0.40    # Track wetness above this = WET
    MONSOON_THRESHOLD = 0.70  # Track wetness above this = MONSOON
    
    def __init__(
        self,
        initial_condition: WeatherCondition = WeatherCondition.DRY,
        random_weather: bool = False,
        seed: Optional[int] = None
    ):
        """
        Initialize weather model.
        
        Args:
            initial_condition: Starting weather condition.
            random_weather: If True, weather changes randomly during race.
            seed: Random seed for reproducibility.
        """
        self.random_weather = random_weather
        self.rng = np.random.default_rng(seed)
        
        # Initialize state based on condition
        self.state = WeatherState(condition=initial_condition)
        self._set_initial_state(initial_condition)
        
        # Time tracking for weather transitions
        self.time_since_last_change = 0.0
        self.next_change_time = self.rng.uniform(60.0, 300.0) if random_weather else float('inf')
        
        logger.info(f"WeatherModel initialized: {initial_condition.value}")
        
    def _set_initial_state(self, condition: WeatherCondition) -> None:
        """Set initial state based on weather condition."""
        if condition == WeatherCondition.DRY:
            self.state.rain_intensity = 0.0
            self.state.track_wetness = 0.0
            self.state.air_temperature = 25.0
            self.state.track_temperature = 35.0
        elif condition == WeatherCondition.DAMP:
            self.state.rain_intensity = 0.1
            self.state.track_wetness = 0.25
            self.state.air_temperature = 20.0
            self.state.track_temperature = 25.0
        elif condition == WeatherCondition.WET:
            self.state.rain_intensity = 0.5
            self.state.track_wetness = 0.55
            self.state.air_temperature = 18.0
            self.state.track_temperature = 20.0
        elif condition == WeatherCondition.MONSOON:
            self.state.rain_intensity = 0.9
            self.state.track_wetness = 0.85
            self.state.air_temperature = 15.0
            self.state.track_temperature = 16.0
            
    def step(self, dt: float) -> WeatherState:
        """
        Advance weather simulation by one timestep.
        
        Args:
            dt: Time step in seconds.
            
        Returns:
            Current weather state.
        """
        # Update track wetness based on rain
        if self.state.rain_intensity > 0:
            # Rain is falling - track gets wetter
            wetness_delta = self.WETTING_RATE * self.state.rain_intensity * dt
            self.state.track_wetness = min(1.0, self.state.track_wetness + wetness_delta)
        else:
            # No rain - track dries gradually
            drying_factor = 1.0 + 0.5 * (self.state.track_temperature / 35.0)  # Hotter = faster drying
            wetness_delta = self.DRYING_RATE * drying_factor * dt
            self.state.track_wetness = max(0.0, self.state.track_wetness - wetness_delta)
            
        # Update weather condition based on track wetness
        self._update_condition()
        
        # Random weather changes
        if self.random_weather:
            self.time_since_last_change += dt
            if self.time_since_last_change >= self.next_change_time:
                self._trigger_weather_change()
                self.time_since_last_change = 0.0
                self.next_change_time = self.rng.uniform(60.0, 300.0)
                
        return self.state
        
    def _update_condition(self) -> None:
        """Update weather condition based on track wetness."""
        wetness = self.state.track_wetness
        
        if wetness >= self.MONSOON_THRESHOLD:
            self.state.condition = WeatherCondition.MONSOON
        elif wetness >= self.WET_THRESHOLD:
            self.state.condition = WeatherCondition.WET
        elif wetness >= self.DAMP_THRESHOLD:
            self.state.condition = WeatherCondition.DAMP
        else:
            self.state.condition = WeatherCondition.DRY
            
    def _trigger_weather_change(self) -> None:
        """Trigger a random weather change."""
        # Determine new rain intensity
        if self.state.rain_intensity == 0:
            # Start raining with 60% probability
            if self.rng.random() < 0.6:
                self.state.rain_intensity = self.rng.uniform(0.2, 0.8)
                logger.info(f"Rain starting! Intensity: {self.state.rain_intensity:.2f}")
        else:
            # Modify existing rain
            change = self.rng.uniform(-0.3, 0.3)
            self.state.rain_intensity = np.clip(self.state.rain_intensity + change, 0.0, 1.0)
            if self.state.rain_intensity < 0.05:
                self.state.rain_intensity = 0.0
                logger.info("Rain stopping!")
            else:
                logger.info(f"Rain intensity changed: {self.state.rain_intensity:.2f}")
                
    def get_grip_multiplier(self, tire_compound: str) -> float:
        """
        Calculate grip multiplier based on weather and tire compound.
        
        Args:
            tire_compound: One of "SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET".
            
        Returns:
            Grip multiplier (0.0 - 1.0).
        """
        wetness = self.state.track_wetness
        compound = tire_compound.upper()
        
        # Base grip reduction from wetness (affects all tires)
        base_reduction = wetness * 0.3  # Max 30% reduction from surface water
        
        # Compound-specific modifiers
        if compound in ["SOFT", "MEDIUM", "HARD"]:
            # Slick tires - terrible on wet surface
            if wetness > self.WET_THRESHOLD:
                # Aquaplaning risk - severe grip loss
                return max(0.2, 0.7 - wetness * 1.0)
            elif wetness > self.DAMP_THRESHOLD:
                # Damp conditions - risky
                return max(0.5, 1.0 - wetness * 0.8)
            else:
                # Dry - normal grip
                return 1.0 - base_reduction * 0.3
                
        elif compound == "INTERMEDIATE":
            # Intermediates - optimal in damp/light wet
            if wetness < self.DAMP_THRESHOLD:
                # Too dry - overheating, high wear, reduced grip
                return 0.75
            elif wetness < self.WET_THRESHOLD:
                # Sweet spot - optimal
                return 0.95
            elif wetness < self.MONSOON_THRESHOLD:
                # Getting too wet - still good
                return 0.85
            else:
                # Too wet for inters
                return 0.70
                
        elif compound == "WET":
            # Full wets - optimal in heavy rain
            if wetness < self.DAMP_THRESHOLD:
                # Too dry - severe overheating
                return 0.60
            elif wetness < self.WET_THRESHOLD:
                # Drying track - not ideal
                return 0.75
            elif wetness < self.MONSOON_THRESHOLD:
                # Good conditions
                return 0.92
            else:
                # Optimal conditions
                return 1.0
                
        else:
            # Unknown compound - assume slick behavior
            logger.warning(f"Unknown tire compound: {compound}")
            return 1.0 - base_reduction
            
    def get_visibility(self) -> float:
        """
        Get visibility factor (affects AI decision making).
        
        Returns:
            Visibility (0.0 = zero visibility, 1.0 = perfect).
        """
        rain_effect = self.state.rain_intensity * 0.3  # Rain reduces visibility by up to 30%
        spray_effect = self.state.track_wetness * 0.2  # Spray from cars reduces by up to 20%
        return max(0.5, 1.0 - rain_effect - spray_effect)
        
    def to_dict(self) -> dict:
        """Convert weather state to dictionary for telemetry."""
        return {
            "condition": self.state.condition.value,
            "rain_intensity": float(self.state.rain_intensity),
            "track_wetness": float(self.state.track_wetness),
            "air_temperature": float(self.state.air_temperature),
            "track_temperature": float(self.state.track_temperature),
            "humidity": float(self.state.humidity),
            "visibility": float(self.get_visibility())
        }
