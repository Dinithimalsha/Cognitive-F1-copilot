"""
Real F1 Data Validation using FastF1.

Compares simulation telemetry against real Formula 1 data to validate realism.
"""

import logging
from typing import Dict, Optional, List
import numpy as np

logger = logging.getLogger(__name__)

try:
    import fastf1
    FASTF1_AVAILABLE = True
except ImportError:
    FASTF1_AVAILABLE = False
    logger.warning("FastF1 not installed. Real F1 data validation unavailable.")

class F1TelemetryValidator:
    """
    Validates simulation telemetry against real F1 data.
    """
    
    def __init__(self, cache_dir: str = "cache/fastf1"):
        if not FASTF1_AVAILABLE:
            raise ImportError("FastF1 is required. Install with: pip install fastf1")
        
        # Enable caching to avoid re-downloading
        fastf1.Cache.enable_cache(cache_dir)
        logger.info(f"FastF1 cache enabled at {cache_dir}")
    
    def load_reference_lap(
        self, 
        year: int = 2024, 
        gp: str = 'Monaco', 
        session_type: str = 'R',
        driver: str = 'VER'
    ) -> Optional[Dict[str, np.ndarray]]:
        """
        Load fastest lap telemetry from a real F1 session.
        
        Args:
            year: Season year
            gp: Grand Prix name (e.g., 'Monaco', 'Monza')
            session_type: 'R' (Race), 'Q' (Qualifying), 'FP1/2/3'
            driver: Driver code (e.g., 'VER', 'HAM', 'LEC')
            
        Returns:
            Dictionary with telemetry arrays: speed, throttle, brake, distance
        """
        try:
            logger.info(f"Loading {year} {gp} {session_type} - Driver: {driver}")
            
            # Load session
            session = fastf1.get_session(year, gp, session_type)
            session.load()
            
            # Get driver's fastest lap
            driver_laps = session.laps.pick_driver(driver)
            if driver_laps.empty:
                logger.error(f"No laps found for driver {driver}")
                return None
            
            fastest_lap = driver_laps.pick_fastest()
            if fastest_lap is None:
                logger.error(f"No fastest lap found for {driver}")
                return None
            
            # Get telemetry
            telemetry = fastest_lap.get_telemetry()
            
            result = {
                'speed': telemetry['Speed'].to_numpy(),
                'throttle': telemetry['Throttle'].to_numpy() / 100.0,  # Normalize to [0, 1]
                'brake': telemetry['Brake'].to_numpy() / 100.0,
                'distance': telemetry['Distance'].to_numpy(),
                'lap_time': fastest_lap['LapTime'].total_seconds()
            }
            
            logger.info(f"Loaded lap: {result['lap_time']:.3f}s, "
                       f"{len(result['speed'])} telemetry points")
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to load F1 data: {e}")
            return None
    
    def compare_telemetry(
        self, 
        real_telemetry: Dict[str, np.ndarray],
        sim_telemetry: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Compare simulation vs real telemetry.
        
        Args:
            real_telemetry: Real F1 telemetry from FastF1
            sim_telemetry: Simulated telemetry from agent
            
        Returns:
            Dictionary with comparison metrics
        """
        # Resample to same length (using distance as reference)
        # Real data is typically at higher frequency
        target_length = min(len(sim_telemetry['speed']), len(real_telemetry['speed']))
        
        # Interpolate real data to match sim length
        real_speed = np.interp(
            np.linspace(0, 1, target_length),
            np.linspace(0, 1, len(real_telemetry['speed'])),
            real_telemetry['speed']
        )
        
        sim_speed = sim_telemetry['speed'][:target_length]
        
        # Compute metrics
        speed_rmse = np.sqrt(np.mean((real_speed - sim_speed)**2))
        speed_mae = np.mean(np.abs(real_speed - sim_speed))
        speed_correlation = np.corrcoef(real_speed, sim_speed)[0, 1]
        
        # Normalized error (as percentage of mean speed)
        mean_speed = np.mean(real_speed)
        normalized_rmse = (speed_rmse / mean_speed) * 100
        
        metrics = {
            'speed_rmse_kmh': speed_rmse,
            'speed_mae_kmh': speed_mae,
            'speed_correlation': speed_correlation,
            'normalized_error_pct': normalized_rmse,
            'real_mean_speed': mean_speed,
            'sim_mean_speed': np.mean(sim_speed)
        }
        
        logger.info("Telemetry Comparison Results:")
        logger.info(f"  Speed Correlation: {metrics['speed_correlation']:.3f}")
        logger.info(f"  RMSE: {metrics['speed_rmse_kmh']:.2f} km/h")
        logger.info(f"  Normalized Error: {metrics['normalized_error_pct']:.2f}%")
        
        return metrics
    
    def validate_lap_time(
        self,
        real_lap_time: float,
        sim_lap_time: float,
        tolerance_pct: float = 10.0
    ) -> bool:
        """
        Validate simulated lap time is within tolerance of real lap time.
        
        Args:
            real_lap_time: Real F1 lap time in seconds
            sim_lap_time: Simulated lap time in seconds
            tolerance_pct: Acceptable percentage difference
            
        Returns:
            True if within tolerance
        """
        diff = abs(sim_lap_time - real_lap_time)
        diff_pct = (diff / real_lap_time) * 100
        
        is_valid = diff_pct <= tolerance_pct
        
        logger.info(f"Lap Time Validation:")
        logger.info(f"  Real: {real_lap_time:.3f}s")
        logger.info(f"  Sim:  {sim_lap_time:.3f}s")
        logger.info(f"  Diff: {diff:.3f}s ({diff_pct:.1f}%)")
        logger.info(f"  Valid: {is_valid} (tolerance: {tolerance_pct}%)")
        
        return is_valid
