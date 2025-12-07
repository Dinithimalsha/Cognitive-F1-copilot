"""
Historical F1 Data Extraction with Synthetic 2026 Physics Injection

This module fetches historical F1 telemetry data via FastF1 API and injects
synthetic 2026 regulation parameters (MGU-K State of Charge, Active Aero).

Based on the "F1 Race Replay" project's timeline normalization approach,
modified for training data generation instead of visualization.
"""

import fastf1
import numpy as np
import pandas as pd
from typing import Optional, Tuple
from datetime import timedelta


def calculate_synthetic_2026_data(
    speed_arr: np.ndarray,
    throttle_arr: np.ndarray,
    brake_arr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimates 2026-specific telemetry channels using heuristic models.
    
    Generates synthetic data for:
    - MGU-K State of Charge (SoC) delta
    - Active Aerodynamics mode (X-Mode/Z-Mode)
    
    Args:
        speed_arr: Speed in km/h (numpy array)
        throttle_arr: Throttle percentage 0-100 (numpy array)
        brake_arr: Brake percentage 0-100 (numpy array)
    
    Returns:
        Tuple of (soc_delta, aero_mode) numpy arrays
        - soc_delta: Estimated energy change per timestep
        - aero_mode: 0 = High Downforce (Z-Mode), 1 = Low Drag (X-Mode)
    """
    soc_delta = np.zeros_like(speed_arr, dtype=np.float32)
    aero_mode = np.zeros_like(speed_arr, dtype=np.int8)
    
    # MGU-K Harvesting Logic: Heavy braking generates electrical energy
    # Real 2026 harvesting is ~350kW, we use arbitrary units for relative changes
    harvesting_mask = brake_arr > 50.0
    soc_delta[harvesting_mask] = 0.05  # Positive delta = charging
    
    # MGU-K Deployment Logic: High speed + full throttle deploys energy
    # Real 2026 deployment is ~350kW sustained
    deploy_mask = (throttle_arr > 90.0) & (speed_arr > 200.0)
    soc_delta[deploy_mask] = -0.08  # Negative delta = discharging
    
    # Active Aero (X-Mode) Logic: Very high speed straights
    # 2026 regs allow driver-activated low-drag mode on straights
    # Heuristic: Full throttle + very high speed = likely straight
    x_mode_mask = (throttle_arr > 95.0) & (speed_arr > 240.0)
    aero_mode[x_mode_mask] = 1  # 1 = X-Mode (Low Drag)
    
    return soc_delta, aero_mode


def get_race_telemetry_for_training(
    session: fastf1.core.Session,
    resample_freq: str = '40ms'
) -> pd.DataFrame:
    """
    Extracts race telemetry from a FastF1 session and normalizes to 25Hz.
    
    Modified from the original "F1 Race Replay" get_race_telemetry function.
    Instead of returning JSON frames for UI playback, this returns a flat
    DataFrame optimized for bulk SQL ingestion.
    
    Args:
        session: FastF1 session object (loaded with telemetry=True)
        resample_freq: Pandas frequency string for resampling (default 40ms = 25Hz)
    
    Returns:
        DataFrame with columns:
        - timestamp, driver_code, speed, throttle, brake, rpm, gear
        - calculated_soc, calculated_aero_mode (synthetic 2026 data)
        - lap_number, rel_distance
    """
    session.load(telemetry=True, laps=True, weather=False)
    drivers = session.drivers
    
    all_driver_data = []
    
    for driver in drivers:
        try:
            laps = session.laps.pick_driver(driver)
            if laps.empty:
                continue
            
            # Get car data (telemetry channels)
            # FastF1 provides: Speed, Throttle, Brake, RPM, nGear, DRS, etc.
            telemetry = laps.get_car_data()
            
            # Add track position metadata
            telemetry = telemetry.add_distance()
            telemetry = telemetry.add_relative_distance()
            
            # Resample to uniform 25Hz timeline (critical for RL training)
            # This is the core value from the original f1_data.py script
            telemetry = telemetry.resample(resample_freq).mean()
            
            # Forward-fill missing values after resampling
            telemetry = telemetry.ffill()
            
            # Apply 2026 Synthetic Physics
            soc, aero = calculate_synthetic_2026_data(
                telemetry['Speed'].to_numpy(),
                telemetry['Throttle'].to_numpy(),
                telemetry['Brake'].to_numpy()
            )
            
            # Build clean DataFrame for SQL ingestion
            df = pd.DataFrame({
                'timestamp': telemetry.index,  # FastF1 uses datetime index
                'driver_code': driver,
                'speed': telemetry['Speed'],
                'throttle': telemetry['Throttle'],
                'brake': telemetry['Brake'],
                'rpm': telemetry['RPM'],
                'gear': telemetry['nGear'],
                'calculated_soc': soc,
                'calculated_aero_mode': aero,
            })
            
            # Add lap numbers (approximated from distance)
            # This is a simplified approach; real implementation would merge lap data
            df['lap_number'] = 0  # Placeholder - would need lap boundary detection
            df['rel_distance'] = 0.0  # Placeholder
            
            all_driver_data.append(df)
            
        except Exception as e:
            print(f"Warning: Skipping driver {driver} - {e}")
            continue
    
    if not all_driver_data:
        return pd.DataFrame()
    
    # Concatenate all drivers into one unified timeline
    final_df = pd.concat(all_driver_data, ignore_index=True)
    
    # Sort by timestamp to ensure chronological order
    final_df = final_df.sort_values('timestamp').reset_index(drop=True)
    
    return final_df


def get_session_metadata(session: fastf1.core.Session) -> dict:
    """
    Extracts session metadata for logging and tracking.
    
    Args:
        session: FastF1 session object
    
    Returns:
        Dictionary with session info
    """
    return {
        'year': session.event.year if hasattr(session.event, 'year') else session.event['EventDate'].year,
        'round_number': session.event.RoundNumber,
        'location': session.event.Location,
        'session_type': session.name,
        'session_date': session.date
    }
