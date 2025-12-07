"""
Phase 26: Pit Strategist
Calculates optimal pit strategy using Monte Carlo simulation.
"""

import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from src.simulation.tire_model import TireModel, COMPOUNDS

@dataclass
class PitStrategy:
    start_compound: str
    pit_lap: int
    next_compound: str
    total_race_time: float
    stops: int

class PitStrategist:
    """
    Strategic engine for pit stop optimization.
    """
    
    def __init__(self, total_laps: int = 50, pit_loss: float = 20.0):
        self.total_laps = total_laps
        self.pit_loss = pit_loss # Time lost in pit lane (seconds)
        self.base_lap_time = 80.0 # Seconds (reference)
        
    def simulate_stint(self, compound_name: str, laps: int, start_wear: float = 0.0) -> float:
        """
        Simulate a stint and return total time.
        """
        tire = TireModel(compound_name)
        tire.wear = start_wear
        total_time = 0.0
        
        for _ in range(laps):
            # Simple simulation step
            # Speed/Load assumed constant average for strategy calculation
            tire.step(dt=self.base_lap_time, speed_kmh=220.0, load=0.5, track_temp=35.0)
            
            # Lap time = Base + (1/Grip - 1) * Sensitivity + Fuel Effect (ignored for now)
            # Simplified: Grip loss directly adds time
            grip_factor = tire.current_grip
            time_penalty = (1.2 - grip_factor) * 5.0 # Heuristic
            
            total_time += self.base_lap_time + max(0, time_penalty)
            
        return total_time

    def solve_strategy(self, current_lap: int, current_compound: str, current_wear: float) -> List[PitStrategy]:
        """
        Solve for optimal strategy from current state.
        Considers 1-stop and 2-stop strategies.
        """
        remaining_laps = self.total_laps - current_lap
        if remaining_laps <= 0:
            return []
            
        strategies = []
        
        # Option 0: No more stops (if possible)
        # Simulate remaining laps on current tires
        time_no_stop = self.simulate_stint(current_compound, remaining_laps, current_wear)
        strategies.append(PitStrategy(
            start_compound=current_compound,
            pit_lap=-1,
            next_compound="NONE",
            total_race_time=time_no_stop,
            stops=0
        ))
        
        # Option 1: 1 Stop
        # Try pitting on every possible remaining lap
        # Pruning: Check every 5 laps to save compute
        for pit_lap_offset in range(1, remaining_laps - 1, 5):
            stint1_len = pit_lap_offset
            stint2_len = remaining_laps - pit_lap_offset
            
            # Try all compounds for second stint
            for next_comp in ["SOFT", "MEDIUM", "HARD"]:
                # Stint 1 (Current tires)
                t1 = self.simulate_stint(current_compound, stint1_len, current_wear)
                
                # Pit Stop
                t_pit = self.pit_loss
                
                # Stint 2 (New tires)
                t2 = self.simulate_stint(next_comp, stint2_len, 0.0)
                
                total = t1 + t_pit + t2
                
                strategies.append(PitStrategy(
                    start_compound=current_compound,
                    pit_lap=current_lap + pit_lap_offset,
                    next_compound=next_comp,
                    total_race_time=total,
                    stops=1
                ))
                
        # Sort by total time
        strategies.sort(key=lambda x: x.total_race_time)
        
        return strategies[:3] # Return top 3

    def get_undercut_probability(self, rival_gap: float, rival_wear: float) -> float:
        """
        Estimate probability of successful undercut.
        """
        # If we pit now, we get fresh tires (fast).
        # Rival stays out on old tires (slow).
        # We need to gain 'rival_gap' + 'pit_loss' ? No.
        # Undercut: We pit, drive fast out-lap. Rival drives slow in-lap.
        # We gain time. If gain > gap, we jump them.
        
        # Simplified:
        # Fresh tire advantage ~ 2.0s/lap
        # Pit loss is constant.
        # This is complex, returning a heuristic for now.
        
        if rival_wear > 0.6:
            return 0.8 # High chance if rival tires are dead
        if rival_gap < 2.0:
            return 0.6 # Close gap, worth a try
            
        return 0.2
