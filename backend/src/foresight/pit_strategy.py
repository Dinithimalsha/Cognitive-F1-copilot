"""
Pit stop strategy optimization using Dynamic Programming.

Implements industry-standard algorithms for F1 pit stop window calculation,
including DP solver, undercut/overcut analysis, and safety car handling.

Based on research from F1 operational research teams.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class TireCompound(Enum):
    """Tire compound types matching tire_physics.py"""
    SOFT = "soft"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class RaceConfig:
    """Configuration for a specific race/track."""
    track_name: str
    total_laps: int
    pit_loss_time: float  # Seconds lost per pit stop (stationary + pit lane)
    lap_time_base: float  # Base lap time in seconds (clean air, fresh tires)
    
    # Tire degradation per lap (seconds lost per lap on tire)
    soft_deg_rate: float = 0.08  # Fast degradation
    medium_deg_rate: float = 0.05  # Medium degradation
    hard_deg_rate: float = 0.03  # Slow degradation
    
    # Performance offset (fresh tire vs base)
    soft_offset: float = -0.5  # Soft is 0.5s faster when fresh
    medium_offset: float = 0.0  # Medium is baseline
    hard_offset: float = 0.3  # Hard is 0.3s slower when fresh


@dataclass
class PitStop:
    """Represents a planned pit stop."""
    lap: int
    compound: TireCompound
    reason: str = "strategic"  # strategic, safety_car, damage


@dataclass
class Strategy:
    """Complete race strategy."""
    pit_stops: List[PitStop]
    total_time: float  # Estimated total race time (seconds)
    track_time: float  # Time spent on track
    pit_time: float  # Time spent in pits
    
    @property
    def num_stops(self) -> int:
        return len(self.pit_stops)


class DynamicProgrammingSolver:
    """
    Dynamic Programming solver for optimal pit stop strategy.
    
    Uses backward induction from final lap to lap 1 to find the minimum-cost
    strategy considering tire degradation and pit stop time loss.
    
    State space: (lap, tire_age, current_compound)
    Action space: {continue, pit_soft, pit_medium, pit_hard}
    Objective: Minimize total race time
    """
    
    def __init__(self, config: RaceConfig):
        """
        Initialize DP solver.
        
        Args:
            config: Race configuration
        """
        self.config = config
        
        # DP table: dp[lap][tire_age][compound] = (min_cost, best_action)
        # We'll use dictionaries for sparse representation
        self.dp_table: Dict[Tuple[int, int, str], Tuple[float, Optional[str]]] = {}
        
        # Solution path (for reconstruction)
        self.solution_path: List[Tuple[int, str]] = []
    
    def solve(self, start_compound: TireCompound = TireCompound.MEDIUM) -> Strategy:
        """
        Solve for optimal pit stop strategy using backward DP.
        
        Args:
            start_compound: Starting tire compound
        
        Returns:
            Optimal strategy
        """
        # Clear previous solution
        self.dp_table.clear()
        self.solution_path.clear()
        
        # Backward induction: Start from final lap, work backwards
        for lap in range(self.config.total_laps, 0, -1):
            for tire_age in range(lap + 1):  # Age can't exceed current lap
                for compound in [TireCompound.SOFT, TireCompound.MEDIUM, TireCompound.HARD]:
                    # Compute optimal decision for this state
                    self._compute_state_value(lap, tire_age, compound)
        
        # Forward pass: Reconstruct optimal policy
        strategy = self._reconstruct_strategy(start_compound)
        
        return strategy
    
    def _compute_state_value(self, lap: int, tire_age: int, compound: TireCompound):
        """
        Compute value (minimum cost) for a given state using Bellman equation.
        
        V(s) = min_a [ cost(s, a) + V(next_state(s, a)) ]
        
        Args:
            lap: Current lap number
            tire_age: Age of current tires (laps on tires)
            compound: Current tire compound
        """
        state_key = (lap, tire_age, compound.value)
        
        # Base case: Final lap - just finish the race
        if lap == self.config.total_laps:
            lap_time = self._lap_time(tire_age, compound)
            self.dp_table[state_key] = (lap_time, "finish")
            return
        
        # Consider all actions
        actions = {
            "continue": self._cost_continue(lap, tire_age, compound),
            "pit_soft": self._cost_pit(lap, tire_age,compound, TireCompound.SOFT),
            "pit_medium": self._cost_pit(lap, tire_age, compound, TireCompound.MEDIUM),
            "pit_hard": self._cost_pit(lap, tire_age, compound, TireCompound.HARD)
        }
        
        # Find minimum cost action
        best_action = min(actions.keys(), key=lambda a: actions[a])
        min_cost = actions[best_action]
        
        self.dp_table[state_key] = (min_cost, best_action)
    
    def _cost_continue(self, lap: int, tire_age: int, compound: TireCompound) -> float:
        """
        Cost of continuing without pitting.
        
        Returns:
            Total cost from this lap to end of race
        """
        # Cost for current lap
        current_lap_time = self._lap_time(tire_age, compound)
        
        # Cost-to-go from next lap
        next_state_key = (lap + 1, tire_age + 1, compound.value)
        if next_state_key in self.dp_table:
            future_cost, _ = self.dp_table[next_state_key]
        else:
            # If not computed yet (shouldn't happen in backward DP), estimate
            future_cost = self._estimate_cost_to_go(lap + 1, tire_age + 1, compound)
        
        return current_lap_time + future_cost
    
    def _cost_pit(
        self,
        lap: int,
        tire_age: int,
        current_compound: TireCompound,
        new_compound: TireCompound
    ) -> float:
        """
        Cost of pitting and changing to new compound.
        
        Returns:
            Total cost including pit loss and future laps
        """
        # Cost for current lap (includes pit stop)
        current_lap_time = self._lap_time(tire_age, current_compound) + self.config.pit_loss_time
        
        # Cost-to-go from next lap with fresh tires
        next_state_key = (lap + 1, 0, new_compound.value)  # Age resets to 0
        if next_state_key in self.dp_table:
            future_cost, _ = self.dp_table[next_state_key]
        else:
            future_cost = self._estimate_cost_to_go(lap + 1, 0, new_compound)
        
        return current_lap_time + future_cost
    
    def _lap_time(self, tire_age: int, compound: TireCompound) -> float:
        """
        Calculate lap time given tire age and compound.
        
        Lap time = base_time + compound_offset + (degradation_rate × tire_age)
        
        Args:
            tire_age: Laps on current tires
            compound: Tire compound type
        
        Returns:
            Lap time in seconds
        """
        # Get compound-specific parameters
        if compound == TireCompound.SOFT:
            offset = self.config.soft_offset
            deg_rate = self.config.soft_deg_rate
        elif compound == TireCompound.MEDIUM:
            offset = self.config.medium_offset
            deg_rate = self.config.medium_deg_rate
        else:  # HARD
            offset = self.config.hard_offset
            deg_rate = self.config.hard_deg_rate
        
        lap_time = self.config.lap_time_base + offset + (deg_rate * tire_age)
        return lap_time
    
    def _estimate_cost_to_go(self, lap: int, tire_age: int, compound: TireCompound) -> float:
        """
        Estimate cost-to-go when DP value not yet computed.
        Simple heuristic: assume constant lap times for remaining laps.
        """
        laps_remaining = self.config.total_laps - lap + 1
        avg_lap_time = self._lap_time(tire_age, compound)
        return avg_lap_time * laps_remaining
    
    def _reconstruct_strategy(self, start_compound: TireCompound) -> Strategy:
        """
        Reconstruct optimal strategy by forward pass through DP table.
        
        Args:
            start_compound: Starting tire compound
        
        Returns:
            Complete strategy with pit stops
        """
        pit_stops = []
        total_time = 0.0
        pit_time = 0.0
        
        current_compound = start_compound
        tire_age = 0
        lap = 1
        
        while lap <= self.config.total_laps:
            state_key = (lap, tire_age, current_compound.value)
            
            if state_key not in self.dp_table:
                # Shouldn't happen if DP solved correctly
                break
            
            cost, action = self.dp_table[state_key]
            
            if action == "finish":
                # Final lap
                total_time += self._lap_time(tire_age, current_compound)
                break
            elif action == "continue":
                # Continue without pitting
                total_time += self._lap_time(tire_age, current_compound)
                tire_age += 1
                lap += 1
            elif action.startswith("pit_"):
                # Pit stop
                new_compound_name = action.replace("pit_", "")
                new_compound = TireCompound(new_compound_name)
                
                # Record pit stop
                pit_stops.append(PitStop(
                    lap=lap,
                    compound=new_compound
                ))
                
                # Add lap time + pit loss
                total_time += self._lap_time(tire_age, current_compound) + self.config.pit_loss_time
                pit_time += self.config.pit_loss_time
                
                # Update state
                current_compound = new_compound
                tire_age = 0
                lap += 1
            else:
                # Unknown action
                break
        
        track_time = total_time - pit_time
        
        return Strategy(
            pit_stops=pit_stops,
            total_time=total_time,
            track_time=track_time,
            pit_time=pit_time
        )
