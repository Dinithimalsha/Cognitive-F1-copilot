"""
Benchmark Runner.

Orchestrates comparative testing between different drivers (AI vs PID).
"""

import time
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent
from src.control.pid import PIDController

@dataclass
class BenchmarkResult:
    driver_name: str
    lap_times: List[float]
    avg_lap_time: float
    best_lap_time: float
    consistency_std: float
    total_distance: float
    collisions: int

class BenchmarkRunner:
    def __init__(self, render: bool = False):
        self.env = F1Environment2026(render_mode="human" if render else None)
        
    def run_agent(self, agent: F1Agent, laps: int = 3) -> BenchmarkResult:
        """Run the RL Agent."""
        print(f"Benchmarking AI Agent for {laps} laps...")
        return self._run_episode("AI_Agent", agent_policy=agent.predict, laps=laps)
        
    def run_pid(self, pid: PIDController, laps: int = 3) -> BenchmarkResult:
        """Run the PID Controller."""
        print(f"Benchmarking PID Controller for {laps} laps...")
        
        def pid_policy(obs, deterministic=True):
            # Extract features from observation
            # Assuming obs structure: [speed_x, speed_y, ..., track_pos, heading_error, ...]
            # We need to know indices. 
            # From environment.py: 
            # 0: speed_x, 1: speed_y, ... 6: track_pos, 7: heading_error
            # This is fragile, ideally we use dict observation or named indices.
            # For now, we use known indices from Phase 3.
            
            # speed_x is index 0 (normalized)
            # track_pos is index 6 (normalized -1 to 1)
            
            # Denormalize speed (approx)
            speed = obs[0] * 350.0 # Rough estimate
            cte = obs[6]
            
            # Target speed: Simple heuristic based on curvature (if available) or constant
            target_speed = 200.0 
            
            steering, accel = pid.compute_action(cte, speed, target_speed)
            
            # Action: [steering, throttle, brake, drs, ers]
            # Map accel to throttle/brake
            throttle = max(0.0, accel)
            brake = max(0.0, -accel)
            
            return np.array([steering, throttle, brake, 0.0, 0.0]), None
            
        return self._run_episode("PID_Baseline", agent_policy=pid_policy, laps=laps)

    def _run_episode(self, name: str, agent_policy, laps: int) -> BenchmarkResult:
        obs, _ = self.env.reset()
        done = False
        
        lap_times = []
        current_lap = 0
        collisions = 0
        total_dist = 0.0
        
        while current_lap < laps:
            action, _ = agent_policy(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            # Track distance traveled (if available in info)
            total_dist += info.get('distance_delta', 0.0)
            
            # Check for lap completion
            # Info dict should have 'lap' and 'lap_time'
            sim_lap = info.get('lap', 0)
            if sim_lap > current_lap:
                last_time = info.get('last_lap_time', 0.0)
                if last_time > 0:
                    lap_times.append(last_time)
                current_lap = sim_lap
                
            if terminated or truncated:
                collisions += 1 # Assume termination is bad in this context
                obs, _ = self.env.reset()
                
        avg_time = np.mean(lap_times) if lap_times else 0.0
        best_time = np.min(lap_times) if lap_times else 0.0
        std_dev = np.std(lap_times) if lap_times else 0.0
        
        return BenchmarkResult(
            driver_name=name,
            lap_times=lap_times,
            avg_lap_time=avg_time,
            best_lap_time=best_time,
            consistency_std=std_dev,
            total_distance=total_dist,  # Now properly tracked
            collisions=collisions
        )
