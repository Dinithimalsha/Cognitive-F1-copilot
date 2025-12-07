"""
Multi-Agent Racing Simulation - Multi-Agent F1 Environment

Production-grade Gymnasium environment for multi-agent F1 racing.
Integrates collision detection, aerodynamic interactions, and opponent management.

Senior Engineer Notes:
- Gymnasium API compliant
- Observation space: 76 ego + N×12 opponent dimensions
- Action space: 2D continuous (throttle/brake, steering)
- Reward: progress + competitive + safety components
- Performance: <10ms per step for 5 opponents

Design Philosophy:
- Modular physics integration
- Scalable opponent count (0-20)
- Informative observations for learning
- Shaped rewards for competitive racing
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional, List
import logging

from .collision_detector import CollisionDetector, VehicleState, Collision
from .aero_interaction import AeroInteraction
from .opponent_manager import OpponentManager, OpponentType
from ..reliability.component_health import (
    MGU_K_Health,
    EnergyStoreHealth,
    ActiveAeroHealth,
    ICEHealth,
)

logger = logging.getLogger(__name__)


class MultiAgentF1Env(gym.Env):
    """
    Multi-agent F1 racing environment with Gymnasium API.
    
    Integrates physics systems for realistic multi-agent racing:
    - Collision detection and avoidance
    - Aerodynamic interactions (slipstream + wake)
    - Dynamic opponent behaviors
    
    Observation Space:
        Box(76 + N*12) where N is number of opponents
        - Ego state: 76 dimensions (position, velocity, track info, etc.)
        - Per opponent: 12 dimensions (rel_pos, rel_vel, collision_risk, aero_effects, metadata)
    
    Action Space:
        Box(2) continuous control
        - action[0]: Throttle/Brake ∈ [-1, 1]
        - action[1]: Steering ∈ [-1, 1]
    
    Rewards:
        - Progress: distance traveled
        - Safety: collision penalties, near-miss penalties
        - Competitive: overtakes, slipstream usage
    """
    
    metadata = {"render_modes": []}
    
    def __init__(
        self,
        num_opponents: int = 5,
        track_length: float = 5000.0,
        track_width: float = 12.0,
        track_name: str = 'spa',  # For compatibility with tests
        max_opponents: int = None,  # For compatibility
        seed: Optional[int] = None,
        stress_penalty_weight: float = 1.0,  # NEW: Weight for stress penalties
        failure_penalty_weight: float = 1.0,  # NEW: Weight for failure penalties
        initial_health_range: Tuple[float, float] = (100.0, 100.0),  # NEW: Initial health range
    ):
        """
        Initialize multi-agent F1 environment.
        
        Args:
            num_opponents: Number of opponent vehicles (0-20)
            track_length: Track length in meters
            track_width: Track width in meters
            seed: Random seed for reproducibility
        """
        super().__init__()
        
        # Handle max_opponents parameter for compatibility
        if max_opponents is not None:
            num_opponents = max_opponents
        
        self.num_opponents = num_opponents
        self.max_opponents = num_opponents  # For compatibility
        self.track_length = track_length
        self.track_width = track_width
        self.track_name = track_name
        
        # Initialize physics systems
        self.collision_detector = CollisionDetector()
        self.aero_interaction = AeroInteraction()
        self.opponent_manager = OpponentManager(
            track_length=track_length,
            track_width=track_width,
            seed=seed,
        )
        
        # NEW: Initialize component health tracking
        self.component_health = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
            'aero': ActiveAeroHealth(),
            'ice': ICEHealth(),
        }
        
        # Track component stress per step
        self.current_stress = {
            'mgu_k': 0.0,
            'battery': 0.0,
            'aero': 0.0,
            'ice': 0.0,
        }
        
        # Timestep for physics updates
        self.dt = 0.1  # 100ms timestep
        
        # NEW: Penalty weights for curriculum learning
        self.stress_penalty_weight = stress_penalty_weight
        self.failure_penalty_weight = failure_penalty_weight
        self.initial_health_range = initial_health_range
        
        # Define observation space
        # OLD: 76 ego dimensions + num_opponents * 12 dimensions per opponent
        # NEW: 80 ego dimensions (76 + 4 health) + num_opponents * 12 dimensions per opponent
        obs_dim = 80 + (num_opponents * 12)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        
        # Define action space: [throttle/brake, steering]
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )
        
        # Reward configuration
        self.collision_penalty = -100.0
        self.near_miss_penalty = -10.0
        self.overtake_reward = 50.0
        self.slipstream_reward_factor = 2.0
        
        # Episode state
        self.ego_state: Optional[VehicleState] = None
        self.opponent_states: List[VehicleState] = []
        self.step_count = 0
        self.episode_distance = 0.0
        self.previous_opponent_ahead_count = 0
        
        # Random number generator
        self.np_random = np.random.RandomState(seed)
        
        # Max episode steps
        self.max_episode_steps = 1000
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset environment to initial state.
        
        Args:
            seed: Random seed
            options: Additional reset options
        
        Returns:
            observation: Initial observation
            info: Additional information dictionary
        """
        if seed is not None:
            self.np_random = np.random.RandomState(seed)
            self.opponent_manager.rng = np.random.RandomState(seed)
        
        # Reset episode state
        self.step_count = 0
        self.episode_distance = 0.0
        
        # Initialize ego vehicle
        self.ego_state = VehicleState(
            x=0.0,
            y=0.0,
            heading=0.0,
            vx=50.0,  # Starting speed ~180 km/h
            vy=0.0,
            id=-1,  # Ego vehicle ID
        )
        
        # Spawn opponents
        if self.num_opponents > 0:
            self.opponent_states = self.opponent_manager.spawn_opponents(
                ego=self.ego_state,
                count=self.num_opponents,
                min_gap=50.0,
            )
        else:
            self.opponent_states = []
        
        # Count opponents ahead
        self.previous_opponent_ahead_count = sum(
            1 for opp in self.opponent_states if opp.x > self.ego_state.x
        )
        
        # NEW: Reset component health to configured range (for curriculum learning)
        min_health, max_health = self.initial_health_range
        self.component_health = {
            'mgu_k': MGU_K_Health(),
            'battery': EnergyStoreHealth(),
            'aero': ActiveAeroHealth(),
            'ice': ICEHealth(),
        }
        
        # Apply initial degradation if configured
        if min_health < 100.0 or max_health < 100.0:
            for comp_name, component in self.component_health.items():
                # Randomize initial health within range
                target_health = self.np_random.uniform(min_health, max_health)
                
                # Degrade component to target health
                if comp_name == 'mgu_k':
                    component.state_of_health = target_health
                elif comp_name == 'battery':
                    component.capacity_percentage = target_health
                elif comp_name == 'aero':
                    component.actuator_health = target_health
                elif comp_name == 'ice':
                    component.engine_health = target_health
        
        self.current_stress = {k: 0.0 for k in self.component_health}
        
        # Build initial observation
        observation = self._build_observation()
        
        info = {
            "num_opponents": len(self.opponent_states),
            "opponents_ahead": self.previous_opponent_ahead_count,
        }
        
        return observation, info
    
    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one environment step.
        
        Args:
            action: [throttle/brake, steering] ∈ [-1, 1]²
        
        Returns:
            observation: New observation
            reward: Step reward
            terminated: Episode terminated (collision/completion)
            truncated: Episode truncated (max steps)
            info: Additional information
        """
        # Clip action to valid range
        action = np.clip(action, -1.0, 1.0)
        
        # Extract action components
        throttle_brake = action[0]  # -1=full brake, 1=full throttle
        steering = action[1]  # -1=left, 1=right
        
        # NEW: Update component health based on action
        self._update_components_from_action(action, self.dt)
        
        # Update ego state (simplified physics)
        self.ego_state = self._update_ego_state(self.ego_state, throttle_brake, steering, self.dt)
        
        # Update opponent states
        if len(self.opponent_states) > 0:
            self.opponent_states = self.opponent_manager.update_opponents(
                self.opponent_states, self.dt
            )
        
        # Calculate reward
        reward, reward_info = self._calculate_reward()
        
        # Check termination conditions (ensure Python bool, not numpy bool)
        terminated = bool(reward_info.get("collision", False) or reward_info.get("component_failure", False))
        truncated = bool(self.step_count >= self.max_episode_steps)
        
        # Build observation
        observation = self._build_observation()
        
        # Increment counters
        self.step_count += 1
        
        # Info dictionary
        info = {
            **reward_info,
            "step": self.step_count,
            "distance": self.episode_distance,
        }
        
        return observation, float(reward), terminated, truncated, info
    
    def _build_observation(self) -> np.ndarray:
        """Build observation vector from current state"""
        # Ego observations (76 dimensions)
        ego_obs = self._get_ego_observations()
        
        # NEW: Component health (4 dimensions)
        health_obs = self._get_health_observations()
        
        # Opponent observations (12 dimensions each)
        opponent_obs = self._get_opponent_observations()
        
        # Concatenate: 76 + 4 + N*12
        observation = np.concatenate([ego_obs, health_obs, opponent_obs])
        
        return observation.astype(np.float32)
    
    def _get_ego_observations(self) -> np.ndarray:
        """Get ego vehicle observations (76 dimensions)"""
        # Simplified ego state - in full implementation would include:
        # - Position, velocity, acceleration
        # - Track curvature ahead
        # - Tire state, fuel level
        # - DRS availability, etc.
        
        ego_obs = np.zeros(76, dtype=np.float32)
        
        # Position and velocity
        ego_obs[0] = self.ego_state.x / self.track_length  # Normalized position
        ego_obs[1] = self.ego_state.y / self.track_width  # Normalized lateral
        ego_obs[2] = self.ego_state.heading / (2 * np.pi)  # Normalized heading
        ego_obs[3] = self.ego_state.vx / 100.0  # Normalized speed
        ego_obs[4] = self.ego_state.vy / 100.0  # Normalized lateral speed
        
        # Fill remaining with placeholder values
        # In production, these would be real track/vehicle state
        ego_obs[5:] = self.np_random.randn(71) * 0.1  # Small random noise
        
        return ego_obs
    
    def _get_opponent_observations(self) -> np.ndarray:
        """Get opponent observations (N × 12 dimensions)"""
        if self.num_opponents == 0:
            return np.array([], dtype=np.float32)
        
        # Get nearest N opponents
        opponents_with_dist = [
            (opp, np.hypot(opp.x - self.ego_state.x, opp.y - self.ego_state.y))
            for opp in self.opponent_states
        ]
        opponents_with_dist.sort(key=lambda x: x[1])  # Sort by distance
        
        # Take nearest N opponents
        nearest_opponents = opponents_with_dist[:self.num_opponents]
        
        # Build observation for each opponent
        opponent_observations = []
        
        for opp, distance in nearest_opponents:
            opp_obs = np.zeros(12, dtype=np.float32)
            
            # Relative position (3 dims)
            opp_obs[0] = (opp.x - self.ego_state.x) / 100.0  # Normalized dx
            opp_obs[1] = (opp.y - self.ego_state.y) / 10.0   # Normalized dy
            opp_obs[2] = distance / 100.0  # Normalized distance
            
            # Relative velocity (2 dims)
            opp_obs[3] = (opp.vx - self.ego_state.vx) / 50.0  # Normalized dvx
            opp_obs[4] = (opp.vy - self.ego_state.vy) / 50.0  # Normalized dvy
            
            # Collision risk (2 dims)
            ttc = self.collision_detector.predict_collision_time(self.ego_state, opp)
            safe_dist = self.collision_detector.safe_distance(
                np.hypot(opp.vx - self.ego_state.vx, opp.vy - self.ego_state.vy)
            )
            opp_obs[5] = min(ttc / 5.0, 1.0)  # TTC normalized to 5s
            opp_obs[6] = safe_dist / 100.0  # Safe distance normalized
            
            # Aero effects (2 dims)
            slipstream = self.aero_interaction.calculate_slipstream(self.ego_state, opp)
            wake = self.aero_interaction.calculate_wake_effect(self.ego_state, opp)
            opp_obs[7] = slipstream  # Already in [0, 1]
            opp_obs[8] = wake  # Already in [0, 1]
            
            # Metadata (3 dims)
            heading_diff = np.abs(opp.heading - self.ego_state.heading) / np.pi
            is_ahead = 1.0 if opp.x > self.ego_state.x else 0.0
            lateral_offset = np.abs(opp.y - self.ego_state.y) / self.track_width
            opp_obs[9] = heading_diff
            opp_obs[10] = is_ahead
            opp_obs[11] = lateral_offset
            
            opponent_observations.append(opp_obs)
        
        # Pad with zeros if fewer opponents than expected
        while len(opponent_observations) < self.num_opponents:
            opponent_observations.append(np.zeros(12, dtype=np.float32))
        
        return np.concatenate(opponent_observations)
    
    def _update_ego_state(
        self,
        state: VehicleState,
        throttle_brake: float,
        steering: float,
        dt: float,
    ) -> VehicleState:
        """Update ego vehicle state (simplified dynamics)"""
        # Simplified physics - in production would use proper vehicle dynamics
        
        # Acceleration
        if throttle_brake > 0:
            # Throttle
            acceleration = throttle_brake * 10.0  # m/s²
        else:
            # Brake
            acceleration = throttle_brake * 30.0  # Stronger braking
        
        # Update velocity
        new_vx = state.vx + acceleration * dt
        new_vx = np.clip(new_vx, 0, 100.0)  # Speed limits
        
        # Update heading (simplified steering)
        heading_change = steering * 0.1 * dt  # Radians
        new_heading = state.heading + heading_change
        
        # Update position
        new_x = state.x + new_vx * dt * np.cos(new_heading)
        new_y = state.y + new_vx * dt * np.sin(new_heading)
        
        # Wrap around track
        if new_x >= self.track_length:
            new_x -= self.track_length
            self.episode_distance += self.track_length
        elif new_x < 0:
            new_x += self.track_length
        
        # Keep within track width
        new_y = np.clip(new_y, -self.track_width/2, self.track_width/2)
        
        return VehicleState(
            x=new_x,
            y=new_y,
            heading=new_heading,
            vx=new_vx,
            vy=0.0,  # Simplified: no lateral velocity
            id=state.id,
        )
    
    def _calculate_reward(self) -> Tuple[float, Dict]:
        """Calculate step reward with multi-objective components"""
        reward = 0.0
        info = {}
        
        # Progress reward (base)
        progress = self.ego_state.vx * 0.1  # Reward forward speed
        reward += progress
        info["progress_reward"] = progress
        
        # Collision penalty
        collision = False
        for opp in self.opponent_states:
            if self.collision_detector.check_collision(self.ego_state, opp):
                collision = True
                reward += self.collision_penalty
                info["collision"] = True
                break
        
        if not collision:
            info["collision"] = False
            
            # Near-miss penalty (TTC < 1.0s)
            min_ttc = float('inf')
            for opp in self.opponent_states:
                ttc = self.collision_detector.predict_collision_time(self.ego_state, opp)
                min_ttc = min(min_ttc, ttc)
            
            if min_ttc < 1.0:
                reward += self.near_miss_penalty
                info["near_miss"] = True
            
            # Slipstream reward
            total_slipstream = 0.0
            for opp in self.opponent_states:
                slipstream = self.aero_interaction.calculate_slipstream(self.ego_state, opp)
                total_slipstream += slipstream
            
            if total_slipstream > 0:
                reward += total_slipstream * self.slipstream_reward_factor
                info["slipstream"] = total_slipstream
            
            # Wake penalty
            total_wake = 0.0
            for opp in self.opponent_states:
                wake = self.aero_interaction.calculate_wake_effect(self.ego_state, opp)
                total_wake += wake
            
            if total_wake > 0:
                reward -= total_wake * 0.5
                info["wake_penalty"] = total_wake
            
            # Overtake reward
            current_opponents_ahead = sum(
                1 for opp in self.opponent_states if opp.x > self.ego_state.x
            )
            overtakes = self.previous_opponent_ahead_count - current_opponents_ahead
            
            if overtakes > 0:
                reward += overtakes * self.overtake_reward
                info["overtakes"] = overtakes
            
            self.previous_opponent_ahead_count = current_opponents_ahead
        
        # NEW: Component stress penalty (weighted for curriculum learning)
        stress_penalty = self._calculate_stress_penalty() * self.stress_penalty_weight
        reward += stress_penalty
        info["stress_penalty"] = stress_penalty
        
        # NEW: Component failure penalty (weighted for curriculum learning)
        failure_penalty = self._calculate_failure_penalty() * self.failure_penalty_weight
        reward += failure_penalty
        info["failure_penalty"] = failure_penalty
        
        # Check if failure occurred (for termination)
        if failure_penalty <= -50.0:
            info["component_failure"] = True
        
        # Reward breakdown for analysis
        info["reward_breakdown"] = {
            "progress": progress,
            "speed_bonus": 0.0,  # Could add explicit speed bonus
            "stress_penalty": stress_penalty,
            "failure_penalty": failure_penalty,
        }
        
        return reward, info
    
    # NEW: Component Health Helper Methods
    
    def _get_health_observations(self) -> np.ndarray:
        """
        Get component health observations (4 dimensions).
        
        Returns normalized health values in [0, 1] range.
        """
        health_obs = np.zeros(4, dtype=np.float32)
        
        health_obs[0] = self.component_health['mgu_k'].state_of_health / 100.0
        health_obs[1] = self.component_health['battery'].capacity_percentage / 100.0
        health_obs[2] = self.component_health['aero'].actuator_health / 100.0
        health_obs[3] = self.component_health['ice'].engine_health / 100.0
        
        return health_obs
    
    def _update_components_from_action(self, action: np.ndarray, dt: float):
        """
        Update component health based on action taken.
        
        Args:
            action: [throttle/brake, steering]
            dt: Time step
        """
        throttle_brake, steering = action
        
        # Calculate power output (0-1 scale)
        if throttle_brake > 0:
            power_factor = throttle_brake  # 0-1
        else:
            power_factor = 0.0  # Braking doesn't use MGU-K power
        
        # Update MGU-K (electrical power deployment)
        mgu_power = power_factor * 350.0  # Scale to 350kW max (2026 spec)
        mgu_temp = 100.0 + (power_factor * 60.0)  # 100-160°C range
        
        self.component_health['mgu_k'].update(
            power_output=mgu_power,
            temperature=mgu_temp,
            dt=dt
        )
        
        # Update Battery (discharge during acceleration)
        battery_temp = 70.0 + (power_factor * 25.0)  # 70-95°C range
        battery_discharge = power_factor * 100.0  # 0-100kW discharge rate
        
        self.component_health['battery'].update(
            temperature=battery_temp,
            charge_rate=0.0,  # Not charging during race
            discharge_rate=battery_discharge,
            dt=dt
        )
        
        # Update Aero (occasional DRS/mode switches)
        # Assume switching happens probabilistically based on speed
        speed = self.ego_state.vx
        if speed > 70.0 and self.np_random.rand() < 0.05:  # 5% chance per step at high speed
            aero_load = (speed / 100.0) ** 2 * 2000.0  # Aero load increases with speed²
            self.component_health['aero'].record_actuation(
                speed=speed,
                aero_load=aero_load
            )
        self.component_health['aero'].update(dt=dt)
        
        # Update ICE (engine)
        # RPM scales with speed and throttle
        rpm = 6000 + (speed / 100.0) * 6000  # 6000-12000 RPM range
        torque = power_factor * 300.0  # 0-300 N·m
        
        self.component_health['ice'].update(
            rpm=rpm,
            torque=torque,
            fuel_mix='normal',
            dt=dt
        )
        
        # Calculate current stress levels for reward calculation
        self._calculate_current_stress(power_factor, speed)
    
    def _calculate_current_stress(self, power_factor: float, speed: float):
        """
        Calculate current component stress levels.
        
        Stress values in [0, 1] range where 1 = maximum stress.
        """
        # MGU-K stress (power + temperature)
        mgu_health = self.component_health['mgu_k'].state_of_health
        mgu_stress = power_factor * (1.0 - mgu_health / 100.0) * 0.5  # Higher stress when degraded
        
        # Battery stress (discharge rate + temperature)
        battery_capacity = self.component_health['battery'].capacity_percentage
        battery_stress = power_factor * (1.0 - battery_capacity / 100.0) * 0.3
        
        # Aero stress (actuation frequency - tracked internally)
        aero_stress = min(self.component_health['aero'].hydraulic_stress / 10.0, 1.0)
        
        # ICE stress (RPM + torque)
        ice_stress = (speed / 100.0) * power_factor
        
        self.current_stress = {
            'mgu_k': float(mgu_stress),
            'battery': float(battery_stress),
            'aero': float(aero_stress),
            'ice': float(ice_stress),
        }
    
    def _calculate_stress_penalty(self) -> float:
        """
        Calculate stress penalty based on current component stress and health.
        
        Returns:
            Negative penalty value (0 to -1.0)
        """
        total_penalty = 0.0
        
        # MGU-K stress
        mgu_health = self.component_health['mgu_k'].state_of_health
        if mgu_health < 80:
            # Penalize high stress on degraded MGU-K
            mgu_penalty = self.current_stress['mgu_k'] * 0.2 * (100 - mgu_health) / 100
            total_penalty -= mgu_penalty
        
        # Battery stress
        battery_health = self.component_health['battery'].capacity_percentage
        if battery_health < 90:
            battery_penalty = self.current_stress['battery'] * 0.1
            total_penalty -= battery_penalty
        
        # Aero stress (high hydraulic stress)
        if self.current_stress['aero'] > 0.5:
            total_penalty -= 0.1
        
        # ICE stress (high RPM)
        if self.current_stress['ice'] > 0.8:
            total_penalty -= 0.15
        
        return float(total_penalty)
    
    def _calculate_failure_penalty(self) -> float:
        """
        Calculate penalty for component failure (race-ending).
        
        Returns:
            Massive penalty if any component failed, 0 otherwise
        """
        # Check for component health reaching 0
        for comp_name, component in self.component_health.items():
            health = component.get_health_percentage()
            if health <= 0.0:
                return -100.0  # DNF penalty
        
        # Check for catastrophic aero failure
        stuck_prob = self.component_health['aero'].check_stuck_wing_probability()
        if stuck_prob > 0.5:  # High risk of stuck wing
            return -50.0  # Severe penalty
        
        return 0.0


__all__ = ["MultiAgentF1Env"]
