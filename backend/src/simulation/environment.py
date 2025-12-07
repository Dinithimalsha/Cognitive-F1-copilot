"""
F1 2026 Gymnasium Environment.

Production-grade RL environment implementing F1 2026 regulations with:
- High-fidelity physics (100Hz Semi-Implicit Euler)
- Normalized observation space (Z-score with running statistics)
- Multi-objective reward function (speed + efficiency + safety)
- Full Gymnasium API compliance

Observation Space: Box(64,) continuous, normalized [-5, 5]
Action Space: Box(5,) continuous, [-1, 1]
  - [0]: Steering angle
  - [1]: Throttle
  - [2]: Brake
  - [3]: Aero mode (X/Z)
  - [4]: Energy deploy request

References:
- Gymnasium API: https://gymnasium.farama.org/api/env/
- FIA 2026 Technical Regulations
"""

import numpy as np
import numpy.typing as npt
from typing import Optional, Tuple,Dict, Any
import gymnasium as gym
from gymnasium import spaces

from .models import VehicleConfig, VehicleState, ControlInputs, AeroMode, TireCompound
from .physics_engine import PhysicsEngine
from .track import Track, ProceduralTrackGenerator
from .normalizer import RunningNormalizer


class F1Environment2026(gym.Env):
    """
    High-fidelity F1 2026 simulation environment for reinforcement learning.
    
    Implements full Gymnasium API with:
    - reset(seed, options) → (obs, info)
    - step(action) → (obs, reward, terminated, truncated, info)
    - render() → optional visualization
    """
    
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 30,
    }
    
    def __init__(
        self,
        config: Optional[VehicleConfig] = None,
        track: Optional[Track] = None,
        dt: float = 0.01,
        max_episode_steps: int = 9000,  # 90 seconds @ 100Hz
        render_mode: Optional[str] = None,
        normalize_observations: bool = True,
    ):
        """
        Initialize F1 environment.
        
        Args:
            config: Vehicle configuration (default if None)
            track: Track model (procedural circle if None)
            dt: Physics timestep (0.01s = 100Hz)
            max_episode_steps: Max steps per episode
            render_mode: "human" or "rgb_array"
            normalize_observations: Whether to normalize observations
        """
        super().__init__()
        
        self.config = config or VehicleConfig()
        self.track = track or ProceduralTrackGenerator.generate_circular_track()
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode
        self.normalize_observations = normalize_observations
        
        # Physics engine
        self.engine = PhysicsEngine(self.config, self.track, dt)
        
        # Observation normalizer
        if normalize_observations:
            # Phase 19.5: Expanded observation space with lookahead
            self.normalizer = RunningNormalizer(shape=(76,), clip_range=5.0)
        else:
            self.normalizer = None
        
        # Phase 19.5: Lookahead configuration
        self.lookahead_distances = [10, 20, 50, 100, 150, 200]  # meters ahead
        
        # Define spaces
        # Original: 64 dims
        # Phase 19.5: +12 dims (6 lookahead points x 2 coords = 12)
        obs_dim = 76
        self.observation_space = spaces.Box(
            low=-5.0 if normalize_observations else -np.inf,
            high=5.0 if normalize_observations else np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32
        )
        
        # State
        self.state: Optional[VehicleState] = None
        self.episode_step = 0
        self.episode_reward = 0.0
        self.last_distance = 0.0
        self.track_limit_violations = 0
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[npt.NDArray, Dict[str, Any]]:
        """
        Reset environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional reset options (e.g., starting position)
            
        Returns:
            Tuple of (initial_observation, info_dict)
        """
        # CRITICAL: Call super().reset() first to initialize self.np_random
        super().reset(seed=seed)
        
        # Initialize vehicle state
        self.state = VehicleState()
        self.state.tire_compound = TireCompound.SOFT
        self.state.tire_temperature = np.full(4, 85.0)  # Start slightly cold
        self.state.battery_soc = 1.0  # Full battery
        self.state.rpm = 11_000.0
        self.state.gear = 3
        
        # Set position to track start (offset to avoid loop boundary issues)
        start_pose = self.track.get_point_at_distance(10.0)
        self.state.position = start_pose.position.copy()
        self.state.heading = start_pose.heading
        self.state.distance_along_track = 10.0
        self.state.lateral_offset = 0.0
        
        # Align velocity with track heading
        speed = 20.0
        self.state.velocity = np.array([
            speed * np.cos(start_pose.heading),
            speed * np.sin(start_pose.heading),
            0.0
        ])
        
        # Reset episode tracking
        self.episode_step = 0
        self.episode_reward = 0.0
        self.last_distance = 10.0
        self.track_limit_violations = 0
        
        # Get initial observation
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info
    
    def step(
        self,
        action: npt.NDArray
    ) -> Tuple[npt.NDArray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one timestep.
        
        Args:
            action: [steering, throttle, brake, aero_mode, energy_deploy]
                   All values in [-1, 1], will be denormalized internally
                   
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        # Validate action
        if not isinstance(action, np.ndarray):
            action = np.array(action)
        
        if action.shape != (5,):
            raise ValueError(f"Action must have shape (5,), got {action.shape}")
        
        if not np.all(np.isfinite(action)):
            raise ValueError("Action contains non-finite values")
        
        # Denormalize actions
        controls = self._action_to_controls(action)
        
        # Physics step
        self.engine.step(self.state, controls, distance_to_car_ahead=float('inf'))
        
        # Check termination conditions
        terminated, truncated, info = self._check_termination()
        
        # Calculate reward
        reward = self._calculate_reward(controls, terminated)
        
        # Update tracking
        self.episode_step += 1
        self.episode_reward += reward
        self.last_distance = self.state.distance_along_track
        
        # Get observation
        obs = self._get_obs()
        
        # Add metrics to info
        info.update({
            'episode_step': self.episode_step,
            'episode_reward': self.episode_reward,
            'velocity': np.linalg.norm(self.state.velocity),
            'battery_soc': self.state.battery_soc,
        })
        
        return obs, reward, terminated, truncated, info
    
    def _action_to_controls(self, action: npt.NDArray) -> ControlInputs:
        """
        Convert normalized action to ControlInputs.
        
        Args:
            action: Normalized actions in [-1, 1]
            
        Returns:
            ControlInputs with denormalized values
        """
        # Steering: [-1, 1] → [-max_steering, +max_steering] radians
        steering = action[0] * np.deg2rad(30.0)  # ±30 degrees
        
        # Throttle: [-1, 1] → [0, 1]
        throttle = (action[1] + 1.0) / 2.0
        throttle = np.clip(throttle, 0.0, 1.0)
        
        # Brake: [-1, 1] → [0, 1]
        brake = (action[2] + 1.0) / 2.0
        brake = np.clip(brake, 0.0, 1.0)
        
        # Aero mode: positive = X-Mode, negative = Z-Mode
        aero_mode = AeroMode.X_MODE if action[3] > 0 else AeroMode.Z_MODE
        
        # Energy deploy: [-1, 1] → [0, 1]
        energy_deploy = (action[4] + 1.0) / 2.0
        energy_deploy = np.clip(energy_deploy, 0.0, 1.0)
        
        return ControlInputs(
            steering=steering,
            throttle=throttle,
            brake=brake,
            requested_aero_mode=aero_mode,
            energy_deploy_request=energy_deploy
        )
    
    def _get_obs(self) -> npt.NDArray:
        """
        Build observation vector from current state.
        
        **Phase 19.5**: Now includes ego-centric lookahead (virtual LIDAR).
        
        Returns:
            76-dimensional observation (64 base + 12 lookahead, normalized if enabled)
        """
        s = self.state
        
        obs = np.array([
            # Vehicle dynamics (10)
            s.velocity[0], s.velocity[1], s.velocity[2],
            s.yaw_rate,
            s.position[0], s.position[1],
            s.heading,
            s.distance_along_track,
            float(s.lap_number),
            s.current_lap_time,
            
            # Powertrain (8)
            s.ice_power,
            s.mgu_k_power,
            s.battery_soc,
            s.energy_deployed_this_lap,
            s.rpm,
            float(s.gear),
            0.0,  # throttle (from controls, not stored in state)
            0.0,  # brake
            
            # Aero (6)
            1.0 if s.aero_mode == AeroMode.X_MODE else 0.0,
            0.0,  # df_front (calculated in physics step, not stored)
            0.0,  # df_rear
            0.0,  # drag
            1.0 if s.aero_mode_switch_cooldown <= 0 else 0.0,
            s.aero_mode_switch_cooldown,
            
            # Tires (16)
            float(list(TireCompound).index(s.tire_compound)),  # 0-4 index
            0.0,  # tire age (not tracked yet)
            s.tire_temperature[0], s.tire_temperature[1],
            s.tire_temperature[2], s.tire_temperature[3],
            s.tire_wear[0], s.tire_wear[1],
            s.tire_wear[2], s.tire_wear[3],
            1.0, 1.0, 1.0, 1.0,  # grip levels (would be calculated)
            0.0,  # graining
            0.0,  # blistering
            
            # Track (6)
            0.0,  # distance to next corner
            0.0,  # corner radius
            0.0,  # elevation
            0.0,  # banking
            1.0,  # grip level
            25.0,  # ambient temp
            
            # Racing (8)
            1000.0,  # distance ahead (large value if no car)
            0.0,  # rel speed ahead
            1000.0,  # distance behind (large value if no car)
            0.0,  # rel speed behind
            0.0,  # manual override active
            0.0,  # DRS available
            1.0,  # fuel (full)
            0,  # laps remaining
            
            # Performance (10)
            0.0,  # lap time delta
            0.0, 0.0, 0.0,  # sector times
            0.0,  # last lap time
            0.0,  # best lap time
            np.linalg.norm(s.velocity[:2]),  # speed
            0.0,  # g_lat
            0.0,  # g_lon
            0.0,  # slip angle
        ], dtype=np.float64)
        
        # === PHASE 19.5: EGO-CENTRIC LOOKAHEAD (Virtual LIDAR) ===
        # This gives the AI "eyes" to see upcoming track geometry
        lookahead_obs = []
        
        # Car's current orientation (yaw)
        cos_yaw = np.cos(-s.heading)
        sin_yaw = np.sin(-s.heading)
        
        for dist in self.lookahead_distances:
            # Query track centerline at (current_distance + lookahead_distance)
            future_s = s.distance_along_track + dist
            future_point = self.track.get_point_at_distance(future_s)
            
            # Vector from car to future point (global frame)
            dx = future_point.position[0] - s.position[0]
            dy = future_point.position[1] - s.position[1]
            
            # Transform to car's local frame (ego-centric)
            # local_x = forward distance, local_y = lateral offset
            local_x = dx * cos_yaw - dy * sin_yaw
            local_y = dx * sin_yaw + dy * cos_yaw
            
            # Normalize by lookahead distance
            # local_x/dist ≈ 1.0 for straight track
            # local_y/dist indicates curvature (sharp turn = high value)
            lookahead_obs.append(local_x / dist)
            lookahead_obs.append(local_y / dist)
        
        # Concatenate base observation + lookahead
        full_obs = np.concatenate([obs, np.array(lookahead_obs, dtype=np.float64)])
        
        assert full_obs.shape == (76,), f"Observation shape mismatch: {full_obs.shape}"
        
        # Normalize if enabled
        if self.normalizer is not None:
            self.normalizer.update(full_obs)
            full_obs = self.normalizer.normalize(full_obs)
        
        return full_obs.astype(np.float32)
    
    def _calculate_reward(self, controls: ControlInputs, terminated: bool) -> float:
        """
        Multi-objective reward function (2026 F1 Regulations).
        
        **Phase 19 Update**: Leverages Phase 18 physics (traction limits, realistic RPM/Gear).
        
        Rewards:
        - Velocity progress along track centerline (PRIMARY)
        - Smart energy deployment (MGU-K strategy)
        - Traction management (no wheelspin)
        
        Penalties:
        - Track limits violations (FIA-style accumulation)
        - Wheelspin/traction loss (Phase 18 physics enforcement)
        - Unused battery (encourages deployment)
        - Inefficient energy use
        
        Args:
            controls: Current control inputs
            terminated: Whether episode ended
            
        Returns:
            Scalar reward
        """
        s = self.state
        
        # 1. Progress reward (primary objective)
        delta_distance = s.distance_along_track - self.last_distance
        
        # Handle wrap-around (both directions)
        half_length = self.track.total_length / 2.0
        if delta_distance < -half_length:
            delta_distance += self.track.total_length
        elif delta_distance > half_length:
            delta_distance -= self.track.total_length
        
        # Velocity progress (reward going fast in the right direction)
        velocity_mag = np.linalg.norm(s.velocity[:2])
        progress_reward = 10.0 * (delta_distance / self.dt)  # Normalize by dt
        
        # 2. Speed maintenance (secondary)
        target_speed = 70.0  # m/s (~250 km/h)
        speed_reward = -0.1 * abs(velocity_mag - target_speed) / target_speed
        
        # 3. Energy Strategy (2026 Regulation: 8.5 MJ deployment per lap)
        energy_efficiency = 0.0
        
        # Reward deploying energy when beneficial (high speed exit, straights)
        if s.mgu_k_power > 0 and velocity_mag > 50.0:
            energy_efficiency += 0.5
        
        # Small penalty for unused battery (encourage deployment, but not wasteful)
        # This simulates real F1 strategy: "Use it or lose it"
        if s.battery_soc > 0.95:  # Battery nearly full
            energy_efficiency -= 0.001 * s.battery_soc
        
        # 4. Traction Management (NEW - Phase 18 Integration)
        # The physics engine now enforces traction limits.
        # Penalize the agent if it causes wheelspin (detectable from tire slip)
        # For now, approximate from throttle applied vs. speed gain
        # TODO: Add explicit slip_ratio tracking in PhysicsEngine
        wheelspin_penalty = 0.0
        if controls.throttle > 0.8 and velocity_mag < 20.0:
            # High throttle at low speed = likely wheelspin
            wheelspin_penalty = -1.0
        
        # 5. Tire conservation
        tire_conservation = -0.1 * np.mean(s.tire_wear)
        
        # 6. Penalties
        penalties = 0.0
        
        # Track limits (FIA 2026: stricter enforcement)
        # Increased from -10 to -50 to encourage learning racing line
        if abs(s.lateral_offset) > 5.0:  # 5m off centerline
            penalties -= 50.0
            self.track_limit_violations += 1
        
        # Termination penalties
        if terminated:
            if self.track_limit_violations >= 4:
                penalties -= 200.0  # Major penalty for DQ (increased from -100)
            else:
                # Completing lap bonus
                penalties += 50.0
        
        # Total reward
        reward = (
            progress_reward +
            speed_reward +
            energy_efficiency +
            wheelspin_penalty +  # NEW
            tire_conservation +
            penalties
        )
        
        return reward
    
    def _check_termination(self) -> Tuple[bool, bool, Dict[str, Any]]:
        """
        Check if episode should end.
        
        Returns:
            Tuple of (terminated, truncated, info)
        """
        info = {}
        
        # Terminated (episode counts as complete)
        terminated = False
        
        # Lap complete
        if self.state.distance_along_track > self.track.total_length * 0.99:
            terminated = True
            info['termination_reason'] = 'lap_complete'
        
        # Too many track limit violations (FIA rule: 4 violations = black flag)
        if self.track_limit_violations >= 4:
            terminated = True
            info['termination_reason'] = 'track_limits_dq'
        
        # Truncated (episode doesn't count, external reason)
        truncated = False
        
        # Time limit
        if self.episode_step >= self.max_episode_steps:
            truncated = True
            info['truncation_reason'] = 'time_limit'
        
        # Numerical instability
        if not np.all(np.isfinite(self.state.velocity)):
            truncated = True
            info['truncation_reason'] = 'numerical_instability'
        
        return terminated, truncated, info
    
    def _get_info(self) -> Dict[str, Any]:
        """
        Get auxiliary information for logging/debugging.
        
        Returns:
            Info dictionary
        """
        return {
            'lap_number': self.state.lap_number,
            'lap_time': self.state.current_lap_time,
            'distance': self.state.distance_along_track,
            'battery_soc': self.state.battery_soc,
            'track_violations': self.track_limit_violations,
        }
    
    def render(self):
        """Render environment (optional, not implemented)."""
        if self.render_mode == "human":
            print(f"Step: {self.episode_step}, "
                  f"Speed: {np.linalg.norm(self.state.velocity):.1f} m/s, "
                  f"Distance: {self.state.distance_along_track:.1f} m")
        return None
