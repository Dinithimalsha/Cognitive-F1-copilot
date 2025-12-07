"""
Simulation Service Wrapper.

Wraps the F1 Environment in an async service that publishes telemetry
and executes control actions received via the Event Bus.
"""

import asyncio
import logging
import time
import numpy as np
from typing import Optional, Dict, Any

from src.integration.event_bus import EventBus, EventTopic, Event
from src.simulation.environment import F1Environment2026
from src.cost_cap.decorators import track_compute_time
from src.brain.agent_manager import agent_manager
from src.brain.neural_perception import create_ai_perception_payload

# Phase 25: Trajectory Optimizer & Overtake Estimator
from src.brain.trajectory_optimizer import TrajectoryOptimizer
from src.foresight.overtake_probability import OvertakeProbabilityEstimator, TrackConfig

# Phase 26: Pit Strategist & Tire Model
from src.simulation.tire_model import TireModel
from src.strategy.pit_strategist import PitStrategist

logger = logging.getLogger(__name__)

class SimulationService:
    """
    Async wrapper for the F1 Physics Simulation.
    """
    
    def __init__(self, event_bus: EventBus):
        self.bus = event_bus
        self.env: Optional[F1Environment2026] = None
        self._running = False
        self._current_action = [0.0, 0.0] # [steering, throttle/brake]
        self._loop_task: Optional[asyncio.Task] = None
        self._demo_mode = True  # DEMO: Enable autopilot for testing
        self._demo_time = 0.0
        
        self.trajectory_optimizer: Optional[TrajectoryOptimizer] = None
        self.overtake_estimator: Optional[OvertakeProbabilityEstimator] = None
        self.tire_model: Optional[TireModel] = None
        self.pit_strategist: Optional[PitStrategist] = None
        self.last_strategy_update = 0.0

    async def start(self):
        """Initialize environment and start simulation loop."""
        logger.info("Starting Simulation Service...")
        
        # Initialize Physics Engine
        self.env = F1Environment2026(render_mode=None)
        self.env.reset()
        
        # Initialize Phase 25 Components
        self.trajectory_optimizer = TrajectoryOptimizer(self.env.track)
        
        track_config = TrackConfig(
            track_name="default",
            drs_zones=2,
            drs_speed_advantage=15.0,
            drs_zone_length=600.0,
            main_straight_length=1000.0,
            corner_difficulty=0.5
        )
        self.overtake_estimator = OvertakeProbabilityEstimator(track_config)
        
        # Initialize Phase 26 Components
        self.tire_model = TireModel("SOFT") # Start on Softs
        self.pit_strategist = PitStrategist(total_laps=50)
        
        # Subscribe to control actions
        self.bus.subscribe(EventTopic.CONTROL_ACTION, self._handle_control_action)
        self.bus.subscribe(EventTopic.SESSION_CONTROL, self._handle_session_control)
        
        self._running = True
        self._loop_task = asyncio.create_task(self._simulation_loop())
        logger.info("Simulation Service started")

    # ... (stop, handle_control_action, handle_session_control remain same)

    @track_compute_time
    def _step_physics(self):
        """Synchronous physics step (wrapped for cost tracking)."""
        if not self.env:
            return None, {}, False, False, {}
            
        # ... (Demo mode logic remains same)
        
        # Update Tire Model (Phase 26)
        if self.tire_model:
            speed_kmh = np.linalg.norm(self.env.state.velocity) * 3.6
            # Estimate load from G-force (simplified)
            # Estimate load from G-force (simplified)
            # lateral_g = v^2 * curvature / 9.81
            current_curvature = self.env.track.get_point_at_distance(self.env.state.distance_along_track).curvature
            lat_g = (self.env.state.velocity[0]**2 + self.env.state.velocity[1]**2) * abs(current_curvature) / 9.81
            load = min(1.0, lat_g / 5.0) # Normalize 5G = 1.0
            
            self.tire_model.step(dt=1.0/60.0, speed_kmh=speed_kmh, load=load)
            
            # Update env state with tire data for telemetry
            # We override the simple env tire model with our advanced one
            # Ideally, we'd inject this back into the env physics, but for now we just visualize it
            pass

        # ... (Action mapping and env.step remain same)
        
        return self.env.step(action)

    async def _simulation_loop(self):
        """Main physics loop (target 60Hz)."""
        target_dt = 1.0 / 60.0
        
        while self._running:
            start_time = time.time()
            
            # 1. Step Physics
            obs, reward, terminated, truncated, info = self._step_physics()
            
            # 2. Publish Telemetry
            state = self.env.state
            
            # ... (Throttle/Brake calc)
            
            # Phase 26: Strategy Update (Low Frequency: 0.2Hz)
            current_time = time.time()
            strategy_data = []
            if self.pit_strategist and self.tire_model and (current_time - self.last_strategy_update > 5.0):
                self.last_strategy_update = current_time
                logger.info(f"Running Strategy Update. Lap={state.lap_number} Wear={self.tire_model.wear:.3f}")
                strategies = self.pit_strategist.solve_strategy(
                    current_lap=int(state.lap_number),
                    current_compound=self.tire_model.compound.name,
                    current_wear=self.tire_model.wear
                )
                logger.info(f"Strategy Solved: {len(strategies)} options found.")
                
                # Convert to dict for JSON
                strategy_data = [
                    {
                        "start_compound": s.start_compound,
                        "pit_lap": s.pit_lap,
                        "next_compound": s.next_compound,
                        "total_time": s.total_race_time,
                        "stops": s.stops
                    }
                    for s in strategies
                ]
                # Store in env for persistence/telemetry if needed, or just send now
                self.env.strategy_data = strategy_data

            # ... (Phase 25 Optimal Line logic)

            # Phase 24/25/26 Telemetry Payload
            ai_perception = create_ai_perception_payload(
                env=self.env,
                state=state,
                current_reward=reward,
                model_stage=agent_manager.current_stage
            )
            
            # Add Strategy Data to AI Perception (or separate field)
            # Let's add it to ai_perception for now as "strategy"
            if hasattr(self.env, 'strategy_data'):
                ai_perception['strategy'] = self.env.strategy_data
                
            # Add Tire Data
            if self.tire_model:
                tire_state = self.tire_model.get_state()
                ai_perception['tire_model'] = tire_state

            # Telemetry data
            telemetry_data = {
                # ... (Standard fields)
                "tires": {
                    "fl": self.tire_model.temperature if self.tire_model else 85.0,
                    "fr": self.tire_model.temperature if self.tire_model else 85.0,
                    "rl": self.tire_model.temperature if self.tire_model else 85.0,
                    "rr": self.tire_model.temperature if self.tire_model else 85.0,
                },
                "ai_perception": ai_perception,
                "observation": obs.tolist()
            }

    async def stop(self):
        """Stop simulation loop."""
        self._running = False
        if self._loop_task:
            await self._loop_task
        if self.env:
            self.env.close()
        logger.info("Simulation Service stopped")

    async def _handle_control_action(self, event: Event):
        """Update current control action from event payload."""
        payload = event.payload
        # Expecting {'action': [steering, throttle]}
        if 'action' in payload:
            self._current_action = payload['action']

    async def _handle_session_control(self, event: Event):
        """Handle session commands (reset, etc)."""
        command = event.payload.get('command')
        if command == 'reset':
            if self.env:
                self.env.reset()
                logger.info("Simulation reset")

    @track_compute_time
    def _step_physics(self):
        """Synchronous physics step (wrapped for cost tracking)."""
        if not self.env:
            return None, {}, False, False, {}
            
        # Execute step
        # Action space: [steering, throttle, brake, drs, ers]
        # Mapping simplified input [steering, throttle_brake] to full action
        # This mapping logic should match what the Brain produces
        
        # DEMO MODE: Autopilot for telemetry testing
        # This provides realistic driving inputs when Brain is not trained
        if self._demo_mode:
            self._demo_time += 1.0 / 60.0  # 60Hz loop
            
            # Simple racing line simulation
            # Accelerate for 5s, coast for 2s, brake for 2s, repeat
            cycle_time = self._demo_time % 9.0
            
            if cycle_time < 5.0:
                # Acceleration phase
                steering = 0.0
                accel = 0.8  # 80% throttle
            elif cycle_time < 7.0:
                # Coasting phase
                steering = 0.0
                accel = 0.3  # Light throttle
            else:
                # Braking phase
                steering = 0.0
                accel = -0.6  # 60% brake
            
            # Override current action with demo inputs
            self._current_action = [steering, accel]
        
        # Map current action to controls
        steering = self._current_action[0]
        accel = self._current_action[1]
        
        throttle = max(0.0, accel)
        brake = max(0.0, -accel)
        
        # Auto-DRS logic for testing/demo
        # If speed > 200 km/h and throttle > 0.9, activate DRS (X-Mode)
        speed_kmh = np.linalg.norm(self.env.state.velocity) * 3.6
        drs_input = 1.0 if (speed_kmh > 200 and throttle > 0.9) else -1.0
        
        # Auto-ERS logic (Deploy when full throttle)
        ers_input = 1.0 if throttle > 0.9 else 0.0
        
        # Full action vector
        # Env expects [-1, 1] for all inputs
        # Map [0, 1] -> [-1, 1] for throttle, brake, ers
        env_throttle = throttle * 2.0 - 1.0
        env_brake = brake * 2.0 - 1.0
        env_ers = ers_input * 2.0 - 1.0
        
        action = [steering, env_throttle, env_brake, drs_input, env_ers] # Auto-DRS/ERS enabled
        
        # DEBUG LOGGING
        if self.env and self.env.episode_step % 60 == 0:
            speed = np.linalg.norm(self.env.state.velocity) * 3.6
            logger.info(f"DEMO={self._demo_mode} Step={self.env.episode_step} Action={action} Speed={speed:.1f}")
        
        return self.env.step(action)

    async def _simulation_loop(self):
        """Main physics loop (target 60Hz)."""
        target_dt = 1.0 / 60.0
        
        while self._running:
            start_time = time.time()
            
            # 1. Step Physics
            obs, reward, terminated, truncated, info = self._step_physics()
            
            # 2. Publish Telemetry
            # Extract rich telemetry directly from environment state
            state = self.env.state
            
            # Calculate throttle/brake from current action
            accel = self._current_action[1]
            throttle = max(0.0, accel)
            brake = max(0.0, -accel)

            # PHASE 25: Update Optimal Line Window
            # Get window of optimal points around current position
            if self.trajectory_optimizer:
                current_s = state.distance_along_track
                optimal_window = []
                
                # Pre-calculate rotation terms
                cos_h = np.cos(state.heading)
                sin_h = np.sin(state.heading)
                
                # Sample points every 5m (finer resolution)
                for i in range(0, 20): # Look ahead 100m
                    sample_s = (current_s + i * 5.0) % self.env.track.total_length
                    pt = self.trajectory_optimizer.get_optimal_point(sample_s)
                    
                    # Transform to local frame
                    dx = pt['x'] - state.position[0]
                    dy = pt['y'] - state.position[1]
                    
                    # Rot(-heading) * [dx, dy]
                    local_x = dx * cos_h + dy * sin_h
                    local_y = -dx * sin_h + dy * cos_h
                    
                    optimal_window.append({
                        "s": pt['s'],
                        "x": float(local_x), # Forward distance
                        "y": float(local_y), # Lateral offset
                        "velocity": pt['velocity'],
                        "braking_zone": pt['braking_zone']
                    })
                
                # Inject into env for neural_perception extraction
                self.env.optimal_line_window = optimal_window

            # PHASE 25: Overtake Probability Estimation
            if self.overtake_estimator and self.trajectory_optimizer:
                current_s = state.distance_along_track
                optimal_pt = self.trajectory_optimizer.get_optimal_point(current_s)
                optimal_speed_kmh = optimal_pt['velocity']
                current_speed_kmh = np.linalg.norm(state.velocity) * 3.6
                
                # Speed delta: Are we faster than the optimal line?
                rival_speed_kmh = optimal_speed_kmh * 0.95
                speed_delta = current_speed_kmh - rival_speed_kmh
                
                # Gap: Simulate closing the gap
                gap_seconds = 1.5 - 0.5 * np.sin(time.time() * 0.2) 
                
                # Estimate probability
                prob_data = self.overtake_estimator.estimate(
                    speed_delta=speed_delta,
                    gap_seconds=gap_seconds,
                    drs_active=(state.aero_mode == "X_MODE"),
                    corner_proximity=abs(self.env.track.get_point_at_distance(state.distance_along_track).curvature) * 10.0,
                    tire_delta=0.1,
                    our_speed=current_speed_kmh
                )
                
                self.env.overtake_probability = prob_data['probability']
                self.env.overtake_zones = []

            # PHASE 24: Neural Perception Data
            ai_perception = create_ai_perception_payload(
                env=self.env,
                state=state,
                current_reward=reward,
                model_stage=agent_manager.current_stage
            )
            
            # PHASE 26: Strategy Update (Low Frequency: every 5 seconds)
            current_time = time.time()
            if self.pit_strategist and self.tire_model and (current_time - self.last_strategy_update > 5.0):
                self.last_strategy_update = current_time
                logger.info(f"Running Strategy Update. Lap={state.lap_number} Wear={self.tire_model.wear:.3f}")
                strategies = self.pit_strategist.solve_strategy(
                    current_lap=int(state.lap_number),
                    current_compound=self.tire_model.compound.name,
                    current_wear=self.tire_model.wear
                )
                logger.info(f"Strategy Solved: {len(strategies)} options found.")
                
                # Store in env for persistence
                self.env.strategy_data = [
                    {
                        "start_compound": s.start_compound,
                        "pit_lap": s.pit_lap,
                        "next_compound": s.next_compound,
                        "total_time": s.total_race_time,
                        "stops": s.stops
                    }
                    for s in strategies
                ]
            
            # Add Strategy and Tire Data to AI Perception
            if hasattr(self.env, 'strategy_data') and self.env.strategy_data:
                ai_perception['strategy'] = self.env.strategy_data
                
            if self.tire_model:
                ai_perception['tire_model'] = self.tire_model.get_state()
            
            # Phase 27: Race Engineer Context Update
            from src.integration.services.race_engineer import race_engineer
            
            # Dynamic Position Logic (Ghost Rival)
            # Simple logic: If we are slow, rival catches up.
            # Rival lap time = 90s (avg). If we are slower, gap decreases.
            # Gap starts at 2.0s. If Gap < 0, Position = 2.
            
            # Initialize gap if not present
            if not hasattr(self.env, 'rival_gap'):
                self.env.rival_gap = 2.0
                self.env.race_position = 1
            
            # Update gap based on sector performance (simplified)
            # If speed < 200km/h on straights, lose time
            current_speed_kmh = np.linalg.norm(state.velocity) * 3.6
            if current_speed_kmh < 100: # Slow corner or mistake
                self.env.rival_gap -= 0.01 # Lose 0.01s per tick
            else:
                self.env.rival_gap += 0.001 # Gain slightly on straights
            
            # Clamp gap
            self.env.rival_gap = max(-5.0, min(10.0, self.env.rival_gap))
            
            # Determine position
            if self.env.rival_gap < 0:
                self.env.race_position = 2
            else:
                self.env.race_position = 1

            # Telemetry data - flat structure for frontend compatibility
            telemetry_data = {
                "timestamp": time.time(),
                "speed": current_speed_kmh,
                "rpm": float(state.rpm),
                "gear": int(state.gear),
                "throttle": float(throttle),
                "brake": float(brake),
                "lap": int(state.lap_number),
                "lap_time": float(state.current_lap_time),
                "position": int(self.env.race_position), # Dynamic Position
                "gap_to_rival": float(self.env.rival_gap), # New field
                "distance": float(state.distance_along_track),
                "drs": state.aero_mode == "X_MODE", # X_MODE is Low Drag (DRS Open)
                "ers": float(state.battery_soc * 100),
                "tires": {
                    "fl": float(state.tire_temperature[0]),
                    "fr": float(state.tire_temperature[1]),
                    "rl": float(state.tire_temperature[2]),
                    "rr": float(state.tire_temperature[3]),
                },
                "weather": self.env.engine.weather.to_dict() if hasattr(self.env.engine, 'weather') else {"condition": "dry", "rain_intensity": 0.0, "track_wetness": 0.0},
                "ai_perception": ai_perception,  # PHASE 24: Glass Brain data
                "observation": obs.tolist()
            }
            
            # Update Race Engineer Context
            race_engineer.update_context(telemetry_data)
            
            # Publish High-Freq (Raw)
            await self.bus.publish(EventTopic.TELEMETRY_RAW, telemetry_data, source="simulation")
            
            # 3. Handle Termination
            if terminated or truncated:
                logger.info("Episode finished, resetting...")
                self.env.reset()
            
            # 4. Maintain Frame Rate
            elapsed = time.time() - start_time
            sleep_time = max(0.0, target_dt - elapsed)
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
