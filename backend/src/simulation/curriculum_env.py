"""
Curriculum Learning Environment for F1 2026

Implements 3-stage progressive learning:
Stage 1 (Crawl): Low speed, wide track, survival focus
Stage 2 (Walk): Medium speed, normal track, navigation  
Stage 3 (Run): Full speed, full physics, racing

Senior Engineer Implementation
"""
import numpy as np
from typing import Optional, Tuple, Dict
import gymnasium as gym

from src.simulation.environment import F1Environment2026
from src.simulation.models import VehicleState, ControlInputs


class CurriculumF1Environment(gym.Wrapper):
    """
    Curriculum learning wrapper for F1Environment2026.
    
    Progressive difficulty stages to bootstrap agent learning:
    - Stage 1: Survive (low speed, wide track)
    - Stage 2: Navigate (medium speed, turns)
    - Stage 3: Race (full performance)
    """
    
    # Stage configuration
    STAGE_CONFIG = {
        0: {  # Pre-Crawl (NEW - Easiest)
            'max_speed_kmh': 50,
            'track_width_mult': 3.0,
            'reward_weights': {
                'survival': 3.0,
                'progress': 10.0,  # High progress reward
                'speed': 0.0,
                'lap_progress': 50.0,  # Bonus for lap milestones
            }
        },
        1: {  # Crawl (ADJUSTED)
            'max_speed_kmh': 100,
            'track_width_mult': 2.0,
            'reward_weights': {
                'survival': 2.0,  # Reduced from 10.0
                'progress': 10.0,  # Increased from 1.0
                'speed': 1.0,  # Small speed incentive
                'lap_progress': 100.0,  # Strong lap completion bonus
            }
        },
        2: {  # Walk
            'max_speed_kmh': 180,
            'track_width_mult': 1.0,
            'reward_weights': {
                'survival': 1.0,  # Further reduced
                'progress': 15.0,  # High progress
                'speed': 5.0,  # Moderate speed reward
                'lap_progress': 150.0,
            }
        },
        3: {  # Run
            'max_speed_kmh': None,  # No limit
            'track_width_mult': 1.0,
            'reward_weights': {
                'survival': 0.5,  # Minimal survival weight
                'progress': 20.0,  # Maximum progress
                'speed': 10.0,  # High speed reward
                'lap_progress': 200.0,
            }
        }
    }
    
    def __init__(
        self,
        stage: int = 1,
        **env_kwargs
    ):
        """
        Initialize curriculum environment.
        
        Args:
            stage: Curriculum stage (0, 1, 2, or 3)
            **env_kwargs: Arguments for F1Environment2026
        """
        assert stage in [0, 1, 2, 3, 4], f"Stage must be 0-4, got {stage}"
        
        self.stage = stage
        self.config = self.STAGE_CONFIG.get(stage, self.STAGE_CONFIG[1])
        
        # PHASE 23: Use progressive track geometry instead of always circular
        from src.simulation.progressive_tracks import ProgressiveTrackGenerator
        track = ProgressiveTrackGenerator.get_track_for_stage(min(stage, 4))
        
        # Create base environment with appropriate track
        base_env = F1Environment2026(track=track, **env_kwargs)
        super().__init__(base_env)
        
        # Stage-specific constraints
        self.max_speed_ms = (
            self.config['max_speed_kmh'] / 3.6 
            if self.config['max_speed_kmh'] 
            else None
        )
        self.track_width_mult = self.config['track_width_mult']
        
        # Lap progress tracking for milestone bonuses
        self.last_lap_progress = 0.0
        self.lap_milestones_reached = set()
        
        track_type = ["straight", "gentle curve", "moderate curve", "tight curve", "circular"][min(stage, 4)]
        print(f"\n🎓 Curriculum Stage {stage} Initialized:")
        print(f"   Track: {track_type} ({track.total_length:.0f}m)")
        print(f"   Max Speed: {self.config['max_speed_kmh'] or 'Unlimited'} km/h")
        print(f"   Track Width: {self.track_width_mult}x")
        print(f"   Reward Weights: {self.config['reward_weights']}\n")
    
    def reset(self, **kwargs):
        """Reset environment with stage-specific initialization."""
        obs, info = self.env.reset(**kwargs)
        
        # Reset lap progress tracking
        self.last_lap_progress = 0.0
        self.lap_milestones_reached = set()
        
        # Stage-specific initialization
        if self.stage == 0:
            # Pre-Crawl: Start very slow
            self.env.state.velocity *= 0.3
        elif self.stage == 1:
            # Crawl: Start slow
            self.env.state.velocity *= 0.5
        
        return obs, info
    
    def step(self, action):
        """Step with curriculum modifications."""
        # 1. Modify action for stage constraints
        action_modified = self._apply_action_constraints(action)
        
        # 2. Step base environment
        obs, base_reward, done, truncated, info = self.env.step(action_modified)
        
        # 3. Compute curriculum reward
        curriculum_reward = self._compute_curriculum_reward(
            self.env.state,
            action_modified,
            base_reward,
            done
        )
        
        # 4. Check curriculum-specific termination
        curriculum_done = self._check_curriculum_done(self.env.state, done)
        
        info['base_reward'] = base_reward
        info['curriculum_reward'] = curriculum_reward
        info['stage'] = self.stage
        
        return obs, curriculum_reward, curriculum_done, truncated, info
    
    def _apply_action_constraints(self, action):
        """Apply stage-specific action constraints."""
        action = action.copy()
        
        # Cap speed by limiting throttle if near max speed
        if self.max_speed_ms:
            current_speed = np.linalg.norm(self.env.state.velocity)
            if current_speed > self.max_speed_ms * 0.95:
                # Reduce throttle, increase brake
                action[1] = min(action[1], 0.2)  # Throttle
                action[2] = max(action[2], 0.3)  # Brake
        
        return action
    
    def _compute_curriculum_reward(
        self,
        state: VehicleState,
        action,
        base_reward: float,
        done: bool
    ) -> float:
        """Compute stage-specific reward with dense shaping + lap progress bonuses."""
        weights = self.config['reward_weights']
        
        # 1. Survival Reward (reduced weight, less dominant)
        lateral_offset = state.lateral_offset if hasattr(state, 'lateral_offset') else 0.0
        effective_track_width = 10.0 * self.track_width_mult  # Base 10m, scaled
        
        on_track = abs(lateral_offset) < effective_track_width * 0.8
        survival_reward = weights['survival'] if on_track else -weights['survival'] * 3
        
        # Gradual penalty as approaching edge
        if abs(lateral_offset) > effective_track_width * 0.5:
            edge_penalty = -weights['survival'] * 2 * (abs(lateral_offset) / effective_track_width)
            survival_reward += edge_penalty
        
        # 2. Progress Reward (INCREASED - primary objective)
        velocity_mag = np.linalg.norm(state.velocity[:2])
        progress_reward = weights['progress'] * velocity_mag * 0.5  # Increased scale
        
        # 3. Speed Reward
        speed_reward = 0.0
        if 'speed' in weights:
            if self.config['max_speed_kmh']:
                target_speed_ms = self.config['max_speed_kmh'] / 3.6
                speed_ratio = min(1.0, velocity_mag / target_speed_ms)
                speed_reward = weights['speed'] * speed_ratio
            else:
                speed_kmh = velocity_mag * 3.6
                speed_reward = weights['speed'] * (speed_kmh / 100.0)
        
        # 4. LAP PROGRESS BONUSES (NEW - Critical Fix)
        lap_progress_bonus = 0.0
        if 'lap_progress' in weights and hasattr(state, 'distance_along_track'):
            # Calculate lap progress as % (0-100)
            track_length = self.env.track.total_length if hasattr(self.env, 'track') else 5000
            current_progress = (state.distance_along_track / track_length) * 100
            
            # Award milestone bonuses at 10%, 25%, 50%, 75%, 90%
            milestones = [10, 25, 50, 75, 90]
            for milestone in milestones:
                if current_progress >= milestone and milestone not in self.lap_milestones_reached:
                    self.lap_milestones_reached.add(milestone)
                    lap_progress_bonus += weights['lap_progress']
                    # print(f"🎯 Milestone: {milestone}% (+{weights['lap_progress']:.0f})")
            
            self.last_lap_progress = current_progress
        
        # 5. Crash penalty
        crash_penalty = 0.0
        if done:
            if state.lap_number >= 1:
                # Completed lap!
                lap_progress_bonus += weights.get('lap_progress', 0) * 5  # Big bonus
            else:
                # Crashed
                crash_penalty = -200.0
        
        # Total reward
        total_reward = (
            survival_reward +
            progress_reward +
            speed_reward +
            lap_progress_bonus +  # NEW
            crash_penalty
        )
        
        return total_reward
    
    def _check_curriculum_done(self, state: VehicleState, env_done: bool) -> bool:
        """Check if episode should terminate (curriculum-specific)."""
        # Always respect base environment termination
        if env_done:
            return True
        
        # Stage-specific early termination
        lateral_offset = state.lateral_offset if hasattr(state, 'lateral_offset') else 0.0
        effective_track_width = 10.0 * self.track_width_mult
        
        # In early stages, be more forgiving
        if self.stage == 1:
            # Only terminate if way off track
            return abs(lateral_offset) > effective_track_width * 1.5
        elif self.stage == 2:
            # Moderate tolerance
            return abs(lateral_offset) > effective_track_width * 1.2
        else:
            # Stage 3: Strict (use base environment rules)
            return False


def make_curriculum_env(stage: int, seed: int = 0):
    """Factory function for curriculum environments."""
    env = CurriculumF1Environment(
        stage=stage,
        normalize_observations=True,
        dt=0.01,
        max_episode_steps=9000
    )
    env.reset(seed=seed)
    return env


if __name__ == "__main__":
    # Quick test
    print("Testing Curriculum Environment...\n")
    
    for stage in [1, 2, 3]:
        env = make_curriculum_env(stage=stage)
        obs, _ = env.reset()
        
        print(f"Stage {stage} - Obs shape: {obs.shape}")
        
        # Test a few steps
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            
            if done or truncated:
                break
        
        print(f"Stage {stage} - Sample reward: {reward:.2f}\n")
    
    print("✅ Curriculum environment test complete!")
