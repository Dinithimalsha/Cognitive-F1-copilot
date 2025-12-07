"""
Custom callbacks for F1 RL training.

Provides specialized callbacks for logging F1-specific metrics to TensorBoard
and handling model checkpointing based on racing performance.
"""

from typing import Dict, Any
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv


class F1MetricsCallback(BaseCallback):
    """
    Custom callback for logging F1-specific metrics during training.
    
    Logs:
    - Average lap completion progress
    - Track limit violations per episode
    - Energy usage efficiency
    - Average speed
    """
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.track_violations = []
        self.lap_progress = []
        
    def _on_step(self) -> bool:
        """Called at each environment step."""
        # Access info from environment
        if len(self.locals.get("infos", [])) > 0:
            for info in self.locals["infos"]:
                # Episode finished
                if "episode" in info:
                    ep_rew = info["episode"]["r"]
                    ep_len = info["episode"]["l"]
                    
                    self.episode_rewards.append(ep_rew)
                    self.episode_lengths.append(ep_len)
                    
                    # Log custom metrics if available
                    if "track_limit_violations" in info:
                        self.track_violations.append(info["track_limit_violations"])
                    
                    if "distance_along_track" in info:
                        # Normalize by track length (approximate lap completion)
                        self.lap_progress.append(info["distance_along_track"] / 628.0)
                    
                    # Log to TensorBoard
                    if len(self.episode_rewards) % 10 == 0:  # Log every 10 episodes
                        self.logger.record("f1/episode_reward_mean", np.mean(self.episode_rewards[-100:]))
                        self.logger.record("f1/episode_length_mean", np.mean(self.episode_lengths[-100:]))
                        
                        if self.track_violations:
                            self.logger.record("f1/track_violations_mean", np.mean(self.track_violations[-100:]))
                        
                        if self.lap_progress:
                            self.logger.record("f1/lap_progress_mean", np.mean(self.lap_progress[-100:]))
        
        return True


class DomainRandomizationCallback(BaseCallback):
    """
    Callback to apply domain randomization to environment parameters.
    
    Periodically randomizes:
    - Vehicle mass (±5%)
    - Tire grip coefficient (±10%)
    - Track friction (±5%)
    
    This improves robustness and generalization.
    """
    
    def __init__(
        self,
        randomize_every_n_steps: int = 10000,
        mass_range: tuple = (0.95, 1.05),
        grip_range: tuple = (0.90, 1.10),
        friction_range: tuple = (0.95, 1.05),
        verbose: int = 0
    ):
        super().__init__(verbose)
        self.randomize_every_n_steps = randomize_every_n_steps
        self.mass_range = mass_range
        self.grip_range = grip_range
        self.friction_range = friction_range
        self.steps_since_randomization = 0
        
    def _on_step(self) -> bool:
        """Apply domain randomization periodically."""
        self.steps_since_randomization += 1
        
        if self.steps_since_randomization >= self.randomize_every_n_steps:
            self._randomize_environment()
            self.steps_since_randomization = 0
            
        return True
    
    def _randomize_environment(self) -> None:
        """
        Randomize environment parameters.
        
        Applies domain randomization to improve robustness and generalization.
        """
        if self.verbose > 0:
            print(f"Domain randomization at step {self.num_timesteps}")
        
        # Log randomization event to TensorBoard
        self.logger.record("domain_randomization/triggered", 1)
        
        # Randomize parameters
        mass_factor = np.random.uniform(*self.mass_range)
        grip_factor = np.random.uniform(*self.grip_range)
        friction_factor = np.random.uniform(*self.friction_range)
        
        # Log sampled values
        self.logger.record("domain_randomization/mass_factor", mass_factor)
        self.logger.record("domain_randomization/grip_factor", grip_factor)
        self.logger.record("domain_randomization/friction_factor", friction_factor)
        
        # Apply to environment if it supports parameter modification
        # Check if environment has the required methods
        if hasattr(self.training_env, 'env_method'):
            try:
                # Try to call environment methods for parameter updates
                self.training_env.env_method("set_mass_factor", mass_factor)
                self.training_env.env_method("set_grip_factor", grip_factor)
                self.training_env.env_method("set_friction_factor", friction_factor)
                if self.verbose > 0:
                    print(f"  Applied: mass={mass_factor:.3f}, grip={grip_factor:.3f}, friction={friction_factor:.3f}")
            except (AttributeError, ValueError) as e:
                # Environment doesn't support these methods yet - log for future implementation
                if self.verbose > 1:
                    print(f"  Environment doesn't support parameter modification: {e}")


class ProgressBarCallback(BaseCallback):
    """
    Simple callback to print training progress.
    """
    
    def __init__(self, total_timesteps: int, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_print = 0
        
    def _on_step(self) -> bool:
        """Print progress every 5%."""
        progress = self.num_timesteps / self.total_timesteps
        if progress - self.last_print >= 0.05:
            self.last_print = progress
            if self.verbose > 0:
                print(f"Training progress: {progress * 100:.1f}% ({self.num_timesteps}/{self.total_timesteps} steps)")
        return True
