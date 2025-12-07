"""
Parallel Training Infrastructure.

Uses Stable Baselines3's SubprocVecEnv to run multiple simulation environments
in parallel, significantly speeding up data collection for RL training.
"""

import gymnasium as gym
import numpy as np
import os
import sys
from typing import Callable, Optional

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from src.simulation.environment import F1Environment2026
from src.brain.callbacks import F1MetricsCallback

def make_env(rank: int, seed: int = 0) -> Callable:
    """
    Utility function for multiprocessed env.
    
    Args:
        rank: Index of the subprocess
        seed: Random seed
    """
    def _init() -> gym.Env:
        env = F1Environment2026(render_mode=None) # No rendering in parallel
        env.reset(seed=seed + rank)
        return env
    return _init

class ParallelTrainer:
    """
    Manages parallel training of the F1 Agent.
    """
    
    def __init__(
        self,
        n_envs: int = 4,
        total_timesteps: int = 1_000_000,
        model_name: str = "ppo_f1_parallel"
    ):
        self.n_envs = n_envs
        self.total_timesteps = total_timesteps
        self.model_name = model_name
        self.log_dir = "logs/parallel_training"
        os.makedirs(self.log_dir, exist_ok=True)
        
    def train(self):
        """Execute parallel training."""
        print(f"Starting parallel training with {self.n_envs} environments...")
        
        # 1. Create Vectorized Environment
        # SubprocVecEnv runs each env in a separate process
        env_fns = [make_env(i) for i in range(self.n_envs)]
        vec_env = SubprocVecEnv(env_fns)
        
        # 2. Wrappers
        # Monitor: Records episode stats
        vec_env = VecMonitor(vec_env, filename=f"{self.log_dir}/monitor.csv")
        # Normalize: Normalizes observations and rewards (crucial for PPO)
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.)
        
        # 3. Initialize Agent
        model = PPO(
            "MlpPolicy",
            vec_env,
            verbose=1,
            tensorboard_log=f"{self.log_dir}/tensorboard",
            learning_rate=3e-4,
            n_steps=2048 // self.n_envs, # Adjust steps per env to keep batch size similar
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01
        )
        
        # 4. Callbacks
        checkpoint_callback = CheckpointCallback(
            save_freq=50000 // self.n_envs,
            save_path=f"{self.log_dir}/checkpoints",
            name_prefix=self.model_name
        )
        
        # 5. Train
        try:
            model.learn(
                total_timesteps=self.total_timesteps,
                callback=[checkpoint_callback],
                progress_bar=True
            )
            print("Training complete.")
            
            # 6. Save Final Model
            model.save(f"models/{self.model_name}_final")
            vec_env.save(f"models/{self.model_name}_vecnormalize.pkl")
            print(f"Model saved to models/{self.model_name}_final")
            
        except KeyboardInterrupt:
            print("Training interrupted. Saving current model...")
            model.save(f"models/{self.model_name}_interrupted")
            vec_env.save(f"models/{self.model_name}_vecnormalize_interrupted.pkl")
            
        finally:
            vec_env.close()

if __name__ == "__main__":
    # Windows requires this for multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    
    trainer = ParallelTrainer(n_envs=4, total_timesteps=100_000)
    trainer.train()
