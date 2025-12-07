"""
RL Agent Wrapper for F1 2026 Simulation.

This module implements the F1Agent class, which wraps Stable Baselines3's PPO algorithm
to provide a clean interface for training, evaluation, and inference.
"""

import os
from typing import Optional, Tuple, Dict, Any, Union
import numpy as np
import numpy.typing as npt
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

class F1Agent:
    """
    Reinforcement Learning Agent for F1 2026 vehicle control.
    
    Wraps PPO algorithm with specific hyperparameters and utilities for
    the F1 environment.
    """
    
    def __init__(
        self,
        env: Union[gym.Env, DummyVecEnv],
        model_path: Optional[str] = None,
        device: str = "auto",
        verbose: int = 1,
        tensorboard_log: Optional[str] = None,
        seed: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize the F1 Agent.
        
        Args:
            env: Gymnasium environment (or vectorized environment)
            model_path: Path to load pretrained model from
            device: 'auto', 'cuda', or 'cpu'
            verbose: Verbosity level (0, 1, 2)
            tensorboard_log: Path to TensorBoard log directory
            seed: Random seed
            **kwargs: Additional PPO hyperparameters
        """
        self.env = env
        self.device = device
        self.verbose = verbose
        self.tensorboard_log = tensorboard_log
        self.seed = seed
        
        # Default PPO Hyperparameters for Continuous Control
        # Tuned for stability and sample efficiency in racing tasks
        self.ppo_params = {
            "policy": "MlpPolicy",
            "learning_rate": 3e-4,
            "n_steps": 2048,  # Long horizon for racing
            "batch_size": 64,
            "n_epochs": 10,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,  # Low entropy for precision, increase if exploration needed
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "use_sde": True,  # State Dependent Exploration (better for continuous control)
            "sde_sample_freq": 4,
            "policy_kwargs": dict(
                net_arch=dict(pi=[256, 256], vf=[256, 256]),
                log_std_init=-2,  # Start with lower exploration noise
            ),
        }
        
        # Override defaults with provided kwargs
        self.ppo_params.update(kwargs)
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
        else:
            self.model = PPO(
                env=self.env,
                device=self.device,
                verbose=self.verbose,
                tensorboard_log=self.tensorboard_log,
                seed=self.seed,
                **self.ppo_params
            )
            if self.verbose > 0:
                print(f"Initialized new PPO agent with params: {self.ppo_params}")

    def train(
        self,
        total_timesteps: int,
        callback: Optional[BaseCallback] = None,
        progress_bar: bool = False
    ) -> "F1Agent":
        """
        Train the agent.
        
        Args:
            total_timesteps: Total environment steps to train for
            callback: SB3 callback(s)
            progress_bar: Whether to show progress bar
            
        Returns:
            Self for chaining
        """
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=progress_bar,
            tb_log_name="PPO_F1"
        )
        return self

    def predict(
        self,
        observation: Union[np.ndarray, Dict[str, np.ndarray]],
        deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, ...]]]:
        """
        Predict action for a given observation.
        
        Args:
            observation: Environment observation
            deterministic: Whether to use deterministic policy (True for racing)
            
        Returns:
            Tuple of (action, state)
        """
        return self.model.predict(observation, deterministic=deterministic)

    def save(self, path: str) -> None:
        """Save the agent model."""
        self.model.save(path)
        if self.verbose > 0:
            print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """Load the agent model."""
        self.model = PPO.load(
            path,
            env=self.env,
            device=self.device,
            **self.ppo_params
        )
        if self.verbose > 0:
            print(f"Model loaded from {path}")

    def get_policy(self) -> Any:
        """Get the underlying policy network."""
        return self.model.policy
