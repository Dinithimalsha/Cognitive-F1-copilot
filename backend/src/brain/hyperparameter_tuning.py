"""
Hyperparameter Optimization using Optuna.

Automatically searches for optimal PPO hyperparameters through
systematic trials and performance evaluation.
"""

import logging
import os
from typing import Dict, Any, Optional
import numpy as np

logger = logging.getLogger(__name__)

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not installed. Run: pip install optuna")

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from src.simulation.environment import F1Environment2026

class HyperparameterOptimizer:
    """
    Optimizes RL hyperparameters using Optuna's Tree-structured Parzen Estimator.
    """
    
    def __init__(
        self,
        study_name: str = "f1-ppo-optimization",
        storage: Optional[str] = None,
        n_trials: int = 50,
        n_timesteps: int = 100_000,
        n_eval_episodes: int = 10
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna required. Install with: pip install optuna")
        
        self.study_name = study_name
        self.storage = storage or f"sqlite:///logs/optuna/{study_name}.db"
        self.n_trials = n_trials
        self.n_timesteps = n_timesteps
        self.n_eval_episodes = n_eval_episodes
        
        # Ensure log directory exists
        os.makedirs("logs/optuna", exist_ok=True)
    
    def objective(self, trial: optuna.Trial) -> float:
        """
        Optuna objective function.
        
        Samples hyperparameters, trains a model, and returns the performance metric.
        
        Args:
            trial: Optuna trial object for hyperparameter sampling
            
        Returns:
            Mean reward across evaluation episodes (higher is better)
        """
        # Sample hyperparameters from search space
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
        n_steps = trial.suggest_categorical('n_steps', [512, 1024, 2048, 4096])
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128, 256])
        n_epochs = trial.suggest_int('n_epochs', 5, 20)
        gamma = trial.suggest_float('gamma', 0.95, 0.995)
        gae_lambda = trial.suggest_float('gae_lambda', 0.9, 0.99)
        clip_range = trial.suggest_float('clip_range', 0.1, 0.4)
        ent_coef = trial.suggest_float('ent_coef', 0.0, 0.1)
        vf_coef = trial.suggest_float('vf_coef', 0.1, 1.0)
        max_grad_norm = trial.suggest_float('max_grad_norm', 0.3, 1.0)
        
        logger.info(f"Trial {trial.number}: testing hyperparameters...")
        logger.info(f"  LR={learning_rate:.2e}, steps={n_steps}, batch={batch_size}")
        
        # Create environment
        env = F1Environment2026(render_mode=None)
        
        try:
            # Create model with sampled hyperparameters
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=learning_rate,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
                gamma=gamma,
                gae_lambda=gae_lambda,
                clip_range=clip_range,
                ent_coef=ent_coef,
                vf_coef=vf_coef,
                max_grad_norm=max_grad_norm,
                verbose=0
            )
            
            # Train
            model.learn(total_timesteps=self.n_timesteps, progress_bar=False)
            
            # Evaluate
            mean_reward, std_reward = evaluate_policy(
                model, 
                env, 
                n_eval_episodes=self.n_eval_episodes,
                deterministic=True
            )
            
            logger.info(f"Trial {trial.number} result: {mean_reward:.2f} ± {std_reward:.2f}")
            
            # Clean up
            env.close()
            
            return mean_reward
            
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {e}")
            return float('-inf')  # Return worst possible score
    
    def optimize(self, n_trials: Optional[int] = None) -> Dict[str, Any]:
        """
        Run hyperparameter optimization.
        
        Args:
            n_trials: Number of trials (overrides constructor value if provided)
            
        Returns:
            Dictionary with best hyperparameters and performance
        """
        n_trials = n_trials or self.n_trials
        
        logger.info(f"Starting Optuna optimization: {n_trials} trials")
        logger.info(f"Study: {self.study_name}")
        logger.info(f"Storage: {self.storage}")
        
        # Create or load study
        study = optuna.create_study(
            study_name=self.study_name,
            storage=self.storage,
            load_if_exists=True,
            direction='maximize',
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        
        # Run optimization
        study.optimize(
            self.objective,
            n_trials=n_trials,
            show_progress_bar=True
        )
        
        # Get results
        best_params = study.best_params
        best_value = study.best_value
        
        logger.info("Optimization complete!")
        logger.info(f"Best reward: {best_value:.2f}")
        logger.info(f"Best hyperparameters:")
        for param, value in best_params.items():
            logger.info(f"  {param}: {value}")
        
        # Generate statistics
        results = {
            'best_params': best_params,
            'best_value': best_value,
            'n_trials': len(study.trials),
            'study': study
        }
        
        return results
    
    def get_best_hyperparameters(self) -> Optional[Dict[str, Any]]:
        """Load best hyperparameters from existing study."""
        try:
            study = optuna.load_study(
                study_name=self.study_name,
                storage=self.storage
            )
            return study.best_params
        except KeyError:
            logger.warning(f"Study {self.study_name} not found")
            return None

def create_optimized_model(
    env,
    hyperparams: Optional[Dict[str, Any]] = None
) -> PPO:
    """
    Create PPO model with optimized hyperparameters.
    
    Args:
        env: F1 environment
        hyperparams: Hyperparameters dict (loads from Optuna if None)
        
    Returns:
        Configured PPO model
    """
    if hyperparams is None:
        optimizer = HyperparameterOptimizer()
        hyperparams = optimizer.get_best_hyperparameters()
        
        if hyperparams is None:
            logger.warning("No optimized hyperparameters found, using defaults")
            hyperparams = {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
                'vf_coef': 0.5,
                'max_grad_norm': 0.5
            }
    
    logger.info("Creating model with hyperparameters:")
    for k, v in hyperparams.items():
        logger.info(f"  {k}: {v}")
    
    model = PPO("MlpPolicy", env, **hyperparams, verbose=1)
    return model
