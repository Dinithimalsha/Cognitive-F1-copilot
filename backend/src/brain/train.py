"""
Training script for F1 RL Agent.

This script trains the PPO agent on the F1Environment2026 using Stable Baselines3.
Includes checkpointing, evaluation callbacks, and TensorBoard logging.
"""

import os
import argparse
from datetime import datetime
from pathlib import Path

from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent
from src.brain.callbacks import F1MetricsCallback, ProgressBarCallback


def make_env():
    """Create and wrap the F1 environment."""
    def _init():
        return F1Environment2026(
            normalize_observations=True,
            max_episode_steps=30_000,  # 5 minutes at 100Hz
        )
    return _init


def train(
    total_timesteps: int = 1_000_000,
    save_freq: int = 50_000,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 5,
    seed: int = 42,
    device: str = "auto",
    tensorboard_log: str = "./logs/f1_ppo",
    checkpoint_dir: str = "./checkpoints",
    resume_from: str = None,
):
    """
    Train the F1 RL agent.
    
    Args:
        total_timesteps: Total training steps
        save_freq: Frequency of checkpoint saves
        eval_freq: Frequency of evaluation episodes
        n_eval_episodes: Number of episodes per evaluation
        seed: Random seed
        device: 'auto', 'cuda', or 'cpu'
        tensorboard_log: TensorBoard log directory
        checkpoint_dir: Directory for saving checkpoints
        resume_from: Path to checkpoint to resume from
    """
    # Create directories
    os.makedirs(tensorboard_log, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Create training and evaluation environments
    print("Creating environments...")
    train_env = DummyVecEnv([make_env()])
    eval_env = DummyVecEnv([make_env()])
    
    # Note: We don't use VecNormalize here because the environment already normalizes observations
    # If we wanted to normalize rewards as well, we could add VecNormalize(normalize_reward=True)
    
    # Create agent
    print("Initializing agent...")
    if resume_from and os.path.exists(resume_from):
        print(f"Resuming from checkpoint: {resume_from}")
        agent = F1Agent(
            env=train_env,
            model_path=resume_from,
            device=device,
            verbose=1,
            tensorboard_log=tensorboard_log,
            seed=seed,
        )
    else:
        agent = F1Agent(
            env=train_env,
            device=device,
            verbose=1,
            tensorboard_log=tensorboard_log,
            seed=seed,
            # Custom hyperparameters can be passed here
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
        )
    
    # Create callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=checkpoint_dir,
        name_prefix="f1_ppo",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{checkpoint_dir}/best_model",
        log_path=f"{checkpoint_dir}/eval_logs",
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    
    metrics_callback = F1MetricsCallback(verbose=1)
    progress_callback = ProgressBarCallback(total_timesteps=total_timesteps, verbose=1)
    
    callback_list = CallbackList([
        checkpoint_callback,
        eval_callback,
        metrics_callback,
        progress_callback,
    ])
    
    # Train
    print(f"Starting training for {total_timesteps:,} timesteps...")
    print(f"TensorBoard logs: {tensorboard_log}")
    print(f"Checkpoints: {checkpoint_dir}")
    print("-" * 80)
    
    try:
        agent.train(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=False,  # We use custom progress callback
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    
    # Save final model
    final_model_path = os.path.join(checkpoint_dir, "final_model")
    agent.save(final_model_path)
    print(f"\nFinal model saved to: {final_model_path}")
    
    # Cleanup
    train_env.close()
    eval_env.close()
    
    return agent


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train F1 RL Agent")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total timesteps")
    parser.add_argument("--save-freq", type=int, default=50_000, help="Checkpoint save frequency")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="Evaluation frequency")
    parser.add_argument("--n-eval-episodes", type=int, default=5, help="Episodes per evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tensorboard-log", type=str, default="./logs/f1_ppo")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--resume-from", type=str, default=None, help="Path to checkpoint")
    
    args = parser.parse_args()
    
    train(
        total_timesteps=args.timesteps,
        save_freq=args.save_freq,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        seed=args.seed,
        device=args.device,
        tensorboard_log=args.tensorboard_log,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
    )
