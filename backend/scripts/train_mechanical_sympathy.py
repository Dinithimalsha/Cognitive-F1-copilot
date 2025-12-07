"""
Train baseline agent with mechanical sympathy using curriculum learning.

Phase 34: Reliability Oracle - RL Integration
Senior Engineer Implementation

Usage:
    python scripts/train_mechanical_sympathy.py --stage 0  # Baseline (no penalties)
    python scripts/train_mechanical_sympathy.py --stage 1  # Soft penalties
    python scripts/train_mechanical_sympathy.py --stage 2  # Balanced penalties
    python scripts/train_mechanical_sympathy.py --stage 3  # Pre-degraded components
    
    # Resume from previous stage:
    python scripts/train_mechanical_sympathy.py --stage 2 --resume
"""

import argparse
import os
import sys
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from src.simulation.multi_agent.multi_agent_env import MultiAgentF1Env
import numpy as np


def make_env(stage: int, seed: int = 0):
    """
    Create environment with stage-specific configuration.
    
    Args:
        stage: Training stage (0-3)
        seed: Random seed
    
    Returns:
        Callable that creates the environment
    """
    def _init():
        # Base environment
        env = MultiAgentF1Env(
            num_opponents=0,  # Solo training for baseline
            track_length=5000.0,
            seed=seed
        )
        
        # Stage-specific penalty weights
        if stage == 0:  # Baseline - No reliability penalties
            env.stress_penalty_weight = 0.0
            env.failure_penalty_weight = 0.0
            print(f"[Stage {stage}] Baseline: No reliability penalties")
            
        elif stage == 1:  # Soft introduction
            env.stress_penalty_weight = 0.1
            env.failure_penalty_weight = 1.0
            print(f"[Stage {stage}] Soft penalties: stress=0.1, failure=1.0")
            
        elif stage == 2:  # Balanced - Full penalties
            env.stress_penalty_weight = 1.0
            env.failure_penalty_weight = 1.0
            print(f"[Stage {stage}] Balanced: Full penalties")
            
        elif stage == 3:  # Pre-degraded components
            env.stress_penalty_weight = 1.0
            env.failure_penalty_weight = 1.0
            env.initial_health_range = (50.0, 70.0)  # Start degraded
            print(f"[Stage {stage}] Pre-degraded: 50-70% initial health")
        
        # Wrap in Monitor for logging
        env = Monitor(env)
        return env
    
    return _init


def train(
    stage: int,
    total_timesteps: int,
    output_dir: str,
    resume: bool = False,
    num_envs: int = 4
):
    """
    Train agent for specified stage.
    
    Args:
        stage: Training stage (0-3)
        total_timesteps: Number of timesteps to train
        output_dir: Output directory for models and logs
        resume: Whether to resume from previous stage
        num_envs: Number of parallel environments
    """
    
    print(f"\n{'='*60}")
    print(f"Training Stage {stage}")
    print(f"Total Timesteps: {total_timesteps:,}")
    print(f"Parallel Envs: {num_envs}")
    print(f"Resume: {resume}")
    print(f"{'='*60}\n")
    
    # Create output directories
    stage_dir = f"{output_dir}/stage{stage}"
    os.makedirs(f"{stage_dir}/best", exist_ok=True)
    os.makedirs(f"{stage_dir}/logs", exist_ok=True)
    os.makedirs(f"{stage_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{output_dir}/tensorboard", exist_ok=True)
    
    # Create environments
    print("Creating environments...")
    env = DummyVecEnv([make_env(stage, seed=i) for i in range(num_envs)])
    eval_env = DummyVecEnv([make_env(stage, seed=100)])
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{stage_dir}/best",
        log_path=f"{stage_dir}/logs",
        eval_freq=10000 // num_envs,  # Adjust for parallel envs
        deterministic=True,
        render=False,
        verbose=1
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000 // num_envs,  # Adjust for parallel envs
        save_path=f"{stage_dir}/checkpoints",
        name_prefix="ppo_mechanical_sympathy"
    )
    
    # Initialize or load model
    model_path = None
    if resume and stage > 0:
        prev_stage_path = f"{output_dir}/stage{stage-1}/best/best_model.zip"
        if os.path.exists(prev_stage_path):
            model_path = prev_stage_path
            print(f"✅ Loading model from stage {stage-1}: {prev_stage_path}")
        else:
            print(f"⚠️  Previous stage model not found, starting fresh")
    
    if model_path and os.path.exists(model_path):
        print("Loading existing model...")
        model = PPO.load(model_path, env=env)
        # Update learning rate for fine-tuning
        model.learning_rate = 1e-4  # Lower LR for fine-tuning
        print(f"Reduced learning rate to {model.learning_rate} for fine-tuning")
    else:
        print("Creating new PPO model...")
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,  # Exploration bonus
            vf_coef=0.5,
            max_grad_norm=0.5,
            verbose=1,
            tensorboard_log=f"{output_dir}/tensorboard"
        )
    
    # Train
    print(f"\n🚀 Starting training for {total_timesteps:,} timesteps...\n")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        tb_log_name=f"stage{stage}",
        reset_num_timesteps=not resume  # Continue timestep count if resuming
    )
    
    # Save final model
    final_path = f"{stage_dir}/final_model"
    model.save(final_path)
    print(f"\n✅ Stage {stage} complete! Final model saved to: {final_path}")
    
    # Cleanup
    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train mechanical sympathy agent with curriculum learning"
    )
    parser.add_argument(
        "--stage",
        type=int,
        required=True,
        choices=[0, 1, 2, 3],
        help="Training stage: 0=baseline, 1=soft, 2=balanced, 3=pre-degraded"
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total timesteps (default: stage-specific)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./models/mechanical_sympathy",
        help="Output directory for models"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous stage"
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=4,
        help="Number of parallel environments"
    )
    
    args = parser.parse_args()
    
    # Stage-specific timesteps (total across all envs)
    stage_timesteps = {
        0: 100_000,  # ~30 min
        1: 200_000,  # ~1 hour
        2: 300_000,  # ~1.5 hours
        3: 200_000,  # ~1 hour
    }
    
    timesteps = args.timesteps or stage_timesteps[args.stage]
    
    try:
        train(
            stage=args.stage,
            total_timesteps=timesteps,
            output_dir=args.output,
            resume=args.resume,
            num_envs=args.envs
        )
    except KeyboardInterrupt:
        print("\n❌ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed with error: {e}")
        raise
