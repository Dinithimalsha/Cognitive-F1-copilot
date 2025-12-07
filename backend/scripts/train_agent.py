"""
Training script for F1 2026 PPO agent.

Usage:
    python scripts/train_agent.py --timesteps 1000000 --eval-freq 5000
"""
import argparse
import os
from datetime import datetime
from pathlib import Path

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent

def make_env(seed=0):
    """Create and wrap a single environment."""
    def _init():
        env = F1Environment2026(
            dt=0.01,
            max_episode_steps=9000,  # 90s episodes
            normalize_observations=True,
            render_mode=None
        )
        env.reset(seed=seed)
        return Monitor(env)
    return _init

def main():
    parser = argparse.ArgumentParser(description="Train F1 PPO Agent")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total timesteps to train")
    parser.add_argument("--eval-freq", type=int, default=5_000, help="Evaluation frequency")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000, help="Checkpoint save frequency")
    parser.add_argument("--n-envs", type=int, default=1, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--model-path", type=str, default=None, help="Path to load existing model")
    args = parser.parse_args()
    
    # Create directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(f"./training_runs/run_{timestamp}")
    models_dir = base_dir / "models"
    logs_dir = base_dir / "logs"
    tensorboard_dir = base_dir / "tensorboard"
    
    for d in [models_dir, logs_dir, tensorboard_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 Starting training run: {timestamp}")
    print(f"📁 Output directory: {base_dir}")
    
    # Create vectorized environments
    print(f"🏎️  Creating {args.n_envs} environment(s)...")
    envs = DummyVecEnv([make_env(seed=args.seed + i) for i in range(args.n_envs)])
    envs = VecNormalize(
        envs,
        norm_obs=True,
        norm_reward=False,  # Don't normalize rewards (can destabilize)
        clip_obs=5.0,
        clip_reward=10.0
    )
    
    # Evaluation environment (separate, deterministic)
    eval_env = DummyVecEnv([make_env(seed=args.seed + 1000)])
    eval_env = VecNormalize(
        eval_env,
        norm_obs=True,
        norm_reward=False,
        training=False  # Don't update normalization stats during eval
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(models_dir / "checkpoints"),
        name_prefix="f1_agent",
        save_vecnormalize=True
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(logs_dir / "eval"),
        eval_freq=args.eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False
    )
    
    callbacks = CallbackList([checkpoint_callback, eval_callback])
    
    # Create or load agent
    print("🧠 Initializing PPO agent...")
    agent = F1Agent(
        env=envs,
        tensorboard_log=str(tensorboard_dir),
        verbose=1,
        seed=args.seed
    )
    
    if args.model_path and os.path.exists(args.model_path):
        print(f"📦 Loading model from {args.model_path}")
        agent.load(args.model_path)
    
    # Train
    print(f"\n🏁 Training for {args.timesteps:,} timesteps...")
    print(f"💾 Checkpoints every {args.checkpoint_freq:,} steps")
    print(f"📊 Evaluation every {args.eval_freq:,} steps")
    print(f"\n📈 Monitor training: tensorboard --logdir {tensorboard_dir}\n")
    
    agent.train(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    final_model_path = models_dir / "final_model"
    agent.save(str(final_model_path))
    envs.save(str(models_dir / "final_vecnormalize.pkl"))
    
    print(f"\n✅ Training complete!")
    print(f"📦 Final model saved to: {final_model_path}")
    print(f"📊 TensorBoard logs: {tensorboard_dir}")
    
    # Cleanup
    envs.close()
    eval_env.close()

if __name__ == "__main__":
    main()
