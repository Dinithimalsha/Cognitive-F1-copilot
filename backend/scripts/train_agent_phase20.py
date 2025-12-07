"""
Phase 20: The Awakening - Full Scale Training Script

Enhanced PPO training with:
- Entropy coefficient (0.01) for exploration
- Long horizons (2048 steps) for credit assignment
- TensorBoard monitoring
- Curriculum learning support

Usage:
    python scripts/train_agent_phase20.py --timesteps 1000000 --save-name "Janus_Phase20_Pro"
"""
import argparse
import os
from datetime import datetime
from pathlib import Path

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent

def make_env(seed=0):
    """Create and wrap a single environment with Phase 19.5 Foresight."""
    def _init():
        env = F1Environment2026(
            dt=0.01,
            max_episode_steps=9000,  # 90s episodes
            normalize_observations=True,  # Critical for lookahead stability
            render_mode=None
        )
        env.reset(seed=seed)
        return Monitor(env)
    return _init

def main():
    parser = argparse.ArgumentParser(description="Phase 20: Train F1 Agent with Foresight")
    parser.add_argument("--timesteps", type=int, default=1_000_000, 
                       help="Total timesteps (1M = gold standard)")
    parser.add_argument("--eval-freq", type=int, default=10_000, 
                       help="Evaluation frequency")
    parser.add_argument("--checkpoint-freq", type=int, default=50_000, 
                       help="Checkpoint save frequency")
    parser.add_argument("--n-envs", type=int, default=1, 
                       help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=42, 
                       help="Random seed")
    parser.add_argument("--save-name", type=str, default="Janus_Phase20",
                       help="Model save name prefix")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    args = parser.parse_args()
    
    # Create directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = Path(f"./training_runs/{args.save_name}_{timestamp}")
    models_dir = base_dir / "models"
    logs_dir = base_dir / "logs"
    tensorboard_dir = base_dir / "tensorboard"
    
    for d in [models_dir, logs_dir, tensorboard_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"🧠 PHASE 20: THE AWAKENING")
    print(f"{'='*60}\n")
    print(f"🚀 Training run: {args.save_name}_{timestamp}")
    print(f"📁 Output directory: {base_dir}")
    print(f"🎯 Target: {args.timesteps:,} timesteps")
    
    # Create vectorized environments
    print(f"\n🏎️  Creating {args.n_envs} environment(s) with Foresight (76 dims)...")
    envs = DummyVecEnv([make_env(seed=args.seed + i) for i in range(args.n_envs)])
    envs = VecNormalize(
        envs,
        norm_obs=True,
        norm_reward=False,  # Don't normalize rewards (can destabilize racing)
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
    
    # === PHASE 20: ENHANCED HYPERPARAMETERS ===
    print("\n⚙️  Enhanced PPO Hyperparameters for Racing:")
    print(f"   - Learning Rate: 3e-4")
    print(f"   - Entropy Coef: 0.01 (encourages exploration)")
    print(f"   - Horizon: 2048 steps (long-term credit)")
    print(f"   - Gamma: 0.99 (future rewards matter)")
    
    phase20_ppo_params = {
        "learning_rate": 3e-4,
        "n_steps": 2048,  # Long horizon for credit assignment
        "batch_size": 64,
        "n_epochs": 10,
        "gamma": 0.99,  # High discount: lap completion matters
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "ent_coef": 0.01,  # CRITICAL: Encourage exploration (prevents "safety car")
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "use_sde": True,  # State Dependent Exploration
        "sde_sample_freq": 4,
        "policy_kwargs": dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            log_std_init=-2,
        ),
    }
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=args.checkpoint_freq,
        save_path=str(models_dir / "checkpoints"),
        name_prefix=args.save_name,
        save_vecnormalize=True,
        verbose=1
    )
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(logs_dir / "eval"),
        eval_freq=args.eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    callbacks = CallbackList([checkpoint_callback, eval_callback])
    
    # Create or load agent
    print("\n🧠 Initializing PPO agent with Phase 20 hyperparameters...")
    agent = F1Agent(
        env=envs,
        tensorboard_log=str(tensorboard_dir),
        verbose=1,
        seed=args.seed,
        **phase20_ppo_params  # Apply Phase 20 tuning
    )
    
    if args.resume and os.path.exists(args.resume):
        print(f"\n📦 Resuming from checkpoint: {args.resume}")
        agent.load(args.resume)
    
    # Training banner
    print(f"\n{'='*60}")
    print(f"🏁 TRAINING PHASE 20: THE AWAKENING")
    print(f"{'='*60}")
    print(f"\n📊 Monitoring:")
    print(f"   - TensorBoard: tensorboard --logdir {tensorboard_dir}")
    print(f"   - URL: http://localhost:6006")
    print(f"\n🔍 Key Metrics to Watch:")
    print(f"   - rollout/ep_rew_mean: Should increase (learns to go fast)")
    print(f"   - rollout/ep_len_mean: Should approach 9000 (completes laps)")
    print(f"   - train/entropy_loss: Should decrease slowly (explores then exploits)")
    print(f"\n⏱️  Estimated Time: {args.timesteps / 20000 * 60:.0f} minutes @ 200 it/s\n")
    
    # Train
    agent.train(
        total_timesteps=args.timesteps,
        callback=callbacks,
        progress_bar=True
    )
    
    # Save final model
    final_model_path = models_dir / f"{args.save_name}_final"
    agent.save(str(final_model_path))
    envs.save(str(models_dir / f"{args.save_name}_vecnormalize.pkl"))
    
    print(f"\n{'='*60}")
    print(f"✅ PHASE 20 TRAINING COMPLETE")
    print(f"{'='*60}\n")
    print(f"📦 Final model: {final_model_path}")
    print(f"📊 TensorBoard logs: {tensorboard_dir}")
    print(f"\n🎯 Success Criteria Check:")
    print(f"   - Lap Completion > 95%: Check TensorBoard")
    print(f"   - Average Speed > 180 kph: Check eval logs")
    print(f"   - Braking Logic Visible: Load best model and observe\n")
    
    # Cleanup
    envs.close()
    eval_env.close()

if __name__ == "__main__":
    main()
