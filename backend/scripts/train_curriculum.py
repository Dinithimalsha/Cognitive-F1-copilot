"""
Phase 22: Curriculum Training Script

3-stage progressive training:
1. Crawl (100K): Survival at low speed
2. Walk (200K): Navigation at medium speed
3. Run (500K): Racing at full speed

Senior Engineer Implementation with checkpointing and evaluation
"""
import argparse
from datetime import datetime
from pathlib import Path

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from src.simulation.curriculum_env import make_curriculum_env
from src.brain.agent import F1Agent


# Stage configuration
STAGE_STEPS = {
    1: 100_000,  # Crawl
    2: 200_000,  # Walk
    3: 500_000,  # Run
}

STAGE_SUCCESS_THRESHOLD = {
    1: 0.80,  # 80% lap completion
    2: 0.90,  # 90% lap completion  
    3: 0.95,  # 95% lap completion
}


def train_curriculum_stage(
    stage: int,
    prev_model_path: str = None,
    base_dir: Path = None,
    total_timesteps: int = None
):
    """Train a single curriculum stage."""
    if base_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = Path(f"./training_runs/Curriculum_{timestamp}")
    
    stage_dir = base_dir / f"stage_{stage}"
    models_dir = stage_dir / "models"
    logs_dir = stage_dir / "logs"
    tensorboard_dir = stage_dir / "tensorboard"
    
    for d in [models_dir, logs_dir, tensorboard_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"🎓 CURRICULUM STAGE {stage}")
    print(f"{'='*70}\n")
    
    # Create vectorized environments
    def make_env_wrapper(seed):
        def _init():
            env = make_curriculum_env(stage=stage, seed=seed)
            return Monitor(env)
        return _init
    
    envs = DummyVecEnv([make_env_wrapper(seed=i) for i in range(1)])
    envs = VecNormalize(envs, norm_obs=True, norm_reward=False)
    
    eval_env = DummyVecEnv([make_env_wrapper(seed=1000)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    
    # Create or load agent
    print(f"🧠 Initializing PPO agent for Stage {stage}...")
    
    # Stage-specific hyperparameters
    if stage == 1:
        # High exploration for survival learning
        ppo_params = {
            'ent_coef': 0.03,  # Higher exploration
            'learning_rate': 5e-4,  # Faster learning
        }
    elif stage == 2:
        # Balanced
        ppo_params = {
            'ent_coef': 0.02,
            'learning_rate': 3e-4,
        }
    else:
        # Exploitation focus
        ppo_params = {
            'ent_coef': 0.01,
            'learning_rate': 3e-4,
        }
    
    agent = F1Agent(
        env=envs,
        tensorboard_log=str(tensorboard_dir),
        verbose=1,
        **ppo_params
    )
    
    if prev_model_path:
        print(f"📦 Loading previous stage model: {prev_model_path}")
        agent.load(prev_model_path)
    
    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=10_000,
        save_path=str(models_dir / "checkpoints"),
        name_prefix=f"stage_{stage}",
        save_vecnormalize=True
    )
    
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(logs_dir / "eval"),
        eval_freq=5_000,
        n_eval_episodes=5,
        deterministic=True
    )
    
    # Train
    steps = total_timesteps or STAGE_STEPS[stage]
    print(f"\n🏁 Training for {steps:,} timesteps...")
    print(f"📊 TensorBoard: tensorboard --logdir {tensorboard_dir}\n")
    
    agent.train(
        total_timesteps=steps,
        callback=[checkpoint_cb, eval_cb],
        progress_bar=True
    )
    
    # Save
    final_model_path = models_dir / f"stage_{stage}_final"
    agent.save(str(final_model_path))
    envs.save(str(models_dir / f"stage_{stage}_vecnormalize.pkl"))
    
    print(f"\n✅ Stage {stage} training complete!")
    print(f"📦 Model saved: {final_model_path}")
    
    envs.close()
    eval_env.close()
    
    return str(models_dir / "best" / "best_model")


def main():
    parser = argparse.ArgumentParser(description="Curriculum Training for F1 Agent")
    parser.add_argument("--stage", type=int, default=None,
                       help="Train specific stage (1, 2, or 3). If None, trains all stages sequentially.")
    parser.add_argument("--timesteps", type=int, default=None,
                       help="Override default timesteps per stage")
    parser.add_argument("--base-dir", type=str, default=None,
                       help="Base directory for training runs")
    parser.add_argument("--resume", type=str, default=None,
                       help="Resume from previous model")
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir) if args.base_dir else None
    
    if args.stage:
        # Train single stage
        print(f"\n🎯 Training Single Stage: {args.stage}")
        train_curriculum_stage(
            stage=args.stage,
            prev_model_path=args.resume,
            base_dir=base_dir,
            total_timesteps=args.timesteps
        )
    else:
        # Train all stages sequentially
        print(f"\n🎓 CURRICULUM TRAINING: ALL STAGES")
        print(f"{'='*70}\n")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = Path(f"./training_runs/Curriculum_{timestamp}")
        
        prev_model = None
        for stage in [1, 2, 3]:
            best_model = train_curriculum_stage(
                stage=stage,
                prev_model_path=prev_model,
                base_dir=base_dir,
                total_timesteps=args.timesteps
            )
            prev_model = best_model
            
            print(f"\n⏭️  Proceeding to next stage with model: {prev_model}\n")
        
        print(f"\n{'='*70}")
        print(f"🏆 CURRICULUM TRAINING COMPLETE")
        print(f"{'='*70}\n")
        print(f"📁 Training output: {base_dir}")
        print(f"📦 Final model: {prev_model}")


if __name__ == "__main__":
    main()
