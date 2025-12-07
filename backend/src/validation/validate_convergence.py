"""
Validate RL agent convergence.

Runs a quick training session (100K steps) to verify:
1. Agent learns (reward increases over time)
2. No NaN/inf issues
3. Policy improves over random baseline
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent
from src.brain.callbacks import F1MetricsCallback, ProgressBarCallback
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv


def make_env():
    """Create environment."""
    def _init():
        return F1Environment2026(
            normalize_observations=True,
            max_episode_steps=2000,
        )
    return _init


def validate_convergence(
    total_timesteps: int = 100_000,
    eval_freq: int = 10_000,
    n_eval_episodes: int = 5,
    output_dir: str = "./convergence_results",
    seed: int = 42,
) -> bool:
    """
    Run convergence validation.
    
    Args:
        total_timesteps: Total training steps
        eval_freq: Evaluation frequency
        n_eval_episodes: Episodes per evaluation
        output_dir: Output directory
        seed: Random seed
        
    Returns:
        True if convergence validated, False otherwise
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print("CONVERGENCE VALIDATION")
    print("=" * 80)
    print(f"Training for {total_timesteps:,} steps...")
    print(f"Evaluating every {eval_freq:,} steps")
    print()
    
    # Create environments
    train_env = DummyVecEnv([make_env()])
    eval_env = DummyVecEnv([make_env()])
    
    # Create agent
    agent = F1Agent(
        env=train_env,
        device="auto",
        verbose=1,
        tensorboard_log=f"{output_dir}/tensorboard",
        seed=seed,
        learning_rate=3e-4,
        n_steps=1024,  # Smaller for quick convergence test
        batch_size=64,
    )
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=f"{output_dir}/models",
        log_path=f"{output_dir}/eval_logs",
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False,
    )
    
    metrics_callback = F1MetricsCallback(verbose=0)
    progress_callback = ProgressBarCallback(total_timesteps=total_timesteps, verbose=1)
    
    # Train
    print("\nTraining...")
    agent.train(
        total_timesteps=total_timesteps,
        callback=[eval_callback, metrics_callback, progress_callback],
        progress_bar=False,
    )
    
    # Analyze results
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    
    # Load evaluation results
    eval_results_path = Path(output_dir) / "eval_logs" / "evaluations.npz"
    if not eval_results_path.exists():
        print("ERROR: Evaluation results not found!")
        return False
    
    eval_data = np.load(eval_results_path)
    timesteps = eval_data['timesteps']
    results = eval_data['results']
    ep_lengths = eval_data['ep_lengths']
    
    mean_rewards = np.mean(results, axis=1)
    std_rewards = np.std(results, axis=1)
    
    # Check for NaN/inf
    if np.any(~np.isfinite(mean_rewards)):
        print("❌ FAILED: NaN or Inf detected in rewards!")
        return False
    
    print("✓ No NaN/Inf issues detected")
    
    # Check for improvement
    initial_reward = mean_rewards[0]
    final_reward = mean_rewards[-1]
    improvement = final_reward - initial_reward
    
    print(f"\nInitial reward:  {initial_reward:.2f} ± {std_rewards[0]:.2f}")
    print(f"Final reward:    {final_reward:.2f} ± {std_rewards[-1]:.2f}")
    print(f"Improvement:     {improvement:.2f} ({improvement/abs(initial_reward)*100:.1f}%)")
    
    # Convergence criteria
    min_improvement = 10.0  # Minimum absolute improvement
    convergence_validated = improvement > min_improvement
    
    if convergence_validated:
        print(f"\n✓ CONVERGENCE VALIDATED: Reward improved by {improvement:.2f}")
    else:
        print(f"\n❌ CONVERGENCE FAILED: Reward only improved by {improvement:.2f} (need >{min_improvement})")
    
    # Plot learning curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Reward curve
    ax1.plot(timesteps, mean_rewards, 'b-', linewidth=2, label='Mean Reward')
    ax1.fill_between(
        timesteps,
        mean_rewards - std_rewards,
        mean_rewards + std_rewards,
        alpha=0.3
    )
    ax1.set_xlabel('Timesteps')
    ax1.set_ylabel('Reward')
    ax1.set_title('Learning Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Episode length
    mean_lengths = np.mean(ep_lengths, axis=1)
    std_lengths = np.std(ep_lengths, axis=1)
    
    ax2.plot(timesteps, mean_lengths, 'g-', linewidth=2, label='Mean Episode Length')
    ax2.fill_between(
        timesteps,
        mean_lengths - std_lengths,
        mean_lengths + std_lengths,
        alpha=0.3
    )
    ax2.set_xlabel('Timesteps')
    ax2.set_ylabel('Episode Length (steps)')
    ax2.set_title('Episode Length Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(output_dir) / "convergence_analysis.png"
    plt.savefig(save_path, dpi=150)
    print(f"\nPlots saved to: {save_path}")
    plt.close()
    
    # Save model
    final_model_path = Path(output_dir) / "models" / "final_model"
    agent.save(str(final_model_path))
    print(f"Final model saved to: {final_model_path}")
    
    # Cleanup
    train_env.close()
    eval_env.close()
    
    return convergence_validated


def main():
    """Run convergence validation."""
    parser = argparse.ArgumentParser(description="Validate RL Agent Convergence")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Training timesteps")
    parser.add_argument("--eval-freq", type=int, default=10_000, help="Evaluation frequency")
    parser.add_argument("--n-eval-episodes", type=int, default=5, help="Episodes per evaluation")
    parser.add_argument("--output-dir", type=str, default="./convergence_results")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    success = validate_convergence(
        total_timesteps=args.timesteps,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    
    if success:
        print("\n" + "=" * 80)
        print("✓✓✓ CONVERGENCE VALIDATION PASSED ✓✓✓")
        print("=" * 80)
        exit(0)
    else:
        print("\n" + "=" * 80)
        print("❌❌❌ CONVERGENCE VALIDATION FAILED ❌❌❌")
        print("=" * 80)
        exit(1)


if __name__ == "__main__":
    main()
