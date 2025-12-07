"""
Benchmark RL agent against baseline controllers.

Compares performance across multiple metrics:
- Lap time (if lap completed)
- Average reward
- Track limit violations
- Energy efficiency
- Control smoothness

Performs statistical significance testing.
"""

import argparse
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent
from src.validation.baseline_controllers import PIDController, PurePursuitController


def run_episodes(
    controller,
    env: F1Environment2026,
    n_episodes: int = 10,
    deterministic: bool = True,
    controller_name: str = "Unknown"
) -> Dict[str, List[float]]:
    """
    Run N episodes with a controller and collect metrics.
    
    Args:
        controller: Agent or baseline controller
        env: Environment
        n_episodes: Number of episodes
        deterministic: Use deterministic policy (for RL agent)
        controller_name: Name for logging
        
    Returns:
        Dictionary of metric lists
    """
    rewards = []
    lengths = []
    violations = []
    final_distances = []
    
    print(f"\nRunning {n_episodes} episodes with {controller_name}...")
    
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)  # Fixed seeds for fair comparison
        done = False
        episode_reward = 0
        steps = 0
        
        while not done and steps < env.max_episode_steps:
            # Get action from controller
            if hasattr(controller, 'predict'):  # RL agent
                action, _ = controller.predict(obs, deterministic=deterministic)
            else:  # Baseline controller
                action = controller.compute_action(env.state, env.track)
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            steps += 1
        
        # Collect metrics
        rewards.append(episode_reward)
        lengths.append(steps)
        
        if hasattr(env, 'track_limit_violations'):
            violations.append(env.track_limit_violations)
        
        final_distances.append(env.state.distance_along_track)
        
        print(f"  Episode {ep + 1}/{n_episodes}: Reward={episode_reward:.2f}, "
              f"Steps={steps}, Violations={env.track_limit_violations if hasattr(env, 'track_limit_violations') else 0}")
        
        # Reset controller state if applicable
        if hasattr(controller, 'reset') and not hasattr(controller, 'predict'):
            controller.reset()
    
    return {
        "rewards": rewards,
        "lengths": lengths,
        "violations": violations,
        "final_distances": final_distances,
    }


def compare_controllers(
    results: Dict[str, Dict[str, List[float]]],
    output_dir: str = "./benchmark_results"
) -> None:
    """
    Compare multiple controllers statistically and visually.
    
    Args:
        results: Dict mapping controller names to their metrics
        output_dir: Directory to save plots
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Mean Reward:      {np.mean(metrics['rewards']):.2f} ± {np.std(metrics['rewards']):.2f}")
        print(f"  Mean Length:      {np.mean(metrics['lengths']):.2f} ± {np.std(metrics['lengths']):.2f}")
        if metrics['violations']:
            print(f"  Mean Violations:  {np.mean(metrics['violations']):.2f} ± {np.std(metrics['violations']):.2f}")
        print(f"  Mean Distance:    {np.mean(metrics['final_distances']):.2f} ± {np.std(metrics['final_distances']):.2f}")
    
    # Statistical comparison (if 2 controllers)
    if len(results) == 2:
        names = list(results.keys())
        name1, name2 = names[0], names[1]
        
        print("\n" + "=" * 80)
        print("STATISTICAL COMPARISON")
        print("=" * 80)
        
        # T-test on rewards
        t_stat, p_value = stats.ttest_ind(
            results[name1]['rewards'],
            results[name2]['rewards']
        )
        
        print(f"\nT-test on Rewards ({name1} vs {name2}):")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value: {p_value:.4f}")
        
        if p_value < 0.05:
            winner = name1 if np.mean(results[name1]['rewards']) > np.mean(results[name2]['rewards']) else name2
            print(f"  Result: {winner} is SIGNIFICANTLY better (p < 0.05)")
        else:
            print(f"  Result: No significant difference (p >= 0.05)")
    
    # Generate plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: Reward distribution
    ax = axes[0, 0]
    for name, metrics in results.items():
        ax.hist(metrics['rewards'], alpha=0.6, label=name, bins=10)
    ax.set_xlabel('Episode Reward')
    ax.set_ylabel('Frequency')
    ax.set_title('Reward Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Episode length
    ax = axes[0, 1]
    for name, metrics in results.items():
        ax.hist(metrics['lengths'], alpha=0.6, label=name, bins=10)
    ax.set_xlabel('Episode Length (steps)')
    ax.set_ylabel('Frequency')
    ax.set_title('Episode Length Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Violations
    ax = axes[1, 0]
    violation_data = []
    labels = []
    for name, metrics in results.items():
        if metrics['violations']:
            violation_data.append(metrics['violations'])
            labels.append(name)
    if violation_data:
        ax.boxplot(violation_data, labels=labels)
        ax.set_ylabel('Track Limit Violations')
        ax.set_title('Track Violations Comparison')
        ax.grid(True, alpha=0.3)
    
    # Plot 4: Reward over episodes
    ax = axes[1, 1]
    for name, metrics in results.items():
        ax.plot(metrics['rewards'], marker='o', label=name, alpha=0.7)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Reward per Episode')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = Path(output_dir) / "benchmark_comparison.png"
    plt.savefig(save_path, dpi=150)
    print(f"\nPlots saved to: {save_path}")
    plt.close()


def main():
    """Run benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark RL Agent vs Baselines")
    parser.add_argument("--agent", type=str, default=None, help="Path to trained RL agent")
    parser.add_argument("--baseline", type=str, default="pid", choices=["pid", "pure_pursuit", "both"])
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per controller")
    parser.add_argument("--output-dir", type=str, default="./benchmark_results")
    
    args = parser.parse_args()
    
    # Create environment
    env = F1Environment2026(
        normalize_observations=True,
        max_episode_steps=5000,  # Longer for benchmarking
    )
    
    results = {}
    
    # Run baseline controller(s)
    if args.baseline in ["pid", "both"]:
        print("\n" + "=" * 80)
        print("Testing PID Controller")
        print("=" * 80)
        pid = PIDController(target_speed=60.0)  # Conservative speed
        results["PID"] = run_episodes(pid, env, args.episodes, controller_name="PID")
    
    if args.baseline in ["pure_pursuit", "both"]:
        print("\n" + "=" * 80)
        print("Testing Pure Pursuit Controller")
        print("=" * 80)
        pp = PurePursuitController(base_speed=60.0)
        results["Pure Pursuit"] = run_episodes(pp, env, args.episodes, controller_name="Pure Pursuit")
    
    # Run RL agent if provided
    if args.agent:
        print("\n" + "=" * 80)
        print("Testing RL Agent")
        print("=" * 80)
        agent = F1Agent(env=env, model_path=args.agent, verbose=0)
        results["RL Agent"] = run_episodes(agent, env, args.episodes, controller_name="RL Agent")
    
    # Compare results
    if len(results) > 0:
        compare_controllers(results, args.output_dir)
    
    env.close()


if __name__ == "__main__":
    main()
