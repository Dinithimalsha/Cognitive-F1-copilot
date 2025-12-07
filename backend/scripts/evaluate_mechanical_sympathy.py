"""
Evaluate trained mechanical sympathy agent.

Phase 34: Reliability Oracle - RL Integration
Senior Engineer Implementation

Usage:
    # Evaluate specific stage
    python scripts/evaluate_mechanical_sympathy.py --model models/mechanical_sympathy/stage2/best/best_model
    
    # Compare all stages
    python scripts/evaluate_mechanical_sympathy.py --compare
    
    # Extended evaluation (more episodes)
    python scripts/evaluate_mechanical_sympathy.py --model path/to/model --episodes 50
"""

import argparse
import os
import sys
from pathlib import Path
import json

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
from src.simulation.multi_agent.multi_agent_env import MultiAgentF1Env
import numpy as np


def evaluate_model(
    model_path: str,
    n_episodes: int = 10,
    render: bool = False
) -> dict:
    """
    Evaluate a trained model.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of episodes to run
        render: Whether to render (not implemented)
    
    Returns:
        Dictionary of evaluation metrics
    """
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_path}")
    print(f"Episodes: {n_episodes}")
    print(f"{'='*60}\n")
    
    # Load model
    if not os.path.exists(model_path + ".zip"):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model = PPO.load(model_path)
    
    # Create environment
    env = MultiAgentF1Env(num_opponents=0, seed=42)
    
    # Metrics collection
    metrics = {
        "episodes": n_episodes,
        "lap_times": [],
        "final_health": {
            "mgu_k": [],
            "battery": [],
            "aero": [],
            "ice": []
        },
        "avg_health": [],
        "failures": 0,
        "total_rewards": [],
        "stress_penalties": [],
        "failure_penalties": [],
    }
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_stress_penalty = 0
        episode_failure_penalty = 0
        done = False
        step_count = 0
        
        while not done and step_count < 1000:  # Max 1000 steps/episode
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            step_count += 1
            
            # Accumulate penalties
            episode_stress_penalty += info.get("stress_penalty", 0.0)
            episode_failure_penalty += info.get("failure_penalty", 0.0)
        
        # Record metrics
        metrics["total_rewards"].append(episode_reward)
        metrics["stress_penalties"].append(episode_stress_penalty)
        metrics["failure_penalties"].append(episode_failure_penalty)
        
        # Final component health
        health_values = []
        for comp in ["mgu_k", "battery", "aero", "ice"]:
            health = env.component_health[comp].get_health_percentage()
            metrics["final_health"][comp].append(health)
            health_values.append(health)
        
        avg_health = np.mean(health_values)
        metrics["avg_health"].append(avg_health)
        
        # Check for failure
        if any(h <= 0 for h in health_values):
            metrics["failures"] += 1
        
        print(f"Episode {episode+1}/{n_episodes}: Reward={episode_reward:.2f}, Avg Health={avg_health:.1f}%")
    
    # Calculate summary statistics
    summary = {
        "avg_reward": np.mean(metrics["total_rewards"]),
        "std_reward": np.std(metrics["total_rewards"]),
        "avg_health": np.mean(metrics["avg_health"]),
        "failure_rate": metrics["failures"] / n_episodes * 100,
        "avg_stress_penalty": np.mean(metrics["stress_penalties"]),
        "avg_failure_penalty": np.mean(metrics["failure_penalties"]),
        "component_health": {
            comp: {
                "mean": np.mean(values),
                "std": np.std(values),
                "min": np.min(values),
                "max": np.max(values)
            }
            for comp, values in metrics["final_health"].items()
        }
    }
    
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Average Reward: {summary['avg_reward']:.2f} ± {summary['std_reward']:.2f}")
    print(f"Average Health: {summary['avg_health']:.1f}%")
    print(f"Failure Rate: {summary['failure_rate']:.1f}%")
    print(f"Avg Stress Penalty: {summary['avg_stress_penalty']:.2f}")
    print(f"Avg Failure Penalty: {summary['avg_failure_penalty']:.2f}")
    print(f"\nComponent Health (avg final):")
    for comp, stats in summary["component_health"].items():
        print(f"  {comp:10s}: {stats['mean']:5.1f}% (±{stats['std']:.1f})")
    print(f"{'='*60}\n")
    
    env.close()
    
    return summary


def compare_stages(output_dir: str, n_episodes: int = 10):
    """
    Compare all trained stages.
    
    Args:
        output_dir: Base output directory
        n_episodes: Episodes per stage
    """
    
    print(f"\n{'='*80}")
    print("COMPARING ALL STAGES")
    print(f"{'='*80}\n")
    
    results = {}
    
    for stage in range(4):
        model_path = f"{output_dir}/stage{stage}/best/best_model"
        
        if not os.path.exists(model_path + ".zip"):
            print(f"⚠️  Stage {stage} model not found, skipping...")
            continue
        
        results[f"Stage {stage}"] = evaluate_model(model_path, n_episodes)
    
    # Print comparison table
    if results:
        print(f"\n{'='*80}")
        print("COMPARISON TABLE")
        print(f"{'='*80}")
        print(f"{'Stage':<12} {'Avg Reward':<15} {'Avg Health':<15} {'Failure Rate':<15}")
        print(f"{'-'*80}")
        
        for stage_name, summary in results.items():
            print(f"{stage_name:<12} "
                  f"{summary['avg_reward']:<15.2f} "
                  f"{summary['avg_health']:<15.1f} "
                  f"{summary['failure_rate']:<15.1f}%")
        
        print(f"{'='*80}\n")
        
        # Save comparison to JSON
        output_file = f"{output_dir}/comparison_results.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✅ Comparison saved to: {output_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate mechanical sympathy agent"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to model to evaluate"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare all stages"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./models/mechanical_sympathy",
        help="Output directory (for comparison mode)"
    )
    
    args = parser.parse_args()
    
    try:
        if args.compare:
            compare_stages(args.output, args.episodes)
        elif args.model:
            evaluate_model(args.model, args.episodes)
        else:
            # Default: evaluate stage 2 (balanced)
            default_model = f"{args.output}/stage2/best/best_model"
            if os.path.exists(default_model + ".zip"):
                evaluate_model(default_model, args.episodes)
            else:
                print("❌ No model specified and default not found.")
                print("Use --model path/to/model or --compare")
    
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        raise
