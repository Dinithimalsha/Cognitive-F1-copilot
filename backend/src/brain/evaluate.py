"""
Evaluation script for trained F1 RL agents.

Runs trained agents for multiple episodes and reports aggregate statistics.
"""

import argparse
import numpy as np
from typing import List, Dict
from stable_baselines3.common.vec_env import DummyVecEnv

from src.simulation.environment import F1Environment2026
from src.brain.agent import F1Agent


def evaluate_agent(
    model_path: str,
    n_episodes: int = 10,
    deterministic: bool = True,
    render: bool = False,
    seed: int = None,
) -> Dict[str, float]:
    """
    Evaluate a trained agent.
    
    Args:
        model_path: Path to saved model
        n_episodes: Number of episodes to run
        deterministic: Use deterministic policy
        render: Whether to render episodes
        seed: Random seed
        
    Returns:
        Dictionary of aggregate metrics
    """
    # Create environment
    env = F1Environment2026(
        normalize_observations=True,
        max_episode_steps=30_000,
    )
    
    if seed is not None:
        env.reset(seed=seed)
    
    # Load agent
    print(f"Loading agent from: {model_path}")
    agent = F1Agent(
        env=env,
        model_path=model_path,
        verbose=0,
    )
    
    # Run episodes
    episode_rewards = []
    episode_lengths = []
    track_violations = []
    final_distances = []
    
    print(f"Running {n_episodes} episodes...")
    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        
        while not done:
            action, _ = agent.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward
            steps += 1
            
            if render:
                env.render()
        
        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        if hasattr(env, 'track_limit_violations'):
            track_violations.append(env.track_limit_violations)
        
        if hasattr(env.state, 'distance_along_track'):
            final_distances.append(env.state.distance_along_track)
        
        print(f"Episode {ep + 1}/{n_episodes}: Reward={episode_reward:.2f}, Steps={steps}")
    
    # Compute statistics
    results = {
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_length": np.mean(episode_lengths),
        "std_length": np.std(episode_lengths),
    }
    
    if track_violations:
        results["mean_violations"] = np.mean(track_violations)
        results["std_violations"] = np.std(track_violations)
    
    if final_distances:
        results["mean_final_distance"] = np.mean(final_distances)
        results["std_final_distance"] = np.std(final_distances)
    
    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print("=" * 80)
    for key, value in results.items():
        print(f"{key:30s}: {value:.2f}")
    print("=" * 80)
    
    env.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate F1 RL Agent")
    parser.add_argument("model_path", type=str, help="Path to trained model")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation episodes")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy")
    parser.add_argument("--render", action="store_true", help="Render episodes")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    
    args = parser.parse_args()
    
    evaluate_agent(
        model_path=args.model_path,
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
        render=args.render,
        seed=args.seed,
    )
