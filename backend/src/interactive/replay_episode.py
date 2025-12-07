"""
Replay saved episodes from recordings.

Load and replay episodes saved from manual control or agent runs.
Useful for:
- Analyzing specific scenarios
- Creating demonstration videos
- Debugging edge cases
"""

import argparse
import numpy as np
from pathlib import Path
import time

from src.simulation.environment import F1Environment2026


def replay_episode(
    recording_path: str,
    speed_factor: float = 1.0,
    render: bool = True,
    save_video: str = None
):
    """
    Replay a recorded episode.
    
    Args:
        recording_path: Path to .npz recording file
        speed_factor: Playback speed (1.0 = real-time, 2.0 = 2x speed)
        render: Whether to render (not implemented yet)
        save_video: Path to save video (not implemented yet)
    """
    # Load recording
    data = np.load(recording_path)
    actions = data['actions']
    observations = data.get('observations', None)
    num_steps = len(actions)
    
    print("=" * 80)
    print("EPISODE REPLAY")
    print("=" * 80)
    print(f"Recording: {recording_path}")
    print(f"Steps: {num_steps}")
    print(f"Speed: {speed_factor}x")
    print("=" * 80)
    
    # Create environment
    env = F1Environment2026(
        normalize_observations=False,
        max_episode_steps=num_steps + 100
    )
    
    obs, info = env.reset(seed=42)  # Fixed seed for determinism
    
    rewards = []
    violations = 0
    
    print("\nReplaying...")
    
    for step_idx in range(num_steps):
        action = actions[step_idx]
        
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        
        if hasattr(env, 'track_limit_violations'):
            violations = env.track_limit_violations
        
        # Display progress
        if (step_idx + 1) % 100 == 0:
            speed = np.linalg.norm(env.state.velocity)
            print(f"Step {step_idx + 1}/{num_steps}: "
                  f"Speed={speed:.1f} m/s, "
                  f"Reward={np.sum(rewards):.1f}, "
                  f"Distance={env.state.distance_along_track:.1f}m")
        
        # Limit playback speed
        if speed_factor > 0:
            time.sleep(0.01 / speed_factor)
        
        if terminated or truncated:
            print(f"\nEpisode ended at step {step_idx + 1}")
            break
    
    # Summary
    print("\n" + "=" * 80)
    print("REPLAY SUMMARY")
    print("=" * 80)
    print(f"Total Reward: {np.sum(rewards):.2f}")
    print(f"Mean Reward: {np.mean(rewards):.2f}")
    print(f"Steps Replayed: {len(rewards)}")
    print(f"Track Violations: {violations}")
    print(f"Final Distance: {env.state.distance_along_track:.1f}m")
    print("=" * 80)
    
    env.close()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Replay Recorded Episodes")
    parser.add_argument("recording", type=str, help="Path to .npz recording file")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed factor")
    parser.add_argument("--render", action="store_true", help="Enable rendering")
    parser.add_argument("--save-video", type=str, default=None, help="Save as video")
    
    args = parser.parse_args()
    
    if not Path(args.recording).exists():
        print(f"ERROR: Recording file not found: {args.recording}")
        return
    
    replay_episode(
        recording_path=args.recording,
        speed_factor=args.speed,
        render=args.render,
        save_video=args.save_video
    )


if __name__ == "__main__":
    main()
