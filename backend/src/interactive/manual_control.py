"""
Manual control script for F1 environment.

Allows keyboard/joystick control for:
- Manual testing and validation
- Expert demonstrations for imitation learning
- Edge case scenario creation
"""

import argparse
import numpy as np
import time
from typing import Optional
import sys

try:
    import pygame
except ImportError:
    print("ERROR: pygame not installed. Install with: pip install pygame")
    sys.exit(1)

from src.simulation.environment import F1Environment2026


class ManualController:
    """Manual keyboard controller for F1 vehicle."""
    
    def __init__(self):
        """Initialize controller."""
        pygame.init()
        self.clock = pygame.time.Clock()
        
        # Control state
        self.steering = 0.0
        self.throttle = 0.0
        self.brake = 0.0
        self.aero_mode = -1.0  # Start with Z-mode
        self.energy_deploy = -1.0  # Start with no deployment
        
        # Settings
        self.steering_speed = 2.0  # deg/frame
        self.throttle_speed = 0.05
        self.brake_speed = 0.1
        
        # Recording
        self.recording_enabled = False
        self.recorded_actions = []
        self.recorded_observations = []
    
    def handle_input(self) -> bool:
        """
        Handle keyboard input.
        
        Returns:
            False if quit requested, True otherwise
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_r:
                    self.recording_enabled = not self.recording_enabled
                    print(f"Recording: {'ON' if self.recording_enabled else 'OFF'}")
                elif event.key == pygame.K_a:
                    self.aero_mode = -self.aero_mode  # Toggle X/Z mode
                    mode_name = "X-MODE" if self.aero_mode > 0 else "Z-MODE"
                    print(f"Aero Mode: {mode_name}")
                elif event.key == pygame.K_e:
                    self.energy_deploy = -self.energy_deploy  # Toggle energy
                    print(f"Energy Deploy: {'ON' if self.energy_deploy > 0 else 'OFF'}")
        
        # Continuous key states
        keys = pygame.key.get_pressed()
        
        # Steering (arrow keys or A/D)
        if keys[pygame.K_LEFT]:
            self.steering = max(-1.0, self.steering - self.steering_speed * 0.01)
        elif keys[pygame.K_RIGHT]:
            self.steering = min(1.0, self.steering + self.steering_speed * 0.01)
        else:
            # Return to center
            if abs(self.steering) < 0.05:
                self.steering = 0.0
            else:
                self.steering *= 0.9
        
        # Throttle (up arrow or W)
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            self.throttle = min(1.0, self.throttle + self.throttle_speed)
            self.brake = 0.0
        # Brake (down arrow or S)
        elif keys[pygame.K_DOWN] or keys[pygame.K_s]:
            self.brake = min(1.0, self.brake + self.brake_speed)
            self.throttle = 0.0
        else:
            # Coast
            self.throttle *= 0.95
            self.brake *= 0.95
            
            if self.throttle < 0.01:
                self.throttle = 0.0
            if self.brake < 0.01:
                self.brake = 0.0
        
        return True
    
    def get_action(self) -> np.ndarray:
        """
        Get current action.
        
        Returns:
            Action array [steering, throttle, brake, aero_mode, energy_deploy]
        """
        # Convert to [-1, 1] range
        throttle_norm = self.throttle * 2.0 - 1.0
        brake_norm = self.brake * 2.0 - 1.0
        
        return np.array([
            self.steering,
            throttle_norm,
            brake_norm,
            self.aero_mode,
            self.energy_deploy
        ])
    
    def record_step(self, observation: np.ndarray, action: np.ndarray):
        """Record observation-action pair."""
        if self.recording_enabled:
            self.recorded_observations.append(observation.copy())
            self.recorded_actions.append(action.copy())
    
    def save_recording(self, filename: str):
        """Save recorded episode."""
        if not self.recorded_actions:
            print("No data to save!")
            return
        
        data = {
            "observations": np.array(self.recorded_observations),
            "actions": np.array(self.recorded_actions),
            "num_steps": len(self.recorded_actions)
        }
        
        np.savez(filename, **data)
        print(f"Saved {len(self.recorded_actions)} steps to {filename}")
        
        # Clear recording
        self.recorded_actions = []
        self.recorded_observations = []


def run_manual_control(
    max_steps: int = 10000,
    render: bool = True,
    save_recording: Optional[str] = None
):
    """
    Run manual control session.
    
    Args:
        max_steps: Maximum steps per episode
        render: Whether to render (not implemented)
        save_recording: Path to save recording (if provided)
    """
    # Create environment
    env = F1Environment2026(
        normalize_observations=False,  # Easier to understand
        max_episode_steps=max_steps
    )
    
    controller = ManualController()
    
    print("=" * 80)
    print("F1 MANUAL CONTROL")
    print("=" * 80)
    print("Controls:")
    print("  Arrow Keys / WASD: Steer, Throttle, Brake")
    print("  A: Toggle Aero Mode (X/Z)")
    print("  E: Toggle Energy Deploy")
    print("  R: Toggle Recording")
    print("  ESC: Quit")
    print("=" * 80)
    
    try:
        while True:
            obs, info = env.reset()
            done = False
            steps = 0
            episode_reward = 0
            
            print(f"\nNew Episode Started")
            
            while not done:
                # Handle input
                if not controller.handle_input():
                    print("\nQuitting...")
                    if save_recording and controller.recorded_actions:
                        controller.save_recording(save_recording)
                    return
                
                # Get action from controller
                action = controller.get_action()
                
                # Record if enabled
                controller.record_step(obs, action)
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward
                steps += 1
                
                # Display info every 100 steps
                if steps % 100 == 0:
                    speed = np.linalg.norm(env.state.velocity)
                    print(f"Step {steps}: Speed={speed:.1f} m/s, "
                          f"Reward={episode_reward:.1f}, "
                          f"Distance={env.state.distance_along_track:.1f}m, "
                          f"Violations={env.track_limit_violations}")
                
                # Limit to real-time (100Hz)
                controller.clock.tick(100)
            
            print(f"\nEpisode ended: {steps} steps, Reward={episode_reward:.2f}")
            
            if terminated:
                print("Reason: Terminated")
            if truncated:
                print("Reason: Truncated")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        if save_recording and controller.recorded_actions:
            controller.save_recording(save_recording)
        env.close()
        pygame.quit()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Manual Control for F1 Environment")
    parser.add_argument("--max-steps", type=int, default=10000, help="Max steps per episode")
    parser.add_argument("--render", action="store_true", help="Enable rendering")
    parser.add_argument("--save", type=str, default=None, help="Save recording to file")
    
    args = parser.parse_args()
    
    run_manual_control(
        max_steps=args.max_steps,
        render=args.render,
        save_recording=args.save
    )


if __name__ == "__main__":
    main()
