# Research: AI Agent Architecture

## Abstract
The autonomous driver is powered by a **Proximal Policy Optimization (PPO)** agent, a state-of-the-art Reinforcement Learning algorithm suitable for continuous control tasks.

## 1. Observation Space (64-dim)
The agent perceives the environment through a normalized vector containing:
*   **Vehicle State**: Speed, Acceleration, Angular Velocity.
*   **Track Perception**: 19 LIDAR-like rays measuring distance to track limits.
*   **Navigation**: Distance and angle to the next 2 waypoints.
*   **Vehicle Health**: Tire wear, Tire temperature.

## 2. Action Space (Continuous)
*   **Steering**: [-1, 1]
*   **Throttle**: [0, 1]
*   **Brake**: [0, 1]

## 3. Reward Function
The reward function is designed to encourage speed while maintaining safety and efficiency.

$$ R = R_{speed} + R_{progress} - P_{collision} - P_{offtrack} $$

*   $R_{speed} = v \times \cos(\alpha)$ (Speed projected along track centerline).
*   $P_{collision} = 100$ (Heavy penalty for crashing).

## 4. Training Methodology
*   **Algorithm**: PPO (Stable Baselines3).
*   **Policy Network**: MLP [256, 256].
*   **Steps**: 1M+ timesteps.
*   **Curriculum**: Started with simple circular tracks, graduated to complex F1 circuits.
