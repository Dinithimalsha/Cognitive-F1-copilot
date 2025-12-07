"""
Senior Engineer Level Agent Evaluation Suite

Comprehensive performance metrics for trained F1 agents:
- Lap time statistics
- Safety metrics (track violations, crashes)
- Efficiency (energy, tires)
- Driving quality (smoothness, racing line adherence)
"""
import numpy as np
import numpy.typing as npt
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json
from pathlib import Path

@dataclass
class EpisodeMetrics:
    """Metrics for a single episode (lap)."""
    episode_id: int
    lap_time: float  # seconds
    completed: bool
    track_violations: int
    crash: bool
    
    # Performance
    average_speed: float  # km/h
    max_speed: float  # km/h
    energy_deployed: float  # MJ
    energy_efficiency: float  # % of optimal
    
    # Driving quality
    throttle_smoothness: float  # Std dev of throttle changes
    brake_smoothness: float  # Std dev of brake application
    steering_smoothness: float  # Std dev of steering angle
    racing_line_error: float  # RMS error from optimal line (meters)
    
    # Raw telemetry (for detailed analysis)
    telemetry: Optional[Dict] = None

@dataclass
class AgentPerformanceReport:
    """Comprehensive agent evaluation report."""
    agent_name: str
    model_path: str
    n_episodes: int
    
    # Lap Time Statistics
    lap_times: npt.NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    mean_lap_time: float = 0.0
    std_lap_time: float = 0.0
    best_lap_time: float = np.inf
    
    # Safety
    completion_rate: float = 0.0  # % of episodes finished
    violations_per_lap: float = 0.0
    crash_rate: float = 0.0
    
    # Efficiency
    mean_energy_efficiency: float = 0.0
    mean_speed: float = 0.0
    
    # Quality
    mean_smoothness: float = 0.0  # Combined smoothness metric
    mean_racing_line_error: float = 0.0
    
    # Raw episode data
    episodes: List[EpisodeMetrics] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Export to JSON-serializable dict."""
        return {
            'agent_name': self.agent_name,
            'model_path': str(self.model_path),
            'n_episodes': self.n_episodes,
            'lap_time_stats': {
                'mean': float(self.mean_lap_time),
                'std': float(self.std_lap_time),
                'best': float(self.best_lap_time),
            },
            'safety': {
                'completion_rate': float(self.completion_rate),
                'violations_per_lap': float(self.violations_per_lap),
                'crash_rate': float(self.crash_rate),
            },
            'efficiency': {
                'energy_efficiency': float(self.mean_energy_efficiency),
                'average_speed': float(self.mean_speed),
            },
            'quality': {
                'smoothness': float(self.mean_smoothness),
                'racing_line_error': float(self.mean_racing_line_error),
            }
        }
    
    def save(self, path: Path):
        """Save report to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"📊 Report saved to {path}")


class AgentEvaluator:
    """
    Senior Engineer Level Agent Evaluation System
    
    Evaluates trained agents with F1-specific metrics:
    - Performance (lap times, speed)
    - Safety (violations, crashes)
    - Efficiency (energy, tires)
    - Quality (smoothness, racing line)
    """
    
    def __init__(self, env, verbose: bool = True):
        """
        Initialize evaluator.
        
        Args:
            env: F1Environment2026 instance
            verbose: Print progress
        """
        self.env = env
        self.verbose = verbose
    
    def evaluate(
        self,
        agent,
        n_episodes: int = 10,
        model_name: str = "trained_agent",
        model_path: Optional[str] = None
    ) -> AgentPerformanceReport:
        """
        Run comprehensive evaluation.
        
        Args:
            agent: Trained F1Agent
            n_episodes: Number of evaluation episodes
            model_name: Name for reporting
            model_path: Path to loaded model
            
        Returns:
            AgentPerformanceReport with all metrics
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"AGENT EVALUATION: {model_name}")
            print(f"{'='*60}\n")
            print(f"Running {n_episodes} evaluation episodes...")
        
        episodes = []
        for ep in range(n_episodes):
            if self.verbose:
                print(f"\nEpisode {ep + 1}/{n_episodes}:")
            
            metrics = self._run_episode(agent, ep)
            episodes.append(metrics)
            
            if self.verbose:
                status = "✅ Completed" if metrics.completed else "❌ Crashed"
                print(f"  {status} - Lap: {metrics.lap_time:.2f}s, Speed: {metrics.average_speed:.1f} kph")
        
        # Compute aggregate statistics
        report = self._compute_report(episodes, model_name, model_path or "unknown")
        
        if self.verbose:
            self._print_report(report)
        
        return report
    
    def _run_episode(self, agent, episode_id: int) -> EpisodeMetrics:
        """Run a single evaluation episode."""
        obs, _ = self.env.reset(seed=episode_id + 1000)  # Fixed seeds for reproducibility
        
        # Telemetry tracking
        telemetry = {
            'speed': [],
            'throttle': [],
            'brake': [],
            'steering': [],
            'energy_deployed': 0.0,
        }
        
        total_steps = 0
        lap_time = 0.0
        track_violations = 0
        crashed = False
        
        for step in range(9000):  # Max 90s
            # Predict action (deterministic for evaluation)
            action, _ = agent.predict(obs, deterministic=True)
            
            # Step environment
            obs, reward, done, truncated, info = self.env.step(action)
            
            # Track telemetry
            state = self.env.state
            telemetry['speed'].append(np.linalg.norm(state.velocity) * 3.6)
            telemetry['throttle'].append(action[1])
            telemetry['brake'].append(action[2])
            telemetry['steering'].append(action[0])
            telemetry['energy_deployed'] = state.energy_deployed_this_lap
            
            lap_time += self.env.dt
            total_steps += 1
            
            # Check violations
            if abs(state.lateral_offset) > 5.0:
                track_violations += 1
            
            if done or truncated:
                crashed = not (state.lap_number >= 1)  # Completed lap check
                break
        
        # Compute metrics
        speeds = np.array(telemetry['speed'])
        throttle_changes = np.diff(telemetry['throttle'])
        brake_changes = np.diff(telemetry['brake'])
        steering_changes = np.diff(telemetry['steering'])
        
        return EpisodeMetrics(
            episode_id=episode_id,
            lap_time=lap_time,
            completed=(not crashed and total_steps < 9000),
            track_violations=track_violations,
            crash=crashed,
            average_speed=speeds.mean(),
            max_speed=speeds.max(),
            energy_deployed=telemetry['energy_deployed'],
            energy_efficiency=min(1.0, telemetry['energy_deployed'] / 8.5) if telemetry['energy_deployed'] > 0 else 0.0,
            throttle_smoothness=throttle_changes.std(),
            brake_smoothness=brake_changes.std(),
            steering_smoothness=steering_changes.std(),
            racing_line_error=0.0,  # TODO: Implement racing line tracking
            telemetry=telemetry
        )
    
    def _compute_report(
        self,
        episodes: List[EpisodeMetrics],
        model_name: str,
        model_path: str
    ) -> AgentPerformanceReport:
        """Aggregate episode metrics into report."""
        completed_episodes = [e for e in episodes if e.completed]
        
        report = AgentPerformanceReport(
            agent_name=model_name,
            model_path=model_path,
            n_episodes=len(episodes),
            episodes=episodes
        )
        
        if completed_episodes:
            lap_times = np.array([e.lap_time for e in completed_episodes])
            report.lap_times = lap_times
            report.mean_lap_time = lap_times.mean()
            report.std_lap_time = lap_times.std()
            report.best_lap_time = lap_times.min()
            
            report.mean_energy_efficiency = np.mean([e.energy_efficiency for e in completed_episodes])
            report.mean_speed = np.mean([e.average_speed for e in completed_episodes])
            
            # Smoothness: inverse of control changes (lower std = smoother)
            smoothness_scores = []
            for e in completed_episodes:
                smoothness = 1.0 / (1.0 + e.throttle_smoothness + e.brake_smoothness + e.steering_smoothness)
                smoothness_scores.append(smoothness)
            report.mean_smoothness = np.mean(smoothness_scores)
        
        report.completion_rate = len(completed_episodes) / len(episodes)
        report.crash_rate = sum(1 for e in episodes if e.crash) / len(episodes)
        report.violations_per_lap = np.mean([e.track_violations for e in episodes])
        
        return report
    
    def _print_report(self, report: AgentPerformanceReport):
        """Pretty print evaluation report."""
        print(f"\n{'='*60}")
        print(f"EVALUATION RESULTS: {report.agent_name}")
        print(f"{'='*60}\n")
        
        print(f"📊 Lap Time Statistics:")
        print(f"  Mean: {report.mean_lap_time:.2f}s")
        print(f"  Best: {report.best_lap_time:.2f}s")
        print(f"  Std:  {report.std_lap_time:.2f}s")
        
        print(f"\n🛡️  Safety Metrics:")
        print(f"  Completion Rate: {report.completion_rate*100:.1f}%")
        print(f"  Crash Rate: {report.crash_rate*100:.1f}%")
        print(f"  Violations/Lap: {report.violations_per_lap:.1f}")
        
        print(f"\n⚡ Efficiency:")
        print(f"  Energy Efficiency: {report.mean_energy_efficiency*100:.1f}%")
        print(f"  Average Speed: {report.mean_speed:.1f} kph")
        
        print(f"\n🎨 Driving Quality:")
        print(f"  Smoothness Score: {report.mean_smoothness:.3f}")
        
        print(f"\n{'='*60}\n")


def main():
    """Demo: Evaluate a trained agent."""
    from src.simulation.environment import F1Environment2026
    from src.brain.agent import F1Agent
    from stable_baselines3.common.vec_env import DummyVecEnv
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python agent_evaluator.py <path_to_model>")
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    print(f"\n🔍 Loading model: {model_path}")
    
    # Create environment
    def make_env():
        return F1Environment2026(normalize_observations=True)
    
    env_raw = make_env()
    env_vec = DummyVecEnv([make_env])
    
    # Load agent
    agent = F1Agent(env=env_vec, verbose=0)
    agent.load(model_path)
    
    # Evaluate
    evaluator = AgentEvaluator(env_raw, verbose=True)
    report = evaluator.evaluate(
        agent,
        n_episodes=10,
        model_name="Janus_Championship_V1",
        model_path=model_path
    )
    
    # Save report
    output_path = Path("evaluation_results") / f"{report.agent_name}_report.json"
    output_path.parent.mkdir(exist_ok=True)
    report.save(output_path)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📄 Full report saved to: {output_path}")


if __name__ == "__main__":
    main()
