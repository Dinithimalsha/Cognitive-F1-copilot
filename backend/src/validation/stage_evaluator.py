"""
Automated Stage Evaluation Pipeline

Senior Engineer Implementation:
- Runs N episodes per stage
- Computes success metrics
- Determines if stage should advance
- Generates detailed reports
"""
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple
from dataclasses import dataclass

from src.simulation.curriculum_env import make_curriculum_env
from src.brain.agent import F1Agent
from stable_baselines3.common.vec_env import DummyVecEnv


@dataclass
class StageEvaluationResults:
    """Results from evaluating a trained agent on a curriculum stage."""
    stage: int
    n_episodes: int
    completion_rate: float
    mean_episode_length: float
    mean_speed_kmh: float
    mean_reward: float
    passed: bool
    threshold: float
    
    def to_dict(self):
        return {
            'stage': self.stage,
            'n_episodes': self.n_episodes,
            'completion_rate': self.completion_rate * 100,
            'mean_episode_length': self.mean_episode_length,
            'mean_speed_kmh': self.mean_speed_kmh,
            'mean_reward': self.mean_reward,
            'passed': self.passed,
            'threshold_required': self.threshold * 100
        }


class CurriculumStageEvaluator:
    """
    Evaluates trained agents against stage-specific success criteria.
    
    Success Criteria:
    - Stage 1: 80% lap completion
    - Stage 2: 90% lap completion
    - Stage 3: 95% lap completion + <90s lap time
    """
    
    STAGE_THRESHOLDS = {
        1: 0.80,
        2: 0.90,
        3: 0.95
    }
    
    MAX_LAP_TIME_STAGE3 = 90.0  # seconds
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
    
    def evaluate_stage(
        self,
        agent,
        stage: int,
        n_episodes: int = 20
    ) -> StageEvaluationResults:
        """
        Evaluate agent performance on a curriculum stage.
        
        Args:
            agent: Trained F1Agent
            stage: Curriculum stage (1, 2, or 3)
            n_episodes: Number of eval episodes
            
        Returns:
            StageEvaluationResults with pass/fail determination
        """
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"EVALUATING STAGE {stage} ({n_episodes} episodes)")
            print(f"{'='*60}\n")
        
        env = make_curriculum_env(stage=stage, seed=1000)
        
        completions = 0
        episode_lengths = []
        speeds = []
        rewards = []
        lap_times = []
        
        for ep in range(n_episodes):
            obs, _ = env.reset(seed=1000 + ep)
            
            ep_length = 0
            ep_reward = 0
            ep_speeds = []
            completed = False
            
            for step in range(9000):  # Max 90s
                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                
                ep_length += 1
                ep_reward += reward
                
                speed_kmh = np.linalg.norm(env.env.state.velocity) * 3.6
                ep_speeds.append(speed_kmh)
                
                if done or truncated:
                    # Check if completed lap (not crashed)
                    if env.env.state.lap_number >= 1:
                        completed = True
                        lap_time = env.env.state.current_lap_time
                        lap_times.append(lap_time)
                    break
            
            if completed:
                completions += 1
            
            episode_lengths.append(ep_length)
            speeds.extend(ep_speeds)
            rewards.append(ep_reward)
            
            if self.verbose:
                status = "✅ Complete" if completed else "❌ Crashed"
                print(f"Episode {ep+1}: {status}, Steps={ep_length}, Reward={ep_reward:.1f}")
        
        # Compute metrics
        completion_rate = completions / n_episodes
        mean_length = np.mean(episode_lengths)
        mean_speed = np.mean(speeds) if speeds else 0.0
        mean_reward = np.mean(rewards)
        mean_lap_time = np.mean(lap_times) if lap_times else float('inf')
        
        # Check pass/fail
        threshold = self.STAGE_THRESHOLDS[stage]
        
        if stage == 3:
            # Stage 3 requires both completion rate AND lap time
            passed = (completion_rate >= threshold) and (mean_lap_time < self.MAX_LAP_TIME_STAGE3)
        else:
            passed = completion_rate >= threshold
        
        results = StageEvaluationResults(
            stage=stage,
            n_episodes=n_episodes,
            completion_rate=completion_rate,
            mean_episode_length=mean_length,
            mean_speed_kmh=mean_speed,
            mean_reward=mean_reward,
            passed=passed,
            threshold=threshold
        )
        
        if self.verbose:
            self._print_results(results, mean_lap_time if stage == 3 else None)
        
        env.close()
        return results
    
    def _print_results(self, results: StageEvaluationResults, lap_time: float = None):
        """Pretty print evaluation results."""
        print(f"\n{'='*60}")
        print(f"STAGE {results.stage} EVALUATION RESULTS")
        print(f"{'='*60}\n")
        
        print(f"📊 Completion Rate: {results.completion_rate*100:.1f}% (Target: {results.threshold*100}%)")
        print(f"📈 Mean Episode Length: {results.mean_episode_length:.0f} steps")
        print(f"🏎️  Mean Speed: {results.mean_speed_kmh:.1f} km/h")
        print(f"💰 Mean Reward: {results.mean_reward:.1f}")
        
        if lap_time:
            print(f"⏱️  Mean Lap Time: {lap_time:.2f}s (Target: <{self.MAX_LAP_TIME_STAGE3}s)")
        
        status = "✅ PASSED" if results.passed else "❌ FAILED"
        print(f"\n{status}\n")
        print(f"{'='*60}\n")


def evaluate_and_save(model_path: str, stage: int, output_dir: Path):
    """
    Convenience function to load model, evaluate, and save results.
    
    Args:
        model_path: Path to trained model
        stage: Curriculum stage
        output_dir: Directory to save results
    """
    from stable_baselines3 import PPO
    
    print(f"\n🔍 Loading model: {model_path}")
    
    # Create dummy env for model loading
    def make_env():
        return make_curriculum_env(stage=stage)
    
    env = DummyVecEnv([make_env])
    
    # Load agent
    agent = F1Agent(env=env, verbose=0)
    agent.load(model_path)
    
    # Evaluate
    evaluator = CurriculumStageEvaluator(verbose=True)
    results = evaluator.evaluate_stage(agent, stage=stage, n_episodes=20)
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"stage_{stage}_evaluation.json"
    
    with open(results_path, 'w') as f:
        json.dump(results.to_dict(), f, indent=2)
    
    print(f"📄 Results saved to: {results_path}")
    
    env.close()
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python stage_evaluator.py <model_path> <stage>")
        print("Example: python stage_evaluator.py models/stage_1/best/best_model 1")
        sys.exit(1)
    
    model_path = sys.argv[1]
    stage = int(sys.argv[2])
    output_dir = Path("evaluation_results") / f"stage_{stage}"
    
    results = evaluate_and_save(model_path, stage, output_dir)
    
    sys.exit(0 if results.passed else 1)
