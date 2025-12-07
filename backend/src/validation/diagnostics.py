"""
Senior Engineer Root Cause Analysis Tool

Analyzes training logs and agent behavior to diagnose failures.
Provides actionable recommendations for fixes.
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, List

class TrainingDiagnostics:
    """Diagnostic tools for failed training runs."""
    
    def __init__(self, training_dir: Path):
        self.training_dir = Path(training_dir)
        self.tensorboard_dir = training_dir / "tensorboard"
        self.eval_results = None
    
    def load_evaluation_results(self, eval_file: Path):
        """Load evaluation results JSON."""
        with open(eval_file, 'r') as f:
            self.eval_results = json.load(f)
    
    def analyze_failure_modes(self):
        """Analyze why training failed."""
        print("\n" + "="*70)
        print("ROOT CAUSE ANALYSIS - STAGE 1 FAILURE")
        print("="*70 + "\n")
        
        if not self.eval_results:
            print("❌ No evaluation results loaded")
            return
        
        results = self.eval_results
        
        print(f"📊 Evaluation Metrics:")
        print(f"   Completion Rate: {results['completion_rate']:.1f}% (Target: 80%)")
        print(f"   Episode Length: {results['mean_episode_length']:.0f} steps")
        print(f"   Speed: {results['mean_speed_kmh']:.1f} km/h")
        print(f"   Reward: {results['mean_reward']:.1f}")
        
        print(f"\n🔍 Failure Mode Analysis:\n")
        
        # Diagnosis 1: Speed too low
        if results['mean_speed_kmh'] < 60:
            print("❌ ISSUE 1: Speed Too Low")
            print(f"   Agent averaging {results['mean_speed_kmh']:.1f} km/h (cap is 100 km/h)")
            print("   → Agent is being overly cautious")
            print("   → Possible cause: Survival penalty too high")
            print("   → Fix: Increase forward progress reward weight\n")
        
        # Diagnosis 2: 0% completion
        if results['completion_rate'] == 0:
            print("❌ ISSUE 2: Zero Lap Completion")
            print("   All episodes crashed before completing lap")
            print("   → Agent hasn't learned racing line")
            print("   → Possible cause: Not enough exploration")
            print("   → Fix: Increase entropy coefficient OR training time\n")
        
        # Diagnosis 3: Positive rewards but crashes
        if results['mean_reward'] > 0 and results['completion_rate'] == 0:
            print("❌ ISSUE 3: Reward Hacking")
            print(f"   Positive reward ({results['mean_reward']:.1f}) but crashes")
            print("   → Agent found local optimum (go slow, survive longer)")
            print("   → Not learning to complete laps")
            print("   → Fix: Add lap progress bonus, reduce survival weight\n")
        
        # Diagnosis 4: Episode length vs training
        print("❌ ISSUE 4: Episode Length Plateau")
        print(f"   Mean episode length: {results['mean_episode_length']:.0f} steps")
        print("   → Not reaching lap completion (~9000 steps)")
        print("   → Agent is stuck in early crash pattern")
        print("   → Fix: Curriculum too hard, need easier Stage 0\n")
    
    def generate_recommendations(self):
        """Generate actionable fix recommendations."""
        print("="*70)
        print("RECOMMENDED FIXES")
        print("="*70 + "\n")
        
        print("🔧 FIX 1: Add Stage 0 (Pre-Crawl)")
        print("   - Track width: 3x (30m - very wide)")
        print("   - Max speed: 50 km/h (very safe)")
        print("   - Training: 100K steps")
        print("   - Goal: 60% completion (easier threshold)\n")
        
        print("🔧 FIX 2: Adjust Reward Function")
        print("   - Reduce survival weight: 10.0 → 5.0")
        print("   - Increase progress weight: 1.0 → 5.0")
        print("   - Add lap progress bonus: +50 for each 10% of lap\n")
        
        print("🔧 FIX 3: Increase Training Time")
        print("   - Current: 50K steps")
        print("   - Recommended: 200K steps")
        print("   - Rationale: Agent needs more time to explore\n")
        
        print("🔧 FIX 4: Hyperparameter Tuning")
        print("   - Entropy coefficient: 0.03 → 0.05 (more exploration)")
        print("   - Learning rate: 5e-4 → 3e-4 (more stable)")
        print("   - Clip range: 0.2 → 0.1 (smaller policy updates)\n")
        
        print("="*70)
        print("PRIORITY: Start with FIX 1 (Stage 0) + FIX 2 (Reward)")
        print("="*70 + "\n")


def run_diagnostics(training_dir: str, eval_file: str):
    """Run full diagnostic analysis."""
    diagnostics = TrainingDiagnostics(Path(training_dir))
    
    if Path(eval_file).exists():
        diagnostics.load_evaluation_results(Path(eval_file))
        diagnostics.analyze_failure_modes()
        diagnostics.generate_recommendations()
    else:
        print(f"❌ Evaluation file not found: {eval_file}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python diagnostics.py <training_dir> <eval_results.json>")
        sys.exit(1)
    
    training_dir = sys.argv[1]
    eval_file = sys.argv[2]
    
    run_diagnostics(training_dir, eval_file)
