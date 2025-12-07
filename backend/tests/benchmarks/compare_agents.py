import os
import sys
import pandas as pd

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.validation.benchmark_runner import BenchmarkRunner
from src.brain.agent import F1Agent
from src.control.pid import PIDController
from src.simulation.environment import F1Environment2026

def main():
    print("Starting Comparative Benchmark...")
    runner = BenchmarkRunner(render=False)
    
    # 1. Run PID Baseline
    pid = PIDController()
    pid_result = runner.run_pid(pid, laps=3)
    
    # 2. Run AI Agent
    # Note: In a real scenario, we load a trained model.
    # Here we initialize a fresh one for demonstration if no model exists.
    # Ideally, we should point to a model artifact.
    env = F1Environment2026()
    agent = F1Agent(env)
    
    # Try to load model if exists
    model_path = "models/ppo_f1_latest.zip"
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print("Warning: No trained model found. Using random initialization.")
        
    ai_result = runner.run_agent(agent, laps=3)
    
    # 3. Generate Report
    results = [pid_result, ai_result]
    
    df = pd.DataFrame([
        {
            "Driver": r.driver_name,
            "Best Lap": r.best_lap_time,
            "Avg Lap": r.avg_lap_time,
            "Consistency (Std)": r.consistency_std,
            "Collisions": r.collisions
        }
        for r in results
    ])
    
    print("\nBenchmark Results:")
    print(df.to_markdown(index=False))
    
    # Save to file
    df.to_csv("tests/benchmarks/benchmark_results.csv", index=False)
    print("\nResults saved to tests/benchmarks/benchmark_results.csv")

if __name__ == "__main__":
    main()
