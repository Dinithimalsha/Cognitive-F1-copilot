"""
Torture Test: Max Power Degradation Validation

Phase 34: Reliability Oracle - Torture Testing
Senior Engineer Implementation

Purpose:
- Validate component degradation rates over extended racing
- Test failure prediction accuracy
- Verify realistic endurance racing behavior
- Stress test all 4 components (MGU-K, Battery, Aero, ICE)

Test Scenario:
- 50 laps at maximum power (100% throttle)
- Track component health every lap
- Record degradation curves
- Identify failure points
- Compare with Oracle predictions

Usage:
    python scripts/torture_test.py --laps 50 --output results/torture_test.json
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime
import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation.multi_agent.multi_agent_env import MultiAgentF1Env
from src.simulation.reliability.oracle_service import OracleService


def run_torture_test(
    n_laps: int = 50,
    power_level: float = 1.0,
    output_file: str = None,
    verbose: bool = True
):
    """
    Run torture test with max power over N laps.
    
    Args:
        n_laps: Number of laps to run
        power_level: Throttle level (0-1, default 1.0 = max power)
        output_file: Optional JSON output file
        verbose: Print progress
    
    Returns:
        Dictionary of test results
    """
    
    if verbose:
        print(f"\n{'='*80}")
        print("TORTURE TEST: Max Power Degradation")
        print(f"{'='*80}")
        print(f"Laps: {n_laps}")
        print(f"Power Level: {power_level*100:.0f}%")
        print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}\n")
    
    # Create environment
    env = MultiAgentF1Env(
        num_opponents=0,
        seed=42,
        stress_penalty_weight=1.0,  # Full penalties
        failure_penalty_weight=1.0
    )
    
    # Create Oracle for predictions
    oracle = OracleService(num_simulations=100, random_seed=42)
    
    # Data collection
    results = {
        "test_config": {
            "n_laps": n_laps,
            "power_level": power_level,
            "timestamp": datetime.now().isoformat()
        },
        "lap_data": [],
        "component_degradation": {
            "mgu_k": [],
            "battery": [],
            "aero": [],
            "ice": []
        },
        "failures": [],
        "oracle_predictions": None
    }
    
    # Get initial predictions from Oracle
    if verbose:
        print("🔮 Running Oracle predictions...")
    
    initial_components = {
        'mgu_k': env.component_health['mgu_k'],
        'battery': env.component_health['battery'],
        'aero': env.component_health['aero'],
        'ice': env.component_health['ice']
    }
    
    # Define load profile for max power racing
    load_profile = {
        'power': 350.0,  # Max power (kW)
        'temp': 150.0,   # High temperature (°C)
    }
    
    # Get predictions for each component
    oracle_predictions = {}
    for comp_name, component in initial_components.items():
        try:
            survival_curve = oracle.predict_survival_curve(
                component,
                comp_name,
                horizon_laps=n_laps,
                load=load_profile
            )
            oracle_predictions[comp_name] = {
                "laps": survival_curve.laps,
                "survival_prob": survival_curve.survival_probability,
                "confidence_lower": survival_curve.confidence_lower,
                "confidence_upper": survival_curve.confidence_upper
            }
        except Exception as e:
            if verbose:
                print(f"⚠️  Oracle prediction failed for {comp_name}: {e}")
    
    results["oracle_predictions"] = oracle_predictions
    
    if verbose:
        print(f"✅ Oracle predictions complete\n")
        print(f"{'Lap':<6} {'MGU-K':<8} {'Battery':<8} {'Aero':<8} {'ICE':<8} {'Status':<15}")
        print(f"{'-'*60}")
    
    # Reset environment
    obs, info = env.reset()
    
    # Run torture test
    lap_count = 0
    step_count = 0
    failed = False
    failure_lap = None
    
    # Assume ~1000 steps per lap (100s lap at 0.1s timestep)
    steps_per_lap = 1000
    
    while lap_count < n_laps and not failed:
        # Action: max throttle, straight ahead
        action = np.array([power_level, 0.0])
        
        obs, reward, terminated, truncated, info = env.step(action)
        step_count += 1
        
        # Record lap data every ~1000 steps
        if step_count % steps_per_lap == 0:
            lap_count += 1
            
            # Get current health
            health = {
                'mgu_k': env.component_health['mgu_k'].state_of_health,
                'battery': env.component_health['battery'].capacity_percentage,
                'aero': env.component_health['aero'].actuator_health,
                'ice': env.component_health['ice'].engine_health
            }
            
            # Record lap data
            lap_data = {
                "lap": lap_count,
                "step": step_count,
                "health": health,
                "reward": float(reward),
                "stress_penalty": float(info.get("stress_penalty", 0.0)),
                "failure_penalty": float(info.get("failure_penalty", 0.0))
            }
            results["lap_data"].append(lap_data)
            
            # Track degradation
            for comp in ["mgu_k", "battery", "aero", "ice"]:
                results["component_degradation"][comp].append(health[comp])
            
            # Check for failure
            if any(h <= 0 for h in health.values()):
                failed = True
                failure_lap = lap_count
                failed_component = [k for k, v in health.items() if v <= 0][0]
                results["failures"].append({
                    "lap": lap_count,
                    "component": failed_component,
                    "health": health
                })
            
            # Print progress
            if verbose:
                status = "🚨 FAILED!" if failed else ("⚠️  Critical" if min(health.values()) < 20 else "✅ Running")
                print(f"{lap_count:<6} {health['mgu_k']:<8.1f} {health['battery']:<8.1f} "
                      f"{health['aero']:<8.1f} {health['ice']:<8.1f} {status:<15}")
        
        # Check termination
        if terminated or truncated:
            if verbose and not failed:
                print(f"\n⚠️  Episode terminated at lap {lap_count}")
            break
    
    # Summary
    if verbose:
        print(f"\n{'='*80}")
        print("TORTURE TEST RESULTS")
        print(f"{'='*80}")
        print(f"Laps Completed: {lap_count}/{n_laps}")
        
        if failed:
            print(f"❌ FAILURE at Lap {failure_lap}: {failed_component}")
        else:
            print(f"✅ NO FAILURES - All components survived!")
        
        print(f"\nFinal Component Health:")
        final_health = results["lap_data"][-1]["health"] if results["lap_data"] else None
        if final_health:
            for comp, health in final_health.items():
                print(f"  {comp:10s}: {health:5.1f}%")
        
        print(f"\nTotal Degradation:")
        if len(results["lap_data"]) > 0:
            initial = results["lap_data"][0]["health"]
            final = results["lap_data"][-1]["health"]
            for comp in ["mgu_k", "battery", "aero", "ice"]:
                degradation = initial[comp] - final[comp]
                print(f"  {comp:10s}: {degradation:5.1f}% ({degradation/lap_count:.2f}% per lap)")
        
        print(f"{'='*80}\n")
    
    # Save results
    if output_file:
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        if verbose:
            print(f"✅ Results saved to: {output_file}\n")
    
    env.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run torture test with max power degradation"
    )
    parser.add_argument(
        "--laps",
        type=int,
        default=50,
        help="Number of laps to run"
    )
    parser.add_argument(
        "--power",
        type=float,
        default=1.0,
        help="Power level (0-1, default: 1.0 = max)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./results/torture_test.json",
        help="Output JSON file"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        results = run_torture_test(
            n_laps=args.laps,
            power_level=args.power,
            output_file=args.output,
            verbose=not args.quiet
        )
    except KeyboardInterrupt:
        print("\n❌ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        raise
