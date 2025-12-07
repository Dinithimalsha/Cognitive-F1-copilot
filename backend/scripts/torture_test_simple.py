"""
Simplified Torture Test: Component Degradation Validation

Direct component degradation testing without episode limits.
Tests all 4 components under maximum stress.
"""

import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.simulation.reliability.component_health import (
    MGU_K_Health,
    EnergyStoreHealth,
    ActiveAeroHealth,
    ICEHealth
)


def torture_test_components(n_laps=50):
    """
    Direct torture test of component degradation.
    
    Simulates 50 laps at maximum power without environment overhead.
    """
    
    print(f"\n{'='*80}")
    print("TORTURE TEST: 50 Laps Maximum Power Degradation")
    print(f"{'='*80}\n")
    
    # Initialize components
    components = {
        'mgu_k': MGU_K_Health(),
        'battery': EnergyStoreHealth(),
        'aero': ActiveAeroHealth(),
        'ice': ICEHealth()
    }
    
    # Max power parameters
    lap_duration = 90.0  # seconds
    dt = 0.1  # timestep
    steps_per_lap = int(lap_duration / dt)
    
    results = {
        "laps": [],
        "degradation_rates": {}
    }
    
    print(f"{'Lap':<6} {'MGU-K':<10} {'Battery':<10} {'Aero':<10} {'ICE':<10} {'Min Health':<12}")
    print(f"{'-'*70}")
    
    for lap in range(1, n_laps + 1):
        # Simulate one lap at max power
        for step in range(steps_per_lap):
            # MGU-K: Max power
            components['mgu_k'].update(
                power_output=350.0,  # 350kW max
                temperature=150.0,   # High temp
                dt=dt
            )
            
            # Battery: Max discharge
            components['battery'].update(
                temperature=90.0,
                charge_rate=0.0,
                discharge_rate=100.0,  # Max discharge
                dt=dt
            )
            
            # Aero: Frequent switching (10 per lap)
            if step % (steps_per_lap // 10) == 0:
                components['aero'].record_actuation(
                    speed=300.0,
                    aero_load=2000.0
                )
            components['aero'].update(dt=dt)
            
            # ICE: High RPM
            components['ice'].update(
                rpm=12000,  # Max RPM
                torque=300.0,
                fuel_mix='rich',  # Rich mix = more stress
                dt=dt
            )
        
        # Record health after lap
        health = {
            'mgu_k': components['mgu_k'].state_of_health,
            'battery': components['battery'].capacity_percentage,
            'aero': components['aero'].actuator_health,
            'ice': components['ice'].engine_health
        }
        
        min_health = min(health.values())
        
        results["laps"].append({
            "lap": lap,
            "health": health,
            "min_health": min_health
        })
        
        # Print progress
        status = ""
        if min_health < 20:
            status = "🚨 CRITICAL"
        elif min_health < 50:
            status = "⚠️  WARNING"
        else:
            status = "✅ OK"
        
        print(f"{lap:<6} {health['mgu_k']:<10.2f} {health['battery']:<10.2f} "
              f"{health['aero']:<10.2f} {health['ice']:<10.2f} {min_health:<8.2f} {status}")
        
        # Check for failure
        if min_health <= 0:
            failed_comp = [k for k, v in health.items() if v <= 0][0]
            print(f"\n❌ COMPONENT FAILURE at Lap {lap}: {failed_comp}")
            break
    
    # Calculate degradation rates
    print(f"\n{'='*80}")
    print("DEGRADATION ANALYSIS")
    print(f"{'='*80}")
    
    if len(results["laps"]) > 0:
        initial = results["laps"][0]["health"]
        final = results["laps"][-1]["health"]
        laps_completed = len(results["laps"])
        
        print(f"\nComponent Degradation over {laps_completed} laps:")
        for comp in ['mgu_k', 'battery', 'aero', 'ice']:
            degradation = initial[comp] - final[comp]
            rate_per_lap = degradation / laps_completed
            remaining_laps = final[comp] / rate_per_lap if rate_per_lap > 0 else float('inf')
            
            results["degradation_rates"][comp] = {
                "total_degradation": degradation,
                "rate_per_lap": rate_per_lap,
                "estimated_life_laps": 100.0 / rate_per_lap if rate_per_lap > 0 else float('inf')
            }
            
            print(f"  {comp:10s}: {degradation:6.2f}% total ({rate_per_lap:.3f}% per lap)")
            if rate_per_lap > 0:
                print(f"               Estimated life: {100.0/rate_per_lap:.1f} laps")
    
    # Save results
    output_file = "results/torture_test_simple.json"
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Results saved to: {output_file}\n")
    print(f"{'='*80}\n")
    
    return results


if __name__ == "__main__":
    torture_test_components(n_laps=50)
