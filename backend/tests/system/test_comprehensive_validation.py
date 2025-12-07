"""
Comprehensive System Validation Suite - Phase 18-20

Senior Engineer Level Testing:
1. Physics Engine Validation
2. Environment Observation/Action Spaces
3. Reward Function Sanity Checks
4. Agent Initialization
5. Training Loop Dry Run
"""
import numpy as np
import sys
from pathlib import Path

def test_phase18_physics():
    """Validate Phase 18 physics improvements."""
    from src.simulation.physics_engine import PhysicsEngine
    from src.simulation.models import VehicleConfig, VehicleState, ControlInputs
    from src.simulation.track import ProceduralTrackGenerator
    
    print("\n=== Phase 18: Physics Engine Validation ===")
    
    config = VehicleConfig()
    track = ProceduralTrackGenerator.generate_circular_track(radius=1000.0)
    engine = PhysicsEngine(config, track, dt=0.01)
    
    state = VehicleState()
    state.position = np.array([0.0, -1000.0, 0.0])
    controls = ControlInputs(throttle=0.8, energy_deploy_request=1.0)
    
    # Test 100 steps
    for _ in range(100):
        engine.step(state, controls)
    
    # Validate RPM is realistic
    assert 10_500 <= state.rpm <= 15_000, f"RPM out of range: {state.rpm}"
    
    # Validate gear is shifting
    assert 1 <= state.gear <= 8, f"Gear invalid: {state.gear}"
    
    # Validate speed is increasing
    speed_kmh = np.linalg.norm(state.velocity) * 3.6
    assert speed_kmh > 50, f"Speed too low: {speed_kmh}"
    
    print(f"✅ Physics OK: Speed={speed_kmh:.1f} kph, RPM={state.rpm:.0f}, Gear={state.gear}")
    return True

def test_phase19_5_foresight():
    """Validate Phase 19.5 lookahead observations."""
    from src.simulation.environment import F1Environment2026
    
    print("\n=== Phase 19.5: Foresight Validation ===")
    
    env = F1Environment2026(normalize_observations=False)
    obs, _ = env.reset(seed=42)
    
    # Check observation space
    assert obs.shape == (76,), f"Wrong obs shape: {obs.shape}"
    
    # Extract lookahead
    lookahead = obs[-12:]
    assert len(lookahead) == 12, f"Lookahead count wrong: {len(lookahead)}"
    
    # Check for NaN/Inf
    assert not np.isnan(lookahead).any(), "Lookahead contains NaN"
    assert not np.isinf(lookahead).any(), "Lookahead contains Inf"
    
    # Step and verify lookahead changes
    action = np.array([0.0, 0.5, 0.0, -1.0, 0.0])
    obs2, _, _, _, _ = env.step(action)
    lookahead2 = obs2[-12:]
    
    # Lookahead should change as car moves
    assert not np.allclose(lookahead, lookahead2), "Lookahead not updating"
    
    print(f"✅ Foresight OK: {len(lookahead)} points, range=[{lookahead.min():.3f}, {lookahead.max():.3f}]")
    return True

def test_phase19_reward_function():
    """Validate Phase 19 reward refinements."""
    from src.simulation.environment import F1Environment2026
    
    print("\n=== Phase 19: Reward Function Validation ===")
    
    env = F1Environment2026(normalize_observations=False)
    obs, _ = env.reset(seed=42)
    
    # Test wheelspin penalty
    action_wheelspin = np.array([0.0, 1.0, 0.0, -1.0, 0.0])  # Full throttle at low speed
    obs, reward_spin, done, truncated, info = env.step(action_wheelspin)
    
    # Test moderate throttle
    env.reset(seed=42)
    action_moderate = np.array([0.0, 0.3, 0.0, -1.0, 0.0])
    obs, reward_mod, done, truncated, info = env.step(action_moderate)
    
    assert reward_spin < reward_mod, f"Wheelspin not penalized: {reward_spin:.2f} vs {reward_mod:.2f}"
    
    print(f"✅ Reward OK: Wheelspin penalty detected ({reward_spin:.2f} < {reward_mod:.2f})")
    return True

def test_phase20_agent():
    """Validate Phase 20 agent initialization."""
    from src.simulation.environment import F1Environment2026
    from src.brain.agent import F1Agent
    from stable_baselines3.common.vec_env import DummyVecEnv
    
    print("\n=== Phase 20: Agent Initialization Validation ===")
    
    def make_env():
        return F1Environment2026(normalize_observations=True)
    
    env = DummyVecEnv([make_env])
    
    # Test with Phase 20 hyperparameters
    agent = F1Agent(
        env=env,
        ent_coef=0.01,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        verbose=0
    )
    
    # Test prediction
    obs = env.reset()
    action, _ = agent.predict(obs, deterministic=True)
    
    assert action.shape == (1, 5), f"Action shape wrong: {action.shape}"
    assert np.all(np.abs(action[0, :3]) <= 1.0), f"Action out of bounds: {action}"
    
    print(f"✅ Agent OK: Initialized with ent_coef=0.01, action shape={action.shape}")
    return True

def test_training_loop_dry_run():
    """Validate training loop can run without errors."""
    from src.simulation.environment import F1Environment2026
    from src.brain.agent import F1Agent
    from stable_baselines3.common.vec_env import DummyVecEnv
    
    print("\n=== Training Loop Dry Run (100 steps) ===")
    
    def make_env():
        return F1Environment2026(normalize_observations=True)
    
    env = DummyVecEnv([make_env] * 1)
    agent = F1Agent(env, verbose=0, n_steps=64, batch_size=32)
    
    # Train for minimal steps
    agent.train(total_timesteps=100, progress_bar=False)
    
    # Test prediction after training
    obs = env.reset()
    action, _ = agent.predict(obs, deterministic=True)
    
    print(f"✅ Training Loop OK: 100 steps completed, agent functional")
    return True

def run_all_tests():
    """Run comprehensive validation suite."""
    print("\n" + "="*60)
    print("COMPREHENSIVE SYSTEM VALIDATION - PHASE 18-20")
    print("="*60)
    
    tests = [
        ("Phase 18 Physics", test_phase18_physics),
        ("Phase 19.5 Foresight", test_phase19_5_foresight),
        ("Phase 19 Reward", test_phase19_reward_function),
        ("Phase 20 Agent", test_phase20_agent),
        ("Training Loop", test_training_loop_dry_run),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            success = test_func()
            results.append((name, "PASS", None))
        except Exception as e:
            results.append((name, "FAIL", str(e)))
            print(f"❌ {name} FAILED: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    passed = sum(1 for _, status, _ in results if status == "PASS")
    total = len(results)
    
    for name, status, error in results:
        icon = "✅" if status == "PASS" else "❌"
        print(f"{icon} {name}: {status}")
        if error:
            print(f"   Error: {error}")
    
    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} tests passed")
    print(f"{'='*60}\n")
    
    if passed == total:
        print("🎉 ALL SYSTEMS OPERATIONAL - READY FOR FULL TRAINING")
        return 0
    else:
        print("⚠️  ERRORS DETECTED - FIX REQUIRED BEFORE TRAINING")
        return 1

if __name__ == "__main__":
    sys.exit(run_all_tests())
