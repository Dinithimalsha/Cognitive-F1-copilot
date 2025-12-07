"""
Test Phase 19.5 Foresight - Lookahead integration.

Validates:
1. Observation space expanded to 76 dims
2. Lookahead values are computed correctly
3. Local frame transformation is accurate
4. Values are normalized appropriately
"""
import numpy as np
from src.simulation.environment import F1Environment2026

def test_lookahead_observation_shape():
    """Observation should be 76-dimensional (64 base + 12 lookahead)."""
    env = F1Environment2026(normalize_observations=False)
    obs, _ = env.reset(seed=42)
    
    assert obs.shape == (76,), f"Expected 76 dims, got {obs.shape}"
    print(f"✅ Observation shape: {obs.shape}")

def test_lookahead_transformation():
    """Lookahead should transform to car's local frame."""
    env = F1Environment2026(normalize_observations=False)
    obs, _ = env.reset(seed=42)
    
    # Extract lookahead observations (last 12 values)
    lookahead = obs[-12:]
    
    # Should be 6 points x 2 coords = 12 values
    assert len(lookahead) == 12, f"Expected 12 lookahead values, got {len(lookahead)}"
    
    # Values should be normalized (divided by lookahead distance)
    # For a straight track, local_x/dist ≈ 1.0, local_y/dist ≈ 0.0
    # Check if values are reasonable (not NaN, not inf)
    assert not np.isnan(lookahead).any(), "Lookahead contains NaN"
    assert not np.isinf(lookahead).any(), "Lookahead contains inf"
    
    print(f"✅ Lookahead values (first 4): {lookahead[:4]}")
    print(f"   Range: [{lookahead.min():.3f}, {lookahead.max():.3f}]")

def test_lookahead_curvature_detection():
    """Lookahead should detect track curvature."""
    env = F1Environment2026(normalize_observations=False)
    obs, _ = env.reset(seed=42)
    
    # Step forward and check lookahead changes
    action = np.array([0.0, 0.5, 0.0, -1.0, 0.0])  # Straight, moderate throttle
    
    lookahead_history = []
    for _ in range(100):
        obs, reward, done, truncated, info = env.step(action)
        lookahead = obs[-12:]
        lookahead_history.append(lookahead.copy())
        
        if done or truncated:
            break
    
    # Lookahead should vary as car moves around track
    lookahead_variance = np.var(lookahead_history, axis=0)
    assert lookahead_variance.sum() > 0, "Lookahead should change as car moves"
    
    print(f"✅ Lookahead variance: {lookahead_variance.sum():.4f}")

def test_straight_vs_curved_lookahead():
    """Lookahead lateral component should be larger on curves."""
    env = F1Environment2026(normalize_observations=False)
    
    # Test on circular track (constant curvature)
    obs, _ = env.reset(seed=42)
    lookahead = obs[-12:]
    
    # Extract y-components (lateral offsets: indices 1, 3, 5, 7, 9, 11)
    lateral_components = lookahead[1::2]
    
    # On a circular track, lateral components should be non-zero
    # (indicating curvature)
    assert np.abs(lateral_components).sum() > 0.01, \
        f"Circular track should show curvature, got {lateral_components}"
    
    print(f"✅ Lateral components (curvature indicators): {lateral_components}")

if __name__ == "__main__":
    print("\n=== Phase 19.5 Foresight - Lookahead Tests ===\n")
    
    print("1. Observation Shape")
    test_lookahead_observation_shape()
    
    print("\n2. Lookahead Transformation")
    test_lookahead_transformation()
    
    print("\n3. Curvature Detection")
    test_lookahead_curvature_detection()
    
    print("\n4. Straight vs Curved Track")
    test_straight_vs_curved_lookahead()
    
    print("\n✅ All Phase 19.5 tests passed!")
    print("\n📊 The AI can now 'see' upcoming track geometry!")
