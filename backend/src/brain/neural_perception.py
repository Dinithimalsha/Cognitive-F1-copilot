"""
Phase 24: Neural Perception Extraction

Extracts lookahead ray data from environment for "Glass Brain" visualization.
"""
import numpy as np
from typing import List, Dict
from src.simulation.environment import F1Environment2026


def extract_lookahead_rays(env: F1Environment2026, state) -> List[Dict]:
    """
    Extract and colorize lookahead rays from environment state.
    
    Args:
        env: F1 environment instance
        state: Current vehicle state
        
    Returns:
        List of ray dictionaries with distance, curvature, and color
    """
    if not hasattr(env, 'lookahead_distances'):
        return []  # Graceful degradation
    
    rays = []
    
    # Environment stores lookahead observations in state or internal buffer
    # Lookahead format: [forward_norm, lateral_norm] pairs for each distance
    # We need to extract the curvature (lateral component)
    
    for i, distance in enumerate(env.lookahead_distances):
        # Extract the lateral curvature from observation
        # The observation space has 12 lookahead dims (6 points x 2 coords)
        # They're at the end of the 76-dim observation vector
        
        if hasattr(state, 'lookahead_observations'):
            # If state has lookahead data directly
            lateral_offset = state.lookahead_observations[i * 2 + 1]
        else:
            # Fallback: extract from track query
            try:
                future_pos = env.track.get_position_at(
                    state.track_progress + distance
                )
                dx = future_pos[0] - state.position[0]
                dy = future_pos[1] - state.position[1]
                
                # Transform to car's local frame
                cos_yaw = np.cos(state.heading)
                sin_yaw = np.sin(state.heading)
                local_y = dx * sin_yaw + dy * cos_yaw
                
                # Normalize by distance
                lateral_offset = local_y / distance
            except:
                lateral_offset = 0.0
        
        # Color code by severity
        severity = abs(lateral_offset)
        
        if severity < 0.3:
            color = "green"      # Straight or gentle
        elif severity < 0.6:
            color = "amber"      # Moderate turn
        else:
            color = "red"        # Sharp turn - brake!
        
        rays.append({
            "distance": float(distance),
            "curvature": float(lateral_offset),
            "color": color
        })
    
    return rays


def create_ai_perception_payload(
    env: F1Environment2026,
    state,
    current_reward: float,
    model_stage: int = None
) -> Dict:
    """
    Create complete AI perception payload for WebSocket.
    
    Args:
        env: F1 environment
        state: Current vehicle state
        current_reward: Instantaneous reward value
        model_stage: Active model stage (0-3) or None for manual
        
    Returns:
        Dictionary with neural visualization data
    """
    return {
        "lookahead_rays": extract_lookahead_rays(env, state),
        "current_reward": float(current_reward),
        "model_stage": model_stage,
        "track_curvature": float(getattr(state, 'curvature', 0.0)),
        "optimal_line": getattr(env, 'optimal_line_window', []), # Window of points around car
        "overtake_zones": getattr(env, 'overtake_zones', []),
        "overtake_probability": getattr(env, 'overtake_probability', 0.0)
    }


if __name__ == "__main__":
    # Test extraction logic
    from src.simulation.curriculum_env import make_curriculum_env
    
    print("\n🧪 Testing Neural Perception Extraction...\n")
    
    env = make_curriculum_env(stage=1)
    obs, _ = env.reset()
    
    # Mock state for testing
    class MockState:
        def __init__(self):
            self.position = np.array([0.0, 0.0, 0.0])
            self.heading = 0.0
            self.track_progress = 0.0
            self.curvature = 0.05
    
    state = MockState()
    
    rays = extract_lookahead_rays(env.env, state)
    
    print(f"✅ Extracted {len(rays)} rays:")
    for ray in rays:
        print(f"   {ray['distance']:>6.0f}m: {ray['curvature']:>+6.3f} → {ray['color']:>6s}")
    
    payload = create_ai_perception_payload(env.env, state, current_reward=12.5, model_stage=1)
    
    print(f"\n✅ AI Perception Payload:")
    print(f"   Rays: {len(payload['lookahead_rays'])}")
    print(f"   Reward: {payload['current_reward']}")
    print(f"   Stage: {payload['model_stage']}")
    print(f"   Curvature: {payload['track_curvature']}\n")
