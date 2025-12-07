import pytest
import numpy as np
from src.simulation.models import VehicleConfig, VehicleState, ControlInputs
from src.simulation.physics_engine import PhysicsEngine
from src.simulation.track import ProceduralTrackGenerator

class TestPhysicsRealism:
    """
    High-fidelity validation of physics engine against F1 2026 expectations.
    """
    
    @pytest.fixture
    def engine(self):
        config = VehicleConfig()
        track = ProceduralTrackGenerator.generate_skidpad(radius=1000.0) # Infinite straight approx
        return PhysicsEngine(config, track, dt=0.01)
        
    def test_acceleration_curve(self, engine):
        """
        Verify 0-300 km/h acceleration time is realistic (~8-10s).
        """
        state = VehicleState()
        state.position = np.array([0.0, -1000.0, 0.0]) # Start on track
        
        # Full throttle + Full Energy Deploy
        controls = ControlInputs(
            throttle=1.0, 
            brake=0.0, 
            steering=0.0,
            energy_deploy_request=1.0 # CRITICAL: Need MGU-K to reach 300+ km/h
        )
        
        time = 0.0
        speed_kmh = 0.0
        
        # Log data for analysis
        telemetry = []
        
        while speed_kmh < 300.0 and time < 20.0:
            engine.step(state, controls)
            speed_kmh = np.linalg.norm(state.velocity) * 3.6
            time += 0.01
            
            telemetry.append({
                "time": time,
                "speed": speed_kmh,
                "rpm": state.rpm,
                "gear": state.gear
            })
            
        # Assertions
        assert time < 15.0, f"Acceleration too slow: 0-300 in {time:.2f}s"
        assert time > 5.0, f"Acceleration too fast: 0-300 in {time:.2f}s"
        
        print(f"\n0-300 km/h Time: {time:.2f}s")
        
    def test_gear_ratios_and_rpm(self, engine):
        """
        Verify RPM drops on upshifts and gear selection is logical.
        """
        state = VehicleState()
        state.velocity = np.array([80.0, 0.0, 0.0]) # ~290 km/h
        state.gear = 7
        
        # Step physics to trigger gear selection
        controls = ControlInputs(throttle=1.0)
        engine.step(state, controls)
        
        # Should be in high gear (6, 7, or 8 depending on ratios)
        assert state.gear >= 6, f"Should be in high gear at 290kph, got {state.gear}"
        
        # RPM should be high but not redline
        assert 10000 < state.rpm < 15000, f"RPM out of range: {state.rpm}"
        
    def test_braking_performance(self, engine):
        """
        Verify 300-0 km/h braking distance (~100m - 120m).
        """
        state = VehicleState()
        state.velocity = np.array([300.0 / 3.6, 0.0, 0.0]) # 300 km/h
        state.position = np.array([0.0, -1000.0, 0.0]) # Start on track
        
        controls = ControlInputs(throttle=0.0, brake=1.0)
        
        time = 0.0
        distance = 0.0
        prev_pos = state.position.copy()
        
        while np.linalg.norm(state.velocity) > 1.0 and time < 10.0:
            engine.step(state, controls)
            
            # Calculate distance traveled this step
            delta = state.position - prev_pos
            distance += np.linalg.norm(delta[:2]) # Only XY plane
            prev_pos = state.position.copy()
            
            time += 0.01
            
        print(f"\n300-0 km/h Distance: {distance:.2f}m")
        
        # F1 cars brake at ~5G, so distance should be short
        # v^2 = u^2 + 2as -> s = u^2 / 2a
        # a ~ 5g ~ 50 m/s^2
        # s ~ (83.3)^2 / 100 ~ 69m (theoretical max)
        # With aero drag + tires, should be around 70-100m
        assert 50.0 < distance < 150.0, f"Braking distance unrealistic: {distance:.2f}m"

if __name__ == "__main__":
    # Manual run for quick feedback
    t = TestPhysicsRealism()
    # Manually setup engine
    config = VehicleConfig()
    track = ProceduralTrackGenerator.generate_skidpad(radius=1000.0)
    engine = PhysicsEngine(config, track, dt=0.01)
    
    t.test_acceleration_curve(engine)
    t.test_gear_ratios_and_rpm(engine)
    t.test_braking_performance(engine)
