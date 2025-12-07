"""
Unit tests for Phase 26: Tire Model and Pit Strategist.
"""

import pytest
from src.simulation.tire_model import TireModel, COMPOUNDS
from src.strategy.pit_strategist import PitStrategist, PitStrategy

class TestTireModel:
    
    def test_initialization(self):
        tire = TireModel("SOFT")
        assert tire.compound.name == "SOFT"
        assert tire.wear == 0.0
        assert tire.temperature == 85.0
        
    def test_degradation(self):
        tire = TireModel("SOFT")
        # Run for 10km at high load
        # Speed 200km/h -> 10km takes 0.05 hours = 180 seconds
        dt = 1.0
        steps = 180
        
        for _ in range(steps):
            tire.step(dt=dt, speed_kmh=200.0, load=0.8, track_temp=30.0)
            
        assert tire.mileage > 9.0
        assert tire.wear > 0.0
        assert tire.current_grip < tire.compound.base_grip
        
    def test_thermal_dynamics(self):
        tire = TireModel("HARD")
        tire.temperature = 80.0 # Cold
        
        # Heat up
        tire.step(dt=10.0, speed_kmh=300.0, load=1.0)
        assert tire.temperature > 80.0
        
        # Cool down
        tire.temperature = 120.0 # Hot
        tire.step(dt=10.0, speed_kmh=100.0, load=0.0)
        assert tire.temperature < 120.0

class TestPitStrategist:
    
    @pytest.fixture
    def strategist(self):
        return PitStrategist(total_laps=50)
        
    def test_simulate_stint(self, strategist):
        time = strategist.simulate_stint("SOFT", 10)
        assert time > 0
        # 10 laps * ~80s = 800s
        assert time > 750 and time < 900
        
    def test_solve_strategy_start(self, strategist):
        # Start of race
        strategies = strategist.solve_strategy(0, "SOFT", 0.0)
        assert len(strategies) > 0
        
        best = strategies[0]
        assert isinstance(best, PitStrategy)
        assert best.total_race_time > 0
        
    def test_solve_strategy_late_race(self, strategist):
        # Lap 45/50, on Hards, low wear
        strategies = strategist.solve_strategy(45, "HARD", 0.2)
        
        # Should prefer staying out (0 stops)
        best = strategies[0]
        assert best.stops == 0
        assert best.pit_lap == -1

if __name__ == "__main__":
    # Manual run
    t = TestTireModel()
    t.test_degradation()
    print("Tire Model Tests Passed")
    
    s = TestPitStrategist()
    strat = PitStrategist(50)
    res = strat.solve_strategy(0, "SOFT", 0.0)
    print(f"Best Strategy: {res[0]}")
