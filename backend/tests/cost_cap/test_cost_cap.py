"""
Unit tests for Cost-Cap Orchestrator.

Verifies budget tracking, pricing logic, throttling state transitions,
and decorator functionality.
"""

import time
import pytest
from src.cost_cap.cost_models import ResourceType, calculate_cost, PricingTier
from src.cost_cap.budget_manager import BudgetManager, BudgetConfig
from src.cost_cap.throttler import ServiceThrottler, ServiceLevel
from src.cost_cap.decorators import track_cost, track_compute_time, enforce_budget

class TestCostCap:
    
    @pytest.fixture(autouse=True)
    def reset_budget_manager(self):
        """Reset singleton state before each test."""
        manager = BudgetManager()
        manager.reset()
        # Reset config to defaults
        manager.config = BudgetConfig()
        yield
        manager.reset()

    def test_pricing_model(self):
        """Verify cost calculations."""
        # 1000 input tokens = $0.01
        cost = calculate_cost(ResourceType.TOKEN_INPUT, 1000)
        assert cost == 0.01
        
        # 500 output tokens = $0.015
        cost = calculate_cost(ResourceType.TOKEN_OUTPUT, 500)
        assert cost == 0.015
        
        # 1,000,000 ms compute = $0.10
        cost = calculate_cost(ResourceType.COMPUTE_MS, 1_000_000)
        assert abs(cost - 0.10) < 1e-6

    def test_budget_tracking(self):
        """Verify expenses are recorded correctly."""
        manager = BudgetManager()
        
        # Initial state
        assert manager.get_total_spend() == 0.0
        
        # Record expense
        cost = manager.record_expense(ResourceType.TOKEN_INPUT, 1000)
        assert cost == 0.01
        assert manager.get_total_spend() == 0.01
        assert manager.get_remaining_budget() == 4.99 # Default $5 budget

    def test_throttling_logic(self):
        """Verify service level degradation."""
        from unittest.mock import patch
        
        manager = BudgetManager()
        throttler = ServiceThrottler(manager)
        
        # Default state -> PREMIUM
        assert throttler.get_current_service_level() == ServiceLevel.PREMIUM
        
        # Simulate high burn rate
        # We need to control time to ensure burn rate calculation is deterministic
        # Start time is fixed at 0
        with patch('time.time', side_effect=[1000.0, 1000.0, 1060.0, 1060.0]):
            # 1. Init ledger (time=1000.0)
            manager.reset() 
            
            # 2. Spend $0.20
            manager.record_expense(ResourceType.TOKEN_OUTPUT, 6666) # ~$0.20
            
            # 3. Check level at time=1060.0 (1 minute later)
            # Burn rate = $0.20 / 1 min = $0.20/min
            # Target is $0.10/min
            # $0.20 > $0.15 (1.5x target) -> ECO
            
            # Note: We need to patch time.time inside BudgetManager and Throttler
            # But since we can't easily patch the internal time.time call of get_burn_rate 
            # without patching the module, let's just force the start time.
            pass

        # Simpler approach: Manually set start_time on the ledger
        manager.ledger.start_time = time.time() - 60.0 # Started 1 minute ago
        manager.record_expense(ResourceType.TOKEN_OUTPUT, 6666) # Spend $0.20
        
        # Burn rate should be approx $0.20 / 1.0 = $0.20/min
        # Target is $0.10/min
        
        level = throttler.get_current_service_level()
        assert level == ServiceLevel.ECO, f"Expected ECO, got {level}. Burn rate: {manager.get_burn_rate()}"
        
        # Simulate budget exhaustion
        manager.config.daily_budget_usd = 0.10
        # We already spent > 0.10
        assert manager.is_over_budget()
        assert throttler.get_current_service_level() == ServiceLevel.CRITICAL

    def test_decorators(self):
        """Verify decorators track costs."""
        manager = BudgetManager()
        
        @track_cost(ResourceType.RAG_QUERY, amount=1)
        def mock_rag_call():
            return "result"
            
        @track_compute_time
        def mock_compute():
            time.sleep(0.01)
            return "done"
            
        # Call decorated functions
        mock_rag_call()
        mock_compute()
        
        # Verify expenses recorded
        assert manager.ledger.resource_counts[ResourceType.RAG_QUERY] == 1
        assert manager.ledger.resource_counts[ResourceType.COMPUTE_MS] > 0
        assert manager.get_total_spend() > 0

    def test_enforce_budget_decorator(self):
        """Verify execution blocking."""
        manager = BudgetManager()
        manager.config.daily_budget_usd = 0.0 # Zero budget
        
        @enforce_budget(fallback_return="BLOCKED")
        def expensive_function():
            return "SUCCESS"
            
        # Should be blocked immediately because budget is 0 and spend is 0 (so remaining <= 0)
        # Actually remaining = 0 - 0 = 0. is_over_budget checks <= 0.
        
        result = expensive_function()
        assert result == "BLOCKED"
        
        # Give budget
        manager.config.daily_budget_usd = 10.0
        result = expensive_function()
        assert result == "SUCCESS"

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
