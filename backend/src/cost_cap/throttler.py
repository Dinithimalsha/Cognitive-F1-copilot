"""
Service Throttler.

Manages service levels based on budget status and burn rate.
Gracefully degrades capabilities to maintain operation within cost constraints.
"""

from enum import Enum
from typing import Optional
from .budget_manager import BudgetManager

class ServiceLevel(Enum):
    PREMIUM = "premium"   # Full capabilities (GPT-4, High-Freq Sim)
    STANDARD = "standard" # Balanced (GPT-3.5, Standard Sim)
    ECO = "eco"           # Cost saving (No LLM, Basic Sim)
    CRITICAL = "critical" # Budget exhausted (Minimal functionality)

class ServiceThrottler:
    """
    Determines the appropriate service level based on financial telemetry.
    """
    
    def __init__(self, budget_manager: BudgetManager):
        self.budget_manager = budget_manager

    def get_current_service_level(self) -> ServiceLevel:
        """
        Determine current service level.
        
        Logic:
        1. If over budget -> CRITICAL
        2. If burn rate > 150% target -> ECO
        3. If burn rate > 100% target -> STANDARD
        4. Else -> PREMIUM
        """
        if self.budget_manager.is_over_budget():
            return ServiceLevel.CRITICAL
            
        burn_rate = self.budget_manager.get_burn_rate()
        target_burn = self.budget_manager.config.max_burn_rate_usd_per_min
        
        if burn_rate > (target_burn * 1.5):
            return ServiceLevel.ECO
        elif burn_rate > target_burn:
            return ServiceLevel.STANDARD
        else:
            return ServiceLevel.PREMIUM

    def can_use_llm(self) -> bool:
        """Check if LLM usage is permitted at current level."""
        level = self.get_current_service_level()
        return level in [ServiceLevel.PREMIUM, ServiceLevel.STANDARD]

    def can_use_high_fidelity_physics(self) -> bool:
        """Check if high-fidelity physics is permitted."""
        level = self.get_current_service_level()
        return level != ServiceLevel.CRITICAL
