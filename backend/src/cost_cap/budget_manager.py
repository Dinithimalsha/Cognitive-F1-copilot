"""
Budget Manager.

The central ledger for tracking resource consumption and enforcing budget limits.
"""

import threading
import time
from typing import Dict, Optional
from dataclasses import dataclass, field
from .cost_models import ResourceType, calculate_cost, PricingTier

@dataclass
class BudgetConfig:
    """Configuration for budget limits."""
    daily_budget_usd: float = 5.00       # Max daily spend
    max_burn_rate_usd_per_min: float = 0.10 # Max instantaneous spend rate
    session_budget_usd: float = 1.00     # Max spend per session

@dataclass
class SpendingLedger:
    """Tracks spending metrics."""
    total_spend_usd: float = 0.0
    resource_counts: Dict[ResourceType, float] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    
    def __post_init__(self):
        for rt in ResourceType:
            self.resource_counts[rt] = 0.0

class BudgetManager:
    """
    Thread-safe manager for tracking costs and enforcing budgets.
    Singleton pattern recommended for global access.
    """
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = super(BudgetManager, cls).__new__(cls)
        return cls._instance

    def __init__(self, config: Optional[BudgetConfig] = None):
        # Ensure init only runs once
        if not hasattr(self, 'initialized'):
            self.config = config or BudgetConfig()
            self.ledger = SpendingLedger()
            self.lock = threading.Lock()
            self.initialized = True

    def record_expense(self, resource: ResourceType, amount: float) -> float:
        """
        Record a resource usage expense.
        
        Args:
            resource: Type of resource used
            amount: Amount used (tokens, ms, etc.)
            
        Returns:
            Cost incurred in USD
        """
        cost = calculate_cost(resource, amount)
        
        with self.lock:
            self.ledger.total_spend_usd += cost
            self.ledger.resource_counts[resource] += amount
            
        return cost

    def get_total_spend(self) -> float:
        """Get total spend since start."""
        with self.lock:
            return self.ledger.total_spend_usd

    def get_remaining_budget(self) -> float:
        """Get remaining daily budget."""
        with self.lock:
            return max(0.0, self.config.daily_budget_usd - self.ledger.total_spend_usd)

    def get_burn_rate(self) -> float:
        """
        Calculate current burn rate in USD/minute.
        Uses a simple average over the session duration.
        """
        with self.lock:
            duration_min = (time.time() - self.ledger.start_time) / 60.0
            if duration_min < 0.001:
                return 0.0
            return self.ledger.total_spend_usd / duration_min

    def is_over_budget(self) -> bool:
        """Check if budget limits have been exceeded."""
        return self.get_remaining_budget() <= 0

    def reset(self):
        """Reset the ledger (e.g., new day/session)."""
        with self.lock:
            self.ledger = SpendingLedger()
