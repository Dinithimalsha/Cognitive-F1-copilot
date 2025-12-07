"""
Cost-Cap Decorators.

Provides easy-to-use decorators for tracking resource usage and enforcing
budget constraints on function calls.
"""

import time
import functools
import logging
from typing import Any, Callable, Optional
from .budget_manager import BudgetManager
from .throttler import ServiceThrottler, ServiceLevel
from .cost_models import ResourceType

logger = logging.getLogger(__name__)

def track_cost(resource_type: ResourceType, amount: float = 1.0):
    """
    Decorator to track fixed cost for a function call.
    
    Args:
        resource_type: Type of resource to track
        amount: Amount to record per call
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            # Execute function
            result = func(*args, **kwargs)
            
            # Record cost
            manager = BudgetManager()
            manager.record_expense(resource_type, amount)
            
            return result
        return wrapper
    return decorator

def track_compute_time(func: Callable) -> Callable:
    """
    Decorator to track execution time as compute cost.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs) -> Any:
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            return result
        finally:
            duration_ms = (time.time() - start_time) * 1000.0
            manager = BudgetManager()
            manager.record_expense(ResourceType.COMPUTE_MS, duration_ms)
    return wrapper

def enforce_budget(fallback_return: Any = None):
    """
    Decorator to block execution if budget is exhausted.
    
    Args:
        fallback_return: Value to return if execution is blocked
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            manager = BudgetManager()
            throttler = ServiceThrottler(manager)
            
            if throttler.get_current_service_level() == ServiceLevel.CRITICAL:
                logger.warning(f"Blocked call to {func.__name__}: Budget Exhausted")
                return fallback_return
                
            return func(*args, **kwargs)
        return wrapper
    return decorator
