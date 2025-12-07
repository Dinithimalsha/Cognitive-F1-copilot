"""
Performance Profiling Utilities.

Tools for measuring latency and throughput of system components.
"""

import time
import logging
import functools
from typing import Dict, List, Any, Callable
from dataclasses import dataclass, field
import numpy as np

logger = logging.getLogger(__name__)

@dataclass
class LatencyStats:
    """Statistics for a named operation."""
    name: str
    count: int = 0
    total_ms: float = 0.0
    min_ms: float = float('inf')
    max_ms: float = 0.0
    samples: List[float] = field(default_factory=list)

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.count if self.count > 0 else 0.0
    
    @property
    def p95_ms(self) -> float:
        if not self.samples:
            return 0.0
        return np.percentile(self.samples, 95)
        
    @property
    def p99_ms(self) -> float:
        if not self.samples:
            return 0.0
        return np.percentile(self.samples, 99)

class LatencyProfiler:
    """
    Global profiler for measuring system latency.
    Singleton pattern.
    """
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LatencyProfiler, cls).__new__(cls)
            cls._instance.stats = {}
        return cls._instance

    def record(self, name: str, duration_ms: float):
        """Record a measurement."""
        if name not in self.stats:
            self.stats[name] = LatencyStats(name=name)
            
        stat = self.stats[name]
        stat.count += 1
        stat.total_ms += duration_ms
        stat.min_ms = min(stat.min_ms, duration_ms)
        stat.max_ms = max(stat.max_ms, duration_ms)
        stat.samples.append(duration_ms)
        
        # Keep sample size manageable
        if len(stat.samples) > 10000:
            stat.samples.pop(0)

    def get_report(self) -> str:
        """Generate a formatted report."""
        report = ["Performance Report:"]
        report.append(f"{'Operation':<30} | {'Avg (ms)':<10} | {'P95 (ms)':<10} | {'Max (ms)':<10} | {'Count':<8}")
        report.append("-" * 85)
        
        for name, stat in sorted(self.stats.items()):
            report.append(f"{name:<30} | {stat.avg_ms:<10.2f} | {stat.p95_ms:<10.2f} | {stat.max_ms:<10.2f} | {stat.count:<8}")
            
        return "\n".join(report)
        
    def reset(self):
        self.stats = {}

def measure_latency(name: str):
    """Decorator to measure execution time."""
    def decorator(func: Callable):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                duration_ms = (time.perf_counter() - start) * 1000.0
                LatencyProfiler().record(name, duration_ms)
        return wrapper
    return decorator

def measure_async_latency(name: str):
    """Decorator for async functions."""
    def decorator(func: Callable):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                duration_ms = (time.perf_counter() - start) * 1000.0
                LatencyProfiler().record(name, duration_ms)
        return wrapper
    return decorator
