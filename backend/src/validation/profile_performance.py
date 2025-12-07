"""
Performance Profiling Utilities.

Tools for profiling CPU, memory, and inference performance to identify bottlenecks.
"""

import cProfile
import pstats
import time
import logging
from pstats import SortKey
from typing import Callable, List, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

class PerformanceProfiler:
    """CPU and timing profiler."""
    
    def __init__(self):
        self.profiler = cProfile.Profile()
        
    def __enter__(self):
        """Start profiling."""
        self.profiler.enable()
        return self
        
    def __exit__(self, *args):
        """Stop profiling and generate report."""
        self.profiler.disable()
        
    def print_stats(self, top_n: int = 20, sort_by: SortKey = SortKey.CUMULATIVE):
        """Print profiling statistics."""
        stats = pstats.Stats(self.profiler)
        stats.sort_stats(sort_by)
        stats.print_stats(top_n)
        
    def save_stats(self, filename: str):
        """Save stats to file for later analysis."""
        self.profiler.dump_stats(filename)

def profile_inference(agent, env, num_episodes: int = 100) -> Dict[str, float]:
    """
    Profile inference performance.
    
    Args:
        agent: Trained F1Agent
        env: F1Environment2026
        num_episodes: Number of episodes to run
        
    Returns:
        Dictionary with performance metrics
    """
    logger.info(f"Profiling inference over {num_episodes} episodes...")
    
    inference_times = []
    step_times = []
    
    with PerformanceProfiler() as profiler:
        for ep in range(num_episodes):
            obs, _ = env.reset()
            done = False
            steps = 0
            
            while not done and steps < 1000:
                # Measure inference time
                start = time.perf_counter()
                action, _ = agent.predict(obs, deterministic=True)
                inference_time = (time.perf_counter() - start) * 1000  # ms
                inference_times.append(inference_time)
                
                # Measure step time
                step_start = time.perf_counter()
                obs, _, terminated, truncated, _ = env.step(action)
                step_time = (time.perf_counter() - step_start) * 1000  # ms
                step_times.append(step_time)
                
                done = terminated or truncated
                steps += 1
    
    # Generate stats
    profiler.print_stats(top_n=20)
    
    # Compute metrics
    metrics = {
        'inference_mean_ms': np.mean(inference_times),
        'inference_p50_ms': np.percentile(inference_times, 50),
        'inference_p95_ms': np.percentile(inference_times, 95),
        'inference_p99_ms': np.percentile(inference_times, 99),
        'inference_max_ms': np.max(inference_times),
        'step_mean_ms': np.mean(step_times),
        'step_p95_ms': np.percentile(step_times, 95),
        'total_inferences': len(inference_times),
        'throughput_inf_per_sec': 1000.0 / np.mean(inference_times)
    }
    
    logger.info("Inference Performance Metrics:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.3f}")
    
    return metrics

def benchmark_inference_latency(agent, env, num_samples: int = 1000) -> Dict[str, float]:
    """
    Benchmark raw inference latency without environment stepping.
    
    Args:
        agent: Trained agent
        env: Environment (for getting observation)
        num_samples: Number of inference calls to measure
        
    Returns:
        Latency statistics in milliseconds
    """
    obs, _ = env.reset()
    latencies = []
    
    # Warmup
    for _ in range(10):
        agent.predict(obs, deterministic=True)
    
    # Measure
    for _ in range(num_samples):
        start = time.perf_counter()
        action, _ = agent.predict(obs, deterministic=True)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
    
    metrics = {
        'mean_ms': np.mean(latencies),
        'median_ms': np.median(latencies),
        'p95_ms': np.percentile(latencies, 95),
        'p99_ms': np.percentile(latencies, 99),
        'min_ms': np.min(latencies),
        'max_ms': np.max(latencies),
        'std_ms': np.std(latencies)
    }
    
    logger.info("Inference Latency Benchmark:")
    logger.info(f"  Mean: {metrics['mean_ms']:.3f} ms")
    logger.info(f"  P95:  {metrics['p95_ms']:.3f} ms")
    logger.info(f"  P99:  {metrics['p99_ms']:.3f} ms")
    
    return metrics
