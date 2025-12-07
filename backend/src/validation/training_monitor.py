"""
Training Monitoring Dashboard Utilities.

Provides tools for real-time training monitoring and visualization.
"""

import json
import logging
from typing import Dict, List, Any
from pathlib import Path
import time

logger = logging.getLogger(__name__)

class TrainingMonitor:
    """
    Monitors and logs training progress.
    """
    
    def __init__(self, log_dir: str = "logs/training"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_file = self.log_dir / "metrics.jsonl"
        self.start_time = time.time()
        
        logger.info(f"Training monitor initialized: {self.log_dir}")
    
    def log_episode(
        self,
        episode: int,
        reward: float,
        length: int,
        **kwargs
    ):
        """Log episode metrics."""
        metrics = {
            'timestamp': time.time() - self.start_time,
            'episode': episode,
            'reward': reward,
            'length': length,
            **kwargs
        }
        
        # Append to JSONL file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')
    
    def log_training_step(
        self,
        timestep: int,
        loss: float,
        **kwargs
    ):
        """Log training step metrics."""
        metrics = {
            'timestamp': time.time() - self.start_time,
            'timestep': timestep,
            'loss': loss,
            **kwargs
        }
        
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')
    
    def get_metrics(self) -> List[Dict[str, Any]]:
        """Load all logged metrics."""
        if not self.metrics_file.exists():
            return []
        
        metrics = []
        with open(self.metrics_file, 'r') as f:
            for line in f:
                metrics.append(json.loads(line))
        
        return metrics
    
    def get_summary(self) -> Dict[str, Any]:
        """Get training summary statistics."""
        metrics = self.get_metrics()
        
        if not metrics:
            return {}
        
        episodes = [m for m in metrics if 'episode' in m]
        
        if not episodes:
            return {}
        
        rewards = [e['reward'] for e in episodes]
        lengths = [e['length'] for e in episodes]
        
        import numpy as np
        
        summary = {
            'total_episodes': len(episodes),
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'min_reward': np.min(rewards),
            'max_reward': np.max(rewards),
            'mean_length': np.mean(lengths),
            'recent_mean_reward': np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
        }
        
        return summary
