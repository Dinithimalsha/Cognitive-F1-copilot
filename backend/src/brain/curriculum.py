"""
Curriculum Learning for Progressive Training.

Implements a multi-stage training curriculum that starts with simple tasks
and progressively increases difficulty to achieve expert-level performance.
"""

import logging
from enum import Enum
from typing import Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

class CurriculumStage(str, Enum):
    """Training curriculum stages."""
    STAGE_1_OVAL = "oval_track"           # Simple circular track
    STAGE_2_MONZA = "monza_simplified"    # High-speed, low-downforce
    STAGE_3_MONACO = "monaco_simplified"  # Technical, slow corners
    STAGE_4_FULL = "all_tracks"           # Random track selection

@dataclass
class StageThreshold:
    """Thresholds for progressing to next stage."""
    min_reward: float
    min_timesteps: int
    min_success_rate: float = 0.8  # 80% episode completion

class CurriculumTrainer:
    """
    Manages curriculum learning progression.
    
    Automatically advances through training stages based on performance.
    """
    
    def __init__(self):
        self.current_stage = CurriculumStage.STAGE_1_OVAL
        self.timesteps_in_stage = 0
        self.episodes_completed = 0
        self.episodes_successful = 0
        
        # Define progression thresholds for each stage
        self.thresholds: Dict[CurriculumStage, StageThreshold] = {
            CurriculumStage.STAGE_1_OVAL: StageThreshold(
                min_reward=500.0,
                min_timesteps=1_000_000,
                min_success_rate=0.9
            ),
            CurriculumStage.STAGE_2_MONZA: StageThreshold(
                min_reward=1000.0,
                min_timesteps=3_000_000,
                min_success_rate=0.85
            ),
            CurriculumStage.STAGE_3_MONACO: StageThreshold(
                min_reward=800.0,
                min_timesteps=5_000_000,
                min_success_rate=0.8
            ),
        }
    
    def update(self, reward: float, timesteps: int, episode_success: bool) -> bool:
        """
        Update training progress and check for stage progression.
        
        Args:
            reward: Average reward from recent episodes
            timesteps: Total timesteps trained in current stage
            episode_success: Whether the last episode completed successfully
            
        Returns:
            True if progressed to next stage
        """
        self.timesteps_in_stage = timesteps
        self.episodes_completed += 1
        if episode_success:
            self.episodes_successful += 1
        
        # Check if we should progress to next stage
        if self._should_progress(reward, timesteps):
            return self._progress_stage()
        
        return False
    
    def _should_progress(self, avg_reward: float, timesteps: int) -> bool:
        """Check if criteria met to progress to next stage."""
        # If we're at the final stage, no progression needed
        if self.current_stage == CurriculumStage.STAGE_4_FULL:
            return False
        
        threshold = self.thresholds.get(self.current_stage)
        if threshold is None:
            return False
        
        # Calculate success rate
        success_rate = (self.episodes_successful / self.episodes_completed 
                       if self.episodes_completed > 0 else 0.0)
        
        # Check all criteria
        reward_met = avg_reward >= threshold.min_reward
        timesteps_met = timesteps >= threshold.min_timesteps
        success_met = success_rate >= threshold.min_success_rate
        
        logger.info(f"Stage {self.current_stage} progress: "
                   f"reward={avg_reward:.1f}/{threshold.min_reward}, "
                   f"timesteps={timesteps}/{threshold.min_timesteps}, "
                   f"success={success_rate:.2%}/{threshold.min_success_rate:.2%}")
        
        return reward_met and timesteps_met and success_met
    
    def _progress_stage(self) -> bool:
        """Advance to the next training stage."""
        stage_order = [
            CurriculumStage.STAGE_1_OVAL,
            CurriculumStage.STAGE_2_MONZA,
            CurriculumStage.STAGE_3_MONACO,
            CurriculumStage.STAGE_4_FULL
        ]
        
        current_idx = stage_order.index(self.current_stage)
        if current_idx < len(stage_order) - 1:
            old_stage = self.current_stage
            self.current_stage = stage_order[current_idx + 1]
            
            # Reset stage-specific counters
            self.timesteps_in_stage = 0
            self.episodes_completed = 0
            self.episodes_successful = 0
            
            logger.info(f"🎓 Curriculum progression: {old_stage} → {self.current_stage}")
            return True
        
        return False
    
    def get_track_config(self) -> Dict:
        """Get track configuration for current stage."""
        configs = {
            CurriculumStage.STAGE_1_OVAL: {
                "track_type": "oval",
                "length_m": 2000.0,
                "corners": 2,
                "difficulty": 0.3
            },
            CurriculumStage.STAGE_2_MONZA: {
                "track_type": "monza",
                "length_m": 5793.0,
                "corners": 11,
                "difficulty": 0.5
            },
            CurriculumStage.STAGE_3_MONACO: {
                "track_type": "monaco",
                "length_m": 3337.0,
                "corners": 19,
                "difficulty": 0.9
            },
            CurriculumStage.STAGE_4_FULL: {
                "track_type": "random",
                "difficulty": 1.0
            }
        }
        return configs.get(self.current_stage, configs[CurriculumStage.STAGE_1_OVAL])
