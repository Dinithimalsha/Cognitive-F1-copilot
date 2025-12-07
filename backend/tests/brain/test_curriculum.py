"""
Tests for Curriculum Learning.
"""

import pytest
from src.brain.curriculum import CurriculumTrainer, CurriculumStage, StageThreshold

def test_curriculum_initialization():
    """Test curriculum starts at stage 1."""
    curriculum = CurriculumTrainer()
    assert curriculum.current_stage == CurriculumStage.STAGE_1_OVAL
    assert curriculum.timesteps_in_stage == 0
    assert curriculum.episodes_completed == 0

def test_curriculum_no_progression_insufficient_reward():
    """Test curriculum doesn't progress with insufficient reward."""
    curriculum = CurriculumTrainer()
    
    # Below threshold (500 required)
    progressed = curriculum.update(
        reward=400.0,
        timesteps=1_500_000,  # Enough timesteps
        episode_success=True
    )
    
    assert progressed is False
    assert curriculum.current_stage == CurriculumStage.STAGE_1_OVAL

def test_curriculum_no_progression_insufficient_timesteps():
    """Test curriculum doesn't progress with insufficient timesteps."""
    curriculum = CurriculumTrainer()
    
    # Below threshold (1M required)
    progressed = curriculum.update(
        reward=600.0,  # Enough reward
        timesteps=500_000,
        episode_success=True
    )
    
    assert progressed is False
    assert curriculum.current_stage == CurriculumStage.STAGE_1_OVAL

def test_curriculum_progression_all_criteria_met():
    """Test curriculum progresses when all criteria met."""
    curriculum = CurriculumTrainer()
    
    # Simulate successful episodes to build success rate
    for _ in range(10):
        curriculum.episodes_completed += 1
        curriculum.episodes_successful += 1
    
    # Now update with good metrics
    progressed = curriculum.update(
        reward=600.0,  # Above 500
        timesteps=1_200_000,  # Above 1M
        episode_success=True
    )
    
    assert progressed is True
    assert curriculum.current_stage == CurriculumStage.STAGE_2_MONZA
    # Counters should reset
    assert curriculum.timesteps_in_stage == 0
    assert curriculum.episodes_completed == 0

def test_curriculum_full_progression():
    """Test full curriculum progression through all stages."""
    curriculum = CurriculumTrainer()
    
    stages = [
        CurriculumStage.STAGE_1_OVAL,
        CurriculumStage.STAGE_2_MONZA,
        CurriculumStage.STAGE_3_MONACO,
        CurriculumStage.STAGE_4_FULL
    ]
    
    for idx, expected_stage in enumerate(stages[:-1]):
        assert curriculum.current_stage == expected_stage
        
        # Build success rate
        for _ in range(10):
            curriculum.episodes_completed += 1
            curriculum.episodes_successful += 1
        
        # Progress to next stage
        threshold = curriculum.thresholds[expected_stage]
        progressed = curriculum.update(
            reward=threshold.min_reward + 100,
            timesteps=threshold.min_timesteps + 100_000,
            episode_success=True
        )
        
        if idx < len(stages) - 2:  # Not the last transition
            assert progressed is True
    
    # Should be at final stage
    assert curriculum.current_stage == CurriculumStage.STAGE_4_FULL

def test_curriculum_track_config():
    """Test track configuration changes with stage."""
    curriculum = CurriculumTrainer()
    
    config = curriculum.get_track_config()
    assert config['track_type'] == 'oval'
    assert config['difficulty'] == 0.3
    
    # Progress to stage 2
    curriculum.current_stage = CurriculumStage.STAGE_2_MONZA
    config = curriculum.get_track_config()
    assert config['track_type'] == 'monza'
    assert config['difficulty'] == 0.5
