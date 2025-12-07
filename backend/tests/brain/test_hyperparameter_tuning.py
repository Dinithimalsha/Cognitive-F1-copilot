"""
Tests for Hyperparameter Optimization.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock optuna before import
sys.modules['optuna'] = MagicMock()
sys.modules['optuna.pruners'] = MagicMock()
sys.modules['optuna.samplers'] = MagicMock()

from src.brain.hyperparameter_tuning import HyperparameterOptimizer, create_optimized_model

def test_hyperparameter_optimizer_initialization():
    """Test optimizer can be initialized."""
    optimizer = HyperparameterOptimizer(
        study_name="test-study",
        n_trials=10,
        n_timesteps=1000
    )
    
    assert optimizer.study_name == "test-study"
    assert optimizer.n_trials == 10
    assert optimizer.n_timesteps == 1000

def test_objective_function_structure():
    """Test objective function has correct signature."""
    optimizer = HyperparameterOptimizer()
    
    # Mock trial
    mock_trial = Mock()
    mock_trial.number = 1
    mock_trial.suggest_float = Mock(return_value=0.001)
    mock_trial.suggest_categorical = Mock(return_value=2048)
    mock_trial.suggest_int = Mock(return_value=10)
    
    # Should be callable
    assert callable(optimizer.objective)

def test_create_optimized_model_with_defaults():
    """Test model creation with default hyperparameters."""
    mock_env = Mock()
    
    # Should create model with defaults when no hyperparams provided
    with patch('src.brain.hyperparameter_tuning.PPO') as mock_ppo:
        model = create_optimized_model(mock_env, hyperparams=None)
        
        # Verify PPO was called
        assert mock_ppo.called

def test_create_optimized_model_with_custom_params():
    """Test model creation with custom hyperparameters."""
    mock_env = Mock()
    custom_params = {
        'learning_rate': 0.0001,
        'n_steps': 1024,
        'batch_size': 32
    }
    
    with patch('src.brain.hyperparameter_tuning.PPO') as mock_ppo:
        model = create_optimized_model(mock_env, hyperparams=custom_params)
        
        # Verify custom params were used
        call_kwargs = mock_ppo.call_args.kwargs
        assert call_kwargs['learning_rate'] == 0.0001
        assert call_kwargs['n_steps'] == 1024
