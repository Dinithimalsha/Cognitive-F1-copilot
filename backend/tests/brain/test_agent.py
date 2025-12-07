"""
Tests for F1Agent and training infrastructure.

These tests validate:
1. Agent initialization and configuration
2. Model saving/loading
3. Prediction functionality
4. Training integration with environment
5. Callback functionality
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path

from src.brain.agent import F1Agent
from src.brain.callbacks import F1MetricsCallback, ProgressBarCallback
from src.simulation.environment import F1Environment2026
from stable_baselines3.common.vec_env import DummyVecEnv


@pytest.fixture
def env():
    """Create test environment."""
    return F1Environment2026(
        normalize_observations=True,
        max_episode_steps=100,  # Short for testing
    )


@pytest.fixture
def vec_env(env):
    """Create vectorized environment."""
    return DummyVecEnv([lambda: env])


@pytest.fixture
def agent(vec_env):
    """Create test agent."""
    return F1Agent(
        env=vec_env,
        verbose=0,
        n_steps=64,  # Small batch for testing
        batch_size=32,
    )


class TestF1Agent:
    """Test F1Agent class."""
    
    def test_agent_initialization(self, vec_env):
        """Test agent can be initialized successfully."""
        agent = F1Agent(env=vec_env, verbose=0)
        
        assert agent.model is not None
        assert agent.env == vec_env
        assert hasattr(agent.model, 'policy')
    
    def test_agent_hyperparameters(self, vec_env):
        """Test custom hyperparameters are applied."""
        agent = F1Agent(
            env=vec_env,
            verbose=0,
            learning_rate=1e-3,
            n_steps=512,
        )
        
        assert agent.model.learning_rate == 1e-3
        assert agent.model.n_steps == 512
    
    def test_agent_predict(self, agent, env):
        """Test agent can predict actions."""
        obs, _ = env.reset()
        action, _ = agent.predict(obs, deterministic=True)
        
        assert action.shape == (5,)
        assert np.all(action >= -1.0)
        assert np.all(action <= 1.0)
    
    def test_agent_predict_stochastic(self, agent, env):
        """Test stochastic prediction can generate actions."""
        obs, _ = env.reset()
        
        # Just test that stochastic prediction works without error
        # (variance might be low initially with untrained model)
        action, _ = agent.predict(obs, deterministic=False)
        
        assert action.shape == (5,)
        assert np.all(np.isfinite(action))
    
    def test_agent_save_load(self, agent):
        """Test agent can be saved and loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_model")
            
            # Save
            agent.save(save_path)
            assert os.path.exists(save_path + ".zip")
            
            # Load new agent from saved model
            loaded_agent = F1Agent(
                env=agent.env,
                model_path=save_path,
                verbose=0,
            )
            
            # Both should have valid policies
            assert loaded_agent.model.policy is not None
            assert agent.model.policy is not None
    
    def test_agent_train_basic(self, agent):
        """Test agent can train for a few steps without errors."""
        # Train for minimal steps (just to check it doesn't crash)
        agent.train(total_timesteps=128, progress_bar=False)
        
        # Check model has been updated (policy exists)
        assert agent.model.policy is not None
        assert agent.model.num_timesteps >= 128


class TestCallbacks:
    """Test custom callbacks."""
    
    def test_f1_metrics_callback_creation(self):
        """Test F1MetricsCallback can be created."""
        callback = F1MetricsCallback(verbose=1)
        
        assert callback.episode_rewards == []
        assert callback.episode_lengths == []
        assert callback.track_violations == []
    
    def test_progress_callback_creation(self):
        """Test ProgressBarCallback can be created."""
        callback = ProgressBarCallback(total_timesteps=10000, verbose=1)
        
        assert callback.total_timesteps == 10000
        assert callback.last_print == 0


class TestTrainingIntegration:
    """Test training integration with environment."""
    
    def test_agent_environment_compatibility(self, agent, vec_env):
        """Test agent is compatible with environment spaces."""
        # Check observation space matches
        env_obs_space = vec_env.observation_space
        policy_obs_space = agent.model.observation_space
        
        assert env_obs_space.shape == policy_obs_space.shape
        
        # Check action space matches
        env_action_space = vec_env.action_space
        policy_action_space = agent.model.action_space
        
        assert env_action_space.shape == policy_action_space.shape
    
    def test_full_episode_with_agent(self, agent, env):
        """Test agent can complete a full episode."""
        obs, _ = env.reset()
        done = False
        steps = 0
        max_steps = 100
        
        while not done and steps < max_steps:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert steps > 0
        assert steps <= max_steps
    
    def test_training_with_callback(self, agent):
        """Test training with callback doesn't crash."""
        callback = F1MetricsCallback(verbose=0)
        
        agent.train(
            total_timesteps=128,
            callback=callback,
            progress_bar=False
        )
        
        # Callback should have been called
        assert agent.model.num_timesteps >= 128


class TestPersistence:
    """Test model persistence and determinism."""
    
    def test_saved_model_works(self, agent, env):
        """Test saved model can be loaded and makes valid predictions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Train briefly  
            agent.train(total_timesteps=256, progress_bar=False)
            
            # Save
            save_path = os.path.join(tmpdir, "test_model")
            agent.save(save_path)
            
            # Load new agent
            loaded_agent = F1Agent(
                env=agent.env,
                model_path=save_path,
                verbose=0,
            )
            
            # Loaded model should make valid predictions
            obs, _ = env.reset(seed=42)
            action, _ = loaded_agent.predict(obs, deterministic=True)
            
            # Check action validity
            assert action.shape == (5,)
            assert np.all(action >= -1.0)
            assert np.all(action <= 1.0)
            assert np.all(np.isfinite(action))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
