"""
Phase 24: Agent Manager - Hot-Swappable AI Brain

Manages lifecycle of trained RL agents with sub-500ms model swapping.
Supports multiple curriculum stages with intelligent caching.
"""
from typing import Optional, Dict
from pathlib import Path
import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import logging

logger = logging.getLogger(__name__)


class AgentManager:
    """
    Singleton manager for AI agent lifecycle.
    
    Features:
    - Hot-reload models without server restart
    - Model caching for instant swaps
    - Graceful fallback to manual control
    """
    
    _instance: Optional['AgentManager'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.current_agent: Optional[PPO] = None
        self.current_stage: Optional[int] = None
        self.model_cache: Dict[int, PPO] = {}
        self.models_directory = Path("training_runs")
        
        logger.info("🧠 AgentManager initialized")
    
    def discover_models(self) -> Dict[int, Path]:
        """
        Auto-discover available trained models.
        
        Returns:
            Dict mapping stage number to model path
        """
        models = {}
        
        # Find all *_final.zip models
        for run_dir in self.models_directory.glob("Curriculum_*"):
            for stage_dir in run_dir.glob("stage_*"):
                stage_num = int(stage_dir.name.split("_")[1])
                model_path = stage_dir / "models" / f"stage_{stage_num}_final.zip"
                
                if model_path.exists():
                    models[stage_num] = model_path
                    logger.info(f"📦 Discovered: Stage {stage_num} | {model_path}")
        
        return models
    
    def preload_models(self, env_factory):
        """
        Pre-load all discovered models into cache for instant swapping.
        
        Args:
            env_factory: Function that creates environment instance
        """
        discovered = self.discover_models()
        
        logger.info(f"🚀 Pre-loading {len(discovered)} models...")
        
        for stage, model_path in discovered.items():
            try:
                # Create dummy env for model loading
                env = DummyVecEnv([env_factory])
                agent = PPO.load(str(model_path), env=env)
                self.model_cache[stage] = agent
                logger.info(f"✅ Cached: Stage {stage}")
            except Exception as e:
                logger.error(f"❌ Failed to load Stage {stage}: {e}")
        
        logger.info(f"🎯 {len(self.model_cache)} models ready for instant swap")
    
    def swap_model(self, stage: int, env_factory=None) -> bool:
        """
        Hot-swap to a different model.
        
        Args:
            stage: Stage number (0-4) or None for manual control
            env_factory: Environment factory (required if model not cached)
            
        Returns:
            True if swap successful, False otherwise
        """
        if stage is None:
            # Manual control mode
            self.current_agent = None
            self.current_stage = None
            logger.info("🎮 Switched to MANUAL control")
            return True
        
        # Check cache first
        if stage in self.model_cache:
            self.current_agent = self.model_cache[stage]
            self.current_stage = stage
            logger.info(f"⚡ Hot-swapped to Stage {stage} (cached)")
            return True
        
        # Load from disk if not cached
        discovered = self.discover_models()
        
        if stage not in discovered:
            logger.error(f"❌ Stage {stage} model not found")
            return False
        
        if env_factory is None:
            logger.error("❌ env_factory required for non-cached models")
            return False
        
        try:
            model_path = discovered[stage]
            env = DummyVecEnv([env_factory])
            agent = PPO.load(str(model_path), env=env)
            
            self.current_agent = agent
            self.current_stage = stage
            self.model_cache[stage] = agent  # Cache for next time
            
            logger.info(f"✅ Loaded Stage {stage} from disk: {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to swap to Stage {stage}: {e}")
            return False
    
    def predict(self, observation, deterministic: bool = True):
        """
        Get action from current agent.
        
        Args:
            observation: Environment observation
            deterministic: Use deterministic policy
            
        Returns:
            (action, _states) tuple, or None if in manual mode
        """
        if self.current_agent is None:
            return None  # Manual control
        
        return self.current_agent.predict(observation, deterministic=deterministic)
    
    def get_status(self) -> dict:
        """Get current manager status for debugging."""
        return {
            "mode": "manual" if self.current_agent is None else "ai",
            "current_stage": self.current_stage,
            "cached_models": list(self.model_cache.keys()),
            "available_models": list(self.discover_models().keys())
        }


# Global singleton instance
agent_manager = AgentManager()


if __name__ == "__main__":
    # Test discovery
    manager = AgentManager()
    models = manager.discover_models()
    
    print(f"\n🔍 Discovered {len(models)} models:")
    for stage, path in models.items():
        print(f"   Stage {stage}: {path}")
    
    print(f"\n✅ AgentManager ready\n")
