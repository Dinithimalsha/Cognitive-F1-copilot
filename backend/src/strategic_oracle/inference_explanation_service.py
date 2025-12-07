"""
Inference Explanation Service - SHAP-Based Decision Explanation for RL Policies

Provides transparent, trust-building explanations for RL agent decisions using SHAP
(SHapley Additive exPlanations) values combined with semantic factor mapping.

Senior Engineer Notes:
- Wraps Stable-Baselines3 (PPO/SAC) policy networks for SHAP compatibility
- Uses KernelExp

lainer for model-agnostic explanation
- Background dataset pre-computed from training trajectories
- Performance target: <100ms for real-time explanations
- Integrates with FactorMapper and DecisionConfidenceScorer

Architecture:
1. ModelWrapper: Wraps SB3 policy → PyTorch nn.Module
2. SHAP Explainer: Computes feature importance
3. FactorMapper: Aggregates SHAP values → semantic factors
4. ConfidenceScorer: Quantifies decision certainty

Mathematical Foundation:
- SHAP values: φᵢ = contribution of feature i to prediction
- Based on Shapley values from cooperative game theory
- Satisfies efficiency, symmetry, dummy, additivity properties
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, field
from pathlib import Path
import pickle
import logging

try:
    import shap
    from stable_baselines3 import PPO, SAC, TD3, A2C
    from stable_baselines3.common.base_class import BaseAlgorithm
except ImportError as e:
    logging.warning(f"Optional dependencies not installed: {e}")

from .factor_mapper import FactorMapper
from .confidence_scorer import DecisionConfidenceScorer, ConfidenceMetrics

logger = logging.getLogger(__name__)


@dataclass
class DecisionExplanation:
    """
    Complete explanation for an RL agent decision.
    
    Attributes:
        confidence: Confidence score (0-100%)
        factors: Dict mapping factor names to importance weights
        dominant_factor: Most important factor
        alternatives: List of alternative actions (if confidence < threshold)
        shap_values: Raw SHAP values (for debugging)
        metadata: Additional diagnostic information
    """
    confidence: float
    factors: Dict[str, float]
    dominant_factor: str
    alternatives: Optional[List[Dict[str, Any]]] = None
    shap_values: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SB3PolicyWrapper(nn.Module):
    """
    PyTorch wrapper for Stable-Baselines3 policy networks.
    
    Extracts the actor (policy) network from SB3 models and wraps it
    as a standalone nn.Module for compatibility with SHAP explainers.
    
    Supports: PPO, SAC, TD3, A2C
    
    Example:
        >>> model = PPO.load("path/to/model.zip")
        >>> wrapper = SB3PolicyWrapper(model)
        >>> obs = torch.tensor([...])
        >>> action_mean = wrapper(obs)
    """
    
    def __init__(self, sb3_model: BaseAlgorithm):
        """
        Initialize wrapper from SB3 model.
        
        Args:
            sb3_model: Trained Stable-Baselines3 model (PPO, SAC, etc.)
        """
        super().__init__()
        
        self.sb3_model = sb3_model
        self.policy = sb3_model.policy
        
        # Extract relevant sub-networks
        # For MlpPolicy: mlp_extractor → action_net
        if hasattr(self.policy, 'mlp_extractor'):
            self.mlp_extractor = self.policy.mlp_extractor
        
        if hasattr(self.policy, 'action_net'):
            self.action_net = self.policy.action_net
        elif hasattr(self.policy, 'mu'):  # SAC uses 'mu' for mean
            self.action_net = self.policy.mu
        else:
            raise ValueError("Unsupported policy type - cannot find action network")
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through policy network.
        
        Args:
            obs: Observation tensor, shape [batch_size, obs_dim]
            
        Returns:
            Action means tensor, shape [batch_size, action_dim]
        """
        # Normalize observation if policy has normalization
        if hasattr(self.policy, 'obs_normalization') and self.policy.obs_normalization:
            obs = self.policy.normalize_obs(obs)
        
        # Extract features
        if hasattr(self, 'mlp_extractor'):
            features = self.mlp_extractor.forward_actor(obs)
        else:
            features = obs
        
        # Compute action (mean for continuous, logits for discrete)
        action_mean = self.action_net(features)
        
        return action_mean


class InferenceExplanationService:
    """
    SHAP-based explanation service for RL agent decisions.
    
    Provides:
    - Decision confidence scores
    - Factor-level importance attribution
    - Alternative action recommendations
    - Raw SHAP values for detailed analysis
    
    Example:
        >>> service = InferenceExplanationService("models/best_model.zip")
        >>> obs = np.array([...])  # Current observation
        >>> explanation = service.explain_decision(obs)
        >>> print(f"Confidence: {explanation.confidence:.1f}%")
        >>> print(f"Key factor: {explanation.dominant_factor}")
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        sb3_model: Optional[BaseAlgorithm] = None,
        background_data_path: Optional[str] = None,
        background_data: Optional[np.ndarray] = None,
        use_kernel_explainer: bool = True
    ):
        """
        Initialize explanation service.
        
        Args:
            model_path: Path to Stable-Baselines3 model .zip file
            sb3_model: Pre-loaded SB3 model (alternative to model_path)
            background_data_path: Path to pre-computed background dataset
            background_data: Pre-loaded background observations
            use_kernel_explainer: If True, use KernelExplainer (slower but model-agnostic)
                                 If False, use DeepExplainer (faster but gradient-based)
        
        Raises:
            ValueError: If neither model_path nor sb3_model provided
            FileNotFoundError: If model_path doesn't exist
        """
        # Load model
        if sb3_model is not None:
            self.model = sb3_model
        elif model_path is not None:
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            # Auto-detect algorithm type from filename or try loading
            for algo_class in [PPO, SAC, TD3, A2C]:
                try:
                    self.model = algo_class.load(model_path)
                    logger.info(f"Loaded {algo_class.__name__} model from {model_path}")
                    break
                except:
                    continue
            else:
                raise ValueError(f"Could not load model from {model_path}")
        else:
            raise ValueError("Must provide either model_path or sb3_model")
        
        # Wrap policy for SHAP
        self.policy_wrapper = SB3PolicyWrapper(self.model)
        self.policy_wrapper.eval()  # Set to evaluation mode
        
        # Load or use background data
        if background_data is not None:
            self.background_data = background_data
        elif background_data_path is not None and Path(background_data_path).exists():
            with open(background_data_path, 'rb') as f:
                self.background_data = pickle.load(f)
        else:
            # Generate default background data (uniform sampling)
            logger.warning("No background data provided, using random sampling")
            obs_dim = self.model.observation_space.shape[0]
            self.background_data = np.random.randn(100, obs_dim)  # Default: 100 samples
        
        # Initialize SHAP explainer
        background_tensor = torch.FloatTensor(self.background_data)
        
        if use_kernel_explainer:
            # KernelExplainer: model-agnostic, slower
            self.explainer = shap.KernelExplainer(
                self._predict_wrapper,
                self.background_data
            )
        else:
            # DeepExplainer: gradient-based, faster
            self.explainer = shap.DeepExplainer(
                self.policy_wrapper,
                background_tensor
            )
        
        # Initialize helper services
        self.factor_mapper = FactorMapper()
        self.confidence_scorer = DecisionConfidenceScorer(
            action_dim=self.model.action_space.shape[0]
        )
        
        logger.info("InferenceExplanationService initialized successfully")
    
    def _predict_wrapper(self, obs: np.ndarray) -> np.ndarray:
        """
        Wrapper for SHAP KernelExplainer predictions.
        
        Args:
            obs: Observations, shape [n_samples, obs_dim]
            
        Returns:
            Action means, shape [n_samples, action_dim]
        """
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs)
            action_mean = self.policy_wrapper(obs_tensor)
            return action_mean.cpu().numpy()
    
    def explain_decision(
        self,
        observation: np.ndarray,
        return_alternatives: bool = True,
        confidence_threshold: float = 75.0
    ) -> DecisionExplanation:
        """
        Explain an RL agent decision for a given observation.
        
        Args:
            observation: Current observation, shape [obs_dim]
            return_alternatives: If True and confidence < threshold, include alternatives
            confidence_threshold: Threshold below which to show alternatives (default: 75%)
            
        Returns:
            DecisionExplanation with confidence, factors, and optionally alternatives
            
        Raises:
            ValueError: If observation shape is invalid
            
        Example:
            >>> service = InferenceExplanationService("model.zip")
            >>> obs = env.reset()[0]
            >>> explanation = service.explain_decision(obs)
            >>> print(f"Decision driven by: {explanation.dominant_factor}")
        """
        # Validate observation
        if not self.factor_mapper.validate_observation(observation):
            raise ValueError(f"Invalid observation: contains NaN or Inf")
        
        expected_dim = self.model.observation_space.shape[0]
        if len(observation) != expected_dim:
            raise ValueError(f"Observation dim {len(observation)} != expected {expected_dim}")
        
        # Get policy output for confidence calculation
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
            action_mean = self.policy_wrapper(obs_tensor).squeeze(0).cpu().numpy()
            
            # Get action distribution for confidence
            action_dist = self.model.policy.get_distribution(obs_tensor)
            if hasattr(action_dist, 'distribution'):
                std = action_dist.distribution.stddev.squeeze(0).cpu().numpy()
            else:
                std = np.ones_like(action_mean) * 0.1  # Default uncertainty
        
        # Calculate confidence
        policy_output = {'mean': action_mean, 'std': std}
        confidence_metrics = self.confidence_scorer.calculate_confidence(policy_output)
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(observation.reshape(1, -1))
        if isinstance(shap_values, list):
            # For multi-output, take first output
            shap_values = shap_values[0]
        shap_values = shap_values.reshape(-1)
        
        # Map SHAP values to factors
        factors = self.factor_mapper.map_to_factors(observation, shap_values)
        dominant_factor = self.factor_mapper.get_dominant_factor(factors)
        
        # Generate alternatives if confidence is low
        alternatives = None
        if return_alternatives and confidence_metrics.confidence < confidence_threshold:
            alternatives = self._generate_alternatives(observation, factors)
        
        # Build explanation
        explanation = DecisionExplanation(
            confidence=confidence_metrics.confidence,
            factors=factors,
            dominant_factor=dominant_factor,
            alternatives=alternatives,
            shap_values=shap_values,
            metadata={
                'confidence_category': self.confidence_scorer.get_confidence_category(
                    confidence_metrics.confidence
                ),
                'entropy': confidence_metrics.entropy,
                'action_mean': action_mean.tolist(),
                'action_std': std.tolist(),
            }
        )
        
        return explanation
    
    def _generate_alternatives(
        self,
        observation: np.ndarray,
        factors: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Generate alternative action recommendations.
        
        For low-confidence decisions, suggest alternative strategies
        based on secondary factors.
        
        Args:
            observation: Current observation
            factors: Factor importance weights
            
        Returns:
            List of alternative options with explanations
        """
        # Sort factors by importance
        sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
        
        alternatives = []
        
        # Option A: Based on second most important factor
        if len(sorted_factors) >= 2:
            second_factor = sorted_factors[1][0]
            alternatives.append({
                'name': 'Option A',
                'description': f"Prioritize {second_factor}",
                'factor': second_factor,
                'weight': sorted_factors[1][1],
                'pros': [f"Addresses {second_factor} concerns"],
                'cons': ["May reduce immediate pace"]
            })
        
        # Option B: Conservative approach
        if 'Component Health' in factors and factors['Component Health'] > 0.1:
            alternatives.append({
                'name': 'Option B',
                'description': "Conservative strategy to preserve components",
                'factor': 'Component Health',
                'weight': factors['Component Health'],
                'pros': ["Reduces reliability risk", "Ensures race finish"],
                'cons': ["Lower race pace"]
            })
        
        return alternatives[:2]  # Return top 2 alternatives
    
    def generate_background_dataset(
        self,
        env,
        n_episodes: int = 10,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate background dataset from environment rollouts.
        
        Args:
            env: Gymnasium environment
            n_episodes: Number of episodes to collect
            save_path: Optional path to save dataset
            
        Returns:
            Background observations array, shape [n_samples, obs_dim]
        """
        observations = []
        
        for episode in range(n_episodes):
            obs, _ = env.reset()
            observations.append(obs)
            
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=False)
                obs, _, terminated, truncated, _ = env.step(action)
                observations.append(obs)
                done = terminated or truncated
        
        background_data = np.array(observations)
        
        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(background_data, f)
            logger.info(f"Saved background dataset to {save_path}")
        
        return background_data
