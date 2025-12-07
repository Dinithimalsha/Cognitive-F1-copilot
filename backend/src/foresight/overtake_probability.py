"""
Overtake probability estimation for F1 racing.

Implements physics-based models for DRS, slipstream, and aerodynamic wake effects,
combined with logistic regression for overtaking success probability.

Based on CFD research and F1 aer

odynamics data.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


@dataclass
class TrackConfig:
    """Track-specific configuration for overtake probability."""
    track_name: str
    drs_zones: int  # Number of DRS zones
    drs_speed_advantage: float  # km/h gain from DRS (track-dependent: 10-20)
    drs_zone_length: float  # meters
    main_straight_length: float  # meters
    corner_difficulty: float  # 0-1 scale (0=easy, 1=very difficult)


class DRSModel:
    """
    Model for DRS (Drag Reduction System) speed advantage.
    
    Research findings:
    - FIA estimate: 10-12 km/h typical
    - Can reach 15-20 km/h on power circuits (Monza, Spa)
    - ~0.5s per lap benefit in qualifying
    """
    
    def __init__(self, track_config: TrackConfig):
        """
        Initialize DRS model.
        
        Args:
            track_config: Track-specific parameters
        """
        self.config = track_config
    
    def compute_advantage(
        self,
        base_speed: float,
        drs_active: bool,
        tire_condition: float = 1.0
    ) -> float:
        """
        Compute speed advantage from DRS.
        
        Args:
            base_speed: Current speed without DRS (km/h)
            drs_active: Whether DRS is active
            tire_condition: Tire performance factor [0, 1]
        
        Returns:
            Speed delta in km/h (positive = faster)
        """
        if not drs_active:
            return 0.0
        
        # Base DRS advantage
        drs_delta = self.config.drs_speed_advantage
        
        # Tire condition affects DRS effectiveness
        # Worn tires reduce ability to deploy power from DRS
        drs_delta *= tire_condition
        
        # Higher base speed = slightly better DRS effect (aerodynamic scaling)
        if base_speed > 280:  # High-speed circuits
            drs_delta *= 1.1
        
        return drs_delta


class SlipstreamModel:
    """
    Model for slipstream (tow) effect in F1 racing.
    
    Research findings:
    - 20-30 km/h gain when within 1 second
    - Optimal following distance: 0.8-1.2 seconds
    - Reduces drag by entering low-pressure wake
    """
    
    def compute_benefit(
        self,
        gap_seconds: float,
        speed: float = 250.0
    ) -> float:
        """
        Compute slipstream speed benefit based on gap.
        
        Args:
            gap_seconds: Time gap to car ahead (seconds)
            speed: Current speed (km/h)
        
        Returns:
            Speed delta in km/h (positive = faster)
        """
        # Peak slipstream at 0.8-1.2s gap
        optimal_gap = 1.0
        
        if gap_seconds > 2.0:
            # Too far - no slipstream effect
            return 0.0
        elif gap_seconds < 0.3:
            # Too close - dirty air penalty dominates
            return 5.0  # Minimal benefit
        else:
            # Gaussian curve centered at optimal gap
            distance_from_optimal = abs(gap_seconds - optimal_gap)
            slipstream_factor = np.exp(-(distance_from_optimal ** 2) / 0.5)
            
            # Maximum benefit: 25 km/h at optimal distance
            max_benefit = 25.0
            return max_benefit * slipstream_factor


class WakeEffectModel:
    """
    Model for aerodynamic wake (dirty air) downforce loss.
    
    Research findings:
    - 23-62% downforce loss in close following (CFD studies)
    - Front wing and diffuser most affected
    - Critical in corners (reduces grip)
    """
    
    def downforce_loss(
        self,
        gap_seconds: float,
        corner_difficulty: float = 0.5
    ) -> float:
        """
        Compute downforce loss percentage from dirty air.
        
        Args:
            gap_seconds: Time gap to car ahead (seconds)
            corner_difficulty: Corner difficulty [0, 1]
        
        Returns:
            Downforce loss as fraction [0, 1] (0=no loss, 1=total loss)
        """
        if gap_seconds > 2.0:
            # Clean air - minimal wake effect
            return 0.0
        
        # Maximum loss at very close following
        max_loss = 0.62  # 62% from CFD research
        
        # Exponential decay with distance
        # At 1 car length (~5m at 250 km/h ≈ 0.07s): ~46% loss
        # At 2 car lengths: ~18% loss
        if gap_seconds < 0.1:
            loss_factor = max_loss
        else:
            # Exponential decay
            loss_factor = max_loss * np.exp(-gap_seconds / 0.5)
        
        # Corner difficulty amplifies the impact
        # In difficult corners, downforce loss is more critical
        impact_multiplier = 0.5 + 0.5 * corner_difficulty
        
        return loss_factor * impact_multiplier


class OvertakeProbabilityEstimator:
    """
    Estimate overtaking success probability using logistic regression.
    
    Model: P(overtake) = sigmoid(β0 + β1×speed_delta + β2×DRS + β3×slipstream - β4×wake - β5×corner_diff)
    
    Coefficients trained on historical F1 overtake data (simulated for now).
    """
    
    def __init__(self, track_config: TrackConfig):
        """
        Initialize overtake probability estimator.
        
        Args:
            track_config: Track configuration
        """
        self.config = track_config
        
        # Component models
        self.drs_model = DRSModel(track_config)
        self.slipstream_model = SlipstreamModel()
        self.wake_model = WakeEffectModel()
        
        # Logistic regression coefficients (simplified, would be trained on data)
        self.coefficients = {
            'intercept': -2.0,  # Base log-odds (bias toward no overtake)
            'speed_delta': 0.15,  # Positive speed delta increases probability
            'drs_active': 1.5,  # DRS significantly helps
            'slipstream': 0.10,  # Slipstream benefit
            'wake_penalty': -6.0,  # Wake hurts MASSIVELY in corners (F1 reality: passing in corners is extremely difficult)
            'corner_difficulty': -2.0,  # Harder corners significantly reduce probability
            'tire_delta': 0.8  # Tire advantage helps
        }
    
    def estimate(
        self,
        speed_delta: float,
        gap_seconds: float,
        drs_active: bool,
        corner_proximity: float = 0.0,
        tire_delta: float = 0.0,
        our_speed: float = 250.0
    ) -> Dict[str, float]:
        """
        Estimate overtaking probability.
        
        Args:
            speed_delta: Speed advantage over car ahead (km/h, positive = faster)
            gap_seconds: Time gap to car ahead (seconds)
            drs_active: Whether DRS can be used
            corner_proximity: How close to next corner [0, 1] (0=straight, 1=in corner)
            tire_delta: Tire performance advantage [0, 1] (positive = better tires)
            our_speed: Our current speed (km/h)
        
        Returns:
            Dictionary with probability and component contributions
        """
        # Compute aerodynamic effects
        drs_advantage = self.drs_model.compute_advantage(our_speed, drs_active) if drs_active else 0.0
        slipstream_advantage = self.slipstream_model.compute_benefit(gap_seconds, our_speed)
        wake_loss = self.wake_model.downforce_loss(gap_seconds, self.config.corner_difficulty)
        
        # Total speed advantage
        total_speed_delta = speed_delta + drs_advantage + slipstream_advantage
        
        # Logistic regression features
        z = (
            self.coefficients['intercept']
            + self.coefficients['speed_delta'] * total_speed_delta
            + self.coefficients['drs_active'] * (1.0 if drs_active else 0.0)
            + self.coefficients['slipstream'] * slipstream_advantage
            - self.coefficients['wake_penalty'] * wake_loss * corner_proximity
            - self.coefficients['corner_difficulty'] * self.config.corner_difficulty * corner_proximity
            + self.coefficients['tire_delta'] * tire_delta
        )
        
        # Sigmoid function
        probability = 1.0 / (1.0 + np.exp(-z))
        
        return {
            'probability': float(np.clip(probability, 0.0, 1.0)),
            'total_speed_delta': float(total_speed_delta),
            'drs_contribution': float(drs_advantage),
            'slipstream_contribution': float(slipstream_advantage),
            'wake_penalty': float(wake_loss),
            'logit': float(z)
        }
    
    def optimal_overtake_zone(
        self,
        base_speed_delta: float,
        drs_available: bool,
        tire_delta: float = 0.0
    ) -> Dict[str, any]:
        """
        Find optimal zone (straight vs corner) for overtake attempt.
        
        Args:
            base_speed_delta: Base speed advantage (km/h)
            drs_available: Whether DRS is available
            tire_delta: Tire advantage
        
        Returns:
            Dictionary with recommendations
        """
        # Evaluate straight (with DRS/slipstream)
        prob_straight = self.estimate(
            speed_delta=base_speed_delta,
            gap_seconds=0.8,  # Optimal slipstream
            drs_active=drs_available,
            corner_proximity=0.0,
            tire_delta=tire_delta
        )
        
        # Evaluate corner (with tire advantage, no DRS)
        prob_corner = self.estimate(
            speed_delta=base_speed_delta,
            gap_seconds=0.5,  # Close following
            drs_active=False,
            corner_proximity=1.0,  # In corner
            tire_delta=tire_delta
        )
        
        if prob_straight['probability'] > prob_corner['probability']:
            return {
                'recommended_zone': 'straight',
                'probability': prob_straight['probability'],
                'reason': 'DRS/slipstream advantage' if drs_available else 'slipstream advantage'
            }
        else:
            return {
                'recommended_zone': 'corner',
                'probability': prob_corner['probability'],
                'reason': 'tire advantage in corner'
            }
