"""
Cost-Cap Orchestrator - Bayesian Simulation Scheduler
======================================================

Autonomous simulation scheduling system using Bayesian Optimization
to maximize information gain per computational dollar spent.

Components:
- BayesianScheduler: BoTorch-based active learning for CFD experiments
- SimulationQueue: Manages job queue for CFD/simulation backends
- BudgetTracker: Monitors computational spend against cost cap
- CFDInterface: Abstract interface for CFD integration (OpenFOAM, STAR-CCM+)

Key Features:
- Gaussian Process surrogate modeling
- Expected Improvement acquisition function
- Multi-fidelity optimization (low/medium/high resolution CFD)
- Real-time budget constraint enforcement
"""

__all__ = [
    "BayesianScheduler",
    "SimulationQueue",
    "BudgetTracker",
    "CFDInterface",
]

# Module implementations will be added in Phase 5
