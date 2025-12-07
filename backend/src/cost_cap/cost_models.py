"""
Cost Models and Pricing Definitions.

Defines the "exchange rate" for various computational resources.
"""

from enum import Enum
from dataclasses import dataclass

class ResourceType(Enum):
    TOKEN_INPUT = "token_input"   # LLM Input Tokens
    TOKEN_OUTPUT = "token_output" # LLM Output Tokens
    COMPUTE_MS = "compute_ms"     # Simulation Compute Time (ms)
    RAG_QUERY = "rag_query"       # Vector DB Lookups

@dataclass
class CostRate:
    """Cost rate for a specific resource."""
    resource_type: ResourceType
    cost_per_unit: float  # USD per unit
    unit_size: int = 1    # e.g., 1000 for tokens

class PricingTier(Enum):
    STANDARD = "standard"
    PREMIUM = "premium"

# Pricing Configurations (USD)
# Based on approximate API costs (e.g., OpenAI, Cloud Compute)
PRICING_MODELS = {
    PricingTier.STANDARD: {
        ResourceType.TOKEN_INPUT: CostRate(ResourceType.TOKEN_INPUT, 0.01, 1000),   # $0.01 per 1k input (GPT-4 Turbo approx)
        ResourceType.TOKEN_OUTPUT: CostRate(ResourceType.TOKEN_OUTPUT, 0.03, 1000), # $0.03 per 1k output
        ResourceType.COMPUTE_MS: CostRate(ResourceType.COMPUTE_MS, 0.0000001, 1),   # Negligible but tracked
        ResourceType.RAG_QUERY: CostRate(ResourceType.RAG_QUERY, 0.001, 1),         # Cost per DB lookup
    }
}

def calculate_cost(resource: ResourceType, amount: float, tier: PricingTier = PricingTier.STANDARD) -> float:
    """Calculate cost for a given resource usage."""
    rate = PRICING_MODELS[tier][resource]
    return (amount / rate.unit_size) * rate.cost_per_unit
