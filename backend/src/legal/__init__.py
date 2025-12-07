"""
Legal Interaction Layer - FIA Compliance Engine
================================================

Ensures all AI-generated strategy complies with FIA Article 27.1:
"The driver must drive the car alone and unaided."

This module translates complex AI strategy into regulation-compliant
symbolic states (e.g., dashboard LED colors, pre-agreed codes) that
provide information without constituting "assistance."

Components:
- ComplianceEngine: Validates strategy against FIA regulations
- SymbolicTranslator: Converts AI outputs to pre-agreed symbolic states
- NLPInterface: Hugging Face-based voice command processing
- RegulationParser: Parses and monitors FIA technical regulations

Key Principle:
AI provides INFORMATION (compliant), not INSTRUCTION (non-compliant).
Example: "Dashboard LED = Blue" vs. "Deploy full energy now" (illegal)
"""

__all__ = [
    "ComplianceEngine",
    "SymbolicTranslator",
    "NLPInterface",
    "RegulationParser",
]

# Module implementations will be added in Phase 6
