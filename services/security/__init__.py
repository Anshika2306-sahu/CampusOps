"""
CampusOps Security Package (Step 9).
Preserves password hashing exports while adding UEBA anomaly detection.
"""

from .canary_engine import (
    CANARY_PREFIX,
    CanaryBreachError,
    CanaryEngine,
    canary_engine,
    scan_document_for_indirect_injection,
)
from .passwords import PBKDF2_ITERATIONS, SALT_BYTES, hash_password, verify_password
from .presidio_vault import PresidioVault, RedactionResult, presidio_vault
from .ueba_scorer import UEBAEvaluation, UEBAScorer, ueba_scorer

__all__ = [
    "CANARY_PREFIX",
    "CanaryBreachError",
    "CanaryEngine",
    "canary_engine",
    "scan_document_for_indirect_injection",
    "PBKDF2_ITERATIONS",
    "SALT_BYTES",
    "hash_password",
    "verify_password",
    "PresidioVault",
    "RedactionResult",
    "presidio_vault",
    "UEBAEvaluation",
    "UEBAScorer",
    "ueba_scorer",
]
