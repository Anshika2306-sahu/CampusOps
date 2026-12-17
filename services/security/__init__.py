"""
CampusOps Security Package (Step 9).
Preserves password hashing exports while adding UEBA anomaly detection.
"""

from .passwords import PBKDF2_ITERATIONS, SALT_BYTES, hash_password, verify_password
from .presidio_vault import PresidioVault, RedactionResult, presidio_vault
from .ueba_scorer import UEBAEvaluation, UEBAScorer, ueba_scorer

__all__ = [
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
