"""ASEMN-X: Adaptive Sparse Expert Memory Network with eXtreme Test-Time Reasoning.

A hierarchical sparse expert architecture with hybrid attention/SSM sequence
modeling, latent recurrent reasoning, learned long-term memory, retrieval,
and verifier-guided adaptive inference.
"""

__version__ = "0.1.0"

from .config import ASEMNXConfig
from .model import ASEMNXModel, ASEMNXOutput

__all__ = [
    "ASEMNXConfig",
    "ASEMNXModel",
    "ASEMNXOutput",
    "__version__",
]
