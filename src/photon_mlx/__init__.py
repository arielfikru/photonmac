"""PHOTON from scratch in Apple MLX (arXiv:2512.20687)."""

from .baseline import VanillaTransformer
from .config import PHOTONConfig, VanillaConfig
from .photon import PHOTONModel

__all__ = [
    "PHOTONConfig",
    "VanillaConfig",
    "PHOTONModel",
    "VanillaTransformer",
]
