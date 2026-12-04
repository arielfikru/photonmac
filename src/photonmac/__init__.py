"""PHOTON from scratch in Apple MLX (arXiv:2512.20687)."""

from .baseline import VanillaTransformer
from .checkpoint import load_checkpoint, quantize_model, save_checkpoint
from .config import PHOTONConfig, VanillaConfig
from .convert import (
    build_converted_photon_config,
    compute_distillation_loss,
    transplant_transformer_to_photon,
)
from .photon import PHOTONModel, count_parameters
from .tokenizer import ByteTokenizer, TiktokenBPE, get_tokenizer

__all__ = [
    "ByteTokenizer",
    "PHOTONConfig",
    "PHOTONModel",
    "TiktokenBPE",
    "VanillaConfig",
    "VanillaTransformer",
    "build_converted_photon_config",
    "compute_distillation_loss",
    "count_parameters",
    "get_tokenizer",
    "load_checkpoint",
    "quantize_model",
    "save_checkpoint",
    "transplant_transformer_to_photon",
]
