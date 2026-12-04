"""PHOTON from scratch in Apple MLX (arXiv:2512.20687)."""

from .baseline import VanillaTransformer
from .checkpoint import load_checkpoint, quantize_model, save_checkpoint
from .config import PHOTONConfig, VanillaConfig
from .convert import (
    build_converted_photon_config,
    compute_distillation_loss,
    transplant_transformer_to_photon,
)
from .modalities import (
    AudioCodecConfig,
    PHOTONAudioCodec,
    PHOTONTimeSeries,
    TimeSeriesConfig,
    VanillaTimeSeries,
)
from .photon import PHOTONModel, count_parameters
from .tokenizer import ByteTokenizer, TiktokenBPE, get_tokenizer

__all__ = [
    "AudioCodecConfig",
    "ByteTokenizer",
    "PHOTONAudioCodec",
    "PHOTONConfig",
    "PHOTONModel",
    "PHOTONTimeSeries",
    "TiktokenBPE",
    "TimeSeriesConfig",
    "VanillaConfig",
    "VanillaTimeSeries",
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
