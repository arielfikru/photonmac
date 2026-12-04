"""PHOTON from scratch in Apple MLX (arXiv:2512.20687)."""

from .baseline import VanillaTransformer
from .checkpoint import load_checkpoint, quantize_model, save_checkpoint
from .chrono_kv import (
    ChronoPHOTONBook,
    ChronoPHOTONConfig,
    ChronoPHOTONPage,
    ChronoPHOTONSystem,
    kivi_dequantize,
    kivi_quantize_k_per_channel,
    kivi_quantize_v_per_token,
)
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
    "ChronoPHOTONBook",
    "ChronoPHOTONConfig",
    "ChronoPHOTONPage",
    "ChronoPHOTONSystem",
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
    "kivi_dequantize",
    "kivi_quantize_k_per_channel",
    "kivi_quantize_v_per_token",
    "load_checkpoint",
    "quantize_model",
    "save_checkpoint",
    "transplant_transformer_to_photon",
]
