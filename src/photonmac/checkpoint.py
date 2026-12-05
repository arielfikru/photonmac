"""Zero-dependency safetensors checkpoint save/load (FP32/BF16/FP16 & 4-bit/8-bit quantized)."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Type, TypeVar, Union

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .config import PHOTONConfig, VanillaConfig

TModel = TypeVar("TModel", bound=nn.Module)


def _config_to_dict(cfg: Union[PHOTONConfig, VanillaConfig]) -> dict:
    raw = asdict(cfg)
    raw["model_type"] = "photon" if isinstance(cfg, PHOTONConfig) else "vanilla"
    return raw


def _dict_to_photon_config(d: dict) -> PHOTONConfig:
    data = {k: v for k, v in d.items() if k not in ("model_type", "quantization", "_metadata")}
    for tuple_field in (
        "dims",
        "chunk_sizes",
        "converter_lengths",
        "encoder_layers",
        "decoder_layers",
        "num_heads",
        "num_kv_heads",
        "intermediate_sizes",
    ):
        if tuple_field in data and isinstance(data[tuple_field], list):
            data[tuple_field] = tuple(data[tuple_field])
    return PHOTONConfig(**data)


def _dict_to_vanilla_config(d: dict) -> VanillaConfig:
    data = {k: v for k, v in d.items() if k not in ("model_type", "quantization", "_metadata")}
    return VanillaConfig(**data)


def quantize_model(
    model: nn.Module,
    bits: int = 4,
    group_size: int = 64,
) -> nn.Module:
    """In-place MLX affine quantization (4-bit or 8-bit) of Linear & Embedding layers.

    Only quantizes layers whose input dimension is divisible by `group_size`.
    """

    def _predicate(path: str, module: nn.Module) -> bool:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            in_dim = module.weight.shape[-1]
            return in_dim % group_size == 0
        return False

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=_predicate)
    model._quantization_config = {"bits": bits, "group_size": group_size}
    mx.eval(model.parameters())
    return model


def save_checkpoint(
    model: nn.Module,
    save_dir: Union[str, Path],
    metadata: Optional[dict] = None,
) -> Path:
    """Save model config.json (including quantization metadata) and model.safetensors."""
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg_dict = _config_to_dict(model.config)
    qcfg = getattr(model, "_quantization_config", None)
    if qcfg is not None:
        cfg_dict["quantization"] = qcfg
    if metadata:
        cfg_dict["_metadata"] = metadata
    (out / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    weights = dict(tree_flatten(model.parameters()))
    mx.eval(weights)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    return out


def load_checkpoint(
    model_cls: Type[TModel],
    load_dir: Union[str, Path],
) -> TModel:
    """Load a PHOTONModel or VanillaTransformer (unquantized or 4/8-bit quantized)."""
    src = Path(load_dir)
    cfg_path = src / "config.json"
    weights_path = src / "model.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(
            f"Expected config.json and model.safetensors inside {src}"
        )

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = raw_cfg.get("quantization")
    model_type = raw_cfg.get("model_type")

    if model_type == "photon" or model_cls.__name__ == "PHOTONModel":
        cfg = _dict_to_photon_config(raw_cfg)
    else:
        cfg = _dict_to_vanilla_config(raw_cfg)

    model = model_cls(cfg)
    if qcfg is not None:
        quantize_model(model, bits=int(qcfg["bits"]), group_size=int(qcfg["group_size"]))

    loaded = mx.load(str(weights_path))
    model.load_weights(list(loaded.items()))
    mx.eval(model.parameters())
    return model
