"""Direct Hugging Face (Llama / SmolLM2 / Qwen2) safetensors & tokenizer loader for photonmac.

Zero PyTorch / transformers dependency: uses `huggingface_hub` + Rust `tokenizers` +
native `mx.load` to load real open-weight models directly into Apple MLX.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import mlx.core as mx

from .baseline import VanillaTransformer
from .config import VanillaConfig


class HFTokenizer:
    """Thin wrapper around Hugging Face Rust `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer_json_path: Union[str, Path]) -> None:
        try:
            from tokenizers import Tokenizer as RustTokenizer
        except ImportError as exc:
            raise ImportError(
                "The `tokenizers` package is required for Hugging Face models. "
                "Install with: `pip install tokenizers huggingface-hub` or `pip install -e '.[hf]'`"
            ) from exc
        self._tok = RustTokenizer.from_file(str(tokenizer_json_path))
        self.vocab_size = int(self._tok.get_vocab_size())
        self.name = f"hf:{Path(tokenizer_json_path).parent.name}"

    def encode(self, text: str) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: List[int]) -> str:
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=False)


def hf_config_to_vanilla_config(hf_cfg: dict) -> VanillaConfig:
    """Map a Hugging Face Llama / SmolLM2 / Qwen2 config.json dict to VanillaConfig."""
    model_type = str(hf_cfg.get("model_type", "llama")).lower()
    if model_type not in ("llama", "qwen2", "mistral"):
        raise ValueError(
            f"Unsupported HF model_type={model_type!r}. Supported: llama, qwen2, mistral."
        )
    dim = int(hf_cfg["hidden_size"])
    num_heads = int(hf_cfg["num_attention_heads"])
    num_kv_heads = int(hf_cfg.get("num_key_value_heads", num_heads))
    num_layers = int(hf_cfg["num_hidden_layers"])
    vocab_size = int(hf_cfg["vocab_size"])
    inter_size = int(hf_cfg["intermediate_size"])
    rms_eps = float(hf_cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    tie_emb = bool(hf_cfg.get("tie_word_embeddings", False))
    # Qwen2 uses bias on q/k/v projections; Llama/SmolLM2 uses attention_bias=False
    attn_bias = bool(hf_cfg.get("attention_bias", model_type == "qwen2"))

    return VanillaConfig(
        vocab_size=vocab_size,
        dim=dim,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=inter_size,
        rms_norm_eps=rms_eps,
        attention_bias=attn_bias,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_emb,
    )


def map_hf_weights_to_vanilla(
    hf_weights: Dict[str, mx.array],
    cfg: VanillaConfig,
) -> List[Tuple[str, mx.array]]:
    """Translate Hugging Face Llama/Qwen2 safetensors keys to VanillaTransformer parameter keys."""
    mapped: List[Tuple[str, mx.array]] = []

    def _take(hf_key: str, dst_key: str) -> None:
        if hf_key not in hf_weights:
            raise KeyError(f"Missing expected Hugging Face weight key: {hf_key}")
        mapped.append((dst_key, hf_weights[hf_key]))

    _take("model.embed_tokens.weight", "tok_embeddings.weight")
    _take("model.norm.weight", "backbone.norm.weight")
    if not cfg.tie_word_embeddings and "lm_head.weight" in hf_weights:
        _take("lm_head.weight", "lm_head.weight")

    for i in range(cfg.num_layers):
        p = f"model.layers.{i}"
        d = f"backbone.layers.{i}"
        _take(f"{p}.input_layernorm.weight", f"{d}.attn_norm.weight")
        _take(f"{p}.post_attention_layernorm.weight", f"{d}.ffn_norm.weight")
        _take(f"{p}.self_attn.q_proj.weight", f"{d}.attn.q_proj.weight")
        _take(f"{p}.self_attn.k_proj.weight", f"{d}.attn.k_proj.weight")
        _take(f"{p}.self_attn.v_proj.weight", f"{d}.attn.v_proj.weight")
        _take(f"{p}.self_attn.o_proj.weight", f"{d}.attn.o_proj.weight")
        if cfg.attention_bias:
            _take(f"{p}.self_attn.q_proj.bias", f"{d}.attn.q_proj.bias")
            _take(f"{p}.self_attn.k_proj.bias", f"{d}.attn.k_proj.bias")
            _take(f"{p}.self_attn.v_proj.bias", f"{d}.attn.v_proj.bias")
        _take(f"{p}.mlp.gate_proj.weight", f"{d}.ffn.w_gate.weight")
        _take(f"{p}.mlp.up_proj.weight", f"{d}.ffn.w_up.weight")
        _take(f"{p}.mlp.down_proj.weight", f"{d}.ffn.w_down.weight")

    return mapped


def resolve_hf_model_dir(repo_id_or_path: Union[str, Path]) -> Path:
    """Return local directory path, downloading safetensors + config + tokenizer from HF if needed."""
    local = Path(repo_id_or_path)
    if local.exists() and local.is_dir():
        return local
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Install `huggingface-hub` to download models from Hugging Face: "
            "`pip install huggingface-hub tokenizers`"
        ) from exc
    path_str = snapshot_download(
        repo_id=str(repo_id_or_path),
        allow_patterns=["config.json", "tokenizer.json", "*.safetensors", "model.safetensors.index.json"],
    )
    return Path(path_str)


def load_hf_teacher(
    repo_id_or_path: Union[str, Path],
    dtype: Optional[mx.Dtype] = mx.bfloat16,
) -> Tuple[VanillaTransformer, HFTokenizer, dict]:
    """Load a Hugging Face Llama / SmolLM2 / Qwen2 model directly into MLX VanillaTransformer."""
    model_dir = resolve_hf_model_dir(repo_id_or_path)
    hf_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg = hf_config_to_vanilla_config(hf_cfg)

    # Load single or sharded safetensors via native mx.load
    sf_files = sorted(model_dir.glob("*.safetensors"))
    if not sf_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    hf_weights: Dict[str, mx.array] = {}
    for sf in sf_files:
        hf_weights.update(mx.load(str(sf)))

    model = VanillaTransformer(cfg)
    mapped = map_hf_weights_to_vanilla(hf_weights, cfg)
    model.load_weights(mapped)
    if dtype is not None:
        model.set_dtype(dtype)
    mx.eval(model.parameters())

    tokenizer = HFTokenizer(model_dir / "tokenizer.json")
    return model, tokenizer, hf_cfg
