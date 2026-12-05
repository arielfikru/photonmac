"""Configuration dataclasses for PHOTON and Vanilla Transformer baselines."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class PHOTONConfig:
    """Configuration for a multi-level PHOTON model (arXiv:2512.20687).

    Hierarchy notation:
      - Level 0: token embeddings with dimension `dims[0]` and length M_0 = T.
      - Level l (1..L): chunk size `chunk_sizes[l-1]`, dimension `dims[l]`,
        sequence length M_l = M_{l-1} // C_l.
      - Bottom-up encoder F^{(l)} has `encoder_layers[l-1]` Transformer blocks.
      - Top-down chunk-local decoder G^{(l)} has `decoder_layers[l-1]` blocks,
        conditioned on `converter_lengths[l-1]` (R_l) prefix vectors from U^{(l)}.
    """

    vocab_size: int = 256
    # dims has length L + 1: [D_0, D_1, ..., D_L]
    dims: Tuple[int, ...] = (256, 384, 512)
    # Per-level hyperparameters of length L (for l = 1..L)
    chunk_sizes: Tuple[int, ...] = (4, 4)
    converter_lengths: Tuple[int, ...] = (2, 2)
    encoder_layers: Tuple[int, ...] = (2, 4)
    decoder_layers: Tuple[int, ...] = (2, 2)
    num_heads: Tuple[int, ...] = (4, 6, 8)  # length L + 1 (per dim D_0..D_L)
    num_kv_heads: Tuple[int, ...] = (2, 2, 4)  # length L + 1 (GQA)
    ffn_mult: float = 8.0 / 3.0
    intermediate_sizes: Optional[Tuple[int, ...]] = None  # optional explicit FFN dims (len L+1)
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    rope_theta: float = 10000.0
    rec_loss_weight: float = 0.5  # alpha in L = L_token + alpha * L_rec
    rec_loss_type: str = "cosine"  # "cosine" or "mse"
    detach_rec_target: bool = True  # stop-gradient on bottom-up target to prevent collapse
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        L = len(self.chunk_sizes)
        if L < 1:
            raise ValueError("PHOTON requires at least 1 hierarchy level (L >= 1).")
        if len(self.dims) != L + 1:
            raise ValueError(f"dims must have length L+1={L+1}, got {len(self.dims)}")
        if len(self.converter_lengths) != L:
            raise ValueError("converter_lengths must have length L")
        if len(self.encoder_layers) != L or len(self.decoder_layers) != L:
            raise ValueError("encoder_layers and decoder_layers must have length L")
        if len(self.num_heads) != L + 1 or len(self.num_kv_heads) != L + 1:
            raise ValueError("num_heads and num_kv_heads must have length L+1")
        for c in self.chunk_sizes:
            if c < 2:
                raise ValueError(f"Each chunk size must be >= 2, got {c}")
        for r in self.converter_lengths:
            if r < 1:
                raise ValueError(f"Each converter length R_l must be >= 1, got {r}")
        for d, h, kvh in zip(self.dims, self.num_heads, self.num_kv_heads):
            if d % h != 0:
                raise ValueError(f"dim {d} must be divisible by num_heads {h}")
            if h % kvh != 0:
                raise ValueError(f"num_heads {h} must be divisible by num_kv_heads {kvh}")

    @property
    def num_levels(self) -> int:
        return len(self.chunk_sizes)

    @property
    def total_compression(self) -> int:
        prod = 1
        for c in self.chunk_sizes:
            prod *= c
        return prod


@dataclass
class VanillaConfig:
    """Configuration for a standard flat LLaMA-style Transformer baseline."""

    vocab_size: int = 256
    dim: int = 384
    num_layers: int = 8
    num_heads: int = 6
    num_kv_heads: int = 2
    ffn_mult: float = 8.0 / 3.0
    intermediate_size: Optional[int] = None
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
