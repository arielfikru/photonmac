"""Parameter-matched Vanilla LLaMA-style Transformer baseline in Apple MLX."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import mlx.core as mx
import mlx.nn as nn

from .checkpoint import load_checkpoint, save_checkpoint
from .config import VanillaConfig
from .layers import CausalTransformerStack, KVCache
from .photon import _sample_token


class VanillaTransformer(nn.Module):
    """Standard flat token-by-token Transformer with KV cache for benchmarking."""

    def __init__(self, config: VanillaConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.backbone = CausalTransformerStack(
            dim=config.dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            ffn_mult=config.ffn_mult,
            rope_theta=config.rope_theta,
            hidden_dim=config.intermediate_size,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=config.attention_bias,
        )
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        else:
            self.lm_head = None

    def save_pretrained(
        self, save_dir: Union[str, Path], metadata: Optional[dict] = None
    ) -> Path:
        return save_checkpoint(self, save_dir, metadata=metadata)

    @classmethod
    def from_pretrained(cls, load_dir: Union[str, Path]) -> "VanillaTransformer":
        return load_checkpoint(cls, load_dir)

    def project_logits(self, hidden: mx.array) -> mx.array:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return self.tok_embeddings.as_linear(hidden)

    def __call__(
        self, tokens: mx.array, caches: Optional[List[KVCache]] = None
    ) -> mx.array:
        x = self.tok_embeddings(tokens)
        h = self.backbone(x, caches=caches)
        return self.project_logits(h)

    def compute_loss(self, tokens: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        """Standard next-token cross-entropy predicting tokens[:, 1:] from tokens[:, :-1]."""
        logits = self(tokens[:, :-1])
        loss = mx.mean(
            nn.losses.cross_entropy(logits, tokens[:, 1:], reduction="none")
        )
        return loss, {"total_loss": loss, "token_loss": loss}

    def generate(
        self,
        prompt: mx.array,
        num_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        return_cache_stats: bool = False,
    ):
        """Standard autoregressive token-by-token decoding with flat KV cache."""
        caches = self.backbone.make_cache(step=256)
        logits = self(prompt, caches=caches)
        next_tok = _sample_token(
            logits[:, -1, :], temperature=temperature, top_k=top_k
        )
        generated = [next_tok]

        for _ in range(1, num_new_tokens):
            logits = self(next_tok[:, None], caches=caches)
            next_tok = _sample_token(
                logits[:, -1, :], temperature=temperature, top_k=top_k
            )
            generated.append(next_tok)

        new_toks = mx.stack(generated, axis=1)
        out_tokens = mx.concatenate([prompt, new_toks], axis=1)

        if return_cache_stats:
            kv_bytes = sum(c.active_nbytes for c in caches)
            kv_len = caches[0].offset if caches else 0
            return out_tokens, {"kv_cache_bytes": kv_bytes, "kv_len": kv_len}
        return out_tokens
