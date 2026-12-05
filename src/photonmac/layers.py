"""Core LLaMA-style Transformer building blocks with KV cache in Apple MLX."""

from typing import List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


class KVCache:
    """Simple dynamic KV cache for a single attention layer in MLX.

    Stores K, V in layout [B, H_kv, T, D_head] using amortized buffer growth
    so single-step decoding avoids repeated full-sequence reallocations.
    """

    def __init__(self, step: int = 256) -> None:
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0
        self.step: int = step

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> Tuple[mx.array, mx.array]:
        prev = self.offset
        seq_len = keys.shape[2]
        if self.keys is None or (prev + seq_len) > self.keys.shape[2]:
            B, H_kv, _, D_head = keys.shape
            n_steps = (self.step + seq_len - 1) // self.step
            new_cap = n_steps * self.step
            k_buf = mx.zeros((B, H_kv, new_cap, D_head), dtype=keys.dtype)
            v_buf = mx.zeros((B, H_kv, new_cap, D_head), dtype=values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[:, :, :prev, :]
                    self.values = self.values[:, :, :prev, :]
                self.keys = mx.concatenate([self.keys, k_buf], axis=2)
                self.values = mx.concatenate([self.values, v_buf], axis=2)
            else:
                self.keys = k_buf
                self.values = v_buf

        self.offset = prev + seq_len
        self.keys[:, :, prev : self.offset, :] = keys
        self.values[:, :, prev : self.offset, :] = values
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]

    @property
    def active_nbytes(self) -> int:
        if self.keys is None or self.offset == 0:
            return 0
        B, H_kv, _, D_head = self.keys.shape
        return 2 * B * H_kv * self.offset * D_head * self.keys.dtype.size


def _round_multiple(x: float, mult: int = 64) -> int:
    return max(mult, int((int(x) + mult - 1) // mult) * mult)


class SwiGLU(nn.Module):
    """LLaMA-style SwiGLU feed-forward network."""

    def __init__(
        self,
        dim: int,
        ffn_mult: float = 8.0 / 3.0,
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden = hidden_dim if hidden_dim is not None else _round_multiple(dim * ffn_mult, 64)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class CausalSelfAttention(nn.Module):
    """Multi-head / Grouped-Query Causal Self-Attention with RoPE and KV cache."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000.0,
        attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=attention_bias)
        self.k_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=attention_bias)
        self.v_proj = nn.Linear(dim, num_kv_heads * self.head_dim, bias=attention_bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, dim, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_theta)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
        return_pre_rope_kv: bool = False,
    ):
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k_pre = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k_pre, offset=offset)

        if cache is not None:
            k, v = cache.update_and_fetch(k, v)

        # For short bf16/fp16 training sequences (e.g. chunk-local decoders L=5 or coarsest L=16),
        # MLX's fast vector SDPA kernel does not produce logsumexp for VJP.
        # Explicit GQA causal attention is tiny for L <= 32 and fuses cleanly under mx.compile.
        if cache is None and L <= 32 and q.dtype != mx.float32:
            if self.num_kv_heads != self.num_heads:
                repeats = self.num_heads // self.num_kv_heads
                k_exp = mx.repeat(k, repeats, axis=1)
                v_exp = mx.repeat(v, repeats, axis=1)
            else:
                k_exp, v_exp = k, v
            scores = (q @ k_exp.transpose(0, 1, 3, 2)) * self.scale
            if L > 1:
                idx = mx.arange(L)
                causal = idx[:, None] >= idx[None, :]
                scores = mx.where(causal, scores, mx.array(-1e9, dtype=scores.dtype))
            weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
            out = weights @ v_exp
        else:
            # MLX fast scaled_dot_product_attention natively supports GQA & "causal" mask
            mask = "causal" if L > 1 else None
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.dim)
        out = self.o_proj(out)
        if return_pre_rope_kv:
            return out, k_pre, v
        return out


class TransformerBlock(nn.Module):
    """Pre-norm LLaMA-style causal Transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        ffn_mult: float = 8.0 / 3.0,
        rope_theta: float = 10000.0,
        hidden_dim: Optional[int] = None,
        rms_norm_eps: float = 1e-5,
        attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(dim, eps=rms_norm_eps)
        self.attn = CausalSelfAttention(
            dim=dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
            attention_bias=attention_bias,
        )
        self.ffn_norm = nn.RMSNorm(dim, eps=rms_norm_eps)
        self.ffn = SwiGLU(dim=dim, ffn_mult=ffn_mult, hidden_dim=hidden_dim)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[KVCache] = None,
        return_pre_rope_kv: bool = False,
    ):
        if return_pre_rope_kv:
            attn_out, k_pre, v = self.attn(
                self.attn_norm(x), cache=cache, return_pre_rope_kv=True
            )
            x = x + attn_out
            x = x + self.ffn(self.ffn_norm(x))
            return x, k_pre, v
        x = x + self.attn(self.attn_norm(x), cache=cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CausalTransformerStack(nn.Module):
    """Stack of causal TransformerBlocks with final RMSNorm and KV cache support."""

    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        ffn_mult: float = 8.0 / 3.0,
        rope_theta: float = 10000.0,
        hidden_dim: Optional[int] = None,
        rms_norm_eps: float = 1e-5,
        attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.layers = [
            TransformerBlock(
                dim=dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                ffn_mult=ffn_mult,
                rope_theta=rope_theta,
                hidden_dim=hidden_dim,
                rms_norm_eps=rms_norm_eps,
                attention_bias=attention_bias,
            )
            for _ in range(num_layers)
        ]
        self.norm = nn.RMSNorm(dim, eps=rms_norm_eps)

    def make_cache(self, step: int = 256) -> List[KVCache]:
        return [KVCache(step=step) for _ in self.layers]

    def __call__(
        self,
        x: mx.array,
        caches: Optional[List[KVCache]] = None,
        return_pre_rope_kv: bool = False,
    ):
        if return_pre_rope_kv:
            k_pres: List[mx.array] = []
            vs: List[mx.array] = []
            for i, layer in enumerate(self.layers):
                layer_cache = caches[i] if caches is not None else None
                x, k_pre, v = layer(x, cache=layer_cache, return_pre_rope_kv=True)
                k_pres.append(k_pre)
                vs.append(v)
            return self.norm(x), k_pres, vs
        for i, layer in enumerate(self.layers):
            layer_cache = caches[i] if caches is not None else None
            x = layer(x, cache=layer_cache)
        return self.norm(x)
