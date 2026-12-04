"""ChronoPHOTON: PHOTON Hierarchical Sequence Compression x ChronoKV Pre-RoPE 4K2V Paged KV.

Combines two orthogonal memory-compression axes in Apple MLX:
  1. Sequence-axis compression (PHOTON, arXiv:2512.20687): compresses each page of
     `page_tokens` tokens into `page_tokens / S` coarsest level-L latent states (e.g. 16x).
  2. Bit-axis Pre-RoPE `4K2V` compression (ChronoKV): stores the coarsest level-L KV
     independently per page BEFORE RoPE using asymmetric per-channel INT4 Keys (`pack_uint4`)
     and per-token INT2 Values (`pack_uint2`) with FP16 `(scale, x_min)` (~4.2-4.5x).

Together this unlocks:
  - ~70x-95x compound KV-cache compression vs flat BF16 Transformers (1M+ tokens in 16 GB RAM).
  - O(1) deterministic in-place page updates (`update_page`) with zero suffix cascade.
  - Dynamic target-position RoPE assembly + compiled `RecGen` decoding over any page subset.
"""

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx

from .layers import KVCache
from .photon import PHOTONModel


# ======================================================================
# 1. Exact ChronoKV Pre-RoPE 4K2V Bit-Packing in Apple MLX
# ======================================================================


_U8_0F = mx.array(0x0F, dtype=mx.uint8)
_U8_03 = mx.array(0x03, dtype=mx.uint8)
_U8_2 = mx.array(2, dtype=mx.uint8)
_U8_4 = mx.array(4, dtype=mx.uint8)
_U8_6 = mx.array(6, dtype=mx.uint8)


def pack_uint4(codes: mx.array) -> Tuple[mx.array, int]:
    """Pack uint8 4-bit codes (0..15) 2-per-byte into uint8."""
    flat = (codes.astype(mx.uint8) & _U8_0F).reshape(-1)
    orig_numel = int(flat.size)
    if orig_numel % 2 != 0:
        flat = mx.concatenate([flat, mx.zeros((1,), dtype=mx.uint8)], axis=0)
    pairs = flat.reshape(-1, 2)
    packed = (pairs[:, 0] | (pairs[:, 1] << _U8_4)).astype(mx.uint8)
    return packed, orig_numel


def unpack_uint4(packed: mx.array, orig_numel: int, orig_shape: Tuple[int, ...]) -> mx.array:
    lo = packed & _U8_0F
    hi = (packed >> _U8_4) & _U8_0F
    return mx.stack([lo, hi], axis=-1).reshape(-1)[:orig_numel].reshape(orig_shape)


def pack_uint2(codes: mx.array) -> Tuple[mx.array, int]:
    """Pack uint8 2-bit codes (0..3) 4-per-byte into uint8."""
    flat = (codes.astype(mx.uint8) & _U8_03).reshape(-1)
    orig_numel = int(flat.size)
    rem = orig_numel % 4
    if rem != 0:
        flat = mx.concatenate([flat, mx.zeros((4 - rem,), dtype=mx.uint8)], axis=0)
    quads = flat.reshape(-1, 4)
    packed = (
        quads[:, 0]
        | (quads[:, 1] << _U8_2)
        | (quads[:, 2] << _U8_4)
        | (quads[:, 3] << _U8_6)
    ).astype(mx.uint8)
    return packed, orig_numel


def unpack_uint2(packed: mx.array, orig_numel: int, orig_shape: Tuple[int, ...]) -> mx.array:
    c0 = packed & _U8_03
    c1 = (packed >> _U8_2) & _U8_03
    c2 = (packed >> _U8_4) & _U8_03
    c3 = (packed >> _U8_6) & _U8_03
    return mx.stack([c0, c1, c2, c3], axis=-1).reshape(-1)[:orig_numel].reshape(orig_shape)


@dataclass
class PackedKIVITensor:
    """Bit-packed KIVI quantized tensor matching ChronoKV's 4K2V geometry."""

    packed: mx.array        # uint8 packed codes
    scale: mx.array         # float16
    x_min: mx.array         # float16
    codes_shape: Tuple[int, ...]
    orig_shape: Tuple[int, ...]
    orig_numel: int
    bits: int
    axis: str               # "channel" (along T) or "token" (along D)
    group_size: int

    @property
    def nbytes(self) -> int:
        return int(self.packed.nbytes + self.scale.nbytes + self.x_min.nbytes)


def kivi_quantize_k_per_channel(
    k_pre: mx.array, bits: int = 4, group_size: int = 64
) -> PackedKIVITensor:
    """Asymmetric per-channel quantization of K_pre_rope [L, H_kv, T, D] along T."""
    orig_shape = tuple(int(s) for s in k_pre.shape)
    t_len = orig_shape[-2]
    d_head = orig_shape[-1]
    g = min(int(group_size), t_len)
    if t_len % g != 0:
        g = t_len

    xf = k_pre.astype(mx.float32)
    xg = xf.reshape(*orig_shape[:-2], t_len // g, g, d_head)
    qmax = float((1 << bits) - 1)
    x_min = mx.min(xg, axis=-2, keepdims=True)
    x_max = mx.max(xg, axis=-2, keepdims=True)
    scale = mx.maximum(x_max - x_min, 1e-8) / qmax
    codes = mx.clip(mx.round((xg - x_min) / scale), 0.0, qmax).astype(mx.uint8)
    codes_shape = tuple(int(s) for s in codes.shape)

    if bits == 4:
        packed, orig_numel = pack_uint4(codes)
    elif bits == 2:
        packed, orig_numel = pack_uint2(codes)
    else:
        packed, orig_numel = codes.reshape(-1), int(codes.size)

    return PackedKIVITensor(
        packed=packed,
        scale=scale.astype(mx.float16),
        x_min=x_min.astype(mx.float16),
        codes_shape=codes_shape,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        bits=bits,
        axis="channel",
        group_size=g,
    )


def kivi_quantize_v_per_token(
    v: mx.array, bits: int = 2, group_size: int = 16
) -> PackedKIVITensor:
    """Asymmetric per-token quantization of V [L, H_kv, T, D] along head_dim D."""
    orig_shape = tuple(int(s) for s in v.shape)
    d_head = orig_shape[-1]
    g = min(int(group_size), d_head)
    if d_head % g != 0:
        g = d_head

    xf = v.astype(mx.float32)
    xg = xf.reshape(*orig_shape[:-1], d_head // g, g)
    qmax = float((1 << bits) - 1)
    x_min = mx.min(xg, axis=-1, keepdims=True)
    x_max = mx.max(xg, axis=-1, keepdims=True)
    scale = mx.maximum(x_max - x_min, 1e-8) / qmax
    codes = mx.clip(mx.round((xg - x_min) / scale), 0.0, qmax).astype(mx.uint8)
    codes_shape = tuple(int(s) for s in codes.shape)

    if bits == 2:
        packed, orig_numel = pack_uint2(codes)
    elif bits == 4:
        packed, orig_numel = pack_uint4(codes)
    else:
        packed, orig_numel = codes.reshape(-1), int(codes.size)

    return PackedKIVITensor(
        packed=packed,
        scale=scale.astype(mx.float16),
        x_min=x_min.astype(mx.float16),
        codes_shape=codes_shape,
        orig_shape=orig_shape,
        orig_numel=orig_numel,
        bits=bits,
        axis="token",
        group_size=g,
    )


def kivi_dequantize(qt: PackedKIVITensor, out_dtype: mx.Dtype = mx.float16) -> mx.array:
    """Unpack and dequantize a PackedKIVITensor back to `[L, H_kv, T, D]`."""
    if qt.bits == 4:
        codes = unpack_uint4(qt.packed, qt.orig_numel, qt.codes_shape)
    elif qt.bits == 2:
        codes = unpack_uint2(qt.packed, qt.orig_numel, qt.codes_shape)
    else:
        codes = qt.packed.reshape(qt.codes_shape)
    deq = codes.astype(mx.float32) * qt.scale.astype(mx.float32) + qt.x_min.astype(mx.float32)
    return deq.reshape(qt.orig_shape).astype(out_dtype)


# ======================================================================
# 2. ChronoPHOTON Paged Memory Store & O(1) Mutable Book
# ======================================================================


@dataclass
class ChronoPHOTONConfig:
    """Configuration for ChronoPHOTON paged coarsest KV storage."""

    page_tokens: int = 1024  # Raw tokens per page (must be divisible by PHOTON total_compression S)
    k_bits: int = 4          # Per-channel INT4 Keys (Pre-RoPE)
    v_bits: int = 2          # Per-token INT2 Values
    g_k: int = 64            # Group size along coarsest T (page_tokens / S)
    g_v: int = 16            # Group size along head_dim D
    compute_dtype: str = "float16"


@dataclass
class ChronoPHOTONPage:
    """One position-independent PHOTON coarsest-level Pre-RoPE 4K2V page."""

    page_id: int
    raw_token_count: int
    coarse_len: int
    k_quant: PackedKIVITensor    # [L_top, H_kv, coarse_len, D_head]
    v_quant: PackedKIVITensor    # [L_top, H_kv, coarse_len, D_head]
    last_top_latent: mx.array    # [1, 1, D_L] summary for seamless continuation
    content_hash: str
    version_id: int = 1

    @property
    def nbytes_packed(self) -> int:
        return self.k_quant.nbytes + self.v_quant.nbytes + int(self.last_top_latent.nbytes)

    @property
    def nbytes_coarse_fp16(self) -> int:
        # Uncompressed FP16 coarsest KV size (2 tensors K & V, 2 bytes each)
        l_top, h_kv, t_c, d = self.k_quant.orig_shape
        return 2 * l_top * h_kv * t_c * d * 2


@dataclass
class ChronoPHOTONBook:
    """Collection of position-independent ChronoPHOTONPages with O(1) page updates."""

    pages: List[ChronoPHOTONPage] = field(default_factory=list)
    total_compression: int = 16

    @property
    def total_raw_tokens(self) -> int:
        return sum(p.raw_token_count for p in self.pages)

    @property
    def total_coarse_len(self) -> int:
        return sum(p.coarse_len for p in self.pages)

    @property
    def total_nbytes_packed(self) -> int:
        return sum(p.nbytes_packed for p in self.pages)

    @property
    def total_nbytes_coarse_fp16(self) -> int:
        return sum(p.nbytes_coarse_fp16 for p in self.pages)


class ChronoPHOTONSystem:
    """Combines PHOTONModel with ChronoKV Pre-RoPE 4K2V paged coarsest KV memory."""

    def __init__(
        self,
        model: PHOTONModel,
        cfg: Optional[ChronoPHOTONConfig] = None,
    ) -> None:
        self.model = model
        self.cfg = cfg or ChronoPHOTONConfig()
        S = model.config.total_compression
        if self.cfg.page_tokens % S != 0:
            raise ValueError(
                f"page_tokens={self.cfg.page_tokens} must be divisible by total_compression={S}"
            )
        self.dtype = getattr(mx, self.cfg.compute_dtype)

    def _encode_to_coarsest_input(self, tokens: mx.array) -> mx.array:
        """Run bottom-up levels 0 .. L-1 and chunker L to produce input A^{(L)} for coarsest encoder."""
        L = self.model.config.num_levels
        x = self.model.tok_embeddings(tokens)
        for idx in range(L - 1):
            a_l = self.model.chunkers[idx](x)
            x = self.model.encoders[idx](a_l)
        return self.model.chunkers[L - 1](x)

    def encode_page(
        self,
        page_id: int,
        page_tokens: mx.array,
        version_id: int = 1,
    ) -> ChronoPHOTONPage:
        """Independently encode one page [1, T_page] into a Pre-RoPE 4K2V ChronoPHOTONPage."""
        if page_tokens.ndim == 1:
            page_tokens = page_tokens[None, :]
        B, T_page = page_tokens.shape
        if B != 1:
            raise ValueError(f"encode_page expects batch size 1, got {B}")
        S = self.model.config.total_compression
        rem = T_page % S
        if rem != 0:
            pad = mx.zeros((1, S - rem), dtype=page_tokens.dtype)
            aligned = mx.concatenate([page_tokens, pad], axis=1)
        else:
            aligned = page_tokens

        a_top = self._encode_to_coarsest_input(aligned)
        L = self.model.config.num_levels
        top_out, k_pres, vs = self.model.encoders[L - 1](a_top, return_pre_rope_kv=True)

        # Stack layers -> [L_top, H_kv, coarse_len, D_head]
        k_stack = mx.stack([k.squeeze(0) for k in k_pres], axis=0)
        v_stack = mx.stack([v.squeeze(0) for v in vs], axis=0)

        k_q = kivi_quantize_k_per_channel(k_stack, bits=self.cfg.k_bits, group_size=self.cfg.g_k)
        v_q = kivi_quantize_v_per_token(v_stack, bits=self.cfg.v_bits, group_size=self.cfg.g_v)
        last_top = top_out[:, -1:, :].astype(self.dtype)
        mx.eval(k_q.packed, k_q.scale, k_q.x_min, v_q.packed, v_q.scale, v_q.x_min, last_top)

        h = hashlib.sha256(bytes(page_tokens.reshape(-1).tolist()[:256])).hexdigest()[:16]
        return ChronoPHOTONPage(
            page_id=page_id,
            raw_token_count=T_page,
            coarse_len=int(k_stack.shape[2]),
            k_quant=k_q,
            v_quant=v_q,
            last_top_latent=last_top,
            content_hash=h,
            version_id=version_id,
        )

    def encode_book(self, pages_tokens: Sequence[mx.array]) -> ChronoPHOTONBook:
        """Encode a list of document pages into a ChronoPHOTONBook."""
        book = ChronoPHOTONBook(total_compression=self.model.config.total_compression)
        for i, ptoks in enumerate(pages_tokens):
            book.pages.append(self.encode_page(page_id=i, page_tokens=ptoks))
        return book

    def update_page(
        self,
        book: ChronoPHOTONBook,
        page_idx: int,
        new_page_tokens: mx.array,
    ) -> ChronoPHOTONPage:
        """O(1) deterministic in-place page update without touching any other page."""
        old = book.pages[page_idx]
        updated = self.encode_page(
            page_id=old.page_id,
            page_tokens=new_page_tokens,
            version_id=old.version_id + 1,
        )
        book.pages[page_idx] = updated
        return updated

    def assemble_active_cache(
        self,
        book: ChronoPHOTONBook,
        page_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[List[KVCache], mx.array]:
        """Unpack selected Pre-RoPE 4K2V pages and apply dynamic target-position RoPE.

        Returns `(coarsest_kv_caches, last_top_latent)` ready for `RecGen` continuation.
        """
        indices = list(range(len(book.pages))) if page_indices is None else list(page_indices)
        if not indices:
            raise ValueError("Cannot assemble empty page selection.")

        L = self.model.config.num_levels
        top_encoder = self.model.encoders[L - 1]
        n_layers = len(top_encoder.layers)

        k_per_layer: List[List[mx.array]] = [[] for _ in range(n_layers)]
        v_per_layer: List[List[mx.array]] = [[] for _ in range(n_layers)]

        pos_offset = 0
        for idx in indices:
            page = book.pages[idx]
            k_deq = kivi_dequantize(page.k_quant, out_dtype=self.dtype)  # [L_top, H_kv, Tc, D]
            v_deq = kivi_dequantize(page.v_quant, out_dtype=self.dtype)

            for layer_i in range(n_layers):
                k_l = k_deq[layer_i : layer_i + 1]  # [1, H_kv, Tc, D]
                v_l = v_deq[layer_i : layer_i + 1]
                # Dynamic target-position RoPE at stitched offset!
                k_rot = top_encoder.layers[layer_i].attn.rope(k_l, offset=pos_offset)
                k_per_layer[layer_i].append(k_rot)
                v_per_layer[layer_i].append(v_l)

            pos_offset += page.coarse_len

        caches = top_encoder.make_cache(step=max(pos_offset + 64, 128))
        for layer_i in range(n_layers):
            k_cat = mx.concatenate(k_per_layer[layer_i], axis=2)
            v_cat = mx.concatenate(v_per_layer[layer_i], axis=2)
            caches[layer_i].update_and_fetch(k_cat, v_cat)

        last_top_latent = book.pages[indices[-1]].last_top_latent
        return caches, last_top_latent

    def generate_from_book(
        self,
        book: ChronoPHOTONBook,
        query_tokens: Optional[mx.array] = None,
        page_indices: Optional[Sequence[int]] = None,
        num_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        compile_step: bool = True,
    ) -> Tuple[mx.array, Dict[str, float]]:
        """Assemble selected 4K2V pages, optionally prefill query, and decode via RecGen."""
        coarsest_cache, top_latent = self.assemble_active_cache(book, page_indices=page_indices)
        L = self.model.config.num_levels
        S = self.model.config.total_compression

        if query_tokens is not None and query_tokens.size > 0:
            if query_tokens.ndim == 1:
                query_tokens = query_tokens[None, :]
            T_q = int(query_tokens.shape[1])
            rem = T_q % S
            if rem != 0:
                pad = mx.zeros((1, S - rem), dtype=query_tokens.dtype)
                aligned_q = mx.concatenate([pad, query_tokens], axis=1)
            else:
                aligned_q = query_tokens
            a_q = self._encode_to_coarsest_input(aligned_q)
            top_out = self.model.encoders[L - 1](a_q, caches=coarsest_cache)
            top_latent = top_out[:, -1:, :]

        use_compiled = compile_step and temperature <= 0.0
        top_down_fn = (
            self.model._get_compiled_top_down_greedy()
            if use_compiled
            else lambda tl: self.model._top_down_super_chunk(tl, temperature=temperature, top_k=top_k)
        )

        num_sc = (num_new_tokens + S - 1) // S
        chunks: List[mx.array] = []
        for _ in range(num_sc):
            toks, a_top = top_down_fn(top_latent)
            chunks.append(toks)
            top_latent = self.model.encoders[L - 1](a_top, caches=coarsest_cache)

        new_tokens = mx.concatenate(chunks, axis=1)[:, :num_new_tokens]
        active_kv_bytes = sum(c.active_nbytes for c in coarsest_cache)
        return new_tokens, {
            "active_kv_bytes": float(active_kv_bytes),
            "book_packed_bytes": float(book.total_nbytes_packed),
            "book_raw_tokens": float(book.total_raw_tokens),
            "coarsest_kv_len": float(coarsest_cache[0].offset),
        }
