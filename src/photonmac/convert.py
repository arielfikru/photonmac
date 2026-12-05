"""Transformer -> PHOTON model conversion, weight transplanting, & KL distillation.

Implements a lightweight, open-source conversion pipeline inspired by the model
conversion approach in Fujitsu Kozuchi PHOTON:
  1. Transplant pretrained token embeddings and Transformer blocks from a flat
     VanillaTransformer teacher into a matching-width PHOTONModel student.
  2. Warm-start `ContextChunker` with mean-pooling weights ([I/C, ..., I/C]) and
     `ContextConverter` with identity-aligned weights so semantic representations
     flow smoothly across chunk boundaries from step 0.
  3. Distill with KL divergence + boundary-weighted cross-entropy + L_rec.
"""

from typing import Dict, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .baseline import VanillaTransformer
from .config import PHOTONConfig
from .photon import PHOTONModel


def _copy_module_weights(src: nn.Module, dst: nn.Module) -> None:
    """Copy exact parameter arrays from `src` into `dst` (matching structure)."""
    src_weights = list(tree_flatten(src.parameters()))
    dst.load_weights(src_weights)


def _init_mean_pool_chunker(chunker, noise_std: float = 0.01) -> None:
    """Initialize ContextChunker linear projection near mean-pooling when in_dim == out_dim."""
    if chunker.in_dim != chunker.out_dim:
        return
    D = chunker.in_dim
    C = chunker.chunk_size
    eye = mx.eye(D, dtype=chunker.proj.weight.dtype) / float(C)
    # nn.Linear weight has shape [out_dim, in_dim * C]
    w_mean = mx.concatenate([eye] * C, axis=1)
    noise = mx.random.normal(w_mean.shape).astype(w_mean.dtype) * noise_std
    chunker.proj.weight = w_mean + noise


def _init_identity_converter(converter, noise_std: float = 0.01) -> None:
    """Initialize ContextConverter linear projection near identity blocks when in_dim == out_dim."""
    if converter.in_dim != converter.out_dim:
        return
    D = converter.in_dim
    R = converter.converter_len
    eye = mx.eye(D, dtype=converter.proj.weight.dtype)
    # nn.Linear weight has shape [R * out_dim, in_dim]
    w_id = mx.concatenate([eye] * R, axis=0)
    noise = mx.random.normal(w_id.shape).astype(w_id.dtype) * noise_std
    converter.proj.weight = w_id + noise


def build_converted_photon_config(
    teacher: VanillaTransformer,
    chunk_sizes: Tuple[int, ...] = (4,),
    converter_lengths: Optional[Tuple[int, ...]] = None,
    encoder_layers: Optional[Tuple[int, ...]] = None,
    decoder_layers: Optional[Tuple[int, ...]] = None,
    rec_loss_weight: float = 0.2,
) -> PHOTONConfig:
    """Create a PHOTONConfig dimension-matched to a pretrained VanillaTransformer."""
    L = len(chunk_sizes)
    tc = teacher.config
    dims = tuple([tc.dim] * (L + 1))
    heads = tuple([tc.num_heads] * (L + 1))
    kv_heads = tuple([tc.num_kv_heads] * (L + 1))

    if converter_lengths is None:
        converter_lengths = tuple([2] * L)

    if encoder_layers is None:
        if L == 1:
            encoder_layers = (max(1, tc.num_layers - 2),)
        else:
            # Put 2 layers in lower encoders and remaining in coarsest encoder
            lower = [2] * (L - 1)
            top = max(2, tc.num_layers - 2 * L)
            encoder_layers = tuple(lower + [top])

    if decoder_layers is None:
        decoder_layers = tuple([2] * L)

    inter_sizes = (
        tuple([tc.intermediate_size] * (L + 1))
        if tc.intermediate_size is not None
        else None
    )

    return PHOTONConfig(
        vocab_size=tc.vocab_size,
        dims=dims,
        chunk_sizes=chunk_sizes,
        converter_lengths=converter_lengths,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        num_heads=heads,
        num_kv_heads=kv_heads,
        ffn_mult=tc.ffn_mult,
        intermediate_sizes=inter_sizes,
        rms_norm_eps=tc.rms_norm_eps,
        attention_bias=tc.attention_bias,
        rope_theta=tc.rope_theta,
        rec_loss_weight=rec_loss_weight,
        rec_loss_type="cosine",
        tie_word_embeddings=tc.tie_word_embeddings,
    )


def transplant_transformer_to_photon(
    teacher: VanillaTransformer,
    student_cfg: Optional[PHOTONConfig] = None,
    chunk_sizes: Tuple[int, ...] = (4,),
    converter_lengths: Optional[Tuple[int, ...]] = None,
    rec_loss_weight: float = 0.2,
) -> PHOTONModel:
    """Build a PHOTONModel warm-started from a pretrained VanillaTransformer teacher.

    Transplants:
      - Token embeddings (and untied lm_head if present)
      - Teacher's upper layers -> coarsest PHOTON encoder F^{(L)}
      - Teacher's lower layers -> token-level chunk-local decoder G^{(1)}
      - Teacher's middle layers -> intermediate encoders/decoders (when L > 1)
      - Mean-pooling init for ContextChunkers & identity init for ContextConverters
    """
    if student_cfg is None:
        student_cfg = build_converted_photon_config(
            teacher,
            chunk_sizes=chunk_sizes,
            converter_lengths=converter_lengths,
            rec_loss_weight=rec_loss_weight,
        )

    student = PHOTONModel(student_cfg)
    dtype = teacher.tok_embeddings.weight.dtype
    student.set_dtype(dtype)

    # 1. Transplant embeddings & lm_head
    if student_cfg.dims[0] == teacher.config.dim:
        _copy_module_weights(teacher.tok_embeddings, student.tok_embeddings)
        if student.lm_head is not None and teacher.lm_head is not None:
            _copy_module_weights(teacher.lm_head, student.lm_head)

    t_layers = teacher.backbone.layers
    n_t = len(t_layers)
    L = student_cfg.num_levels

    # 2. Transplant Transformer blocks into encoders & decoders when dims match
    if all(d == teacher.config.dim for d in student_cfg.dims):
        top_enc = student.encoders[L - 1]
        tok_dec = student.decoders[0]
        n_top = len(top_enc.layers)
        n_dec0 = len(tok_dec.layers)

        if L == 1 and (n_top + n_dec0) <= n_t:
            # Preserve exact sequential layer hierarchy: lower layers -> encoder, upper -> decoder
            for i in range(n_top):
                _copy_module_weights(t_layers[i], top_enc.layers[i])
            for i in range(n_dec0):
                _copy_module_weights(t_layers[n_t - n_dec0 + i], tok_dec.layers[i])
            _copy_module_weights(teacher.backbone.norm, tok_dec.norm)
        else:
            # Multi-level or custom depth fallback
            for i in range(n_top):
                src_idx = max(0, n_t - n_top + i)
                _copy_module_weights(t_layers[src_idx], top_enc.layers[i])
            _copy_module_weights(teacher.backbone.norm, top_enc.norm)

            for l_idx in range(L - 1):
                enc = student.encoders[l_idx]
                for i, layer in enumerate(enc.layers):
                    _copy_module_weights(t_layers[i % n_t], layer)

            for i in range(n_dec0):
                src_idx = max(0, n_t - n_dec0 + i)
                _copy_module_weights(t_layers[src_idx], tok_dec.layers[i])
            _copy_module_weights(teacher.backbone.norm, tok_dec.norm)

            for l_idx in range(1, L):
                dec = student.decoders[l_idx]
                mid_start = max(0, (n_t - len(dec.layers)) // 2)
                for i, layer in enumerate(dec.layers):
                    _copy_module_weights(t_layers[(mid_start + i) % n_t], layer)

    # 3. Warm-start chunkers (mean-pool) & converters (identity)
    for chunker in student.chunkers:
        _init_mean_pool_chunker(chunker)
    for converter in student.converters:
        _init_identity_converter(converter)

    mx.eval(student.parameters())
    return student


def compute_distillation_loss(
    student: PHOTONModel,
    teacher: VanillaTransformer,
    tokens: mx.array,
    kl_weight: float = 0.7,
    kl_temp: float = 2.0,
    boundary_weight: float = 2.0,
    rec_weight: Optional[float] = None,
    kl_top_k: int = 128,
) -> Tuple[mx.array, Dict[str, mx.array]]:
    """Compute Transformer -> PHOTON conversion loss:
      L = (1 - kl_weight) * L_CE_weighted + kl_weight * L_KL + alpha * L_rec

    Uses memory-efficient top-K KL distillation (`kl_top_k=128`) so 50K-vocab
    distillation stays fast and well inside 16 GB Apple Silicon unified memory,
    and applies `boundary_weight` (>= 1.0) on chunk boundaries `t % C_1 == 0`.
    """
    student_logits, rec_loss, _ = student.forward_with_latents(tokens)
    teacher_logits = mx.stop_gradient(teacher(tokens[:, :-1]))

    s_logits = student_logits[:, 1:, :]
    t_logits = teacher_logits
    targets = tokens[:, 1:]

    # Build per-position weights emphasizing chunk boundaries (token pos t % C_1 == 0)
    T_eval = targets.shape[1]
    C_1 = student.config.chunk_sizes[0]
    pos_ids = mx.arange(1, T_eval + 1)
    is_boundary = (pos_ids % C_1) == 0
    pos_w = mx.where(is_boundary, mx.array(boundary_weight), mx.array(1.0))
    pos_w = pos_w / mx.mean(pos_w)  # normalize so mean weight == 1.0

    # 1. Hard target cross-entropy (unweighted for logging + boundary-weighted for loss)
    ce_per_tok = nn.losses.cross_entropy(s_logits, targets, reduction="none").astype(mx.float32)
    token_loss = mx.mean(ce_per_tok)
    weighted_ce = mx.mean(ce_per_tok * pos_w[None, :])

    # 2. Memory-efficient Top-K KL divergence: KL(p_teacher_topK || p_student_topK) * T^2
    V = t_logits.shape[-1]
    if 0 < kl_top_k < V:
        top_idx = mx.argpartition(-t_logits, kth=kl_top_k, axis=-1)[..., :kl_top_k]
        t_sel = mx.take_along_axis(t_logits, top_idx, axis=-1).astype(mx.float32)
        s_sel = mx.take_along_axis(s_logits, top_idx, axis=-1).astype(mx.float32)
    else:
        t_sel = t_logits.astype(mx.float32)
        s_sel = s_logits.astype(mx.float32)

    t_log_probs = nn.log_softmax(t_sel / kl_temp, axis=-1)
    s_log_probs = nn.log_softmax(s_sel / kl_temp, axis=-1)
    t_probs = mx.exp(t_log_probs)
    kl_per_tok = mx.sum(t_probs * (t_log_probs - s_log_probs), axis=-1) * (kl_temp * kl_temp)
    kl_loss = mx.mean(kl_per_tok * pos_w[None, :])

    alpha = student.config.rec_loss_weight if rec_weight is None else rec_weight
    total_loss = (1.0 - kl_weight) * weighted_ce + kl_weight * kl_loss + alpha * rec_loss
    return total_loss, {
        "total_loss": total_loss,
        "token_loss": token_loss,
        "kl_loss": kl_loss,
        "rec_loss": rec_loss,
    }
