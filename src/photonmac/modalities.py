"""Non-text sequence modalities built on the PHOTON hierarchical engine in Apple MLX.

Provides:
  1. `PHOTONTimeSeries` + `VanillaTimeSeries`: continuous multivariate time-series
     forecasting (e.g., sensors, finance, weather) with hierarchical RecGen forecasting.
  2. `PHOTONAudioCodec`: multi-codebook discrete RVQ audio codec modeling (EnCodec /
     Mimi / DAC style `[B, T, Q]` frames) with hierarchical RecGen synthesis.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import PHOTONConfig, VanillaConfig
from .layers import CausalTransformerStack, KVCache
from .photon import (
    ContextChunker,
    ContextConverter,
    _reconstruction_distance,
    _sample_token,
)


@dataclass
class TimeSeriesConfig(PHOTONConfig):
    """PHOTON configuration for continuous multivariate time-series (`[B, T, num_channels]`)."""

    num_channels: int = 4
    # vocab_size unused for continuous streams (kept for config compatibility)
    vocab_size: int = 0


@dataclass
class AudioCodecConfig(PHOTONConfig):
    """PHOTON configuration for multi-codebook RVQ audio streams (`[B, T, num_codebooks]`)."""

    num_codebooks: int = 4
    codebook_size: int = 1024
    vocab_size: int = 1024


class _PHOTONCore(nn.Module):
    """Shared modality-agnostic hierarchical encoder-decoder core.

    Takes embedded continuous sequence X^{(0)} of shape [B, T, D_0] and returns
    causally predicted level-0 states X_hat^{(0)} of shape [B, T, D_0] + L_rec.
    """

    def __init__(self, config: PHOTONConfig) -> None:
        super().__init__()
        self.config = config
        L = config.num_levels

        self.chunkers = [
            ContextChunker(
                in_dim=config.dims[l - 1],
                out_dim=config.dims[l],
                chunk_size=config.chunk_sizes[l - 1],
            )
            for l in range(1, L + 1)
        ]
        self.encoders = [
            CausalTransformerStack(
                dim=config.dims[l],
                num_layers=config.encoder_layers[l - 1],
                num_heads=config.num_heads[l],
                num_kv_heads=config.num_kv_heads[l],
                ffn_mult=config.ffn_mult,
                rope_theta=config.rope_theta,
            )
            for l in range(1, L + 1)
        ]
        self.start_latent = mx.random.normal((1, 1, config.dims[L])) * 0.02
        self.converters = [
            ContextConverter(
                in_dim=config.dims[l],
                out_dim=config.dims[l - 1],
                converter_len=config.converter_lengths[l - 1],
            )
            for l in range(1, L + 1)
        ]
        self.decoders = [
            CausalTransformerStack(
                dim=config.dims[l - 1],
                num_layers=config.decoder_layers[l - 1],
                num_heads=config.num_heads[l - 1],
                num_kv_heads=config.num_kv_heads[l - 1],
                ffn_mult=config.ffn_mult,
                rope_theta=config.rope_theta,
            )
            for l in range(1, L + 1)
        ]

    def encode_bottom_up(
        self,
        x0: mx.array,
        encoder_caches: Optional[List[Optional[List[KVCache]]]] = None,
    ) -> List[mx.array]:
        x = x0
        enc_states: List[mx.array] = [x]
        for idx, (chunker, encoder) in enumerate(zip(self.chunkers, self.encoders)):
            a_l = chunker(x)
            caches_l = encoder_caches[idx] if encoder_caches is not None else None
            x = encoder(a_l, caches=caches_l)
            enc_states.append(x)
        return enc_states

    def forward_core(self, x0: mx.array) -> Tuple[mx.array, mx.array]:
        B, T, _ = x0.shape
        S = self.config.total_compression
        if T % S != 0:
            raise ValueError(f"Sequence length T={T} must be divisible by total_compression={S}")

        enc_states = self.encode_bottom_up(x0)
        L = self.config.num_levels
        x_hat_upper: Optional[mx.array] = None
        rec_losses: List[mx.array] = []

        for l in range(L, 0, -1):
            idx = l - 1
            C_l = self.config.chunk_sizes[idx]
            R_l = self.config.converter_lengths[idx]
            D_lower = self.config.dims[l - 1]
            M_l = enc_states[l].shape[1]

            if l == L:
                start = mx.broadcast_to(self.start_latent, (B, 1, self.config.dims[L]))
                cond = mx.concatenate([start, enc_states[L][:, :-1, :]], axis=1)
            else:
                cond = x_hat_upper

            u_cond = self.converters[idx](cond)
            x_lower = enc_states[l - 1]
            x_lower_chunks = x_lower.reshape(B, M_l, C_l, D_lower)

            dec_in = mx.concatenate([u_cond, x_lower_chunks[:, :, :-1, :]], axis=2)
            dec_in_flat = dec_in.reshape(B * M_l, R_l + C_l - 1, D_lower)
            dec_out_flat = self.decoders[idx](dec_in_flat)

            pred_chunks = dec_out_flat[:, R_l - 1 : R_l + C_l - 1, :]
            pred_lower = pred_chunks.reshape(B, M_l * C_l, D_lower)

            if L == 1 or l > 1:
                target_lower = (
                    mx.stop_gradient(x_lower) if self.config.detach_rec_target else x_lower
                )
                rec_losses.append(
                    _reconstruction_distance(
                        pred_lower, target_lower, loss_type=self.config.rec_loss_type
                    )
                )
            x_hat_upper = pred_lower

        rec_loss = sum(rec_losses) / len(rec_losses)
        return x_hat_upper, rec_loss

    def decode_latent_level(self, level_idx: int, cond: mx.array) -> mx.array:
        C_l = self.config.chunk_sizes[level_idx]
        R_l = self.config.converter_lengths[level_idx]
        decoder = self.decoders[level_idx]
        local_caches = decoder.make_cache(step=R_l + C_l)

        u_prefix = self.converters[level_idx](cond.squeeze(1))
        out = decoder(u_prefix, caches=local_caches)
        h_curr = out[:, -1:, :]
        generated = [h_curr]
        for _ in range(1, C_l):
            h_curr = decoder(h_curr, caches=local_caches)
            generated.append(h_curr)
        return mx.concatenate(generated, axis=1)


# ======================================================================
# Modality 1: Continuous Multivariate Time-Series Forecasting
# ======================================================================


class PHOTONTimeSeries(nn.Module):
    """PHOTON hierarchical autoregressive model for continuous multivariate time-series.

    Input / Output shape: `[B, T, num_channels]` (float32 / bfloat16 / float16).
    Strict causality: `preds[:, t, :]` predicts `series[:, t, :]` using ONLY `series[:, :t, :]`.
    """

    def __init__(self, config: TimeSeriesConfig) -> None:
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.num_channels, config.dims[0])
        self.core = _PHOTONCore(config)
        self.out_head = nn.Linear(config.dims[0], config.num_channels)

    def __call__(self, series: mx.array) -> mx.array:
        x0 = self.in_proj(series)
        h0, _ = self.core.forward_core(x0)
        return self.out_head(h0)

    def compute_loss(self, series: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        """MSE forecasting loss on positions 1..T-1 + alpha * L_rec."""
        x0 = self.in_proj(series)
        h0, rec_loss = self.core.forward_core(x0)
        preds = self.out_head(h0)
        mse_loss = mx.mean((preds[:, 1:, :] - series[:, 1:, :]) ** 2)
        total = mse_loss + self.config.rec_loss_weight * rec_loss
        return total, {"total_loss": total, "mse_loss": mse_loss, "rec_loss": rec_loss}

    def forecast_recursive(
        self,
        history: mx.array,
        horizon: int,
        return_cache_stats: bool = False,
    ):
        """Recursive hierarchical forecasting (RecGen) retaining only level-L KV cache."""
        B, T_p, K = history.shape
        S = self.config.total_compression
        L = self.config.num_levels

        rem = T_p % S
        if rem != 0:
            pad = mx.broadcast_to(history[:, :1, :], (B, S - rem, K))
            aligned = mx.concatenate([pad, history], axis=1)
        else:
            aligned = history

        coarsest_cache = self.core.encoders[L - 1].make_cache(step=128)
        enc_caches: List[Optional[List[KVCache]]] = [None] * L
        enc_caches[L - 1] = coarsest_cache

        enc_states = self.core.encode_bottom_up(self.in_proj(aligned), encoder_caches=enc_caches)
        top_latent = enc_states[L][:, -1:, :]

        C_1 = self.config.chunk_sizes[0]
        R_1 = self.config.converter_lengths[0]
        num_sc = (horizon + S - 1) // S
        chunks: List[mx.array] = []

        for _ in range(num_sc):
            curr_cond = top_latent
            top_children: Optional[mx.array] = None
            for l in range(L, 1, -1):
                latents_lower = self.core.decode_latent_level(l - 1, curr_cond)
                if l == L:
                    top_children = latents_lower
                N_prev, C_l, D_lower = latents_lower.shape
                curr_cond = latents_lower.reshape(N_prev * C_l, 1, D_lower)

            # Parallel local forecasting across all chunks at level 1
            dec0 = self.core.decoders[0]
            local_caches = dec0.make_cache(step=R_1 + C_1)
            u_prefix = self.core.converters[0](curr_cond.squeeze(1))
            h_curr = dec0(u_prefix, caches=local_caches)[:, -1:, :]
            y_curr = self.out_head(h_curr)
            ys = [y_curr]
            hiddens = [h_curr]

            for _ in range(1, C_1):
                h_curr = dec0(self.in_proj(y_curr), caches=local_caches)
                y_curr = self.out_head(h_curr)
                ys.append(y_curr)
                hiddens.append(h_curr)

            chunk_y = mx.concatenate(ys, axis=1).reshape(B, S, K)
            chunks.append(chunk_y)

            if L > 1:
                assert top_children is not None
                a_top = self.core.chunkers[L - 1](top_children)
            else:
                a_top = self.core.chunkers[0](mx.concatenate(hiddens, axis=1))
            top_latent = self.core.encoders[L - 1](a_top, caches=coarsest_cache)

        forecast = mx.concatenate(chunks, axis=1)[:, :horizon, :]
        if return_cache_stats:
            kv_bytes = sum(c.active_nbytes for c in coarsest_cache)
            kv_len = coarsest_cache[0].offset if coarsest_cache else 0
            return forecast, {"kv_cache_bytes": kv_bytes, "coarsest_kv_len": kv_len}
        return forecast


class VanillaTimeSeries(nn.Module):
    """Parameter-matched flat causal Transformer baseline for continuous time-series."""

    def __init__(self, config: VanillaConfig, num_channels: int = 4) -> None:
        super().__init__()
        self.config = config
        self.num_channels = num_channels
        self.in_proj = nn.Linear(num_channels, config.dim)
        self.backbone = CausalTransformerStack(
            dim=config.dim,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            ffn_mult=config.ffn_mult,
            rope_theta=config.rope_theta,
        )
        self.out_head = nn.Linear(config.dim, num_channels)

    def __call__(self, series: mx.array, caches: Optional[List[KVCache]] = None) -> mx.array:
        return self.out_head(self.backbone(self.in_proj(series), caches=caches))

    def compute_loss(self, series: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        preds = self(series[:, :-1, :])
        mse = mx.mean((preds - series[:, 1:, :]) ** 2)
        return mse, {"total_loss": mse, "mse_loss": mse}

    def forecast(
        self,
        history: mx.array,
        horizon: int,
        return_cache_stats: bool = False,
    ):
        caches = self.backbone.make_cache(step=256)
        pred = self(history, caches=caches)[:, -1:, :]
        preds = [pred]
        for _ in range(1, horizon):
            pred = self(pred, caches=caches)
            preds.append(pred)
        out = mx.concatenate(preds, axis=1)
        if return_cache_stats:
            kv_bytes = sum(c.active_nbytes for c in caches)
            kv_len = caches[0].offset if caches else 0
            return out, {"kv_cache_bytes": kv_bytes, "kv_len": kv_len}
        return out


# ======================================================================
# Modality 2: Multi-Codebook Audio Codec Streams (EnCodec / Mimi RVQ)
# ======================================================================


class PHOTONAudioCodec(nn.Module):
    """PHOTON hierarchical model for multi-codebook discrete audio codec frames.

    Input shape: `codes` of shape `[B, T, Q]` where Q = `num_codebooks`, values in `[0, codebook_size)`.
    Output logits shape: `[B, T, Q, codebook_size]`.
    Strict causality: `logits[:, t, :, :]` depends ONLY on `codes[:, :t, :]`.
    """

    def __init__(self, config: AudioCodecConfig) -> None:
        super().__init__()
        self.config = config
        self.codebook_embeddings = [
            nn.Embedding(config.codebook_size, config.dims[0])
            for _ in range(config.num_codebooks)
        ]
        self.core = _PHOTONCore(config)
        self.codebook_heads = [
            nn.Linear(config.dims[0], config.codebook_size, bias=False)
            for _ in range(config.num_codebooks)
        ]

    def embed_frames(self, codes: mx.array) -> mx.array:
        # codes: [B, T, Q] -> sum of Q embeddings [B, T, D_0]
        acc = self.codebook_embeddings[0](codes[:, :, 0])
        for q in range(1, self.config.num_codebooks):
            acc = acc + self.codebook_embeddings[q](codes[:, :, q])
        return acc * (self.config.num_codebooks**-0.5)

    def project_codebooks(self, hidden: mx.array) -> mx.array:
        # hidden: [..., D_0] -> [..., Q, codebook_size]
        per_q = [head(hidden) for head in self.codebook_heads]
        return mx.stack(per_q, axis=-2)

    def __call__(self, codes: mx.array) -> mx.array:
        x0 = self.embed_frames(codes)
        h0, _ = self.core.forward_core(x0)
        return self.project_codebooks(h0)

    def compute_loss(self, codes: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        """Mean cross-entropy across all Q codebooks on frames 1..T-1 + alpha * L_rec."""
        x0 = self.embed_frames(codes)
        h0, rec_loss = self.core.forward_core(x0)
        logits = self.project_codebooks(h0)  # [B, T, Q, V]
        ce = mx.mean(
            nn.losses.cross_entropy(logits[:, 1:, :, :], codes[:, 1:, :], reduction="none")
        )
        total = ce + self.config.rec_loss_weight * rec_loss
        return total, {"total_loss": total, "codec_loss": ce, "rec_loss": rec_loss}

    def generate_recursive(
        self,
        prompt_codes: mx.array,
        num_new_frames: int,
        temperature: float = 0.0,
        top_k: int = 0,
        return_cache_stats: bool = False,
    ):
        """Recursive hierarchical audio-codec frame synthesis (RecGen)."""
        B, T_p, Q = prompt_codes.shape
        S = self.config.total_compression
        L = self.config.num_levels

        rem = T_p % S
        if rem != 0:
            pad = mx.zeros((B, S - rem, Q), dtype=prompt_codes.dtype)
            aligned = mx.concatenate([pad, prompt_codes], axis=1)
        else:
            aligned = prompt_codes

        coarsest_cache = self.core.encoders[L - 1].make_cache(step=128)
        enc_caches: List[Optional[List[KVCache]]] = [None] * L
        enc_caches[L - 1] = coarsest_cache

        enc_states = self.core.encode_bottom_up(
            self.embed_frames(aligned), encoder_caches=enc_caches
        )
        top_latent = enc_states[L][:, -1:, :]

        C_1 = self.config.chunk_sizes[0]
        R_1 = self.config.converter_lengths[0]
        num_sc = (num_new_frames + S - 1) // S
        gen_chunks: List[mx.array] = []

        for _ in range(num_sc):
            curr_cond = top_latent
            top_children: Optional[mx.array] = None
            for l in range(L, 1, -1):
                latents_lower = self.core.decode_latent_level(l - 1, curr_cond)
                if l == L:
                    top_children = latents_lower
                N_prev, C_l, D_lower = latents_lower.shape
                curr_cond = latents_lower.reshape(N_prev * C_l, 1, D_lower)

            dec0 = self.core.decoders[0]
            local_caches = dec0.make_cache(step=R_1 + C_1)
            u_prefix = self.core.converters[0](curr_cond.squeeze(1))
            h_curr = dec0(u_prefix, caches=local_caches)[:, -1:, :]  # [N, 1, D_0]

            def _sample_frame(h_step: mx.array) -> mx.array:
                # h_step: [N, 1, D_0] -> sampled [N, 1, Q]
                logits_q = self.project_codebooks(h_step.squeeze(1))  # [N, Q, V]
                sampled = [
                    _sample_token(logits_q[:, q, :], temperature=temperature, top_k=top_k)
                    for q in range(Q)
                ]
                return mx.stack(sampled, axis=-1)[:, None, :]

            f_curr = _sample_frame(h_curr)
            frames = [f_curr]
            hiddens = [h_curr]

            for _ in range(1, C_1):
                h_curr = dec0(self.embed_frames(f_curr), caches=local_caches)
                f_curr = _sample_frame(h_curr)
                frames.append(f_curr)
                hiddens.append(h_curr)

            chunk_frames = mx.concatenate(frames, axis=1).reshape(B, S, Q)
            gen_chunks.append(chunk_frames)

            if L > 1:
                assert top_children is not None
                a_top = self.core.chunkers[L - 1](top_children)
            else:
                a_top = self.core.chunkers[0](mx.concatenate(hiddens, axis=1))
            top_latent = self.core.encoders[L - 1](a_top, caches=coarsest_cache)

        new_frames = mx.concatenate(gen_chunks, axis=1)[:, :num_new_frames, :]
        out = mx.concatenate([prompt_codes, new_frames], axis=1)
        if return_cache_stats:
            kv_bytes = sum(c.active_nbytes for c in coarsest_cache)
            kv_len = coarsest_cache[0].offset if coarsest_cache else 0
            return out, {"kv_cache_bytes": kv_bytes, "coarsest_kv_len": kv_len}
        return out
