"""PHOTON: Parallel Hierarchical Operation for Top-down Networks in Apple MLX.

Faithful from-scratch implementation of arXiv:2512.20687:
  - Bottom-Up Hierarchical Encoder: ContextChunker C_theta^{(l)} + Causal Encoder F_theta^{(l)}
  - Top-Down Hierarchical Decoder: ContextConverter U_theta^{(l)} + Chunk-Local Causal Decoder G_theta^{(l)}
  - Training objective: L = L_token + alpha * L_rec (hierarchical reconstruction consistency)
  - Inference modes:
      1. `generate_recursive` (RecGen): updates ONLY the coarsest latent stream; zero bottom-up
         re-encoding of lower levels; parallel chunk decoding at lower levels.
      2. `generate_hierarchical` (HierGen): bottom-up re-encoding of generated chunks for exact
         teacher-forced distribution alignment.
"""

from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import PHOTONConfig
from .layers import CausalTransformerStack, KVCache


class ContextChunker(nn.Module):
    """Maps C_l consecutive lower-level vectors into 1 coarser chunk embedding.

    A_g^{(l)} = C_theta^{(l)}(X_{I_g^{(l)}}^{(l-1)}) in R^{D_l}
    """

    def __init__(self, in_dim: int, out_dim: int, chunk_size: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.chunk_size = chunk_size
        self.proj = nn.Linear(chunk_size * in_dim, out_dim, bias=False)
        self.norm = nn.RMSNorm(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [B, M_{l-1}, D_{l-1}] where M_{l-1} % C_l == 0
        B, M_prev, D_prev = x.shape
        if M_prev % self.chunk_size != 0:
            raise ValueError(
                f"Sequence length {M_prev} must be divisible by chunk_size {self.chunk_size}"
            )
        M_curr = M_prev // self.chunk_size
        x_grouped = x.reshape(B, M_curr, self.chunk_size * D_prev)
        return self.norm(self.proj(x_grouped))


class ContextConverter(nn.Module):
    """Expands a coarse level-l state into R_l conditioning vectors in level-(l-1) space.

    U_{g-1}^{(l)} = U_theta^{(l)}(X_hat_{g-1}^{(l)}) in R^{R_l x D_{l-1}}
    """

    def __init__(self, in_dim: int, out_dim: int, converter_len: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.converter_len = converter_len
        self.proj = nn.Linear(in_dim, converter_len * out_dim, bias=False)
        self.norm = nn.RMSNorm(out_dim)

    def __call__(self, x: mx.array) -> mx.array:
        # x: [..., D_l] -> [..., R_l, D_{l-1}]
        prefix_shape = x.shape[:-1]
        y = self.proj(x).reshape(*prefix_shape, self.converter_len, self.out_dim)
        return self.norm(y)


def _sample_token(
    logits: mx.array, temperature: float = 0.0, top_k: int = 0
) -> mx.array:
    """Sample next token IDs from logits of shape [B, V]."""
    if temperature <= 0.0:
        return mx.argmax(logits, axis=-1)
    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        # Keep top_k logits per row
        top_vals = mx.topk(scaled, k=top_k, axis=-1)
        thresh = mx.min(top_vals, axis=-1, keepdims=True)
        scaled = mx.where(scaled < thresh, mx.array(-1e9, dtype=scaled.dtype), scaled)
    return mx.random.categorical(scaled)


def _reconstruction_distance(
    pred: mx.array, target: mx.array, loss_type: str = "cosine"
) -> mx.array:
    """Distance metric D(X_hat, X) for L_rec."""
    if loss_type == "mse":
        return mx.mean((pred - target) ** 2)
    if loss_type == "cosine":
        eps = 1e-6
        # Keep eps INSIDE sqrt so gradient at zero vector is well-defined (no NaN)
        pred_norm = pred / mx.sqrt(mx.sum(pred * pred, axis=-1, keepdims=True) + eps)
        tgt_norm = target / mx.sqrt(mx.sum(target * target, axis=-1, keepdims=True) + eps)
        cos_sim = mx.sum(pred_norm * tgt_norm, axis=-1)
        return mx.mean(1.0 - cos_sim)
    raise ValueError(f"Unsupported rec_loss_type: {loss_type}")


class PHOTONModel(nn.Module):
    """Multi-level PHOTON hierarchical autoregressive language model in MLX."""

    def __init__(self, config: PHOTONConfig) -> None:
        super().__init__()
        self.config = config
        L = config.num_levels

        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dims[0])

        # Bottom-Up Encoder components for levels l = 1..L (indexed 0..L-1)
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

        # Learned start latent X_hat_0^{(L)} for the coarsest causal shift
        self.start_latent = mx.random.normal((1, 1, config.dims[L])) * 0.02

        # Top-Down Decoder components for levels l = 1..L (indexed 0..L-1)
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

        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.dims[0], config.vocab_size, bias=False)
        else:
            self.lm_head = None

    def project_logits(self, hidden: mx.array) -> mx.array:
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return self.tok_embeddings.as_linear(hidden)

    def encode_bottom_up(
        self,
        tokens: mx.array,
        encoder_caches: Optional[List[Optional[List[KVCache]]]] = None,
    ) -> List[mx.array]:
        """Run bottom-up hierarchical encoding.

        Returns `enc_states` of length L+1 where enc_states[l] has shape [B, M_l, D_l].
        """
        x = self.tok_embeddings(tokens)
        enc_states: List[mx.array] = [x]
        for idx, (chunker, encoder) in enumerate(zip(self.chunkers, self.encoders)):
            a_l = chunker(x)
            caches_l = encoder_caches[idx] if encoder_caches is not None else None
            x = encoder(a_l, caches=caches_l)
            enc_states.append(x)
        return enc_states

    def forward_with_latents(
        self, tokens: mx.array
    ) -> Tuple[mx.array, mx.array, List[mx.array]]:
        """Full teacher-forced forward pass returning (logits, rec_loss, enc_states).

        Strict causality invariant:
          `logits[:, t, :]` depends ONLY on `tokens[:, :t]` (predicts `tokens[:, t]`).
        """
        B, T = tokens.shape
        S = self.config.total_compression
        if T % S != 0:
            raise ValueError(
                f"Sequence length T={T} must be divisible by total_compression={S}"
            )

        # 1. Bottom-Up Hierarchical Encoder (l = 1..L)
        enc_states = self.encode_bottom_up(tokens)

        # 2. Top-Down Hierarchical Decoder (l = L..1)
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
                # Causal shift at coarsest level with learned start latent X_hat_0^{(L)}
                start = mx.broadcast_to(self.start_latent, (B, 1, self.config.dims[L]))
                cond = mx.concatenate([start, enc_states[L][:, :-1, :]], axis=1)
            else:
                # Already 1-step causally shifted by G^{(l+1)}
                cond = x_hat_upper

            # Context Converter U_theta^{(l)}: [B, M_l, R_l, D_{l-1}]
            u_cond = self.converters[idx](cond)

            # Ground-truth lower states grouped into chunks: [B, M_l, C_l, D_{l-1}]
            x_lower = enc_states[l - 1]
            x_lower_chunks = x_lower.reshape(B, M_l, C_l, D_lower)

            # Strictly causal teacher-forced input: [U_{g-1}^{(l)} || X_{g, 0:C_l-1}^{(l-1)}]
            # Length per chunk = R_l + C_l - 1
            dec_in = mx.concatenate([u_cond, x_lower_chunks[:, :, :-1, :]], axis=2)
            dec_in_flat = dec_in.reshape(B * M_l, R_l + C_l - 1, D_lower)

            # Parallel chunk-local causal decoding (attention bounded to R_l + C_l - 1)
            dec_out_flat = self.decoders[idx](dec_in_flat)

            # Slice positions [R_l - 1 : R_l + C_l - 1] -> C_l causally predicted states
            pred_chunks = dec_out_flat[:, R_l - 1 : R_l + C_l - 1, :]
            pred_lower = pred_chunks.reshape(B, M_l * C_l, D_lower)

            # Hierarchical reconstruction consistency loss L_rec at level l-1
            target_lower = (
                mx.stop_gradient(x_lower) if self.config.detach_rec_target else x_lower
            )
            rec_losses.append(
                _reconstruction_distance(
                    pred_lower, target_lower, loss_type=self.config.rec_loss_type
                )
            )

            x_hat_upper = pred_lower

        logits = self.project_logits(x_hat_upper)
        rec_loss = sum(rec_losses) / len(rec_losses)
        return logits, rec_loss, enc_states

    def __call__(self, tokens: mx.array) -> mx.array:
        logits, _, _ = self.forward_with_latents(tokens)
        return logits

    def compute_loss(self, tokens: mx.array) -> Tuple[mx.array, Dict[str, mx.array]]:
        """Compute L_PHOTON = L_token + alpha * L_rec.

        Evaluates L_token on positions 1..T-1 so token loss / perplexity is 100%
        apples-to-apples with standard autoregressive Transformers (predicting
        tokens[:, 1:] from tokens[:, :-1]).
        """
        logits, rec_loss, _ = self.forward_with_latents(tokens)
        token_loss = mx.mean(
            nn.losses.cross_entropy(logits[:, 1:, :], tokens[:, 1:], reduction="none")
        )
        total_loss = token_loss + self.config.rec_loss_weight * rec_loss
        return total_loss, {
            "total_loss": total_loss,
            "token_loss": token_loss,
            "rec_loss": rec_loss,
        }

    # ------------------------------------------------------------------
    # Inference Mode 1: Recursive Generation (RecGen)
    # ------------------------------------------------------------------
    def prefill_recursive(
        self, prompt: mx.array, cache_step: int = 128
    ) -> Tuple[mx.array, List[KVCache]]:
        """Prefill prompt and retain ONLY the coarsest level-L KV cache.

        Prompt length T_p must be a positive multiple of total_compression S.
        Returns (latest_coarsest_latent [B, 1, D_L], coarsest_kv_caches).
        """
        B, T_p = prompt.shape
        S = self.config.total_compression
        if T_p == 0 or T_p % S != 0:
            raise ValueError(
                f"Prompt length T_p={T_p} must be a positive multiple of total_compression={S}"
            )
        L = self.config.num_levels
        coarsest_cache = self.encoders[L - 1].make_cache(step=cache_step)
        encoder_caches: List[Optional[List[KVCache]]] = [None] * L
        encoder_caches[L - 1] = coarsest_cache

        enc_states = self.encode_bottom_up(prompt, encoder_caches=encoder_caches)
        top_latent = enc_states[L][:, -1:, :]
        return top_latent, coarsest_cache

    def _decode_latent_level(
        self, level_idx: int, cond: mx.array
    ) -> mx.array:
        """Autoregressively expand `cond` [N, 1, D_l] -> C_l latents [N, C_l, D_{l-1}]."""
        C_l = self.config.chunk_sizes[level_idx]
        R_l = self.config.converter_lengths[level_idx]
        decoder = self.decoders[level_idx]
        local_caches = decoder.make_cache(step=R_l + C_l)

        # Prefix conditioning vectors: [N, R_l, D_{l-1}]
        u_prefix = self.converters[level_idx](cond.squeeze(1))
        out = decoder(u_prefix, caches=local_caches)
        h_curr = out[:, -1:, :]
        generated = [h_curr]

        for _ in range(1, C_l):
            h_curr = decoder(h_curr, caches=local_caches)
            generated.append(h_curr)

        return mx.concatenate(generated, axis=1)  # [N, C_l, D_{l-1}]

    def _decode_token_level(
        self,
        cond: mx.array,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> Tuple[mx.array, mx.array]:
        """Autoregressively decode C_1 tokens per chunk in parallel across N chunks.

        Args:
            cond: [N, 1, D_1]
        Returns:
            tokens: [N, C_1] (int32)
            hidden_states: [N, C_1, D_0] (reconstructed token-level latents)
        """
        C_1 = self.config.chunk_sizes[0]
        R_1 = self.config.converter_lengths[0]
        decoder = self.decoders[0]
        local_caches = decoder.make_cache(step=R_1 + C_1)

        u_prefix = self.converters[0](cond.squeeze(1))  # [N, R_1, D_0]
        out = decoder(u_prefix, caches=local_caches)
        h_curr = out[:, -1:, :]  # [N, 1, D_0]

        tok_0 = _sample_token(
            self.project_logits(h_curr.squeeze(1)),
            temperature=temperature,
            top_k=top_k,
        )
        toks = [tok_0]
        hiddens = [h_curr]

        for _ in range(1, C_1):
            emb = self.tok_embeddings(toks[-1])[:, None, :]  # [N, 1, D_0]
            h_curr = decoder(emb, caches=local_caches)
            tok_j = _sample_token(
                self.project_logits(h_curr.squeeze(1)),
                temperature=temperature,
                top_k=top_k,
            )
            toks.append(tok_j)
            hiddens.append(h_curr)

        tokens_out = mx.stack(toks, axis=1)  # [N, C_1]
        hiddens_out = mx.concatenate(hiddens, axis=1)  # [N, C_1, D_0]
        return tokens_out, hiddens_out

    def generate_recursive(
        self,
        prompt: mx.array,
        num_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
        return_cache_stats: bool = False,
    ):
        """Recursive Generation (RecGen): zero bottom-up re-encoding of lower levels.

        Each outer step produces S = prod(C_l) tokens in parallel across lower chunks
        and appends ONLY 1 entry to the coarsest level-L KV cache.
        """
        B, T_p = prompt.shape
        S = self.config.total_compression
        L = self.config.num_levels

        # Align prompt length to multiple of S if needed (left-pad with token 0)
        rem = T_p % S
        if rem != 0:
            pad_len = S - rem
            pad = mx.zeros((B, pad_len), dtype=prompt.dtype)
            aligned_prompt = mx.concatenate([pad, prompt], axis=1)
        else:
            aligned_prompt = prompt

        num_super_chunks = (num_new_tokens + S - 1) // S
        top_latent, coarsest_cache = self.prefill_recursive(aligned_prompt)

        generated_chunks: List[mx.array] = []
        for _ in range(num_super_chunks):
            curr_cond = top_latent  # [B, 1, D_L]
            top_children: Optional[mx.array] = None

            # Descend latent levels L -> 2 (generating chunks in parallel!)
            for l in range(L, 1, -1):
                latents_lower = self._decode_latent_level(l - 1, curr_cond)
                if l == L:
                    # [B, C_L, D_{L-1}] used to recursively update coarsest stream
                    top_children = latents_lower
                N_prev, C_l, D_lower = latents_lower.shape
                curr_cond = latents_lower.reshape(N_prev * C_l, 1, D_lower)

            # Decode all token chunks at level 1 in parallel!
            toks_flat, hiddens_flat = self._decode_token_level(
                curr_cond, temperature=temperature, top_k=top_k
            )
            super_chunk_tokens = toks_flat.reshape(B, S)
            generated_chunks.append(super_chunk_tokens)

            # Update ONLY the coarsest level-L encoder stream (1 new KV entry!)
            if L > 1:
                assert top_children is not None
                a_top = self.chunkers[L - 1](top_children)  # [B, 1, D_L]
            else:
                # For L == 1, update directly from decoder-reconstructed latents (no re-embedding)
                a_top = self.chunkers[0](hiddens_flat)  # [B, 1, D_1]
            top_latent = self.encoders[L - 1](a_top, caches=coarsest_cache)

        all_new = mx.concatenate(generated_chunks, axis=1)[:, :num_new_tokens]
        out_tokens = mx.concatenate([prompt, all_new], axis=1)

        if return_cache_stats:
            kv_bytes = sum(c.active_nbytes for c in coarsest_cache)
            kv_len = coarsest_cache[0].offset if coarsest_cache else 0
            return out_tokens, {"kv_cache_bytes": kv_bytes, "coarsest_kv_len": kv_len}
        return out_tokens

    # ------------------------------------------------------------------
    # Inference Mode 2: Hierarchical Generation (HierGen, bottom-up re-encoded)
    # ------------------------------------------------------------------
    def generate_hierarchical(
        self,
        prompt: mx.array,
        num_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> mx.array:
        """Hierarchical Generation (HierGen): re-encodes generated super-chunks bottom-up.

        Matches the teacher-forced training distribution more closely than RecGen,
        while still decoding every super-chunk of S tokens hierarchically.
        """
        B, T_p = prompt.shape
        S = self.config.total_compression
        L = self.config.num_levels

        rem = T_p % S
        if rem != 0:
            pad_len = S - rem
            aligned_prompt = mx.concatenate(
                [mx.zeros((B, pad_len), dtype=prompt.dtype), prompt], axis=1
            )
        else:
            aligned_prompt = prompt

        encoder_caches = [enc.make_cache(step=128) for enc in self.encoders]
        enc_states = self.encode_bottom_up(aligned_prompt, encoder_caches=encoder_caches)
        top_latent = enc_states[L][:, -1:, :]

        num_super_chunks = (num_new_tokens + S - 1) // S
        generated_chunks: List[mx.array] = []

        for _ in range(num_super_chunks):
            curr_cond = top_latent
            for l in range(L, 1, -1):
                latents_lower = self._decode_latent_level(l - 1, curr_cond)
                N_prev, C_l, D_lower = latents_lower.shape
                curr_cond = latents_lower.reshape(N_prev * C_l, 1, D_lower)

            toks_flat, _ = self._decode_token_level(
                curr_cond, temperature=temperature, top_k=top_k
            )
            super_chunk_tokens = toks_flat.reshape(B, S)
            generated_chunks.append(super_chunk_tokens)

            # Bottom-up re-encoding of actual generated tokens across all L levels
            new_enc_states = self.encode_bottom_up(
                super_chunk_tokens, encoder_caches=encoder_caches
            )
            top_latent = new_enc_states[L][:, -1:, :]

        all_new = mx.concatenate(generated_chunks, axis=1)[:, :num_new_tokens]
        return mx.concatenate([prompt, all_new], axis=1)


def count_parameters(model: nn.Module) -> int:
    """Count total scalar parameters in an MLX module."""
    from mlx.utils import tree_flatten

    return sum(v.size for _, v in tree_flatten(model.parameters()))
