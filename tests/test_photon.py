"""Unit tests for PHOTON-MLX: strict causality, KV cache parity, RecGen, and gradients."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from photon_lm_mlx.baseline import VanillaTransformer
from photon_lm_mlx.config import PHOTONConfig, VanillaConfig
from photon_lm_mlx.layers import CausalTransformerStack
from photon_lm_mlx.photon import PHOTONModel, count_parameters


@pytest.mark.parametrize(
    "dims,chunk_sizes,conv_lens,enc_layers,dec_layers,heads,kv_heads,seq_len",
    [
        # L = 1 (4x compression)
        ((32, 48), (4,), (2,), (1,), (1,), (4, 4), (2, 2), 16),
        # L = 2 (16x compression)
        ((32, 48, 64), (4, 4), (2, 2), (1, 2), (1, 1), (4, 4, 4), (2, 2, 2), 32),
        # L = 3 (16x compression with 3 levels: 2 * 2 * 4)
        (
            (32, 32, 48, 64),
            (2, 2, 4),
            (1, 2, 2),
            (1, 1, 1),
            (1, 1, 1),
            (4, 4, 4, 4),
            (2, 2, 2, 2),
            32,
        ),
    ],
)
def test_strict_causality(
    dims, chunk_sizes, conv_lens, enc_layers, dec_layers, heads, kv_heads, seq_len
):
    """Perturbing token at index `t` must have ZERO effect on logits[:, :t+1]."""
    mx.random.seed(123)
    cfg = PHOTONConfig(
        vocab_size=64,
        dims=dims,
        chunk_sizes=chunk_sizes,
        converter_lengths=conv_lens,
        encoder_layers=enc_layers,
        decoder_layers=dec_layers,
        num_heads=heads,
        num_kv_heads=kv_heads,
    )
    model = PHOTONModel(cfg)

    x1 = mx.random.randint(0, cfg.vocab_size, (2, seq_len))
    logits1 = model(x1)
    mx.eval(logits1)

    for perturb_pos in [0, 1, chunk_sizes[0] - 1, chunk_sizes[0], seq_len // 2, seq_len - 1]:
        x2_list = x1.tolist()
        for b in range(2):
            x2_list[b][perturb_pos] = (x2_list[b][perturb_pos] + 17) % cfg.vocab_size
        x2 = mx.array(x2_list, dtype=mx.int32)
        logits2 = model(x2)
        mx.eval(logits2)

        # Positions <= perturb_pos MUST NOT see token at perturb_pos
        diff_prefix = mx.max(mx.abs(logits1[:, : perturb_pos + 1, :] - logits2[:, : perturb_pos + 1, :])).item()
        assert diff_prefix < 1e-5, (
            f"Causality violation at pos={perturb_pos} for L={cfg.num_levels}: "
            f"max diff={diff_prefix}"
        )

        # Future positions (> perturb_pos) SHOULD change (when perturb_pos < seq_len - 1)
        if perturb_pos < seq_len - 1:
            diff_future = mx.max(
                mx.abs(logits1[:, perturb_pos + 1 :, :] - logits2[:, perturb_pos + 1 :, :])
            ).item()
            assert diff_future > 1e-5, (
                f"Expected future logits to depend on pos={perturb_pos}, got diff={diff_future}"
            )


def test_kv_cache_matches_full_forward():
    """Chunked KV-cached forward must match uncached causal Transformer forward."""
    mx.random.seed(7)
    stack = CausalTransformerStack(
        dim=32, num_layers=2, num_heads=4, num_kv_heads=2
    )
    x = mx.random.normal((2, 12, 32))
    full_out = stack(x)

    caches = stack.make_cache(step=8)
    out_a = stack(x[:, :5, :], caches=caches)
    out_b = stack(x[:, 5:10, :], caches=caches)
    out_c = stack(x[:, 10:12, :], caches=caches)
    cached_out = mx.concatenate([out_a, out_b, out_c], axis=1)
    mx.eval(full_out, cached_out)

    max_diff = mx.max(mx.abs(full_out - cached_out)).item()
    assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"


def test_recgen_and_hiergen_and_kv_compression():
    """RecGen and HierGen produce valid outputs and RecGen compresses KV cache by S."""
    mx.random.seed(42)
    cfg = PHOTONConfig(
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 2),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONModel(cfg)
    prompt = mx.random.randint(0, 64, (2, 32))

    rec_out, stats = model.generate_recursive(
        prompt, num_new_tokens=20, temperature=0.0, return_cache_stats=True
    )
    hier_out = model.generate_hierarchical(prompt, num_new_tokens=20, temperature=0.0)
    mx.eval(rec_out, hier_out)

    assert rec_out.shape == (2, 52)
    assert hier_out.shape == (2, 52)
    # Prompt tokens preserved verbatim
    assert mx.array_equal(rec_out[:, :32], prompt).item()
    assert mx.array_equal(hier_out[:, :32], prompt).item()
    # 32 prompt tokens = 2 super-chunks; 20 new tokens = 2 super-chunks -> coarsest KV len = 4!
    assert stats["coarsest_kv_len"] == 4
    assert stats["kv_cache_bytes"] > 0


def test_gradient_flow_all_modules():
    """Loss backward updates embeddings, chunkers, encoders, start_latent, converters, decoders."""
    mx.random.seed(99)
    cfg = PHOTONConfig(
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
        rec_loss_weight=0.5,
    )
    model = PHOTONModel(cfg)
    tokens = mx.random.randint(0, 64, (2, 32))

    def loss_fn(m):
        loss, _ = m.compute_loss(tokens)
        return loss

    loss, grads = nn.value_and_grad(model, loss_fn)(model)
    mx.eval(loss, grads)

    assert float(loss.item()) > 0.0
    grad_norms = {k: float(mx.linalg.norm(v).item()) for k, v in tree_flatten(grads)}
    for prefix in ["tok_embeddings", "chunkers", "encoders", "start_latent", "converters", "decoders"]:
        matching = [gn for k, gn in grad_norms.items() if k.startswith(prefix)]
        assert matching and max(matching) > 0.0, f"Zero gradient for {prefix}!"


def test_vanilla_baseline_parity():
    mx.random.seed(11)
    cfg = VanillaConfig(vocab_size=64, dim=48, num_layers=2, num_heads=4, num_kv_heads=2)
    model = VanillaTransformer(cfg)
    tokens = mx.random.randint(0, 64, (2, 24))
    loss, _ = model.compute_loss(tokens)
    out, stats = model.generate(tokens[:, :12], num_new_tokens=8, return_cache_stats=True)
    mx.eval(loss, out)
    assert out.shape == (2, 20)
    assert stats["kv_len"] == 19  # prefill 12 + 7 cached steps before final token
    assert count_parameters(model) > 0
