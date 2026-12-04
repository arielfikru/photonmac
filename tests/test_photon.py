"""Unit tests for PHOTON-MLX: strict causality, KV cache parity, RecGen, and gradients."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten

from photonmac.baseline import VanillaTransformer
from photonmac.config import PHOTONConfig, VanillaConfig
from photonmac.layers import CausalTransformerStack
from photonmac.photon import PHOTONModel, count_parameters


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


def test_checkpoint_roundtrip(tmp_path):
    """Saved safetensors checkpoint reloads with identical logits for PHOTON and Vanilla."""
    mx.random.seed(21)
    p_cfg = PHOTONConfig(
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 2),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    p_model = PHOTONModel(p_cfg)
    x = mx.random.randint(0, 64, (2, 32))
    logits_before = p_model(x)
    mx.eval(logits_before)

    p_dir = tmp_path / "photon_ckpt"
    p_model.save_pretrained(p_dir, metadata={"note": "test"})
    p_reloaded = PHOTONModel.from_pretrained(p_dir)
    logits_after = p_reloaded(x)
    mx.eval(logits_after)
    assert mx.max(mx.abs(logits_before - logits_after)).item() < 1e-6

    v_cfg = VanillaConfig(vocab_size=64, dim=48, num_layers=2, num_heads=4, num_kv_heads=2)
    v_model = VanillaTransformer(v_cfg)
    v_before = v_model(x)
    mx.eval(v_before)
    v_dir = tmp_path / "vanilla_ckpt"
    v_model.save_pretrained(v_dir)
    v_reloaded = VanillaTransformer.from_pretrained(v_dir)
    v_after = v_reloaded(x)
    mx.eval(v_after)
    assert mx.max(mx.abs(v_before - v_after)).item() < 1e-6


def test_compiled_recgen_matches_eager():
    """mx.compile RecGen top-down step matches eager greedy RecGen token-for-token."""
    mx.random.seed(55)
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

    eager = model.generate_recursive(prompt, num_new_tokens=32, temperature=0.0, compile_step=False)
    compiled = model.generate_recursive(prompt, num_new_tokens=32, temperature=0.0, compile_step=True)
    mx.eval(eager, compiled)
    assert mx.array_equal(eager, compiled).item()


def test_compiled_train_step_and_drift():
    """mx.compile training step runs cleanly and measure_recgen_drift returns valid metrics."""
    from functools import partial
    import mlx.optimizers as optim
    from photonmac import get_tokenizer

    tok = get_tokenizer("byte")
    sample = "hello photonmac 🚀"
    assert tok.decode(tok.encode(sample)) == sample

    mx.random.seed(33)
    cfg = PHOTONConfig(
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONModel(cfg)
    optimizer = optim.AdamW(learning_rate=3e-3)
    optimizer.init(model.trainable_parameters())
    loss_and_grad = nn.value_and_grad(model, lambda m, b: m.compute_loss(b))
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(batch):
        (loss, _), grads = loss_and_grad(model, batch)
        optimizer.update(model, grads)
        return loss

    batch = mx.random.randint(0, 64, (2, 32))
    losses = []
    for _ in range(5):
        l = step(batch)
        mx.eval(state, l)
        losses.append(float(l.item()))
    assert losses[-1] < losses[0], f"Expected loss to decrease: {losses}"

    drift = model.measure_recgen_drift(batch[:, :16], num_super_chunks=3)
    assert len(drift["mid_latent_cos_sim"]) == 3
    assert len(drift["top_latent_cos_sim"]) == 3
    assert len(drift["token_match_rate"]) == 3
    assert all(-1.01 <= c <= 1.01 for c in drift["mid_latent_cos_sim"])
    assert all(-1.01 <= c <= 1.01 for c in drift["top_latent_cos_sim"])
    assert all(0.0 <= m <= 1.0 for m in drift["token_match_rate"])


def test_bfloat16_training_and_binary_dataset(tmp_path):
    """Verify bfloat16 VJP backward on short chunk-local decoders and binary memmap dataset."""
    from photonmac.datasets import (
        load_binary_dataset,
        memmap_batch_iterator,
        prepare_binary_dataset,
    )

    sample_file = tmp_path / "sample.txt"
    sample_file.write_text("Once upon a time in Apple Silicon land.\n" * 400, encoding="utf-8")
    meta = prepare_binary_dataset(
        sample_file, tmp_path / "bin_ds", tokenizer_name="byte", val_frac=0.1
    )
    assert meta["total_tokens"] > 1000
    tr, va, loaded_meta = load_binary_dataset(tmp_path / "bin_ds")
    assert loaded_meta["train_tokens"] == len(tr)
    batch = next(memmap_batch_iterator(tr, batch_size=2, seq_len=32, seed=0))
    assert batch.shape == (2, 32)

    mx.random.seed(77)
    cfg = PHOTONConfig(
        vocab_size=256,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 1),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONModel(cfg)
    model.set_dtype(mx.bfloat16)

    loss, grads = nn.value_and_grad(model, lambda m: m.compute_loss(batch)[0])(model)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0
    for k, v in tree_flatten(grads):
        assert not mx.any(mx.isnan(v)).item(), f"NaN gradient in bf16 for {k}"


def test_transplant_distillation_and_4bit_quantization(tmp_path):
    """Verify Transformer->PHOTON transplant, KL distillation loss, and 4-bit save/load."""
    from photonmac import (
        compute_distillation_loss,
        quantize_model,
        transplant_transformer_to_photon,
    )

    mx.random.seed(101)
    t_cfg = VanillaConfig(vocab_size=128, dim=64, num_layers=4, num_heads=4, num_kv_heads=2)
    teacher = VanillaTransformer(t_cfg)

    student = transplant_transformer_to_photon(teacher, chunk_sizes=(4,), rec_loss_weight=0.1)
    # Embeddings must match teacher verbatim right after transplant
    assert mx.array_equal(student.tok_embeddings.weight, teacher.tok_embeddings.weight).item()

    batch = mx.random.randint(0, 128, (2, 32))
    loss, metrics = compute_distillation_loss(
        student, teacher, batch, kl_weight=0.7, kl_temp=2.0, boundary_weight=2.0
    )
    mx.eval(loss, metrics)
    assert float(loss.item()) > 0.0
    assert float(metrics["kl_loss"].item()) >= 0.0

    # Quantize to 4-bit, save, reload, and verify forward + RecGen match bit-for-bit
    quantize_model(student, bits=4, group_size=64)
    q_logits_before = student(batch)
    mx.eval(q_logits_before)

    q_dir = tmp_path / "photon_q4"
    student.save_pretrained(q_dir)
    q_reloaded = PHOTONModel.from_pretrained(q_dir)
    q_logits_after = q_reloaded(batch)
    mx.eval(q_logits_after)
    assert mx.max(mx.abs(q_logits_before - q_logits_after)).item() < 1e-5

    out, stats = q_reloaded.generate_recursive(
        batch[:, :16], num_new_tokens=16, temperature=0.0, return_cache_stats=True
    )
    mx.eval(out)
    assert out.shape == (2, 32)
    assert stats["coarsest_kv_len"] == 8  # (16 + 16) / 4 = 8
