"""Convert a real Hugging Face Llama / SmolLM2 / Qwen2 model directly into PHOTON + 4-bit MLX.

Example:
  PYTHONPATH=src python scripts/convert_hf.py \
    --hf-model HuggingFaceTB/SmolLM2-135M-Instruct \
    --text-file data/tinystories_gpt2/tinystories.txt \
    --steps 300 --quant-bits 4
"""

import argparse
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from photonmac import (
    PHOTONModel,
    build_converted_photon_config,
    compute_distillation_loss,
    count_parameters,
    load_hf_teacher,
    quantize_model,
    transplant_transformer_to_photon,
)
from photonmac.datasets import DATASET_URLS, download_file, memmap_batch_iterator


def tokenize_text_with_hf(text_file: Path, tok, max_chars: int = 8_000_000):
    text = text_file.read_text(encoding="utf-8", errors="replace")[:max_chars]
    chunk_chars = 1_000_000
    chunks = []
    for s in range(0, len(text), chunk_chars):
        chunks.append(np.asarray(tok.encode(text[s : s + chunk_chars]), dtype=np.int32))
    all_ids = np.concatenate(chunks)
    split = int(len(all_ids) * 0.95)
    return all_ids[:split], all_ids[split:]


def eval_detailed(model, val_ids, batch_size: int = 4, seq_len: int = 256, num_batches: int = 8):
    it = memmap_batch_iterator(val_ids, batch_size=batch_size, seq_len=seq_len, seed=999)
    C_1 = model.config.chunk_sizes[0] if isinstance(model, PHOTONModel) else 4
    losses = []
    pos_sums = [0.0] * C_1
    for _ in range(num_batches):
        batch = next(it)
        if isinstance(model, PHOTONModel):
            logits = model(batch)[:, 1:, :]
        else:
            logits = model(batch[:, :-1])
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), batch[:, 1:], reduction="none")
        mx.eval(ce)
        losses.append(float(mx.mean(ce).item()))
        for r in range(C_1):
            idxs = [t - 1 for t in range(1, seq_len) if t % C_1 == r]
            pos_sums[r] += float(mx.mean(ce[:, idxs]).item())
    mean_l = sum(losses) / len(losses)
    return mean_l, math.exp(min(mean_l, 20.0)), [s / num_batches for s in pos_sums]


def bench_throughput(model, batch_size: int, ctx: int, gen_tokens: int = 64):
    prompt = mx.random.randint(0, model.config.vocab_size, (batch_size, ctx))
    mx.eval(prompt)
    if isinstance(model, PHOTONModel):
        w, _ = model.generate_recursive(prompt, model.config.total_compression, return_cache_stats=True)
        mx.eval(w)
        t0 = time.perf_counter()
        out, stats = model.generate_recursive(prompt, gen_tokens, temperature=0.0, return_cache_stats=True)
    else:
        w, _ = model.generate(prompt, 4, return_cache_stats=True)
        mx.eval(w)
        t0 = time.perf_counter()
        out, stats = model.generate(prompt, gen_tokens, temperature=0.0, return_cache_stats=True)
    mx.eval(out)
    dt = time.perf_counter() - t0
    return (batch_size * gen_tokens) / dt, stats["kv_cache_bytes"] / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description="Convert Hugging Face model -> PHOTON + 4-bit MLX")
    parser.add_argument("--hf-model", type=str, default="HuggingFaceTB/SmolLM2-135M-Instruct")
    parser.add_argument("--text-file", type=str, default="data/tinystories_gpt2/tinystories.txt")
    parser.add_argument("--chunk-sizes", type=str, default="4")
    parser.add_argument("--converter-lens", type=str, default="4")
    parser.add_argument("--enc-layers", type=int, default=24)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl-weight", type=float, default=0.7)
    parser.add_argument("--boundary-weight", type=float, default=2.0)
    parser.add_argument("--rec-weight", type=float, default=0.1)
    parser.add_argument("--freeze-embeddings", action="store_true", default=True)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--quant-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--save-dir", type=str, default="checkpoints/smollm2_135m_photon")
    args = parser.parse_args()

    print(f"Loading HF teacher `{args.hf_model}` into Apple MLX ({mx.default_device()})...", flush=True)
    teacher, tok, hf_cfg = load_hf_teacher(args.hf_model, dtype=mx.bfloat16)
    t_params = count_parameters(teacher)
    print(
        f"Loaded {hf_cfg.get('model_type')} teacher: {t_params/1e6:.2f}M params "
        f"(layers={teacher.config.num_layers}, dim={teacher.config.dim}, "
        f"heads={teacher.config.num_heads}/{teacher.config.num_kv_heads}, vocab={teacher.config.vocab_size})",
        flush=True,
    )

    # Sanity check: verify teacher produces fluent English before conversion!
    test_prompt = "Once upon a time, a little robot named Pixel wanted to learn how to"
    p_ids = mx.array([tok.encode(test_prompt)], dtype=mx.int32)
    t_gen = teacher.generate(p_ids, num_new_tokens=48, temperature=0.0)
    mx.eval(t_gen)
    print(f"\n[Teacher Sanity Check]\n{tok.decode(t_gen[0].tolist())}\n", flush=True)

    text_path = Path(args.text_file)
    if not text_path.exists():
        text_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading TinyStories corpus -> {text_path} ...", flush=True)
        download_file(DATASET_URLS["tinystories"], text_path)

    train_ids, val_ids = tokenize_text_with_hf(text_path, tok)
    print(f"Tokenized corpus with HF tokenizer: train={len(train_ids):,}, val={len(val_ids):,}", flush=True)

    t_loss, t_ppl, t_pos = eval_detailed(teacher, val_ids, batch_size=4, seq_len=args.seq_len)
    print(f"Teacher Val Loss={t_loss:.4f} (PPL={t_ppl:.2f}) | pos%4={[round(x, 3) for x in t_pos]}", flush=True)

    chunk_sizes = tuple(int(c.strip()) for c in args.chunk_sizes.split(","))
    conv_lens = tuple(int(r.strip()) for r in args.converter_lens.split(","))
    enc_layers = (args.enc_layers,) if len(chunk_sizes) == 1 else None
    dec_layers = (args.dec_layers,) if len(chunk_sizes) == 1 else None

    student_cfg = build_converted_photon_config(
        teacher,
        chunk_sizes=chunk_sizes,
        converter_lengths=conv_lens,
        encoder_layers=enc_layers,
        decoder_layers=dec_layers,
        rec_loss_weight=args.rec_weight,
    )
    mx.random.seed(42)
    student = transplant_transformer_to_photon(teacher, student_cfg=student_cfg)
    if args.freeze_embeddings:
        student.tok_embeddings.freeze()

    s_params = count_parameters(student)
    print(
        f"Transplanted PHOTON: {s_params/1e6:.2f}M params "
        f"(L={student_cfg.num_levels}, C={chunk_sizes}, enc={student_cfg.encoder_layers}, "
        f"dec={student_cfg.decoder_layers}, freeze_emb={args.freeze_embeddings})",
        flush=True,
    )

    warmup = optim.linear_schedule(args.lr * 0.1, args.lr, steps=max(1, args.steps // 10))
    cosine = optim.cosine_decay(args.lr, max(1, args.steps - args.steps // 10), end=args.lr * 0.1)
    schedule = optim.join_schedules([warmup, cosine], [max(1, args.steps // 10)])
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    optimizer.init(student.trainable_parameters())

    def loss_fn(m, batch):
        return compute_distillation_loss(
            m,
            teacher,
            batch,
            kl_weight=args.kl_weight,
            kl_temp=2.0,
            boundary_weight=args.boundary_weight,
            rec_weight=args.rec_weight,
            kl_top_k=128,
        )

    loss_and_grad = nn.value_and_grad(student, loss_fn)
    train_state = [student.state, optimizer.state]
    compile_inputs = [student.state, optimizer.state, teacher.state]

    @partial(mx.compile, inputs=compile_inputs, outputs=train_state)
    def train_step(batch):
        (loss, metrics), grads = loss_and_grad(student, batch)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(student, grads)
        return loss, metrics

    it = memmap_batch_iterator(train_ids, batch_size=args.batch_size, seq_len=args.seq_len, seed=42)
    wl, _ = train_step(next(it))
    mx.eval(train_state, wl)

    t0 = time.perf_counter()
    tokens_seen = 0
    for step in range(1, args.steps + 1):
        loss, metrics = train_step(next(it))
        mx.eval(train_state, metrics)
        tokens_seen += args.batch_size * args.seq_len
        if step % args.eval_every == 0 or step == args.steps:
            dt = time.perf_counter() - t0
            vl, vp, vpos = eval_detailed(student, val_ids, batch_size=4, seq_len=args.seq_len)
            print(
                f"Step {step:4d}/{args.steps} | kl={float(metrics['kl_loss'].item()):.3f} | "
                f"Val Loss={vl:.4f} (PPL={vp:6.2f}) | pos%C1={[round(x, 3) for x in vpos]} | "
                f"{tokens_seen / dt:,.0f} tok/s",
                flush=True,
            )

    save_root = Path(args.save_dir)
    bf16_dir = save_root / "bf16"
    student.save_pretrained(bf16_dir, metadata={"converted_from": args.hf_model})
    bf16_mb = (bf16_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    bf16_l, bf16_ppl, bf16_pos = eval_detailed(student, val_ids, batch_size=4, seq_len=args.seq_len)

    # Quantize to 4-bit MLX and reload
    q_student = PHOTONModel.from_pretrained(bf16_dir)
    quantize_model(q_student, bits=args.quant_bits, group_size=64)
    q_dir = save_root / f"q{args.quant_bits}"
    q_student.save_pretrained(q_dir, metadata={"converted_from": args.hf_model, "quant_bits": args.quant_bits})
    q_reloaded = PHOTONModel.from_pretrained(q_dir)
    q_mb = (q_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    q_l, q_ppl, q_pos = eval_detailed(q_reloaded, val_ids, batch_size=4, seq_len=args.seq_len)

    # Benchmark inference throughput & KV cache (B=1 & B=8, ctx=2048)
    t_b1, t_kv1 = bench_throughput(teacher, 1, 2048)
    t_b8, t_kv8 = bench_throughput(teacher, 8, 2048)
    p_b1, p_kv1 = bench_throughput(student, 1, 2048)
    p_b8, p_kv8 = bench_throughput(student, 8, 2048)
    q_b1, q_kv1 = bench_throughput(q_reloaded, 1, 2048)
    q_b8, q_kv8 = bench_throughput(q_reloaded, 8, 2048)

    print("\n=== Hugging Face -> PHOTON 135M Conversion Summary (ctx=2048) ===")
    print(f"{'Model':<26} | {'Disk':>7} | {'Val PPL':>7} | {'Bound.':>6} | {'B=1 tok/s':>9} | {'B=8 tok/s':>9} | {'B=8 KV':>8}")
    print("-" * 92)
    print(f"{'HF Teacher BF16 (135M)':<26} | {'~257M':>7} | {t_ppl:7.2f} | {t_pos[0]:6.3f} | {t_b1:9,.1f} | {t_b8:9,.1f} | {t_kv8:6.1f}MB")
    print(f"{'PHOTON BF16 (4x)':<26} | {bf16_mb:6.1f}M | {bf16_ppl:7.2f} | {bf16_pos[0]:6.3f} | {p_b1:9,.1f} | {p_b8:9,.1f} | {p_kv8:6.1f}MB")
    print(f"{f'PHOTON Q{args.quant_bits} (4x)':<26} | {q_mb:6.1f}M | {q_ppl:7.2f} | {q_pos[0]:6.3f} | {q_b1:9,.1f} | {q_b8:9,.1f} | {q_kv8:6.1f}MB")

    # Side-by-side generation comparison
    s_gen = student.generate_hierarchical(p_ids, num_new_tokens=64, temperature=0.7, top_k=40)
    q_gen = q_reloaded.generate_hierarchical(p_ids, num_new_tokens=64, temperature=0.7, top_k=40)
    mx.eval(s_gen, q_gen)
    print(f"\n=== Side-by-Side Generation ===\nPrompt: {test_prompt}")
    print(f"\n[HF Teacher]\n{tok.decode(t_gen[0].tolist())}")
    print(f"\n[Converted PHOTON BF16]\n{tok.decode(s_gen[0].tolist())}")
    print(f"\n[Converted PHOTON Q{args.quant_bits}]\n{tok.decode(q_gen[0].tolist())}")


if __name__ == "__main__":
    main()
