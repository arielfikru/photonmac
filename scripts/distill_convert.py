"""Convert a pretrained VanillaTransformer into a PHOTONModel via weight transplant + KL distillation,
then quantize to 4-bit MLX and benchmark accuracy, boundary loss, disk size, and RecGen speed.
"""

import argparse
import math
import time
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from photonmac import (
    PHOTONModel,
    VanillaTransformer,
    compute_distillation_loss,
    count_parameters,
    get_tokenizer,
    quantize_model,
    transplant_transformer_to_photon,
)
from photonmac.datasets import load_binary_dataset, memmap_batch_iterator


def evaluate_detailed(model, val_data, batch_size: int = 8, seq_len: int = 256, num_batches: int = 12):
    it = memmap_batch_iterator(val_data, batch_size=batch_size, seq_len=seq_len, seed=999)
    losses = []
    C_1 = model.config.chunk_sizes[0] if isinstance(model, PHOTONModel) else 4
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
    pos_means = [s / num_batches for s in pos_sums]
    return mean_l, math.exp(min(mean_l, 20.0)), pos_means


def bench_recgen(model: PHOTONModel, batch_size: int, ctx: int, gen_tokens: int = 64):
    prompt = mx.random.randint(0, model.config.vocab_size, (batch_size, ctx))
    mx.eval(prompt)
    # Warmup
    out, _ = model.generate_recursive(
        prompt, num_new_tokens=model.config.total_compression, return_cache_stats=True, compile_step=False
    )
    mx.eval(out)
    t0 = time.perf_counter()
    out, stats = model.generate_recursive(
        prompt, num_new_tokens=gen_tokens, temperature=0.0, return_cache_stats=True, compile_step=False
    )
    mx.eval(out)
    dt = time.perf_counter() - t0
    return (batch_size * gen_tokens) / dt, stats["kv_cache_bytes"] / (1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description="Transformer -> PHOTON distillation & 4-bit quantization")
    parser.add_argument("--teacher-ckpt", type=str, required=True, help="Pretrained VanillaTransformer dir")
    parser.add_argument("--data-dir", type=str, default="data/tinystories_gpt2")
    parser.add_argument("--chunk-sizes", type=str, default="4", help="e.g. 4 (L=1, 4x) or 2,2 (L=2, 4x) or 4,4 (16x)")
    parser.add_argument("--converter-lens", type=str, default=None, help="Comma-separated R_l values (default 2 per level)")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--kl-weight", type=float, default=0.7)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--boundary-weight", type=float, default=2.0)
    parser.add_argument("--rec-weight", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-dir", type=str, default="checkpoints/converted_photon")
    parser.add_argument("--quant-bits", type=int, default=4, choices=[4, 8])
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()

    train_data, val_data, meta = load_binary_dataset(args.data_dir)
    tok = get_tokenizer(meta["tokenizer"])

    teacher = VanillaTransformer.from_pretrained(args.teacher_ckpt)
    t_loss, t_ppl, t_pos = evaluate_detailed(teacher, val_data, batch_size=8, seq_len=args.seq_len)
    print(
        f"Teacher Vanilla ({count_parameters(teacher)/1e6:.2f}M) | "
        f"Val Loss={t_loss:.4f} (PPL={t_ppl:.2f}) | pos%4={[round(x, 3) for x in t_pos]}"
    )

    chunk_sizes = tuple(int(c.strip()) for c in args.chunk_sizes.split(","))
    conv_lens = (
        tuple(int(r.strip()) for r in args.converter_lens.split(","))
        if args.converter_lens
        else tuple([2] * len(chunk_sizes))
    )

    mx.random.seed(42)
    student = transplant_transformer_to_photon(
        teacher,
        chunk_sizes=chunk_sizes,
        converter_lengths=conv_lens,
        rec_loss_weight=args.rec_weight,
    )
    print(
        f"Transplanted PHOTON ({count_parameters(student)/1e6:.2f}M, L={student.config.num_levels}, "
        f"C={chunk_sizes}, S={student.config.total_compression}x) on {mx.default_device()}"
    )

    s0_loss, s0_ppl, s0_pos = evaluate_detailed(student, val_data, batch_size=8, seq_len=args.seq_len)
    print(f"Step    0 (post-transplant) | Val Loss={s0_loss:.4f} (PPL={s0_ppl:.2f}) | pos%C1={[round(x, 3) for x in s0_pos]}")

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
            kl_temp=args.kl_temp,
            boundary_weight=args.boundary_weight,
            rec_weight=args.rec_weight,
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

    it = memmap_batch_iterator(train_data, batch_size=args.batch_size, seq_len=args.seq_len, seed=42)
    # Warmup compile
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
            vl, vp, vpos = evaluate_detailed(student, val_data, batch_size=8, seq_len=args.seq_len)
            print(
                f"Step {step:4d}/{args.steps} | kl={float(metrics['kl_loss'].item()):.3f} | "
                f"Val Loss={vl:.4f} (PPL={vp:6.2f}) | pos%C1={[round(x, 3) for x in vpos]} | "
                f"{tokens_seen / dt:,.0f} tok/s",
                flush=True,
            )

    save_root = Path(args.save_dir)
    bf16_dir = save_root / "bf16"
    student.save_pretrained(bf16_dir, metadata={"tokenizer": meta["tokenizer"], "converted_from": args.teacher_ckpt})
    bf16_mb = (bf16_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    bf16_loss, bf16_ppl, bf16_pos = evaluate_detailed(student, val_data, batch_size=8, seq_len=args.seq_len)
    bf16_tok_s_b1, bf16_kv_b1 = bench_recgen(student, batch_size=1, ctx=2048)
    bf16_tok_s_b16, bf16_kv_b16 = bench_recgen(student, batch_size=16, ctx=2048)

    # Quantize to 4-bit MLX & verify round-trip checkpoint reload!
    q_student = PHOTONModel.from_pretrained(bf16_dir)
    quantize_model(q_student, bits=args.quant_bits, group_size=args.group_size)
    q_dir = save_root / f"q{args.quant_bits}"
    q_student.save_pretrained(q_dir, metadata={"tokenizer": meta["tokenizer"], "quant_bits": args.quant_bits})
    q_reloaded = PHOTONModel.from_pretrained(q_dir)
    q_mb = (q_dir / "model.safetensors").stat().st_size / (1024 * 1024)
    q_loss, q_ppl, q_pos = evaluate_detailed(q_reloaded, val_data, batch_size=8, seq_len=args.seq_len)
    q_tok_s_b1, _ = bench_recgen(q_reloaded, batch_size=1, ctx=2048)
    q_tok_s_b16, _ = bench_recgen(q_reloaded, batch_size=16, ctx=2048)

    print("\n=== Conversion & 4-Bit Quantization Summary ===")
    print(f"{'Model':<28} | {'Disk MB':>8} | {'Val PPL':>8} | {'Bound. Loss':>11} | {'B=1 tok/s':>10} | {'B=16 tok/s':>10}")
    print("-" * 89)
    print(f"{'Teacher Vanilla (BF16)':<28} | {(Path(args.teacher_ckpt)/'model.safetensors').stat().st_size/(1024*1024):7.1f}M | {t_ppl:8.2f} | {t_pos[0]:11.3f} | {'--':>10} | {'--':>10}")
    print(f"{'Converted PHOTON (BF16)':<28} | {bf16_mb:7.1f}M | {bf16_ppl:8.2f} | {bf16_pos[0]:11.3f} | {bf16_tok_s_b1:10,.1f} | {bf16_tok_s_b16:10,.1f}")
    print(f"{f'Converted PHOTON (Q{args.quant_bits})':<28} | {q_mb:7.1f}M | {q_ppl:8.2f} | {q_pos[0]:11.3f} | {q_tok_s_b1:10,.1f} | {q_tok_s_b16:10,.1f}")

    prompt = "Once upon a time, there was a little girl named Lily who loved to"
    p_ids = mx.array([tok.encode(prompt)], dtype=mx.int32)
    mx.random.seed(7)
    s_bf16 = student.generate_hierarchical(p_ids, num_new_tokens=96, temperature=0.8, top_k=40)
    mx.random.seed(7)
    s_q = q_reloaded.generate_hierarchical(p_ids, num_new_tokens=96, temperature=0.8, top_k=40)
    mx.eval(s_bf16, s_q)
    print(f"\n=== Converted PHOTON Story Preview ===\nPrompt: {prompt}")
    print("\n[Converted PHOTON BF16]\n" + tok.decode(s_bf16[0].tolist()))
    print(f"\n[Converted PHOTON Q{args.quant_bits}]\n" + tok.decode(s_q[0].tolist()))


if __name__ == "__main__":
    main()
