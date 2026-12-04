"""BPE pretraining recipe for PHOTON vs parameter-matched Vanilla Transformer on Apple Silicon.

Features:
  - Fast memmap `.bin` token loading (`scripts/prepare_data.py`)
  - Optional `bfloat16` mixed/native precision on Apple Silicon (`--dtype bfloat16`)
  - `mx.compile` fused training step with linear warmup + cosine decay
  - Periodic validation PPL & best-checkpoint saving (`safetensors`)
  - Live RecGen / HierGen / Vanilla story generation preview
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
    PHOTONConfig,
    PHOTONModel,
    VanillaConfig,
    VanillaTransformer,
    count_parameters,
    get_tokenizer,
)
from photonmac.datasets import load_binary_dataset, memmap_batch_iterator


def evaluate_ppl(model, val_data, batch_size: int, seq_len: int, num_batches: int = 16):
    it = memmap_batch_iterator(val_data, batch_size=batch_size, seq_len=seq_len, seed=999)
    tok_losses = []
    rec_losses = []
    for _ in range(num_batches):
        batch = next(it)
        _, metrics = model.compute_loss(batch)
        mx.eval(metrics)
        tok_losses.append(float(metrics["token_loss"].item()))
        if "rec_loss" in metrics:
            rec_losses.append(float(metrics["rec_loss"].item()))
    mean_tok = sum(tok_losses) / len(tok_losses)
    mean_rec = sum(rec_losses) / len(rec_losses) if rec_losses else 0.0
    return mean_tok, math.exp(min(mean_tok, 20.0)), mean_rec


def train_one(
    name: str,
    model: nn.Module,
    train_data,
    val_data,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    warmup_steps: int,
    eval_every: int,
    save_dir: Path | None,
    tokenizer_name: str,
    use_compile: bool = True,
):
    n_params = count_parameters(model)
    print(
        f"\n=== Pretraining {name} ({n_params / 1e6:.2f}M params) "
        f"on {mx.default_device()} ==="
    )

    if warmup_steps > 0 and warmup_steps < steps:
        warmup = optim.linear_schedule(lr * 0.05, lr, steps=warmup_steps)
        cosine = optim.cosine_decay(lr, steps - warmup_steps, end=lr * 0.1)
        schedule = optim.join_schedules([warmup, cosine], [warmup_steps])
    else:
        schedule = optim.cosine_decay(lr, steps, end=lr * 0.1)

    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.05)
    optimizer.init(model.trainable_parameters())

    loss_and_grad = nn.value_and_grad(model, lambda m, b: m.compute_loss(b))
    state = [model.state, optimizer.state]

    def _raw_step(batch):
        (loss, metrics), grads = loss_and_grad(model, batch)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        return loss, metrics

    step_fn = (
        partial(mx.compile, inputs=state, outputs=state)(_raw_step)
        if use_compile
        else _raw_step
    )

    it = memmap_batch_iterator(train_data, batch_size=batch_size, seq_len=seq_len, seed=42)

    # Warmup compile step
    warm_loss, _ = step_fn(next(it))
    mx.eval(state, warm_loss)

    best_val_loss = float("inf")
    t0 = time.perf_counter()
    tokens_seen = 0

    for step in range(1, steps + 1):
        loss, metrics = step_fn(next(it))
        mx.eval(state, metrics)
        tokens_seen += batch_size * seq_len

        if step % eval_every == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            tok_s = tokens_seen / max(elapsed, 1e-6)
            tr_tok = float(metrics["token_loss"].item())
            val_tok, val_ppl, val_rec = evaluate_ppl(
                model, val_data, batch_size=batch_size, seq_len=seq_len, num_batches=12
            )
            rec_str = f" | val_rec={val_rec:.4f}" if val_rec > 0 else ""
            saved_tag = ""
            if save_dir is not None and val_tok < best_val_loss:
                best_val_loss = val_tok
                model.save_pretrained(
                    save_dir,
                    metadata={
                        "tokenizer": tokenizer_name,
                        "step": step,
                        "val_token_loss": round(val_tok, 4),
                        "val_ppl": round(val_ppl, 2),
                    },
                )
                saved_tag = " [saved]"
            print(
                f"  step {step:4d}/{steps} | train={tr_tok:.4f} | "
                f"val={val_tok:.4f} (ppl={val_ppl:6.2f}){rec_str} | "
                f"{tok_s:,.0f} tok/s{saved_tag}"
            )

    total_time = time.perf_counter() - t0
    final_tok, final_ppl, final_rec = evaluate_ppl(
        model, val_data, batch_size=batch_size, seq_len=seq_len, num_batches=16
    )
    print(
        f"-> {name} Done in {total_time:.1f}s ({tokens_seen / total_time:,.0f} tok/s) | "
        f"Final Val Loss={final_tok:.4f} (PPL={final_ppl:.2f})"
    )
    return {
        "name": name,
        "params": n_params,
        "val_loss": final_tok,
        "val_ppl": final_ppl,
        "val_rec": final_rec,
        "train_tok_s": tokens_seen / total_time,
        "wall_s": total_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Pretrain PHOTON vs Vanilla on BPE dataset")
    parser.add_argument("--data-dir", type=str, default="data/tinystories_gpt2")
    parser.add_argument("--model", type=str, default="both", choices=["both", "photon", "vanilla"])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--warmup-steps", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=150)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--chunk-sizes", type=str, default="4,4", help="Comma-separated chunk sizes, e.g. 4,4 or 2,2")
    parser.add_argument("--rec-weight", type=float, default=0.5)
    parser.add_argument("--save-dir", type=str, default="checkpoints/tinystories_bpe")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    train_data, val_data, meta = load_binary_dataset(args.data_dir)
    vocab_size = int(meta["vocab_size"])
    tok_name = str(meta["tokenizer"])
    tok = get_tokenizer(tok_name)
    dtype = getattr(mx, args.dtype)
    print(
        f"Dataset: {args.data_dir} ({tok_name}, vocab={vocab_size:,}, "
        f"train={len(train_data):,}, val={len(val_data):,}) | dtype={args.dtype}"
    )

    save_root = Path(args.save_dir) if args.save_dir else None
    results = []

    photon = None
    vanilla = None

    chunk_sizes = tuple(int(c.strip()) for c in args.chunk_sizes.split(","))
    total_comp = 1
    for c in chunk_sizes:
        total_comp *= c

    if args.model in ("both", "photon"):
        mx.random.seed(42)
        p_cfg = PHOTONConfig(
            vocab_size=vocab_size,
            dims=(256, 384, 512),
            chunk_sizes=chunk_sizes,
            converter_lengths=(2, 2),
            encoder_layers=(2, 4),
            decoder_layers=(2, 2),
            num_heads=(4, 6, 8),
            num_kv_heads=(2, 2, 4),
            rec_loss_weight=args.rec_weight,
            rec_loss_type="cosine",
            tie_word_embeddings=True,
        )
        photon = PHOTONModel(p_cfg)
        photon.set_dtype(dtype)
        mx.eval(photon.parameters())
        results.append(
            train_one(
                f"PHOTON (L={len(chunk_sizes)}, C={'x'.join(map(str, chunk_sizes))}={total_comp}x)",
                photon,
                train_data,
                val_data,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
                eval_every=args.eval_every,
                save_dir=(save_root / "photon") if save_root else None,
                tokenizer_name=tok_name,
                use_compile=not args.no_compile,
            )
        )

    if args.model in ("both", "vanilla"):
        mx.random.seed(42)
        v_cfg = VanillaConfig(
            vocab_size=vocab_size,
            dim=384,
            num_layers=8,
            num_heads=6,
            num_kv_heads=2,
            tie_word_embeddings=True,
        )
        vanilla = VanillaTransformer(v_cfg)
        vanilla.set_dtype(dtype)
        mx.eval(vanilla.parameters())
        results.append(
            train_one(
                "Vanilla Transformer",
                vanilla,
                train_data,
                val_data,
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
                eval_every=args.eval_every,
                save_dir=(save_root / "vanilla") if save_root else None,
                tokenizer_name=tok_name,
                use_compile=not args.no_compile,
            )
        )

    print("\n=== Pretraining Summary ===")
    print(f"{'Model':<26} | {'Params':>8} | {'Val Loss':>8} | {'Val PPL':>8} | {'Train tok/s':>12} | {'Time':>7}")
    print("-" * 84)
    for r in results:
        print(
            f"{r['name']:<26} | {r['params']/1e6:7.2f}M | {r['val_loss']:8.4f} | "
            f"{r['val_ppl']:8.2f} | {r['train_tok_s']:12,.0f} | {r['wall_s']:6.1f}s"
        )

    prompt = "Once upon a time, there was a little girl named Lily who loved to"
    p_ids = mx.array([tok.encode(prompt)], dtype=mx.int32)
    print(f"\n=== Sample Story Continuations ===\nPrompt: {prompt}")
    if photon is not None:
        mx.random.seed(7)
        rec = photon.generate_recursive(p_ids, num_new_tokens=96, temperature=0.8, top_k=40)
        mx.random.seed(7)
        hier = photon.generate_hierarchical(p_ids, num_new_tokens=96, temperature=0.8, top_k=40)
        mx.eval(rec, hier)
        print("\n[PHOTON RecGen]\n" + tok.decode(rec[0].tolist()))
        print("\n[PHOTON HierGen]\n" + tok.decode(hier[0].tolist()))
    if vanilla is not None:
        mx.random.seed(7)
        van = vanilla.generate(p_ids, num_new_tokens=96, temperature=0.8, top_k=40)
        mx.eval(van)
        print("\n[Vanilla]\n" + tok.decode(van[0].tolist()))


if __name__ == "__main__":
    main()
