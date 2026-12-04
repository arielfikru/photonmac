"""Train PHOTON vs parameter-matched Vanilla Transformer from scratch on Apple MLX.

Supports:
  - `--compile`: `mx.compile` fused training step
  - `--save-dir`: save safetensors checkpoints for both models
  - `--tokenizer`: `byte` (default, 0 deps) or tiktoken BPE (`gpt2`, `cl100k_base`, etc.)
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
from photonmac.data import batch_iterator, load_text_corpus, make_train_val_split


def evaluate_val(model, val_data, batch_size: int, seq_len: int, num_batches: int = 8):
    it = batch_iterator(val_data, batch_size=batch_size, seq_len=seq_len, seed=999)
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


def train_model(
    name: str,
    model: nn.Module,
    train_data,
    val_data,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    log_every: int,
    use_compile: bool = True,
):
    n_params = count_parameters(model)
    mode_tag = "mx.compile" if use_compile else "eager"
    print(
        f"\n=== Training {name} ({n_params / 1e6:.2f}M params, {mode_tag}) "
        f"on {mx.default_device()} ==="
    )

    schedule = optim.cosine_decay(lr, steps, end=lr * 0.1)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
    optimizer.init(model.trainable_parameters())

    def loss_fn(m, batch):
        loss, metrics = m.compute_loss(batch)
        return loss, metrics

    loss_and_grad = nn.value_and_grad(model, loss_fn)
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

    it = batch_iterator(train_data, batch_size=batch_size, seq_len=seq_len, seed=42)

    # Warmup step (compile Metal graphs)
    warm_loss, _ = step_fn(next(it))
    mx.eval(state, warm_loss)

    t0 = time.perf_counter()
    tokens_seen = 0
    for step in range(1, steps + 1):
        loss, metrics = step_fn(next(it))
        mx.eval(state, metrics)
        tokens_seen += batch_size * seq_len

        if step % log_every == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            tok_s = tokens_seen / max(elapsed, 1e-6)
            tok_loss = float(metrics["token_loss"].item())
            rec_str = (
                f" | rec={float(metrics['rec_loss'].item()):.4f}"
                if "rec_loss" in metrics
                else ""
            )
            print(
                f"  step {step:4d}/{steps} | tok_loss={tok_loss:.4f} "
                f"(ppl={math.exp(min(tok_loss, 20)):6.2f}){rec_str} | {tok_s:,.0f} tok/s"
            )

    total_time = time.perf_counter() - t0
    val_loss, val_ppl, val_rec = evaluate_val(model, val_data, batch_size, seq_len)
    print(
        f"-> {name} Final Val: token_loss={val_loss:.4f} | PPL={val_ppl:.2f}"
        + (f" | rec_loss={val_rec:.4f}" if val_rec > 0 else "")
        + f" | avg_train={tokens_seen / total_time:,.0f} tok/s ({total_time:.1f}s)"
    )
    return {
        "name": name,
        "params": n_params,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "val_rec": val_rec,
        "train_tok_s": tokens_seen / total_time,
    }


def main():
    parser = argparse.ArgumentParser(description="Train PHOTON vs Vanilla Transformer in MLX")
    parser.add_argument("--data-path", type=str, default=None, help="Path to text file or directory")
    parser.add_argument("--tokenizer", type=str, default="byte", help="byte, gpt2, cl100k_base, ...")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--no-compile", action="store_true", help="Disable mx.compile training step")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save checkpoints")
    args = parser.parse_args()

    tok = get_tokenizer(args.tokenizer)
    corpus = load_text_corpus(data_path=args.data_path, tokenizer=tok)
    train_data, val_data = make_train_val_split(corpus, val_frac=0.1)
    print(
        f"Loaded corpus ({tok.name}, vocab={tok.vocab_size}): {len(corpus):,} tokens "
        f"(train={len(train_data):,}, val={len(val_data):,})"
    )

    use_compile = not args.no_compile

    mx.random.seed(42)
    photon_cfg = PHOTONConfig(
        vocab_size=tok.vocab_size,
        dims=(192, 256, 384),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(2, 4),
        decoder_layers=(2, 2),
        num_heads=(6, 8, 8),
        num_kv_heads=(2, 2, 4),
        rec_loss_weight=0.5,
        rec_loss_type="cosine",
    )
    photon = PHOTONModel(photon_cfg)

    mx.random.seed(42)
    vanilla_cfg = VanillaConfig(
        vocab_size=tok.vocab_size,
        dim=384,
        num_layers=8,
        num_heads=6,
        num_kv_heads=2,
    )
    vanilla = VanillaTransformer(vanilla_cfg)

    res_p = train_model(
        "PHOTON (L=2, C=4x4=16x)",
        photon,
        train_data,
        val_data,
        args.steps,
        args.batch_size,
        args.seq_len,
        args.lr,
        args.log_every,
        use_compile=use_compile,
    )
    res_v = train_model(
        "Vanilla Transformer",
        vanilla,
        train_data,
        val_data,
        args.steps,
        args.batch_size,
        args.seq_len,
        args.lr,
        args.log_every,
        use_compile=use_compile,
    )

    if args.save_dir is not None:
        base = Path(args.save_dir)
        photon.save_pretrained(base / "photon", metadata={"tokenizer": tok.name})
        vanilla.save_pretrained(base / "vanilla", metadata={"tokenizer": tok.name})
        print(f"\nSaved checkpoints to {base / 'photon'} and {base / 'vanilla'}")

    print("\n=== Summary ===")
    print(
        f"{'Model':<26} | {'Params':>8} | {'Val Loss':>8} | {'Val PPL':>8} | {'Train tok/s':>12}"
    )
    print("-" * 74)
    for r in (res_p, res_v):
        print(
            f"{r['name']:<26} | {r['params']/1e6:7.2f}M | {r['val_loss']:8.4f} | "
            f"{r['val_ppl']:8.2f} | {r['train_tok_s']:12,.0f}"
        )


if __name__ == "__main__":
    main()
