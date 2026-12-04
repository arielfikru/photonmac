"""Evaluate RecGen vs HierGen latent & token drift across super-chunks.

Can either:
  1. Load an existing checkpoint (`--checkpoint path/to/ckpt`), OR
  2. Run a controlled ablation over `rec_loss_weight` (alpha = 0.0 vs 0.5 vs 2.0)
     to measure how much L_rec suppresses RecGen latent drift over long horizons.
"""

import argparse
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from photonmac import PHOTONConfig, PHOTONModel, get_tokenizer
from photonmac.data import batch_iterator, load_text_corpus, make_train_val_split


def quick_train(
    alpha: float,
    train_data,
    vocab_size: int,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float = 1e-3,
) -> PHOTONModel:
    mx.random.seed(42)
    cfg = PHOTONConfig(
        vocab_size=vocab_size,
        dims=(128, 192, 256),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(2, 3),
        decoder_layers=(2, 2),
        num_heads=(4, 6, 8),
        num_kv_heads=(2, 2, 4),
        rec_loss_weight=alpha,
        rec_loss_type="cosine",
    )
    model = PHOTONModel(cfg)
    optimizer = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, end=lr * 0.1), weight_decay=0.01)
    optimizer.init(model.trainable_parameters())
    loss_and_grad = nn.value_and_grad(model, lambda m, b: m.compute_loss(b))
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(batch):
        (loss, metrics), grads = loss_and_grad(model, batch)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        optimizer.update(model, grads)
        return loss, metrics

    it = batch_iterator(train_data, batch_size=batch_size, seq_len=seq_len, seed=42)
    for _ in range(steps):
        loss, _ = train_step(next(it))
        mx.eval(state, loss)
    return model


def print_drift_table(label: str, drift: dict, super_chunk_size: int) -> None:
    mid_sims = drift["mid_latent_cos_sim"]
    top_sims = drift["top_latent_cos_sim"]
    tok_matches = drift["token_match_rate"]
    distinct = drift["distinct_token_ratio"]
    print(f"\n=== RecGen vs HierGen Drift: {label} (S={super_chunk_size} tok/step) ===")
    print(
        f"{'Step':>4} | {'Gen Tok':>7} | {'L-1 CosSim':>10} | {'L CosSim':>10} | "
        f"{'Match':>7} | {'Distinct':>8}"
    )
    print("-" * 62)
    for k, (ms, ts, tm, dr) in enumerate(zip(mid_sims, top_sims, tok_matches, distinct), start=1):
        print(
            f"{k:4d} | {k * super_chunk_size:7d} | {ms:10.4f} | {ts:10.4f} | "
            f"{tm * 100:6.1f}% | {dr * 100:7.1f}%"
        )
    n = len(mid_sims)
    print(
        f"Mean | {'':>7} | {sum(mid_sims)/n:10.4f} | {sum(top_sims)/n:10.4f} | "
        f"{100.0 * sum(tok_matches)/n:6.1f}% | {100.0 * sum(distinct)/n:7.1f}%"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate RecGen vs HierGen drift")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--tokenizer", type=str, default="byte")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--num-super-chunks", type=int, default=8)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature for non-degenerate rollout")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    tok = get_tokenizer(args.tokenizer)
    corpus = load_text_corpus(data_path=args.data_path, tokenizer=tok)
    train_data, val_data = make_train_val_split(corpus, val_frac=0.1)
    prompts = next(batch_iterator(val_data, batch_size=args.eval_batch, seq_len=args.prompt_len, seed=123))

    if args.checkpoint is not None:
        model = PHOTONModel.from_pretrained(args.checkpoint)
        drift = model.measure_recgen_drift(
            prompts,
            num_super_chunks=args.num_super_chunks,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print_drift_table(args.checkpoint, drift, model.config.total_compression)
        return

    print(f"Running L_rec ablation on {mx.default_device()} ({args.steps} train steps each)...")
    for alpha in (0.0, 0.5, 2.0):
        model = quick_train(
            alpha=alpha,
            train_data=train_data,
            vocab_size=tok.vocab_size,
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
        )
        val_batch = next(batch_iterator(val_data, batch_size=8, seq_len=args.seq_len, seed=999))
        _, val_metrics = model.compute_loss(val_batch)
        mx.eval(val_metrics)
        drift = model.measure_recgen_drift(
            prompts,
            num_super_chunks=args.num_super_chunks,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print_drift_table(
            f"alpha={alpha} (val_tok={float(val_metrics['token_loss'].item()):.3f}, "
            f"val_rec={float(val_metrics['rec_loss'].item()):.4f})",
            drift,
            model.config.total_compression,
        )


if __name__ == "__main__":
    main()
