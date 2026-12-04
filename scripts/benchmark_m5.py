"""Inference throughput & KV-cache memory benchmark: PHOTON (RecGen) vs Vanilla Transformer on Apple M5.

Measures:
  - Persistent KV-cache memory (MB) & compression ratio
  - End-to-end generation throughput (generated tokens/sec) across:
      * Single-stream (B=1) vs Multi-query batched (B=8, 16, 32)
      * Context lengths (512, 2048, 4096)
  - Throughput per MB of KV-cache (the core metric in arXiv:2512.20687!)
"""

import argparse
import time

import mlx.core as mx

from photonmac.baseline import VanillaTransformer
from photonmac.config import PHOTONConfig, VanillaConfig
from photonmac.photon import PHOTONModel, count_parameters


def benchmark_photon(
    model: PHOTONModel,
    batch_size: int,
    prompt_len: int,
    gen_tokens: int,
    compile_step: bool = False,
):
    prompt = mx.random.randint(0, model.config.vocab_size, (batch_size, prompt_len))
    mx.eval(prompt)

    # Warmup
    out, _ = model.generate_recursive(
        prompt,
        num_new_tokens=model.config.total_compression,
        return_cache_stats=True,
        compile_step=compile_step,
    )
    mx.eval(out)

    t0 = time.perf_counter()
    out, stats = model.generate_recursive(
        prompt,
        num_new_tokens=gen_tokens,
        temperature=0.0,
        return_cache_stats=True,
        compile_step=compile_step,
    )
    mx.eval(out)
    dt = time.perf_counter() - t0
    tok_s = (batch_size * gen_tokens) / dt
    kv_mb = stats["kv_cache_bytes"] / (1024 * 1024)
    return tok_s, kv_mb, dt


def benchmark_vanilla(model: VanillaTransformer, batch_size: int, prompt_len: int, gen_tokens: int):
    prompt = mx.random.randint(0, model.config.vocab_size, (batch_size, prompt_len))
    mx.eval(prompt)

    # Warmup
    out, _ = model.generate(prompt, num_new_tokens=4, return_cache_stats=True)
    mx.eval(out)

    t0 = time.perf_counter()
    out, stats = model.generate(
        prompt, num_new_tokens=gen_tokens, temperature=0.0, return_cache_stats=True
    )
    mx.eval(out)
    dt = time.perf_counter() - t0
    tok_s = (batch_size * gen_tokens) / dt
    kv_mb = stats["kv_cache_bytes"] / (1024 * 1024)
    return tok_s, kv_mb, dt


def main():
    parser = argparse.ArgumentParser(description="Benchmark PHOTON vs Vanilla on Apple M5")
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--compile", action="store_true", help="Compile PHOTON RecGen top-down step with mx.compile")
    args = parser.parse_args()

    dtype = getattr(mx, args.dtype)

    # ~12M parameter-matched pair
    photon_cfg = PHOTONConfig(
        vocab_size=256,
        dims=(192, 256, 384),
        chunk_sizes=(4, 4),          # S = 16x sequence compression
        converter_lengths=(2, 2),
        encoder_layers=(2, 4),
        decoder_layers=(2, 2),
        num_heads=(6, 8, 8),
        num_kv_heads=(2, 2, 4),
    )
    vanilla_cfg = VanillaConfig(
        vocab_size=256,
        dim=384,
        num_layers=8,
        num_heads=6,
        num_kv_heads=2,
    )

    photon = PHOTONModel(photon_cfg)
    vanilla = VanillaTransformer(vanilla_cfg)
    photon.set_dtype(dtype)
    vanilla.set_dtype(dtype)
    mx.eval(photon.parameters(), vanilla.parameters())

    print(
        f"Device: {mx.default_device()} | dtype: {args.dtype} | "
        f"gen_tokens: {args.gen_tokens} | compile_recgen: {args.compile}"
    )
    print(f"PHOTON  params: {count_parameters(photon)/1e6:.2f}M (L=2, C=4x4 -> 16x seq compression)")
    print(f"Vanilla params: {count_parameters(vanilla)/1e6:.2f}M (flat 8-layer LLaMA)")

    grid = [
        (1, 512),
        (1, 2048),
        (1, 4096),
        (8, 2048),
        (16, 2048),
        (16, 4096),
        (32, 2048),
    ]

    print(
        f"\n{'B':>3} | {'Ctx':>5} | {'PHOTON tok/s':>12} | {'Vanilla tok/s':>13} | "
        f"{'Speedup':>7} | {'PHOTON KV':>10} | {'Vanilla KV':>10} | {'KV Ratio':>8} | {'(tok/s)/MB Ratio':>16}"
    )
    print("-" * 108)

    for B, ctx in grid:
        p_tok_s, p_kv, _ = benchmark_photon(photon, B, ctx, args.gen_tokens, compile_step=args.compile)
        v_tok_s, v_kv, _ = benchmark_vanilla(vanilla, B, ctx, args.gen_tokens)
        speedup = p_tok_s / max(v_tok_s, 1e-9)
        kv_ratio = v_kv / max(p_kv, 1e-9)
        eff_ratio = (p_tok_s / max(p_kv, 1e-9)) / max(v_tok_s / max(v_kv, 1e-9), 1e-9)
        print(
            f"{B:3d} | {ctx:5d} | {p_tok_s:12,.1f} | {v_tok_s:13,.1f} | "
            f"{speedup:6.2f}x | {p_kv:8.2f}MB | {v_kv:8.2f}MB | {kv_ratio:7.1f}x | {eff_ratio:15.1f}x"
        )


if __name__ == "__main__":
    main()
