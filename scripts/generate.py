"""Generate sequences from a saved photonmac checkpoint via RecGen or HierGen."""

import argparse
import time

import mlx.core as mx

from photonmac import PHOTONModel, count_parameters, get_tokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate with a saved photonmac checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--prompt", type=str, required=True, help="Input prompt text")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--mode", type=str, default="recgen", choices=["recgen", "hiergen"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--tokenizer", type=str, default="byte")
    parser.add_argument("--compile", action="store_true", help="Use mx.compile for greedy RecGen")
    args = parser.parse_args()

    tok = get_tokenizer(args.tokenizer)
    model = PHOTONModel.from_pretrained(args.checkpoint)
    print(
        f"Loaded PHOTON ({count_parameters(model)/1e6:.2f}M params, "
        f"L={model.config.num_levels}, S={model.config.total_compression}x) "
        f"on {mx.default_device()}"
    )

    prompt_ids = mx.array([tok.encode(args.prompt)], dtype=mx.int32)
    t0 = time.perf_counter()
    if args.mode == "recgen":
        out, stats = model.generate_recursive(
            prompt_ids,
            num_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            return_cache_stats=True,
            compile_step=args.compile,
        )
    else:
        out = model.generate_hierarchical(
            prompt_ids,
            num_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        stats = None
    mx.eval(out)
    dt = time.perf_counter() - t0

    gen_ids = out[0].tolist()[prompt_ids.shape[1] :]
    print(f"\n--- Generated ({args.mode}, {args.max_tokens / dt:,.1f} tok/s, {dt:.3f}s) ---")
    if stats is not None:
        print(
            f"[RecGen KV cache: {stats['kv_cache_bytes'] / 1024:.1f} KB, "
            f"coarsest_kv_len={stats['coarsest_kv_len']}]"
        )
    print(args.prompt + tok.decode(gen_ids))


if __name__ == "__main__":
    main()
