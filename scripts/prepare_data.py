"""Download and pre-tokenize TinyStories, TinyShakespeare, or a custom text file."""

import argparse
from pathlib import Path

from photonmac.datasets import DATASET_URLS, download_file, prepare_binary_dataset


def main():
    parser = argparse.ArgumentParser(description="Prepare BPE/byte binary token dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default="tinystories",
        choices=["tinystories", "tinyshakespeare", "custom"],
    )
    parser.add_argument("--input", type=str, default=None, help="Required when --dataset custom")
    parser.add_argument("--tokenizer", type=str, default="gpt2", help="gpt2, cl100k_base, byte")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--max-chars", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir or f"data/{args.dataset}_{args.tokenizer}")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "custom":
        if not args.input:
            raise ValueError("--input is required when --dataset custom")
        raw_path = Path(args.input)
    else:
        url = DATASET_URLS[args.dataset]
        raw_path = out_dir / f"{args.dataset}.txt"
        print(f"Downloading {args.dataset} from {url} -> {raw_path} ...")
        download_file(url, raw_path)
        print(f"Downloaded {raw_path.stat().st_size / (1024 * 1024):.2f} MB")

    print(f"Tokenizing with `{args.tokenizer}` -> {out_dir} ...")
    meta = prepare_binary_dataset(
        input_path=raw_path,
        out_dir=out_dir,
        tokenizer_name=args.tokenizer,
        val_frac=args.val_frac,
        max_chars=args.max_chars,
    )
    print(
        f"Done! total={meta['total_tokens']:,} tokens "
        f"(train={meta['train_tokens']:,}, val={meta['val_tokens']:,}, "
        f"vocab={meta['vocab_size']:,}, dtype={meta['dtype']})"
    )


if __name__ == "__main__":
    main()
