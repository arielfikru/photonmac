"""Binary memory-mapped token datasets & lightweight downloaders for photonmac."""

import json
import urllib.request
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import mlx.core as mx
import numpy as np

from .tokenizer import get_tokenizer

DATASET_URLS = {
    "tinystories": (
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
        "TinyStoriesV2-GPT4-valid.txt"
    ),
    "tinyshakespeare": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
        "tinyshakespeare/input.txt"
    ),
}


def download_file(url: str, dest: Union[str, Path]) -> Path:
    """Download a text dataset via stdlib urllib (no extra dependencies)."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path
    req = urllib.request.Request(url, headers={"User-Agent": "photonmac/0.3"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest_path.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    return dest_path


def prepare_binary_dataset(
    input_path: Union[str, Path],
    out_dir: Union[str, Path],
    tokenizer_name: str = "gpt2",
    val_frac: float = 0.05,
    max_chars: Optional[int] = None,
) -> dict:
    """Tokenize a UTF-8 text file into memory-mapped train.bin / val.bin + meta.json."""
    src = Path(input_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = get_tokenizer(tokenizer_name)
    text = src.read_text(encoding="utf-8", errors="replace")
    if max_chars is not None:
        text = text[:max_chars]

    # Tokenize in 1 MiB text chunks to keep peak memory small
    chunk_chars = 1_000_000
    token_chunks = []
    dtype = np.uint16 if tok.vocab_size <= 65535 else np.int32
    for start in range(0, len(text), chunk_chars):
        ids = tok.encode(text[start : start + chunk_chars])
        token_chunks.append(np.asarray(ids, dtype=dtype))

    all_tokens = np.concatenate(token_chunks) if token_chunks else np.zeros((0,), dtype=dtype)
    split = int(len(all_tokens) * (1.0 - val_frac))
    train_arr = all_tokens[:split]
    val_arr = all_tokens[split:]

    train_arr.tofile(out / "train.bin")
    val_arr.tofile(out / "val.bin")

    meta = {
        "tokenizer": tokenizer_name,
        "vocab_size": tok.vocab_size,
        "dtype": str(dtype.__name__),
        "total_tokens": int(len(all_tokens)),
        "train_tokens": int(len(train_arr)),
        "val_tokens": int(len(val_arr)),
        "source": str(src),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_binary_dataset(
    data_dir: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load pre-tokenized train.bin, val.bin, and meta.json via numpy memmap."""
    d = Path(data_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    dtype = np.dtype(meta["dtype"])
    train_arr = np.memmap(d / "train.bin", dtype=dtype, mode="r")
    val_arr = np.memmap(d / "val.bin", dtype=dtype, mode="r")
    return train_arr, val_arr, meta


def memmap_batch_iterator(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[mx.array]:
    """Infinite random-slice batch iterator over a 1D memmap token array."""
    rng = np.random.default_rng(seed)
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Dataset too small ({len(data)} tokens) for seq_len={seq_len}")
    while True:
        starts = rng.integers(0, max_start, size=batch_size)
        batch = np.stack([data[s : s + seq_len] for s in starts], axis=0).astype(np.int32)
        yield mx.array(batch, dtype=mx.int32)
