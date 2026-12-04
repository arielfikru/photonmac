"""Corpus loading and batching utilities supporting byte-level and BPE tokenizers."""

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .tokenizer import ByteTokenizer, Tokenizer, get_tokenizer


def _read_raw_text(data_path: Optional[str] = None, max_bytes: int = 1_500_000) -> bytes:
    chunks: List[bytes] = []
    total = 0

    if data_path is not None:
        target = Path(data_path)
        if not target.exists():
            raise FileNotFoundError(f"data_path does not exist: {data_path}")
        if target.is_file():
            raw = target.read_bytes()[:max_bytes]
            chunks.append(raw)
            total += len(raw)
        else:
            for ext in ("*.txt", "*.md", "*.py"):
                for path in sorted(target.rglob(ext)):
                    if ".venv" in path.parts or ".git" in path.parts:
                        continue
                    try:
                        raw = path.read_bytes()
                    except OSError:
                        continue
                    chunks.append(raw + b"\n\n")
                    total += len(raw) + 2
                    if total >= max_bytes:
                        break
                if total >= max_bytes:
                    break
    else:
        repo_root = Path(__file__).resolve().parents[2]
        for ext in ("*.py", "*.md"):
            for path in sorted(repo_root.rglob(ext)):
                if ".venv" in path.parts or ".git" in path.parts:
                    continue
                try:
                    raw = path.read_bytes()
                except OSError:
                    continue
                chunks.append(raw + b"\n\n")
                total += len(raw) + 2
                if total >= max_bytes:
                    break
            if total >= max_bytes:
                break

    if total < 65_536:
        if chunks:
            base = b"".join(chunks)
            reps = (131_072 // max(len(base), 1)) + 1
            chunks = [base * reps]
        else:
            paragraph = (
                b"PHOTON replaces horizontal token-by-token scanning with vertical "
                b"multi-resolution hierarchical context access. Bottom-up encoders "
                b"compress chunks into coarse latent states, while top-down decoders "
                b"reconstruct fine-grained tokens in parallel with bounded local attention.\n"
            )
            chunks.append(paragraph * 600)

    return b"".join(chunks)[:max_bytes]


def load_text_corpus(
    data_path: Optional[str] = None,
    max_bytes: int = 1_500_000,
    tokenizer: Optional[Tokenizer] = None,
) -> np.ndarray:
    """Load and tokenize a text file or directory into a 1D int32 numpy array."""
    raw = _read_raw_text(data_path=data_path, max_bytes=max_bytes)
    if tokenizer is None or isinstance(tokenizer, ByteTokenizer):
        return np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    text = raw.decode("utf-8", errors="replace")
    return np.asarray(tokenizer.encode(text), dtype=np.int32)


def make_train_val_split(
    data: np.ndarray, val_frac: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    split = int(len(data) * (1.0 - val_frac))
    return data[:split], data[split:]


def batch_iterator(
    data: np.ndarray,
    batch_size: int,
    seq_len: int,
    seed: int = 42,
) -> Iterator[mx.array]:
    rng = np.random.default_rng(seed)
    max_start = len(data) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Corpus too small ({len(data)}) for seq_len={seq_len}")
    while True:
        starts = rng.integers(0, max_start, size=batch_size)
        batch = np.stack([data[s : s + seq_len] for s in starts], axis=0)
        yield mx.array(batch, dtype=mx.int32)


__all__ = [
    "ByteTokenizer",
    "Tokenizer",
    "batch_iterator",
    "get_tokenizer",
    "load_text_corpus",
    "make_train_val_split",
]
