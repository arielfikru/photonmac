"""Lightweight byte-level tokenizer & corpus loader for photon-lm-mlx experiments."""

from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import mlx.core as mx
import numpy as np


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (vocab_size = 256)."""

    vocab_size: int = 256

    @staticmethod
    def encode(text: str) -> List[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids: List[int]) -> str:
        return bytes([int(i) % 256 for i in ids]).decode("utf-8", errors="replace")


def load_text_corpus(
    data_path: Optional[str] = None,
    max_bytes: int = 1_500_000,
) -> np.ndarray:
    """Load UTF-8 bytes from a file/directory, or fall back to repository sources / synthetic text.

    Args:
        data_path: Optional path to a text file or directory of `.txt`/`.md`/`.py` files.
        max_bytes: Maximum number of bytes to load.
    """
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
        # Default: read this repository's own source/docs for zero-download smoke training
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
        # Repeat collected text or fallback structured corpus to ensure enough training sequences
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

    joined = b"".join(chunks)[:max_bytes]
    return np.frombuffer(joined, dtype=np.uint8).astype(np.int32)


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
