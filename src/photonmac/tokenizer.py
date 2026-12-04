"""Tokenizer abstractions for photonmac: zero-dependency ByteTokenizer + optional BPE."""

from typing import List, Protocol, runtime_checkable


@runtime_checkable
class Tokenizer(Protocol):
    vocab_size: int
    name: str

    def encode(self, text: str) -> List[int]: ...
    def decode(self, ids: List[int]) -> str: ...


class ByteTokenizer:
    """Zero-dependency UTF-8 byte-level tokenizer (vocab_size = 256)."""

    vocab_size: int = 256
    name: str = "byte"

    @staticmethod
    def encode(text: str) -> List[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids: List[int]) -> str:
        return bytes([int(i) % 256 for i in ids]).decode("utf-8", errors="replace")


class TiktokenBPE:
    """Optional BPE tokenizer backed by `tiktoken` (e.g. gpt2 / cl100k_base)."""

    def __init__(self, encoding_name: str = "gpt2") -> None:
        try:
            import tiktoken
        except ImportError as exc:
            raise ImportError(
                "tiktoken is required for BPE tokenization. Install with: "
                "`pip install tiktoken` or `pip install -e '.[bpe]'`"
            ) from exc
        self._enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self._enc.n_vocab
        self.name = f"bpe:{encoding_name}"

    def encode(self, text: str) -> List[int]:
        return self._enc.encode_ordinary(text)

    def decode(self, ids: List[int]) -> str:
        return self._enc.decode([int(i) for i in ids])


def get_tokenizer(name: str = "byte") -> Tokenizer:
    """Create a tokenizer by name: 'byte', 'gpt2', 'r50k_base', 'cl100k_base', 'o200k_base'."""
    if name == "byte":
        return ByteTokenizer()
    return TiktokenBPE(encoding_name=name)
