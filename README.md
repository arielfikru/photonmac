# photonmac

Unofficial, from-scratch **Apple MLX** implementation of **PHOTON: Parallel Hierarchical Operation for Top-down Networks** ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — a general-purpose **hierarchical autoregressive sequence engine** for Apple Silicon (built for text LLMs, audio/speech codec tokens, multimodal/video streams, and long time-series).

> **Disclaimer:** Independent open-source research implementation built from the arXiv paper for Apple Silicon (MLX). Not affiliated with or endorsed by Fujitsu.

---

## Why PHOTON?

Standard Transformers operate as flat, horizontal token-by-token scanners whose KV-cache grows linearly with sequence length $T$, making long-context and multi-query decoding heavily memory-bandwidth bound.

PHOTON replaces horizontal scanning with **vertical, multi-resolution hierarchical context access**:

```text
Bottom-Up Hierarchical Encoder (l = 1..L):
  Tokens x (T) -> Embed X^(0)
    -> [ContextChunker C^(1) -> Causal Encoder F^(1)] -> X^(1)  (length T / C_1)
    -> [ContextChunker C^(2) -> Causal Encoder F^(2)] -> X^(2)  (length T / (C_1 * C_2))

Top-Down Hierarchical Decoder (l = L..1):
  X^(L) (shifted by learned X_hat_0^(L))
    -> ContextConverter U^(L) -> Chunk-Local Causal Decoder G^(L) -> X_hat^(L-1)
    -> ...
    -> ContextConverter U^(1) -> Chunk-Local Causal Decoder G^(1) -> Token Logits

Training Objective:
  L_PHOTON = L_token + alpha * L_rec(X_hat^(l-1), sg(X^(l-1)))

Inference Modes:
  1. RecGen (`generate_recursive`): retains ONLY the coarsest level-L KV cache
     (length T / prod(C_l)), updates only the coarsest stream, and decodes all
     lower chunks in parallel with strictly bounded local attention.
  2. HierGen (`generate_hierarchical`): re-encodes generated super-chunks bottom-up
     for exact teacher-forced distribution alignment.
```

---

## Benchmarks on Apple M5 (16 GB Unified Memory)

Comparing an **11.03M-parameter PHOTON** (`L=2, C=4×4 = 16×` sequence compression, `dims=(192, 256, 384)`) against a parameter-matched **12.69M-parameter Vanilla LLaMA-style Transformer** (`8` layers, `dim=384`, GQA `6/2`).

### 1. Inference Throughput & KV-Cache Footprint (`float16`, `gen_tokens=64`)

| Batch (`B`) | Context (`Ctx`) | PHOTON `RecGen` (tok/s) | Vanilla (tok/s) | Speedup | PHOTON KV | Vanilla KV | KV Compression | `(tok/s)/MB` Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 512 | **2,655.7** | 343.6 | **7.73×** | 0.11 MB | 2.25 MB | **21.3×** | **164.6×** |
| 1 | 2048 | **3,648.8** | 399.2 | **9.14×** | 0.39 MB | 8.25 MB | **21.3×** | **194.9×** |
| 1 | 4096 | **917.9** | 258.5 | **3.55×** | 0.76 MB | 16.25 MB | **21.3×** | **75.7×** |
| 8 | 2048 | **7,411.1** | 723.2 | **10.25×** | 3.09 MB | 65.97 MB | **21.3×** | **218.5×** |
| 16 | 2048 | **11,002.8** | 1,220.6 | **9.01×** | 6.19 MB | 131.94 MB | **21.3×** | **192.2×** |
| **16** | **4096** | **7,138.3** | **461.2** | **15.48×** | **12.19 MB** | **259.94 MB** | **21.3×** | **330.1×** |
| 32 | 2048 | **14,213.5** | 1,662.5 | **8.55×** | 12.38 MB | 263.88 MB | **21.3×** | **182.3×** |

*(Measured end-to-end including prompt prefill + 64 generated tokens via `scripts/benchmark_m5.py`. Note: `RecGen` uses uncompiled Python loops in v0.1; `mx.compile` will push throughput further.)*

### 2. From-Scratch Training Sanity Check (`200` steps, byte-level `1.5 MB` corpus, `seq_len=256`, `batch_size=16`)

| Model | Params | Val Token Loss | Val PPL | Avg Train Speed | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PHOTON (`L=2, C=4×4`)** | 11.03M | **2.7039** | **14.94** | **37,967 tok/s** (**2.46×**) | **21.6s** |
| **Vanilla Transformer** | 12.69M | 2.9026 | 18.22 | 15,404 tok/s | 53.2s |

*(Evaluated identically on `tokens[:, 1:]` for apples-to-apples next-token cross-entropy; full long-horizon pretraining benchmarks on BPE/FineWeb-Edu are on the roadmap.)*

---

## Quickstart

```bash
git clone https://github.com/arielfikru/photonmac.git
cd photonmac

# Create environment (Python 3.10–3.12 recommended for MLX)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# 1. Verify strict causality (L=1, L=2, L=3), KV-cache parity, RecGen/HierGen, & gradients
PYTHONPATH=src pytest -v tests/

# 2. Benchmark throughput & KV-cache memory on Apple Silicon
PYTHONPATH=src python scripts/benchmark_m5.py --dtype float16 --gen-tokens 64

# 3. Train PHOTON vs Vanilla Transformer on your own text file or folder
PYTHONPATH=src python scripts/train_compare.py --data-path /path/to/corpus.txt --steps 500
```

## Minimal Usage

```python
import mlx.core as mx
from photonmac import PHOTONConfig, PHOTONModel

cfg = PHOTONConfig(
    vocab_size=256,
    dims=(192, 256, 384),
    chunk_sizes=(4, 4),        # 16x coarsest-level compression
    converter_lengths=(2, 2),
    encoder_layers=(2, 4),
    decoder_layers=(2, 2),
    num_heads=(6, 8, 8),
    num_kv_heads=(2, 2, 4),
)
model = PHOTONModel(cfg)

tokens = mx.random.randint(0, 256, (2, 64))
loss, metrics = model.compute_loss(tokens)

# Recursive Generation (RecGen): retains only level-L KV cache
out, stats = model.generate_recursive(
    tokens[:, :32], num_new_tokens=32, temperature=0.7, return_cache_stats=True
)
print(out.shape, stats)
```

---

## Roadmap

- [x] **v0.1** — Multi-level ($L \ge 1$) PHOTON architecture in pure MLX, strict causality tests (`L=1, 2, 3`), `RecGen` & `HierGen`, parameter-matched Vanilla baseline, Apple M5 benchmark suite.
- [ ] **v0.2** — `mx.compile` compiled training & `RecGen` decoding steps + checkpoint save/load (`safetensors`).
- [ ] **v0.3** — BPE tokenizer + FineWeb-Edu / TinyStories training recipe & long-horizon `RecGen` vs `HierGen` quality/drift evaluation.
- [ ] **v0.4** — Experimental **Transformer → PHOTON distillation/conversion pipeline** (adapting small open-weight models like Qwen-0.5B/1.5B into PHOTON + 4-bit MLX quantization).
- [ ] **v0.5** — Non-text sequence modalities (audio codec tokens, multimodal streams, & long-horizon time-series).

---

## Citation

If you reference the PHOTON architecture, please cite the original authors:

```bibtex
@article{ichikawa2025photon,
  title   = {PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation},
  author  = {Ichikawa, Yuma and Takagi, Naoya and Nakagawa, Takumi and Kanazawa, Yuzi and Sakai, Akira},
  journal = {arXiv preprint arXiv:2512.20687},
  year    = {2025}
}
```

## License

MIT License — see [LICENSE](LICENSE).
