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

| Batch (`B`) | Context (`Ctx`) | PHOTON `RecGen` (`mx.compile`) | Vanilla (tok/s) | Speedup | PHOTON KV | Vanilla KV | KV Compression | `(tok/s)/MB` Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 512 | **1,578.6** | 600.2 | **2.63×** | 0.11 MB | 2.25 MB | **21.3×** | **56.0×** |
| 1 | 2048 | **1,996.9** | 418.5 | **4.77×** | 0.39 MB | 8.25 MB | **21.3×** | **101.7×** |
| 1 | 4096 | **1,369.3** | 278.1 | **4.92×** | 0.76 MB | 16.25 MB | **21.3×** | **105.0×** |
| 8 | 2048 | **9,963.6** | 799.3 | **12.46×** | 3.09 MB | 65.97 MB | **21.3×** | **265.8×** |
| 16 | 2048 | **9,450.7** | 1,200.1 | **7.88×** | 6.19 MB | 131.94 MB | **21.3×** | **167.9×** |
| **16** | **4096** | **11,622.5** | **542.1** | **21.44×** | **12.19 MB** | **259.94 MB** | **21.3×** | **457.2×** |
| 32 | 2048 | **10,931.5** | 1,479.9 | **7.39×** | 12.38 MB | 263.88 MB | **21.3×** | **157.5×** |

*(Measured end-to-end including prompt prefill + 64 generated tokens via `scripts/benchmark_m5.py --dtype float16 --gen-tokens 64 --compile`.)*

### 2. Training Speed (`mx.compile`) & `L_rec` Drift Ablation

With `mx.compile` fused training steps (`scripts/train_compare.py`, `batch_size=16, seq_len=256`), PHOTON (11.03M) trains at **59,473 tok/s** vs **21,551 tok/s** for Vanilla (12.69M) on Apple M5 (**2.76× faster**).

Controlled ablation of recursive consistency weight $\alpha$ in $\mathcal{L} = \mathcal{L}_{\text{token}} + \alpha \mathcal{L}_{\text{rec}}$ (`scripts/eval_drift.py`, 128 generated tokens, `temperature=0.8`):

| $\alpha$ (`rec_loss_weight`) | Val Token Loss | Val $\mathcal{L}_{\text{rec}}$ | Level $L{-}1$ Latent CosSim | Level $L$ Latent CosSim | Distinct Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0` (no $\mathcal{L}_{\text{rec}}$) | 3.058 | 0.4744 | `0.6803` | `0.9644` | 57.6% |
| **`0.5`** | **3.024** | 0.3232 | **`0.9114`** | **`0.9997`** | 59.4% |
| `2.0` | 3.069 | 0.2849 | **`0.9999`** | **`1.0000`** | 55.7% |

Adding $\mathcal{L}_{\text{rec}}$ lifts RecGen's level-$(L{-}1)$ latent alignment from `0.680` to `0.911–0.9999` with no token-loss penalty at $\alpha=0.5$.

---

## Quickstart

```bash
git clone https://github.com/arielfikru/photonmac.git
cd photonmac

# Create environment (Python 3.10–3.12 recommended for MLX)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# 1. Verify strict causality (L=1, L=2, L=3), KV-cache parity, checkpoints, mx.compile, & drift
PYTHONPATH=src python -m pytest -v tests/

# 2. Benchmark compiled RecGen throughput & KV-cache memory on Apple Silicon
PYTHONPATH=src python scripts/benchmark_m5.py --dtype float16 --gen-tokens 64 --compile

# 3. Train PHOTON vs Vanilla with mx.compile & save safetensors checkpoints
PYTHONPATH=src python scripts/train_compare.py --data-path /path/to/corpus.txt --steps 500 --save-dir checkpoints/run1

# 4. Generate from a saved checkpoint via compiled RecGen or HierGen
PYTHONPATH=src python scripts/generate.py --checkpoint checkpoints/run1/photon --prompt "Hello" --mode recgen --compile

# 5. Run L_rec RecGen-vs-HierGen drift ablation
PYTHONPATH=src python scripts/eval_drift.py --steps 150 --num-super-chunks 8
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
- [x] **v0.2** — `mx.compile` fused training & `RecGen` decoding (`21.44×` at `B=16, ctx=4096`), `safetensors` checkpoint save/load, CLI generation (`scripts/generate.py`), optional `tiktoken` BPE tokenizer, and `L_rec` drift ablation (`scripts/eval_drift.py`).
- [ ] **v0.3** — FineWeb-Edu / TinyStories BPE pretraining recipe & long-horizon `RecGen` vs `HierGen` quality/perplexity evaluation.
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
