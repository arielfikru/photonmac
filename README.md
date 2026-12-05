# photonmac

Unofficial, from-scratch **Apple MLX** implementation of **PHOTON: Parallel Hierarchical Operation for Top-down Networks** ([arXiv:2512.20687](https://arxiv.org/abs/2512.20687)) — a general-purpose **hierarchical autoregressive sequence engine** for Apple Silicon (built for text LLMs, audio/speech codec tokens, multimodal/video streams, and long time-series).

> **Disclaimer:** Independent open-source research implementation built from the arXiv paper for Apple Silicon (MLX). Not affiliated with or endorsed by Fujitsu.

## Highlights (`v0.7.0` on Apple M5, 16 GB Unified Memory)

- **Direct Hugging Face → PHOTON Conversion (`SmolLM2-135M`, zero PyTorch):** Loads `Llama`/`SmolLM2`/`Qwen2` safetensors directly into MLX, transplants all 30 pretrained layers (`24` encoder + `6` decoder) + Top-128 KL distillation + Q4 quantization (`73.7 MB`): hits **`6.69×` speedup at `B=1`** (`165.2` vs `24.7 tok/s`), **`7.06×` at `B=8`** (`731.6` vs `103.6 tok/s`, `ctx=2048`), **`5.0×` smaller KV cache** (`74.2` vs `371.1 MB`), and closes the chunk-boundary gap to `0.10` nats in just 200 laptop steps.
- **ChronoPHOTON — 1M Tokens in 51.75 MB (`79.1×` KV Compression):** Combines PHOTON's `16×` sequence compression with ChronoKV's Pre-RoPE `4K2V` bit-packing (per-channel INT4 K, per-token INT2 V): **`1,048,576` tokens** take **`51.75 MB`** (`4,096 MB` flat LLaMA; `128 GB → 2.16 GB` at 8B geometry), with **`2.63 ms` $O(1)$ update** at Page 0 (`938×` faster than suffix recompute) and **`3,184 tok/s`** end-to-end 32K-context assembly + `RecGen`.
- **Text LM (`RecGen` + `mx.compile`):** Up to **`21.44×`** decode throughput speedup and **`21.3×`** smaller KV cache (**`457.2×`** tok/s per MB) at `B=16, ctx=4096`; **`2.76×`** faster training (`59.5k` vs `21.6k tok/s`).
- **Continuous Time-Series (`PHOTONTimeSeries`):** Beats a flat Transformer baseline by **`-27.6%`** on 64-step autoregressive rollout MSE while forecasting **`18.07×`** faster (`395k stp/s`) with **`12.0×`** smaller KV cache.
- **Multi-Codebook Audio Codec (`PHOTONAudioCodec`):** Synthesizes 4-codebook 50 Hz RVQ audio at **`58.2×` real-time** (`2,908 frames/s`) with only **`576 KB`** KV cache over 46 seconds of context (`94.5%` next-frame accuracy).
- **Verified Correctness:** `18/18` unit tests verifying strict causality across $L=1, 2, 3$ (text, time-series, audio), Llama & Qwen2 HF weight mapping, exact `uint4`/`uint2` bit-packing, $O(1)$ page update isolation, KV-cache parity, `safetensors` round-trip, `mx.compile`, `bfloat16` VJP, and 4-bit quantization.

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

### 3. TinyStories GPT-2 BPE Pretraining & Long-Horizon Diagnostics (`v0.3`)

Trained parameter-matched **~34M** models in native `bfloat16` + `mx.compile` on **TinyStoriesV2-GPT4** (`5.7M` GPT-2 BPE tokens, `600` steps × `batch_size=16` × `seq_len=256` = `2.46M` tokens seen, via `scripts/prepare_data.py` & `scripts/pretrain_bpe.py`):

| Model | Params | Train Speed | Val PPL @256 | Val PPL @512 | Val PPL @1024 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PHOTON (`C=4×4=16×`, $\alpha=0.5$)** | 34.21M | **19,062 tok/s** (`1.33×`) | 50.20 | 49.13 | **48.66** (improves) |
| **PHOTON (`C=2×2=4×`, $\alpha=0.1$)** | 33.62M | **20,309 tok/s** (`1.42×`) | 55.46 | 52.92 | **51.49** (improves) |
| **Vanilla LLaMA (8L)** | 31.89M | 14,295 tok/s | **22.32** | **22.94** | 25.09 (+12.4% worse) |

**Key empirical diagnostics from `scripts/eval_long_horizon.py` (256-token rollouts):**
1. **Context-length extrapolation:** Trained at `seq_len=256`, Vanilla degrades by `+12.4%` PPL at `1024`, while both PHOTON variants *improve* at `512` and `1024` because the coarsest encoder spans only `T / S` RoPE positions.
2. **Chunk-boundary bottleneck at low token budgets (2.46M tokens):** Per-position loss breakdown on `C=4×4` reveals interior positions (`pos % 4 == 2, 3`) already match Vanilla (`3.20–3.31` vs `3.10`), while chunk boundaries (`pos % 4 == 0`) spike to `5.78` (`PPL 324`), accounting for almost the entire PPL gap. Learning hierarchical cross-chunk semantics from scratch on 50K BPE requires substantially more tokens—directly motivating `v0.4` (distilling pretrained Transformers into PHOTON).
3. **The $\alpha$ drift vs. alignment trade-off:** Over 256 generated tokens (`temp=0.8`), low $\alpha=0.1$ (`C=2×2`) drifts heavily (`L CosSim: 0.71 → 0.31`, judge PPL `1808` vs `HierGen 391`), whereas $\alpha=0.5$ (`C=4×4`) keeps `RecGen` locked to `HierGen` across all 16 super-chunks (`L-1 CosSim: 0.86 → 0.84`, `L CosSim: 0.98 → 0.97`, judge PPL `119.3 → 98.9` with zero late-horizon degradation).

### 4. Transformer → PHOTON Conversion & 4-Bit MLX Quantization (`v0.4`)

Weight transplanting (embeddings + Transformer blocks + mean-pool chunker / identity converter warm-start) + **Top-128 Sparse KL & boundary-weighted distillation** (`scripts/distill_convert.py`, `400` steps × `batch_size=8` = `0.82M` tokens — **3× fewer tokens** than from-scratch PHOTON's `2.46M` tokens):

| Model (TinyStories GPT-2 BPE) | Disk Size | Val PPL | Boundary Loss (`pos%4==0`) | `B=1` `RecGen` (ctx 2048) | `B=16` `RecGen` (ctx 2048) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Teacher Vanilla (`BF16`, 31.89M) | 60.8 MB | 22.77 | 3.120 | -- | -- |
| From-Scratch PHOTON (`BF16`, 2.46M tok) | 65.3 MB | 50.20 | 5.781 (`PPL 324`) | -- | -- |
| **Converted PHOTON (`BF16`, 0.82M tok)** | 63.1 MB | **44.59** | **4.187** (`PPL 65.8`) | 914.7 tok/s | 4,032.1 tok/s |
| **Converted PHOTON (`Q4`, group 64)** | **17.8 MB** (`3.54×`) | **45.14** (`+0.55`) | **4.195** | **1,447.9 tok/s** (`1.58×`) | **9,682.9 tok/s** (`2.40×`) |

Transplanting + boundary-weighted Top-128 KL slashes chunk-boundary perplexity nearly **5×** (`324 → 65.8`) using 3× fewer tokens, and native 4-bit MLX quantization cuts checkpoint size by `3.54×` while accelerating `RecGen` by `1.58×–2.40×` with only `+0.55` PPL cost.

### 5. Non-Text Modalities: Continuous Time-Series & Multi-Codebook Audio Codec (`v0.5`)

Demonstrating PHOTON as a general-purpose hierarchical sequence engine beyond text (`scripts/bench_modalities.py` on Apple M5):

**A. Continuous Multivariate Time-Series (`K=4` channels, multi-scale signals + cross-channel coupling):**

| Model | Params | 1-Step MSE | 64-Step Rollout MSE | Train (steps/s) | Forecast (`B=16, ctx=2048`) | KV Cache |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PHOTONTimeSeries (`16×`)** | 5.36M | 0.16522 | **0.76130** (`-27.6%`) | **101,310** (`2.97×`) | **395,487.7 stp/s** (**18.07×**) | **8.25 MB** (**12.0×**) |
| **VanillaTimeSeries** | 4.23M | **0.01060** | 1.05188 | 34,078 | 21,889.4 stp/s | 98.95 MB |

*(Vanilla wins 1-step teacher-forced MSE, but compounds error over 64-step autoregressive rollouts; PHOTON's hierarchical latent stream beats Vanilla on 64-step MSE while forecasting `18.07×` faster with `12×` smaller KV cache.)*

**B. Multi-Codebook RVQ Audio Codec (`Q=4` codebooks, `V=512`, 50 Hz EnCodec/Mimi style):**
* **PHOTONAudioCodec (`5.89M, S=16×`):** Trains at **`61,263 frames/s`**, achieves **`94.5%`** next-frame multi-codebook accuracy (`CE 0.3209`), and synthesizes at **`2,907.8 frames/s` (`58.2×` real-time @ 50 Hz)** with only **`576 KB`** KV cache over 46 seconds (`2,304` frames) of audio context.

### 6. ChronoPHOTON — 1M-Token Context in 51.75 MB (`v0.6`)

Integrating [ChronoKV](https://github.com/arielfikru/chronokv-research) Pre-RoPE `4K2V` bit-packing (per-channel INT4 Keys + per-token INT2 Values) with PHOTON's `16×` coarsest latent stream (`src/photonmac/chrono_kv.py`, `scripts/demo_1m_context.py`, `1,024` pages × `1,024` tokens = **`1,048,576` tokens** live on Apple M5 16 GB):

| Metric (`1,048,576` tokens, 11M PHOTON `L=2, S=16×`) | Result | Comparison |
| :--- | :---: | :--- |
| **1M-Token Packed `4K2V` KV RAM** | **`51.75 MB`** | **`79.1×`** smaller than flat 8L LLaMA (`4,096 MB`) / **`59.4×`** pure (`16×` seq × `3.71×` bit) |
| **8B-Class Projection (`32L/8KV/128D` @ 1M tok)** | **`2.16 GB`** | vs **`128.0 GB`** flat BF16 (fits inside 16 GB MacBook RAM!) |
| **Page Ingest Throughput** | **`424,405 tok/s`** | `2.41 ms` per 1,024-token page |
| **$O(1)$ In-Place Update (Page `0` of `1,024`)** | **`2.63 ms`** | **`938×`** faster than linear suffix recompute (`2,470.7 ms`), `0.0` drift on 1,023 other pages |
| **Unpack `4K2V` + Dynamic RoPE (`32` pages = `32K` tok)** | **`3.82 ms`** | End-to-end assemble + compiled `RecGen` (64 tok): **`3,184.0 tok/s`** (`20.1 ms`, `6.02 MB` active KV) |

### 7. Direct Hugging Face → PHOTON Conversion (`SmolLM2-135M-Instruct`, `v0.7`)

Zero-PyTorch adapter (`src/photonmac/hf_adapter.py`, `scripts/convert_hf.py`) loading `HuggingFaceTB/SmolLM2-135M-Instruct` (`134.52M` params, `30` layers, `vocab=49,152`) directly from Hugging Face `safetensors`, transplanting layers `0..23 → encoder` and `24..29 → decoder` (`L=1, C=4`), and running a 3-minute `200`-step (`204K` token) Top-128 KL conversion smoke run on Apple M5 (`ctx=2048`):

| Model (`ctx=2048`, `gen=64`) | Disk Size | Val PPL (200 steps) | Boundary Loss (`pos%4==0`) | `B=1` tok/s | `B=8` tok/s | `B=8` KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HF Teacher `SmolLM2-135M` (`BF16`)** | ~257 MB | 8.93 | 2.184 | 24.7 | 103.6 | 371.1 MB |
| **Converted PHOTON (`BF16`, `4×`)** | 261.7 MB | 63.07 | 4.206 (`+0.10` vs interior) | **165.2** (**6.69×**) | **310.0** (`2.99×`) | **74.2 MB** (**5.0×**) |
| **Converted PHOTON (`Q4`, `4×`)** | **73.7 MB** (`3.5×`) | 81.86 | 4.448 | **106.0** (`4.29×`) | **731.6** (**7.06×**) | **74.2 MB** (**5.0×**) |

*(Note: 200 steps = only `204K` distillation tokens (~3 min on a laptop) already closes the chunk-boundary gap from `+2.5` nats down to `0.10` nats (`4.206` vs `4.104` interior) and demonstrates `6.7×–7.1×` speedups; closing the full `8.93` teacher PPL gap requires multi-million-token distillation.)*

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

# 6. Prepare TinyStories GPT-2 BPE dataset, pretrain ~34M models in bf16, & run long-horizon eval
uv pip install -e ".[dev,bpe]"
PYTHONPATH=src python scripts/prepare_data.py --dataset tinystories --tokenizer gpt2
PYTHONPATH=src python scripts/pretrain_bpe.py --data-dir data/tinystories_gpt2 --steps 600 --dtype bfloat16
PYTHONPATH=src python scripts/eval_long_horizon.py \
  --photon-ckpt checkpoints/tinystories_bpe/photon \
  --vanilla-ckpt checkpoints/tinystories_bpe/vanilla \
  --data-dir data/tinystories_gpt2

# 7. Convert pretrained Vanilla -> PHOTON via Top-128 KL distillation + 4-bit MLX quantization
PYTHONPATH=src python scripts/distill_convert.py \
  --teacher-ckpt checkpoints/tinystories_bpe/vanilla \
  --data-dir data/tinystories_gpt2 \
  --chunk-sizes 4 --converter-lens 4 --steps 400 --quant-bits 4

# 8. Run non-text modality benchmarks (Continuous Time-Series & Multi-Codebook Audio Codec)
PYTHONPATH=src python scripts/bench_modalities.py

# 9. Run the live 1-Million-Token ChronoPHOTON demo (4K2V Pre-RoPE + O(1) page update + RecGen)
PYTHONPATH=src python scripts/demo_1m_context.py --num-pages 1024 --page-tokens 1024

# 10. Convert a real Hugging Face model (SmolLM2-135M / Qwen2.5-0.5B) -> PHOTON + 4-bit MLX
uv pip install -e ".[dev,hf]"
PYTHONPATH=src python scripts/convert_hf.py \
  --hf-model HuggingFaceTB/SmolLM2-135M-Instruct --steps 200 --quant-bits 4
```

## Minimal Usage

### Text / Discrete Tokens (`PHOTONModel` + 4-Bit Quantization)
```python
import mlx.core as mx
from photonmac import PHOTONConfig, PHOTONModel, quantize_model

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
    tokens[:, :32], num_new_tokens=32, temperature=0.0, compile_step=True, return_cache_stats=True
)

# Native 4-bit MLX quantization + safetensors checkpoint
quantize_model(model, bits=4, group_size=64)
model.save_pretrained("checkpoints/my_photon_q4")
reloaded = PHOTONModel.from_pretrained("checkpoints/my_photon_q4")
```

### Continuous Time-Series & Multi-Codebook Audio Codec
```python
import mlx.core as mx
from photonmac import AudioCodecConfig, PHOTONAudioCodec, PHOTONTimeSeries, TimeSeriesConfig

# 1. Multivariate continuous time-series [B, T, K]
ts_model = PHOTONTimeSeries(TimeSeriesConfig(num_channels=4, dims=(128, 192, 256), chunk_sizes=(4, 4)))
history = mx.random.normal((2, 64, 4))
forecast, ts_stats = ts_model.forecast_recursive(history, horizon=32, return_cache_stats=True)

# 2. Multi-codebook RVQ audio codec [B, T, Q]
audio_model = PHOTONAudioCodec(AudioCodecConfig(num_codebooks=4, codebook_size=512, dims=(128, 192, 256), chunk_sizes=(4, 4)))
prompt_frames = mx.random.randint(0, 512, (1, 64, 4))
synth, audio_stats = audio_model.generate_recursive(prompt_frames, num_new_frames=64, return_cache_stats=True)
```

## Repository Layout

```text
photonmac/
├── src/photonmac/
│   ├── config.py       # PHOTONConfig & VanillaConfig
│   ├── layers.py       # GQA CausalSelfAttention (RoPE, KV cache, bf16 short-seq VJP), SwiGLU
│   ├── photon.py       # ContextChunker, ContextConverter, PHOTONModel (RecGen, HierGen, drift)
│   ├── baseline.py     # Parameter-matched VanillaTransformer
│   ├── convert.py      # Weight transplanting & Top-K Sparse KL + boundary-weighted distillation
│   ├── hf_adapter.py   # Zero-PyTorch Hugging Face Llama / SmolLM2 / Qwen2 safetensors loader
│   ├── checkpoint.py   # safetensors save/load + native 4-bit/8-bit MLX quantization
│   ├── chrono_kv.py    # ChronoPHOTON: Pre-RoPE 4K2V bit-packed paged KV & O(1) update_page
│   ├── modalities.py   # PHOTONTimeSeries, VanillaTimeSeries, & PHOTONAudioCodec
│   ├── tokenizer.py    # ByteTokenizer + optional TiktokenBPE
│   └── datasets.py     # TinyStories / TinyShakespeare downloader & uint16 memmap loader
├── scripts/            # benchmark_m5, train_compare, generate, eval_drift, prepare_data,
│                       # pretrain_bpe, eval_long_horizon, distill_convert, bench_modalities,
│                       # demo_1m_context, convert_hf
└── tests/              # 18 unit tests (causality, HF mapping, 4K2V packing, O(1) updates, Q4, modalities)
```

---

## Roadmap

- [x] **v0.1** — Multi-level ($L \ge 1$) PHOTON architecture in pure MLX, strict causality tests (`L=1, 2, 3`), `RecGen` & `HierGen`, parameter-matched Vanilla baseline, Apple M5 benchmark suite.
- [x] **v0.2** — `mx.compile` fused training & `RecGen` decoding (`21.44×` at `B=16, ctx=4096`), `safetensors` checkpoint save/load, CLI generation (`scripts/generate.py`), optional `tiktoken` BPE tokenizer, and `L_rec` drift ablation (`scripts/eval_drift.py`).
- [x] **v0.3** — TinyStories GPT-2 BPE binary memmap pipeline (`scripts/prepare_data.py`), native `bfloat16` pretraining (`scripts/pretrain_bpe.py`), and long-horizon `RecGen` vs `HierGen` extrapolation/drift evaluation (`scripts/eval_long_horizon.py`).
- [x] **v0.4** — Experimental **Transformer → PHOTON conversion pipeline** (`src/photonmac/convert.py`, `scripts/distill_convert.py`: weight transplant + Top-128 KL & boundary-weighted distillation) + native **4-bit/8-bit MLX quantization** with automatic `safetensors` checkpoint reload.
- [x] **v0.5** — Non-text sequence modalities (`src/photonmac/modalities.py`, `scripts/bench_modalities.py`): `PHOTONTimeSeries` (`18.07×` faster & `-27.6%` 64-step rollout MSE vs Vanilla) and `PHOTONAudioCodec` (`58.2×` real-time @ 50 Hz RVQ synthesis with `576 KB` KV cache).
- [x] **v0.6** — **ChronoPHOTON (`PHOTON × ChronoKV`)** (`src/photonmac/chrono_kv.py`, `scripts/demo_1m_context.py`): Pre-RoPE `4K2V` bit-packed coarsest paged KV, $O(1)$ `update_page`, dynamic target-position RoPE, and live **1,048,576-token** demo in **`51.75 MB`** (`79.1×` compression) on Apple M5 16 GB.
- [x] **v0.7** — Direct zero-PyTorch **Hugging Face adapter (`Llama`/`SmolLM2`/`Qwen2`)** (`src/photonmac/hf_adapter.py`, `scripts/convert_hf.py`): converts `SmolLM2-135M-Instruct` into `73.7 MB` Q4 PHOTON (`6.69×` at `B=1`, `7.06×` at `B=8`, `5.0×` smaller KV cache).
- [ ] **v0.8+** — Long-horizon GPU distillation of `SmolLM2-135M` / `Qwen2.5-0.5B` (public HF checkpoints), `chronokv-server` Apple Silicon backend plugin, and autoregressive visual VQ-VAE tokenization.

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
