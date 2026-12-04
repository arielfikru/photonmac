"""Non-text modality benchmarks on Apple Silicon (MLX):
  1. Continuous Multivariate Time-Series: PHOTONTimeSeries vs VanillaTimeSeries
  2. Multi-Codebook Audio Codec (RVQ): PHOTONAudioCodec real-time synthesis & KV cache
"""

import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from photonmac import (
    AudioCodecConfig,
    PHOTONAudioCodec,
    PHOTONTimeSeries,
    TimeSeriesConfig,
    VanillaConfig,
    VanillaTimeSeries,
    count_parameters,
)


def make_multiscale_timeseries(batch_size: int, seq_len: int, num_channels: int = 4, seed: int = 0) -> mx.array:
    """Synthetic multi-scale multivariate signals: fast cycles + slow drift + cross-channel coupling."""
    rng = np.random.default_rng(seed)
    t = np.arange(seq_len, dtype=np.float32)[None, :, None]  # [1, T, 1]
    phase = rng.uniform(0, 2 * np.pi, size=(batch_size, 1, num_channels)).astype(np.float32)
    f_fast = rng.uniform(0.15, 0.35, size=(batch_size, 1, num_channels)).astype(np.float32)
    f_slow = rng.uniform(0.015, 0.04, size=(batch_size, 1, num_channels)).astype(np.float32)
    amp = rng.uniform(0.6, 1.4, size=(batch_size, 1, num_channels)).astype(np.float32)

    base = amp * np.sin(f_fast * t + phase) + 0.5 * np.cos(f_slow * t + 0.5 * phase)
    # Cross-channel lag coupling: channel c partly follows shifted channel (c-1)
    coupled = base + 0.25 * np.roll(base, shift=1, axis=-1)
    noise = rng.normal(0.0, 0.03, size=coupled.shape).astype(np.float32)
    return mx.array(coupled + noise, dtype=mx.float32)


def make_synthetic_audio_rvq(batch_size: int, seq_len: int, num_codebooks: int = 4, vocab: int = 512, seed: int = 0) -> mx.array:
    """Hierarchical multi-codebook RVQ audio stream:
      - Codebook 0: coarse pitch/melody changing every 16 frames (super-chunk)
      - Codebook 1: phrase/envelope changing every 4 frames (chunk)
      - Codebooks 2..Q-1: fine acoustic detail coupled to codebooks 0 & 1
    """
    rng = np.random.default_rng(seed)
    codes = np.zeros((batch_size, seq_len, num_codebooks), dtype=np.int32)
    for b in range(batch_size):
        # Coarse melody progression (changes every 16 frames)
        n_sc = seq_len // 16
        c0_start = int(rng.integers(0, vocab))
        step0 = int(rng.integers(3, 19))
        for sc in range(n_sc):
            val0 = (c0_start + sc * step0) % vocab
            codes[b, sc * 16 : (sc + 1) * 16, 0] = val0
            for ch in range(4):
                val1 = (val0 * 3 + ch * 11) % vocab
                sl = slice(sc * 16 + ch * 4, sc * 16 + (ch + 1) * 4)
                codes[b, sl, 1] = val1
                for j in range(4):
                    idx = sc * 16 + ch * 4 + j
                    codes[b, idx, 2] = (val1 + j * 7) % vocab
                    if num_codebooks > 3:
                        codes[b, idx, 3] = (val0 + val1 + j * 13) % vocab
    return mx.array(codes, dtype=mx.int32)


def run_timeseries_benchmark(steps: int = 250):
    print("\n============================================================")
    print("1. CONTINUOUS MULTIVARIATE TIME-SERIES (K=4 channels, M5)")
    print("============================================================")
    mx.random.seed(42)
    p_cfg = TimeSeriesConfig(
        num_channels=4,
        dims=(128, 192, 256),
        chunk_sizes=(4, 4),          # 16x compression
        converter_lengths=(2, 2),
        encoder_layers=(2, 4),
        decoder_layers=(2, 2),
        num_heads=(4, 6, 8),
        num_kv_heads=(2, 2, 4),
        rec_loss_weight=0.2,
    )
    v_cfg = VanillaConfig(
        vocab_size=0, dim=256, num_layers=6, num_heads=8, num_kv_heads=2
    )

    photon = PHOTONTimeSeries(p_cfg)
    vanilla = VanillaTimeSeries(v_cfg, num_channels=4)

    val_series = make_multiscale_timeseries(16, 256, num_channels=4, seed=999)
    hist_val = val_series[:, :192, :]
    fut_val = val_series[:, 192:, :]  # 64-step forecast horizon

    results = []
    for name, model in [("PHOTONTimeSeries (16x)", photon), ("VanillaTimeSeries", vanilla)]:
        opt = optim.AdamW(learning_rate=optim.cosine_decay(1.5e-3, steps, end=1.5e-4), weight_decay=1e-3)
        opt.init(model.trainable_parameters())
        lg = nn.value_and_grad(model, lambda m, b: m.compute_loss(b))
        state = [model.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def train_step(batch):
            (loss, met), grads = lg(model, batch)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(model, grads)
            return loss, met

        # Warmup
        wl, _ = train_step(make_multiscale_timeseries(16, 256, 4, seed=0))
        mx.eval(state, wl)

        t0 = time.perf_counter()
        for s in range(1, steps + 1):
            batch = make_multiscale_timeseries(16, 256, 4, seed=s)
            l, _ = train_step(batch)
            mx.eval(state, l)
        train_dt = time.perf_counter() - t0
        train_sps = (steps * 16 * 256) / train_dt

        _, val_met = model.compute_loss(val_series)
        val_mse = float(val_met["mse_loss"].item())

        # 64-step autoregressive rollout MSE
        if isinstance(model, PHOTONTimeSeries):
            pred_fut = model.forecast_recursive(hist_val, horizon=64)
        else:
            pred_fut = model.forecast(hist_val, horizon=64)
        mx.eval(pred_fut)
        rollout_mse = float(mx.mean((pred_fut - fut_val) ** 2).item())

        # Long-context forecasting throughput & KV memory (B=16, ctx=2048, horizon=64)
        long_hist = make_multiscale_timeseries(16, 2048, 4, seed=77)
        mx.eval(long_hist)
        # Warmup
        if isinstance(model, PHOTONTimeSeries):
            w = model.forecast_recursive(long_hist, horizon=16)
        else:
            w = model.forecast(long_hist, horizon=4)
        mx.eval(w)

        t_f = time.perf_counter()
        if isinstance(model, PHOTONTimeSeries):
            _, stats = model.forecast_recursive(long_hist, horizon=64, return_cache_stats=True)
        else:
            _, stats = model.forecast(long_hist, horizon=64, return_cache_stats=True)
        mx.eval(stats["kv_cache_bytes"])
        dt_f = time.perf_counter() - t_f
        forecast_sps = (16 * 64) / dt_f
        kv_mb = stats["kv_cache_bytes"] / (1024 * 1024)

        results.append(
            (name, count_parameters(model), val_mse, rollout_mse, train_sps, forecast_sps, kv_mb)
        )

    print(
        f"{'Model':<24} | {'Params':>6} | {'1-Step MSE':>10} | {'64-Step MSE':>11} | "
        f"{'Train stp/s':>11} | {'Fcst stp/s':>10} | {'KV (B16,2K)':>11}"
    )
    print("-" * 100)
    for name, n_p, vmse, rmse, tsps, fsps, kv in results:
        print(
            f"{name:<24} | {n_p/1e6:5.2f}M | {vmse:10.5f} | {rmse:11.5f} | "
            f"{tsps:11,.0f} | {fsps:10,.1f} | {kv:9.2f}MB"
        )
    sp = results[0][5] / max(results[1][5], 1e-9)
    kvr = results[1][6] / max(results[0][6], 1e-9)
    print(f"-> PHOTONTimeSeries forecast speedup: {sp:.2f}x | KV compression: {kvr:.1f}x")


def run_audio_codec_benchmark(steps: int = 200):
    print("\n============================================================")
    print("2. MULTI-CODEBOOK AUDIO CODEC (Q=4 RVQ, V=512, 50Hz, M5)")
    print("============================================================")
    mx.random.seed(42)
    cfg = AudioCodecConfig(
        num_codebooks=4,
        codebook_size=512,
        vocab_size=512,
        dims=(128, 192, 256),
        chunk_sizes=(4, 4),          # 16 frames = 320ms per coarsest latent at 50Hz!
        converter_lengths=(2, 2),
        encoder_layers=(2, 4),
        decoder_layers=(2, 2),
        num_heads=(4, 6, 8),
        num_kv_heads=(2, 2, 4),
        rec_loss_weight=0.2,
    )
    model = PHOTONAudioCodec(cfg)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(1.5e-3, steps, end=1.5e-4), weight_decay=1e-2)
    opt.init(model.trainable_parameters())
    lg = nn.value_and_grad(model, lambda m, b: m.compute_loss(b))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(batch):
        (loss, met), grads = lg(model, batch)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(model, grads)
        return loss, met

    wl, _ = train_step(make_synthetic_audio_rvq(16, 128, 4, 512, seed=0))
    mx.eval(state, wl)

    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        b = make_synthetic_audio_rvq(16, 128, 4, 512, seed=s)
        l, _ = train_step(b)
        mx.eval(state, l)
    dt = time.perf_counter() - t0

    val_codes = make_synthetic_audio_rvq(8, 128, 4, 512, seed=999)
    logits = model(val_codes)
    preds = mx.argmax(logits[:, 1:, :, :], axis=-1)
    acc = float(mx.mean((preds == val_codes[:, 1:, :]).astype(mx.float32)).item())
    _, val_met = model.compute_loss(val_codes)
    val_ce = float(val_met["codec_loss"].item())

    # Benchmark synthesizing 256 frames (5.12s of 50Hz audio) given 2048 frames (41s) context!
    long_audio = make_synthetic_audio_rvq(1, 2048, 4, 512, seed=7)
    w = model.generate_recursive(long_audio, num_new_frames=16)
    mx.eval(w)

    t_g = time.perf_counter()
    out, stats = model.generate_recursive(long_audio, num_new_frames=256, return_cache_stats=True)
    mx.eval(out)
    dt_g = time.perf_counter() - t_g
    fps = 256 / dt_g
    rtf = fps / 50.0  # Real-time multiplier at 50 Hz audio codec frame rate
    kv_kb = stats["kv_cache_bytes"] / 1024

    print(
        f"PHOTONAudioCodec ({count_parameters(model)/1e6:.2f}M, Q=4, S=16x) | "
        f"Train: {(steps*16*128)/dt:,.0f} frames/s"
    )
    print(f"  Val Codec CE: {val_ce:.4f} | Next-Frame Multi-Codebook Acc: {acc * 100:.1f}%")
    print(
        f"  Synthesis (41s ctx -> +5.12s audio, B=1): {fps:,.1f} frames/s "
        f"({rtf:.1f}x real-time @ 50Hz) | KV cache: {kv_kb:.1f} KB (len={stats['coarsest_kv_len']})"
    )


if __name__ == "__main__":
    run_timeseries_benchmark(steps=250)
    run_audio_codec_benchmark(steps=200)
