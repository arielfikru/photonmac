"""Unit tests for non-text PHOTON modalities: continuous time-series & multi-codebook audio."""

import mlx.core as mx
import mlx.nn as nn

from photonmac import (
    AudioCodecConfig,
    PHOTONAudioCodec,
    PHOTONTimeSeries,
    TimeSeriesConfig,
    VanillaConfig,
    VanillaTimeSeries,
)


def test_timeseries_strict_causality_and_forecast():
    """Perturbing timestep `t` in continuous series must have ZERO effect on preds[:, :t+1]."""
    mx.random.seed(11)
    cfg = TimeSeriesConfig(
        num_channels=4,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 2),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONTimeSeries(cfg)
    x1 = mx.random.normal((2, 32, 4))
    p1 = model(x1)
    mx.eval(p1)

    for pos in (0, 3, 4, 15, 16, 31):
        delta = mx.zeros_like(x1)
        mask = (mx.arange(32) == pos)[None, :, None].astype(mx.float32)
        x2 = x1 + mask * 5.0
        p2 = model(x2)
        mx.eval(p2)
        diff_prefix = mx.max(mx.abs(p1[:, : pos + 1, :] - p2[:, : pos + 1, :])).item()
        assert diff_prefix < 1e-5, f"TimeSeries causality leak at pos={pos}: {diff_prefix}"
        if pos < 31:
            diff_future = mx.max(mx.abs(p1[:, pos + 1 :, :] - p2[:, pos + 1 :, :])).item()
            assert diff_future > 1e-5

    forecast, stats = model.forecast_recursive(x1, horizon=20, return_cache_stats=True)
    mx.eval(forecast)
    assert forecast.shape == (2, 20, 4)
    # 32 history (2 super-chunks) + 20 horizon (2 super-chunks) = 4 coarsest KV entries
    assert stats["coarsest_kv_len"] == 4

    loss, grads = nn.value_and_grad(model, lambda m: m.compute_loss(x1)[0])(model)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0

    # Vanilla baseline sanity
    v = VanillaTimeSeries(VanillaConfig(vocab_size=0, dim=48, num_layers=2, num_heads=4, num_kv_heads=2), 4)
    vf, vstats = v.forecast(x1[:, :16, :], horizon=10, return_cache_stats=True)
    mx.eval(vf)
    assert vf.shape == (2, 10, 4)
    assert vstats["kv_len"] == 25


def test_audio_codec_strict_causality_and_recgen():
    """Perturbing frame `t` in multi-codebook RVQ stream must not affect logits[:, :t+1]."""
    mx.random.seed(22)
    cfg = AudioCodecConfig(
        num_codebooks=4,
        codebook_size=64,
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),
        converter_lengths=(2, 2),
        encoder_layers=(1, 2),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONAudioCodec(cfg)
    c1 = mx.random.randint(0, 64, (2, 32, 4))
    l1 = model(c1)
    mx.eval(l1)
    assert l1.shape == (2, 32, 4, 64)

    for pos in (0, 3, 4, 16, 31):
        c2_list = c1.tolist()
        for b in range(2):
            c2_list[b][pos][0] = (c2_list[b][pos][0] + 13) % 64
        c2 = mx.array(c2_list, dtype=mx.int32)
        l2 = model(c2)
        mx.eval(l2)
        diff_prefix = mx.max(mx.abs(l1[:, : pos + 1, :, :] - l2[:, : pos + 1, :, :])).item()
        assert diff_prefix < 1e-5, f"AudioCodec causality leak at pos={pos}: {diff_prefix}"
        if pos < 31:
            diff_future = mx.max(mx.abs(l1[:, pos + 1 :, :, :] - l2[:, pos + 1 :, :, :])).item()
            assert diff_future > 1e-5

    gen, stats = model.generate_recursive(c1[:, :16, :], num_new_frames=20, return_cache_stats=True)
    mx.eval(gen)
    assert gen.shape == (2, 36, 4)
    assert mx.array_equal(gen[:, :16, :], c1[:, :16, :]).item()
    assert stats["coarsest_kv_len"] == 3  # 1 prompt super-chunk + 2 generated super-chunks

    loss, grads = nn.value_and_grad(model, lambda m: m.compute_loss(c1)[0])(model)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0
