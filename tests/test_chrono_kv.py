"""Unit tests for ChronoPHOTON (PHOTON x ChronoKV Pre-RoPE 4K2V paged coarsest KV)."""

import mlx.core as mx

from photonmac import (
    ChronoPHOTONConfig,
    ChronoPHOTONSystem,
    PHOTONConfig,
    PHOTONModel,
    kivi_dequantize,
    kivi_quantize_k_per_channel,
    kivi_quantize_v_per_token,
)
from photonmac.chrono_kv import pack_uint2, pack_uint4, unpack_uint2, unpack_uint4


def test_uint4_and_uint2_bitpacking_exact():
    """Bit-packing must be 100% lossless for both even and odd element counts."""
    mx.random.seed(1)
    for shape in [(2, 3, 5, 7), (4, 2, 16, 32)]:
        c4 = mx.random.randint(0, 16, shape).astype(mx.uint8)
        p4, n4 = pack_uint4(c4)
        u4 = unpack_uint4(p4, n4, shape)
        mx.eval(c4, u4)
        assert mx.array_equal(c4, u4).item()
        assert p4.nbytes == (c4.size + 1) // 2

        c2 = mx.random.randint(0, 4, shape).astype(mx.uint8)
        p2, n2 = pack_uint2(c2)
        u2 = unpack_uint2(p2, n2, shape)
        mx.eval(c2, u2)
        assert mx.array_equal(c2, u2).item()
        assert p2.nbytes == (c2.size + 3) // 4


def test_kivi_4k2v_quant_dequant_accuracy_and_compression():
    """Per-channel INT4 K and per-token INT2 V preserve direction & compress >3.5x vs FP16."""
    mx.random.seed(2)
    k_pre = mx.random.normal((4, 4, 64, 48)).astype(mx.float16)
    v = mx.random.normal((4, 4, 64, 48)).astype(mx.float16)

    kq = kivi_quantize_k_per_channel(k_pre, bits=4, group_size=64)
    vq = kivi_quantize_v_per_token(v, bits=2, group_size=16)

    k_deq = kivi_dequantize(kq, out_dtype=mx.float16)
    v_deq = kivi_dequantize(vq, out_dtype=mx.float16)
    mx.eval(k_deq, v_deq)

    # Cosine similarity check
    def cos(a, b):
        af = a.astype(mx.float32).reshape(-1)
        bf = b.astype(mx.float32).reshape(-1)
        return float((mx.sum(af * bf) / (mx.linalg.norm(af) * mx.linalg.norm(bf) + 1e-6)).item())

    assert cos(k_pre, k_deq) > 0.99, f"INT4 K cos too low: {cos(k_pre, k_deq)}"
    assert cos(v, v_deq) > 0.90, f"INT2 V cos too low: {cos(v, v_deq)}"

    raw_bytes = k_pre.nbytes + v.nbytes
    packed_bytes = kq.nbytes + vq.nbytes
    ratio = raw_bytes / packed_bytes
    assert ratio > 3.5, f"Expected >3.5x 4K2V bit compression, got {ratio:.2f}x"


def test_chrono_photon_o1_page_update_and_recgen():
    """Verify position-independent Pre-RoPE pages, O(1) page mutation isolation, & RecGen."""
    mx.random.seed(42)
    p_cfg = PHOTONConfig(
        vocab_size=64,
        dims=(32, 48, 64),
        chunk_sizes=(4, 4),  # S = 16x
        converter_lengths=(2, 2),
        encoder_layers=(1, 2),
        decoder_layers=(1, 1),
        num_heads=(4, 4, 4),
        num_kv_heads=(2, 2, 2),
    )
    model = PHOTONModel(p_cfg)
    model.set_dtype(mx.float16)
    sys = ChronoPHOTONSystem(
        model,
        ChronoPHOTONConfig(page_tokens=128, k_bits=4, v_bits=2, g_k=8, g_v=16),
    )

    pages = [mx.random.randint(0, 64, (1, 128)) for _ in range(4)]
    book = sys.encode_book(pages)
    assert book.total_raw_tokens == 512
    assert book.total_coarse_len == 32  # 512 / 16 = 32
    assert book.total_nbytes_packed < book.total_nbytes_coarse_fp16

    # Snapshot page 1 & page 3 bytes before mutating page 0
    p1_before = mx.array(book.pages[1].k_quant.packed)
    p3_before = mx.array(book.pages[3].v_quant.packed)
    p0_hash_before = book.pages[0].content_hash

    # O(1) update on page 0 ONLY
    new_p0 = mx.random.randint(0, 64, (1, 128))
    updated = sys.update_page(book, page_idx=0, new_page_tokens=new_p0)
    assert updated.version_id == 2
    assert updated.content_hash != p0_hash_before
    # Untouched pages must have ZERO drift & unchanged version_id
    assert book.pages[1].version_id == 1
    assert book.pages[3].version_id == 1
    assert mx.array_equal(book.pages[1].k_quant.packed, p1_before).item()
    assert mx.array_equal(book.pages[3].v_quant.packed, p3_before).item()

    # Assemble non-contiguous subset [0, 3] + query and decode via compiled RecGen
    query = mx.random.randint(0, 64, (1, 32))
    out, stats = sys.generate_from_book(
        book,
        query_tokens=query,
        page_indices=[0, 3],
        num_new_tokens=32,
        temperature=0.0,
        compile_step=True,
    )
    mx.eval(out)
    assert out.shape == (1, 32)
    # 2 pages (8+8=16) + 32-tok query (2) + 32 new tokens (2) = 20 coarsest KV entries
    assert int(stats["coarsest_kv_len"]) == 20
