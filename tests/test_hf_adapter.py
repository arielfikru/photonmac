"""Unit tests for Hugging Face Llama / Qwen2 safetensors adapter & layer-split transplant."""

import json

import mlx.core as mx

from photonmac import (
    VanillaTransformer,
    build_converted_photon_config,
    hf_config_to_vanilla_config,
    map_hf_weights_to_vanilla,
    transplant_transformer_to_photon,
)


def _make_mock_hf_weights(cfg, is_qwen2: bool = False):
    D = cfg.dim
    H_q = cfg.num_heads * (D // cfg.num_heads)
    H_kv = cfg.num_kv_heads * (D // cfg.num_heads)
    I = cfg.intermediate_size
    w = {
        "model.embed_tokens.weight": mx.random.normal((cfg.vocab_size, D)) * 0.02,
        "model.norm.weight": mx.ones((D,)),
    }
    if not cfg.tie_word_embeddings:
        w["lm_head.weight"] = mx.random.normal((cfg.vocab_size, D)) * 0.02
    for i in range(cfg.num_layers):
        p = f"model.layers.{i}"
        w[f"{p}.input_layernorm.weight"] = mx.ones((D,))
        w[f"{p}.post_attention_layernorm.weight"] = mx.ones((D,))
        w[f"{p}.self_attn.q_proj.weight"] = mx.random.normal((H_q, D)) * 0.02
        w[f"{p}.self_attn.k_proj.weight"] = mx.random.normal((H_kv, D)) * 0.02
        w[f"{p}.self_attn.v_proj.weight"] = mx.random.normal((H_kv, D)) * 0.02
        w[f"{p}.self_attn.o_proj.weight"] = mx.random.normal((D, H_q)) * 0.02
        if is_qwen2:
            w[f"{p}.self_attn.q_proj.bias"] = mx.zeros((H_q,))
            w[f"{p}.self_attn.k_proj.bias"] = mx.zeros((H_kv,))
            w[f"{p}.self_attn.v_proj.bias"] = mx.zeros((H_kv,))
        w[f"{p}.mlp.gate_proj.weight"] = mx.random.normal((I, D)) * 0.02
        w[f"{p}.mlp.up_proj.weight"] = mx.random.normal((I, D)) * 0.02
        w[f"{p}.mlp.down_proj.weight"] = mx.random.normal((D, I)) * 0.02
    return w


def test_hf_llama_and_qwen2_weight_mapping_and_transplant():
    """Verify both Llama/SmolLM2 (no attn bias) and Qwen2 (with q/k/v bias) map & transplant."""
    mx.random.seed(7)
    for model_type in ("llama", "qwen2"):
        hf_cfg = {
            "model_type": model_type,
            "hidden_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 6,
            "intermediate_size": 192,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 100000.0,
            "tie_word_embeddings": True,
        }
        v_cfg = hf_config_to_vanilla_config(hf_cfg)
        assert v_cfg.attention_bias == (model_type == "qwen2")
        assert v_cfg.intermediate_size == 192

        teacher = VanillaTransformer(v_cfg)
        hf_w = _make_mock_hf_weights(v_cfg, is_qwen2=(model_type == "qwen2"))
        teacher.load_weights(map_hf_weights_to_vanilla(hf_w, v_cfg))
        mx.eval(teacher.parameters())

        # Sequential 4+2 layer split transplant into L=1 PHOTON
        p_cfg = build_converted_photon_config(
            teacher, chunk_sizes=(4,), encoder_layers=(4,), decoder_layers=(2,)
        )
        student = transplant_transformer_to_photon(teacher, student_cfg=p_cfg)
        assert mx.array_equal(
            student.encoders[0].layers[0].attn.q_proj.weight,
            teacher.backbone.layers[0].attn.q_proj.weight,
        ).item()
        assert mx.array_equal(
            student.decoders[0].layers[1].ffn.w_down.weight,
            teacher.backbone.layers[5].ffn.w_down.weight,
        ).item()

        x = mx.random.randint(0, 128, (2, 16))
        logits = student(x)
        mx.eval(logits)
        assert logits.shape == (2, 16, 128)
