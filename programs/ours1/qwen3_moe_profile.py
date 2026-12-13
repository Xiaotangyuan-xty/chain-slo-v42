"""Weight and KV shape contract for TP=2 dense and Qwen3 MoE models."""


def resident_mlp_params_per_layer(hf):
    """Count resident experts plus router."""
    if (hf.model_type != "qwen3_moe" or hf.decoder_sparse_step != 1
            or hf.mlp_only_layers or getattr(hf, "shared_expert_intermediate_size", None)):
        raise ValueError("expected Qwen3 MoE with equally sized routed experts in every layer")
    hidden, experts, width = map(int, (hf.hidden_size, hf.num_experts, hf.moe_intermediate_size))
    if min(hidden, experts, width) <= 0 or not 0 < int(hf.num_experts_per_tok) <= experts:
        raise ValueError("invalid Qwen3 MoE expert shape")
    return experts * hidden * (3 * width + 1)


def active_mlp_params_per_layer(hf):
    """Count per-token active routed experts plus router."""
    resident_mlp_params_per_layer(hf)
    hidden, experts, top_k, width = map(
        int, (hf.hidden_size, hf.num_experts, hf.num_experts_per_tok, hf.moe_intermediate_size)
    )
    return top_k * hidden * (3 * width) + experts * hidden


def verify_tp2_kv_shape(hf, spec):
    n_heads = int(hf.num_attention_heads)
    n_kv = int(getattr(hf, "num_key_value_heads", n_heads))
    head_dim = int(getattr(hf, "head_dim", int(hf.hidden_size) // n_heads))
    if (n_heads % 2 or n_kv % 2
            or spec.num_kv_heads * 2 != n_kv
            or spec.head_size != head_dim):
        raise ValueError("TP=2 requires evenly sharded full-attention KV")
    if getattr(hf, "model_type", None) == "qwen3_moe":
        resident_mlp_params_per_layer(hf)
