"""An estimator that forgets the 256-cell rounding. The kit tests use it; learners never see it."""

BLOCK = {
    "f16": (1, 2), "bf16": (1, 2), "f32": (1, 4), "f8_e4m3": (1, 1),
    "q8_0": (32, 34), "q5_1": (32, 24), "q5_0": (32, 22), "q4_1": (32, 20), "q4_0": (32, 18), "iq4_nl": (32, 18),
}
CELL = 256


def cells(tokens):
    """The cells the runtime allocates for this many tokens: round up to a multiple of CELL."""
    return tokens


def bytes_per_token(layers, kv_heads, head_dim, k_type, v_type):
    """Bytes one cached token takes across all layers, K stored as k_type and V as v_type."""
    k_values, k_bytes = BLOCK[k_type]
    v_values, v_bytes = BLOCK[v_type]
    return layers * kv_heads * head_dim * (k_bytes / k_values + v_bytes / v_values)


def cache_bytes(layers, kv_heads, head_dim, k_type, v_type, tokens):
    """Bytes of the whole cache for this many tokens."""
    return bytes_per_token(layers, kv_heads, head_dim, k_type, v_type) * cells(tokens)
