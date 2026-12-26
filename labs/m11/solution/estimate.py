"""Estimate the KV cache of a model from five numbers, before any model is loaded.

The cache holds, for every token already processed, one K vector and one V vector in every layer. Each vector has
`kv_heads * head_dim` values. The runtime stores the context in whole blocks of 256 cells, so a context of 5,000
tokens takes 5,120 cells.

BLOCK says how a cache type stores its values: (values in one block, bytes in one block). A quantized type stores
each block with its scale, so q8_0 takes 34 bytes for 32 values, not 32. These are the layouts that matched the
llama.cpp report to the printed digit.
"""

BLOCK = {
    "f16": (1, 2), "bf16": (1, 2), "f32": (1, 4), "f8_e4m3": (1, 1),
    "q8_0": (32, 34), "q5_1": (32, 24), "q5_0": (32, 22), "q4_1": (32, 20), "q4_0": (32, 18), "iq4_nl": (32, 18),
}
CELL = 256


def cells(tokens):
    """The cells the runtime allocates for this many tokens: round up to a multiple of CELL."""
    return -(-tokens // CELL) * CELL


def bytes_per_token(layers, kv_heads, head_dim, k_type, v_type):
    """Bytes one cached token takes across all layers, K stored as k_type and V as v_type."""
    k_values, k_bytes = BLOCK[k_type]
    v_values, v_bytes = BLOCK[v_type]
    return layers * kv_heads * head_dim * (k_bytes / k_values + v_bytes / v_values)


def cache_bytes(layers, kv_heads, head_dim, k_type, v_type, tokens):
    """Bytes of the whole cache for this many tokens."""
    return bytes_per_token(layers, kv_heads, head_dim, k_type, v_type) * cells(tokens)
