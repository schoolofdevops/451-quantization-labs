"""The KV cache formula, and the shape of a model read from a GGUF file or a Hugging Face `config.json`.

Cache bytes = bytes per cached token x cells. A cell holds one token; the runtime stores the context rounded up
to a multiple of 256 cells. Bytes per token = layers x KV heads x head dimension x (bytes per K value + bytes per
V value). A quantized type stores a block of values with its scale: BLOCK gives values per block and bytes per
block, the layout that matched the llama.cpp 1.2.0 report to the printed digit (RESEARCH probe 2).
"""

import json
from pathlib import Path

from quantkit.measure.gguf_info import read_attention, read_gguf
from quantkit.pins import KitError
from quantkit.ref.verify import load_module

# type: (values per block, bytes per block)
BLOCK = {"f16": (1, 2), "bf16": (1, 2), "f32": (1, 4), "f8_e4m3": (1, 1), "q8_0": (32, 34), "q5_1": (32, 24),
         "q5_0": (32, 22), "q4_1": (32, 20), "q4_0": (32, 18), "iq4_nl": (32, 18)}
CELL = 256
ALIASES = {"fp8": "f8_e4m3", "fp8_e4m3": "f8_e4m3", "fp16": "f16", "float16": "f16", "float32": "f32",
           "fp32": "f32", "bfloat16": "bf16"}
COMPARE_CONTEXTS = (100, 512, 1000, 4096, 5000, 32768)
COMPARE_SHAPE = (24, 2, 64)                                    # layers, KV heads, head dimension of the course model
FULL_ATTENTION = "the formula assumes every layer is full attention"
DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def canonical(kind):
    """The table name of a cache type (`fp8` is `f8_e4m3`); KitError for a type the table does not hold."""
    name = ALIASES.get(str(kind).lower(), str(kind).lower())
    if name not in BLOCK:
        raise KitError(f"cache type '{kind}' is not in the table (known: {', '.join(BLOCK)})")
    return name


def cells(tokens):
    """Tokens rounded up to a whole number of 256-cell blocks."""
    return -(-tokens // CELL) * CELL


def _row_bytes(kind, values):
    block_values, block_bytes = BLOCK[canonical(kind)]
    return -(-values // block_values) * block_bytes


def bytes_per_token(layers, kv_heads, head_dim, k_type, v_type=None):
    """Bytes one cached token takes in every layer: K and V, each stored in its own type."""
    v_type = k_type if v_type is None else v_type
    per_layer = _row_bytes(k_type, kv_heads * head_dim) + _row_bytes(v_type, kv_heads * head_dim)
    return layers * per_layer


def cache_bytes(layers, kv_heads, head_dim, k_type, v_type, tokens):
    return bytes_per_token(layers, kv_heads, head_dim, k_type, v_type) * cells(tokens)


def shape_of(path):
    """The five numbers the formula needs, read from a GGUF file or a Hugging Face config.json.

    Returns {"name", "source", "bytes", "layers", "kv_heads", "heads", "embedding", "context", "head_dim",
    "precision"}. Refuses a model with a sliding window: the formula assumes every layer is full attention.
    """
    path = Path(path)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    head = path.read_bytes()[:4]
    if head == b"GGUF":
        info = read_gguf(path)
        extra = read_attention(path)
        if extra["sliding_window"]:
            raise KitError(f"{path.name} has a sliding window of {extra['sliding_window']} tokens: {FULL_ATTENTION}")
        heads = info["head_count"]
        head_dim = extra["key_length"] or info["embedding_length"] // heads
        head_note = "from the file" if extra["key_length"] else f"embedding {info['embedding_length']} / query heads {heads}"
        stem = path.stem
        precision = stem[4:] if stem.startswith("llm-") else "f16"
        return {"name": path.name, "source": "gguf", "bytes": info["bytes"], "layers": info["block_count"],
                "kv_heads": info["head_count_kv"], "heads": heads, "embedding": info["embedding_length"],
                "context": info["context_length"], "head_dim": head_dim, "head_note": head_note,
                "precision": precision}
    try:
        config = json.loads(path.read_text())
        layers, kv_heads = config["num_hidden_layers"], config["num_key_value_heads"]
        heads, embedding = config["num_attention_heads"], config["hidden_size"]
    except (ValueError, KeyError) as e:
        raise KitError(f"{path.name} is neither a GGUF file nor a Hugging Face config.json with the layer, "
                       f"KV head, head and hidden size keys ({e})")
    if config.get("use_sliding_window"):
        raise KitError(f"{path.name} sets use_sliding_window: {FULL_ATTENTION}")
    return {"name": path.name, "source": "config", "bytes": None, "layers": layers, "kv_heads": kv_heads,
            "heads": heads, "embedding": embedding, "context": config.get("max_position_embeddings"),
            "head_dim": config.get("head_dim") or embedding // heads,
            "head_note": "from the configuration" if config.get("head_dim") else f"embedding {embedding} / query heads {heads}",
            "precision": DTYPES.get(config.get("torch_dtype"), "fp16")}


def compare_impl(path):
    """Compare the learner's three functions with the kit's on 10 cache types x 6 contexts.

    Returns (exit code, lines): `your estimator agrees on 60 of 60 cases` with code 0, or the first difference
    with code 1. Integers are compared exactly.
    """
    module = load_module(path)
    layers, kv_heads, head_dim = COMPARE_SHAPE
    wanted = ("cells", "bytes_per_token", "cache_bytes")
    missing = [n for n in wanted if not callable(getattr(module, n, None))]
    if missing:
        raise KitError(f"{path} has no function named {', '.join(missing)}")
    agree = 0
    for tokens in COMPARE_CONTEXTS:
        for kind in BLOCK:
            checks = (("cells", (tokens,), cells(tokens)),
                      ("bytes_per_token", (layers, kv_heads, head_dim, kind, kind),
                       bytes_per_token(layers, kv_heads, head_dim, kind, kind)),
                      ("cache_bytes", (layers, kv_heads, head_dim, kind, kind, tokens),
                       cache_bytes(layers, kv_heads, head_dim, kind, kind, tokens)))
            for name, arguments, want in checks:
                try:
                    got = getattr(module, name)(*arguments)
                except NotImplementedError:
                    return 1, [f"{name} is not written yet (it still raises NotImplementedError)"]
                except Exception as e:
                    return 1, [f"{name}{arguments} raised {type(e).__name__}: {e}"]
                if got != want:
                    return 1, [f"first difference at context {tokens}, cache type {kind}: your {name}"
                               f"{arguments} gives {got}, the kit gives {want}"]
            agree += 1
    return 0, [f"your estimator agrees on {agree} of {agree} cases"]


_UNITS = {"": 1, "b": 1, "k": 1024, "kb": 1024, "kib": 1024, "m": 1024**2, "mb": 1024**2, "mib": 1024**2,
          "g": 1024**3, "gb": 1024**3, "gib": 1024**3}


def parse_bytes(text):
    """`4GiB`, `4G`, `512 MiB` or `1048576` as a number of bytes (binary units; KitError otherwise)."""
    import re
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]*)\s*", str(text))
    if not m or m.group(2).lower() not in _UNITS:
        raise KitError(f"cannot read '{text}' as a number of bytes (use 4GiB, 512MiB or a plain number)")
    return int(float(m.group(1)) * _UNITS[m.group(2).lower()])


def split_pair(text):
    """`q4_0/f16` as ("q4_0", "f16"); a bare type sets K and V."""
    k, sep, v = str(text).partition("/")
    k = canonical(k)
    return k, canonical(v) if sep else k


def pair_label(k, v):
    return k if k == v else f"{k}/{v}"


def human(n):
    return f"{n / 1024**3:.2f} GiB" if n >= 1024**3 else f"{n / 1024**2:.2f} MiB"
