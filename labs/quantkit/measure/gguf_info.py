"""Read a GGUF file: its metadata keys, its tensor table, bytes by type and by role, and bits per weight."""

import hashlib
import re
from pathlib import Path

from gguf import GGUFReader

from quantkit.pins import KitError

NOT_GGUF = "not a GGUF file"
UNQUANTIZED = {"F32", "F16", "BF16", "F64"}
SMALL_BLOCK_TYPES = {"Q4_0", "Q4_1", "Q5_0", "Q5_1"}      # 32-value blocks: what a K-type falls back to
SAMPLING_KEYS = {"temp": "general.sampling.temp", "top_k": "general.sampling.top_k",
                 "top_p": "general.sampling.top_p", "repeat_penalty": "general.sampling.penalty_repeat"}


def _value(reader, key):
    field = reader.fields.get(key)
    if field is None:
        return None
    value = field.contents()
    return value.item() if hasattr(value, "item") else value


def read_gguf(path):
    """The file's metadata and tensor table as a dict. Raises KitError when the file is not GGUF."""
    path = Path(path)
    with path.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise KitError(f"{NOT_GGUF}: {path.name}")
    try:
        reader = GGUFReader(str(path))
    except Exception as e:                         # a truncated or corrupt file
        raise KitError(f"{NOT_GGUF}: {path.name} ({e})")
    arch = _value(reader, "general.architecture")
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    template = _value(reader, "tokenizer.chat_template")
    sampling = {name: _value(reader, key) for name, key in SAMPLING_KEYS.items()}
    return {
        "name": path.name,
        "bytes": path.stat().st_size,
        "version": _value(reader, "GGUF.version"),
        "tensor_count": len(reader.tensors),
        "key_count": _value(reader, "GGUF.kv_count"),
        "architecture": arch,
        "file_type": _value(reader, "general.file_type"),
        "block_count": _value(reader, f"{arch}.block_count"),
        "context_length": _value(reader, f"{arch}.context_length"),
        "embedding_length": _value(reader, f"{arch}.embedding_length"),
        "head_count": _value(reader, f"{arch}.attention.head_count"),
        "head_count_kv": _value(reader, f"{arch}.attention.head_count_kv"),
        "tokenizer_model": _value(reader, "tokenizer.ggml.model"),
        "token_count": len(tokens.data) if tokens is not None else None,
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
        "sampling": sampling if any(v is not None for v in sampling.values()) else None,
        "tensors": [{"name": t.name, "type": t.tensor_type.name, "elements": int(t.n_elements),
                     "bytes": int(t.n_bytes), "row_length": int(t.shape[0])} for t in reader.tensors],
    }


def total_elements(tensors):
    return sum(t["elements"] for t in tensors)


def bits_per_weight(info):
    """(whole file bits per element, tensor bytes only bits per element).

    The first counts every byte of the file, the metadata and the tokenizer included; the second counts the
    tensors alone. Elements are the sum over every tensor, norms and biases included.
    """
    elements = total_elements(info["tensors"])
    tensor_bytes = sum(t["bytes"] for t in info["tensors"])
    return info["bytes"] * 8 / elements, tensor_bytes * 8 / elements


def by_type(tensors):
    """{type: {"tensors": n, "elements": n, "bytes": n}}, largest bytes first."""
    out = {}
    for t in tensors:
        row = out.setdefault(t["type"], {"tensors": 0, "elements": 0, "bytes": 0})
        row["tensors"] += 1
        row["elements"] += t["elements"]
        row["bytes"] += t["bytes"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["bytes"]))


def role_of(name):
    """The tensor name without its block number: `blk.7.ffn_down.weight` is `ffn_down.weight`."""
    return re.sub(r"^blk\.\d+\.", "", name)


def by_role(tensors):
    """[{"role", "types": {type: count}, "count", "elements"}] in first-seen order."""
    rows = {}
    for t in tensors:
        row = rows.setdefault(role_of(t["name"]), {"role": role_of(t["name"]), "types": {}, "count": 0, "elements": 0})
        row["types"][t["type"]] = row["types"].get(t["type"], 0) + 1
        row["count"] += 1
        row["elements"] += t["elements"]
    return list(rows.values())


def unaligned_rows(tensors, block=256):
    """(how many tensors are stored in a 32-value type although their rows are not a multiple of `block`,
    the set of those row lengths).

    A K-type works on blocks of 256 values, so a matrix with other rows falls back to Q4_0, Q4_1, Q5_0 or Q5_1.
    Q8_0 is not counted: it has 32-value blocks by design, in every recipe.
    """
    lengths = [t["row_length"] for t in tensors if t["type"] in SMALL_BLOCK_TYPES and t["row_length"] % block]
    return len(lengths), set(lengths)


def sampling_line(sampling):
    """`temp 0.7, top_k 20, top_p 0.8, repeat penalty 1.1` for the keys the file has, or None."""
    if not sampling:
        return None
    parts = [f"{label} {sampling[key]:.6g}" for key, label in
             (("temp", "temp"), ("top_k", "top_k"), ("top_p", "top_p"), ("repeat_penalty", "repeat penalty"))
             if sampling.get(key) is not None]
    return ", ".join(parts) or None


def read_attention(path):
    """{"key_length": n or None, "sliding_window": n or None}: the attention keys `read_gguf` leaves out.

    `qk estimate memory` needs them to find the head dimension and to refuse a model whose layers are not
    all full attention.
    """
    path = Path(path)
    try:
        reader = GGUFReader(str(path))
    except Exception as e:
        raise KitError(f"{NOT_GGUF}: {path.name} ({e})")
    arch = _value(reader, "general.architecture")
    return {"key_length": _value(reader, f"{arch}.attention.key_length"),
            "sliding_window": _value(reader, f"{arch}.attention.sliding_window")}
