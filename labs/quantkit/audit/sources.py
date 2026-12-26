"""What the llama.cpp CPU backend multiplies each stored weight type with, read from the source (not from a run).

The pairs come from `type_traits_cpu` in ggml/src/ggml-cpu/ggml-cpu.c at llama.cpp commit 7b923e60a (fetched for the
course research as planning/modules/m12/probes/out/09-ggml-vec-dot-types.out). A source row says what the code is
written to do; no run on this machine showed it.
"""

FILE = "ggml/src/ggml-cpu/ggml-cpu.c"
COMMIT = "7b923e60a"
SOURCE = f"{FILE} type_traits_cpu, llama.cpp {COMMIT}"

# stored weight type -> the type of the activations it is multiplied with (vec_dot_type)
VEC_DOT_TYPE = {
    "F32": "F32", "F16": "F32", "BF16": "BF16",
    "Q4_0": "Q8_0", "Q4_1": "Q8_1", "Q5_0": "Q8_0", "Q5_1": "Q8_1", "Q8_0": "Q8_0", "MXFP4": "Q8_0", "NVFP4": "Q8_0",
    "Q2_K": "Q8_K", "Q3_K": "Q8_K", "Q4_K": "Q8_K", "Q5_K": "Q8_K", "Q6_K": "Q8_K",
    "IQ4_NL": "Q8_0", "IQ4_XS": "Q8_K",
}


def gguf_rows(counts):
    """One `source-only` row per stored type of the file that the table covers."""
    rows = []
    for type_name in counts:
        if type_name in VEC_DOT_TYPE:
            rows.append({"section": "dtype", "item": f"activations meeting {type_name} weights",
                         "value": VEC_DOT_TYPE[type_name], "class": "source-only", "source": SOURCE})
    return rows
