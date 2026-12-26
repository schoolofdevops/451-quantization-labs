"""Trim a `llama-completion -lv 5` log to the lines `qk audit` reads, for the recordings under m12/supplied/traces/.

Usage:  python tools/trim_llama_trace.py <full log> <trimmed log>

Kept: the tensor type counts, the model buffer sizes, the repack lines, the "cannot be used with preferred buffer type"
line, the offload line, the Metal matmul kernel lines, the prompt timing line and, from the last graph of a
`GGML_SCHED_DEBUG=2` dump, one line per MUL_MAT node (name, size, backend). Everything else (thousands of debug lines)
is dropped, so a recording stays small enough to read and to commit.
"""

import re
import sys
from pathlib import Path

KEEP = re.compile(
    r"(llama_model_loader: - type\s|load_tensors:\s+\w+ model buffer size|repack: repack tensor|"
    r"cannot be used with preferred buffer type|load_tensors: offloaded|"
    r"compiling pipeline: base = 'kernel_mul_mv|llama_perf_context_print:\s+(prompt )?eval time|"
    r"llama_perf_context_print:\s+prompt eval time|common_perf_print:\s+prompt eval time)")
NODE = re.compile(r"node #\s*(\d+) \(\s*MUL_MAT\):\s+(\S+)\s+\(\s*(\S+)\) \[\s*(\w+)\s*\]")


def trim(text):
    kept = []
    for line in text.splitlines():
        pieces = re.split(r"(?=\d+\.\d\d\.\d{3}\.\d{3} [A-Z] )", line)           # lines the dump glued together
        for piece in pieces:
            if "## SPLIT" in piece or "node #" in piece:
                continue
            if KEEP.search(piece):
                kept.append(piece.rstrip())
    graphs = re.split(r"(?=## SPLIT #0)", text)[1:]
    if graphs:
        kept.append("## SPLIT #0: the last graph of the dump, one line per MUL_MAT node")
        for number, name, size, backend in NODE.findall(graphs[-1]):
            kept.append(f"node # {number} (   MUL_MAT): {name} ( {size}) [ {backend} ]")
    return "\n".join(kept) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: trim_llama_trace.py <full log> <trimmed log>", file=sys.stderr)
        sys.exit(2)
    Path(sys.argv[2]).write_text(trim(Path(sys.argv[1]).read_text(errors="replace")))
