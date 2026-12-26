"""`qk measure cache`: the memory of one-token runs of llama-completion, row by row, read from the runtime's own log.

A runs file (TOML) lists the weights files, the cache types, the contexts, flash attention, threads and repetitions.
Every combination is run in a fresh process, `repetitions` times: the first run's log gives the reported cache
size, the weights, the compute buffer and the memory breakdown (they do not change between runs), and every run
gives a peak resident size.
"""

import tomllib
from pathlib import Path

from quantkit.estimate import cache_bytes, canonical, shape_of, split_pair
from quantkit.measure.latency import summarize
from quantkit.measure.llama import (MIB, completion_command, parse_breakdown, parse_compute_buffer, parse_kv_line,
                                    parse_refusal, require_program, scrubbed_env)
from quantkit.measure.memory import run_peak
from quantkit.pins import KitError

FLASH = ("on", "off", "auto")
TOLERANCE_MIB = 0.005 + 1e-6                 # the runtime prints MiB with two decimals


def load_runs(path, default_threads):
    """The runs file as a dict, checked before anything runs. KitError names what is wrong."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"runs file not found: {path}")
    try:
        runs = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise KitError(f"{path.name} is not valid TOML: {e}")
    for key in ("weights", "cache", "context"):
        if not runs.get(key):
            raise KitError(f"{path.name} needs a non-empty list named {key}")
    flash = runs.get("flash_attn", "auto")
    if flash not in FLASH:
        raise KitError(f"flash_attn must be one of {', '.join(FLASH)} (got '{flash}')")
    missing = [w for w in runs["weights"] if not Path(w).is_file()]
    if missing:
        raise KitError(f"weights file not found: {', '.join(missing)}")
    return {"weights": [Path(w) for w in runs["weights"]], "cache": [split_pair(c) for c in runs["cache"]],
            "context": [int(c) for c in runs["context"]], "flash_attn": flash,
            "threads": int(runs.get("threads", default_threads)), "repetitions": int(runs.get("repetitions", 3))}


def precision_of(path):
    stem = Path(path).stem
    return stem[4:] if stem.startswith("llm-") else stem


def measure_rows(runs, seed, log=None):
    """One dict per weights x cache x context row, or KitError("llama.cpp refused: ...") at the first failing run."""
    program = require_program("llama-completion")
    env = scrubbed_env()
    rows = []
    for weights in runs["weights"]:
        shape = shape_of(weights)
        for k, v in runs["cache"]:
            for context in runs["context"]:
                where = f"weights {precision_of(weights)}, cache {k}/{v}, context {context}"
                peaks, first = [], None
                for _ in range(runs["repetitions"]):
                    command = completion_command(program, weights, context, runs["threads"], k, v,
                                                 runs["flash_attn"], seed)
                    code, peak, output = run_peak(command, env)
                    if code != 0:
                        last = next((l for l in reversed(output.splitlines()) if l.strip()), "no output")
                        raise KitError(f"llama.cpp refused: {parse_refusal(output) or last.strip()} ({where})")
                    peaks.append(peak)
                    first = first or output
                kv, compute, breakdown = parse_kv_line(first), parse_compute_buffer(first), parse_breakdown(first)
                if kv is None or compute is None or breakdown is None:
                    raise KitError(f"the log of the run has no memory report ({where}): "
                                   "the run needs `-lv 4` and the pinned llama.cpp build")
                estimate = cache_bytes(shape["layers"], shape["kv_heads"], shape["head_dim"], k, v, context)
                rows.append({"weights": weights, "precision": precision_of(weights), "k": k, "v": v, "context": context,
                             "estimate_bytes": estimate, "kv_bytes": round(kv["bytes"]), "kv": kv,
                             "weights_bytes": (breakdown["model_mib"] + breakdown["repack_mib"]) * MIB,
                             "compute_bytes": compute, "peaks": peaks, "stats": summarize(peaks),
                             "breakdown": breakdown})
    return rows


def differs(row):
    """True when the reported cache size is not the estimate to the printed digit (0.005 MiB)."""
    return abs(row["kv_bytes"] - row["estimate_bytes"]) / MIB > TOLERANCE_MIB


def format_rows(rows):
    """The table printed after the runs: every figure in MiB."""
    head = (f"{'file':<17}{'cache K/V':<10}{'context':>8}{'KV estimate':>13}{'KV reported':>13}{'weights':>9}"
            f"{'compute':>9}{'parts':>8}{'peak RSS median (min to max, n 3)':>40}{'RSS minus parts':>17}")
    lines = ["all figures in MiB; parts = KV reported + weights + compute buffer", head.replace("n 3", f"n {len(rows[0]['peaks'])}")]
    for r in rows:
        parts = (r["kv_bytes"] + r["weights_bytes"] + r["compute_bytes"]) / MIB
        peak = r["stats"]["median"] / MIB
        span = f"{peak:.1f} ({r['stats']['min'] / MIB:.1f} to {r['stats']['max'] / MIB:.1f})"
        lines.append(f"{r['weights'].name:<17}{r['k'] + '/' + r['v'] if r['k'] != r['v'] else r['k']:<10}"
                     f"{r['context']:>8}{r['estimate_bytes'] / MIB:>13.2f}{r['kv_bytes'] / MIB:>13.2f}"
                     f"{r['weights_bytes'] / MIB:>9.0f}{r['compute_bytes'] / MIB:>9.0f}{parts:>8.0f}{span:>40}"
                     f"{peak - parts:>+17.1f}")
    return lines
