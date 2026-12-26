"""Join the latest result records of several artifacts into one comparison (comparison/1)."""

import re

from quantkit.pins import KitError
from quantkit.results import read_records


def _latest(records, name, evidence="measured"):
    """{(metric, slice): record}: the last record written for this artifact for each metric and slice.

    A laptop brief keeps `measured` records only; a supplied-trace brief keeps `supplied-trace` only."""
    out = {}
    for r in records:
        if r["artifact"]["name"] == name and r["evidence"] == evidence:
            out[(r["metric"], r["slice"])] = r
    return out


LLM_METRICS = ("bits_per_weight", "peak_rss_bytes", "prompt_tokens_per_s", "gen_tokens_per_s", "exact_field",
               "perplexity")


TRACE_METRICS = ("needle_found", "ttft_ms", "itl_ms", "throughput_rps", "throughput_tokens_per_s")
TIMING_STATS = ("ttft_ms", "itl_ms")


def build_comparison(records, baseline, candidates, current_digest, allow_mixed=False, float_layers=None,
                     failure_example=None, evidence="measured"):
    """Returns (comparison dict, per-artifact summary list). `baseline` and `candidates` are file names.

    `float_layers` maps a file name to the layers an INT8 file leaves in float (None for a file that is not
    a QDQ file). It adds a column to the table, and an entry to the comparison, only when some file leaves one.
    """
    supplied = evidence == "supplied-trace"
    if supplied and any(r["evidence"] == "measured" for r in records):
        raise KitError("this brief holds a measured record: a supplied-trace brief compares supplied-trace records "
                       "only. Start the brief again with `qk manifest init --from-trace`")
    latest = {name: _latest(records, name, evidence) for name in [baseline, *candidates]}
    for name, found in latest.items():
        if not found:
            raise KitError(f"no {evidence} records for {name}: " + ("read the trace and score the replies first"
                           if supplied else "measure it first with `qk measure ...`"))
    wanted = ("file_bytes", "latency_ms", "accuracy", "recall_at_5", "index_bytes", "encode_ms")
    llm = ("exact_field", None) in latest[baseline]
    if llm:
        wanted += LLM_METRICS
    if supplied:
        wanted += TRACE_METRICS
    digests = {r["manifest_sha256"] for found in latest.values() for (m, s), r in found.items()
               if m in wanted}
    if len(digests) > 1 and not allow_mixed:
        raise KitError("these records were measured under different manifests; measure again under one "
                       "manifest, or pass --allow-mixed to compare them anyway")

    def accuracy_by_class(name):
        return {s: r["value"] for (m, s), r in latest[name].items()
                if m == "accuracy" and s and not s.startswith("split:")}

    base_classes = accuracy_by_class(baseline)

    def worst_slice(name):
        classes = accuracy_by_class(name)
        if name == baseline or not classes:
            return min(classes, key=classes.get) if classes else None
        return min(classes, key=lambda s: classes[s] - base_classes.get(s, 0.0))

    worst = {name: worst_slice(name) for name in latest}
    slices = {None} | {s for s in worst.values() if s}
    ordered = sorted(slices, key=lambda v: (v is not None, v or ""))

    def worst_template(name):
        """The template with the lowest exact_field for this artifact (ties: first by name), or None."""
        found = {s: r["value"] for (m, s), r in latest[name].items() if m == "exact_field" and (s or "").startswith("template:")}
        return min(sorted(found), key=found.get) if found else None

    def metric_slices(metric, name=None):
        """Accuracy has one row per slice; encode_ms only the per-query time; exact_field the overall value, the
        unwrapped diagnostic and the artifact's worst template; speeds their one slice; any other metric none."""
        if metric == "exact_field":
            return [None, "unwrapped", worst_template(name)] if worst_template(name) else [None, "unwrapped"]
        if metric in ("prompt_tokens_per_s", "gen_tokens_per_s", *TRACE_METRICS[1:]):
            return sorted({s for (m, s) in latest[name] if m == metric})
        return ordered if metric == "accuracy" else ["query"] if metric == "encode_ms" else [None]

    rows, summary = [], []
    for name in [baseline, *candidates]:
        for metric in wanted:
            for s in metric_slices(metric, name):
                if (metric, s) not in latest[name]:
                    continue
                record = latest[name][(metric, s)]
                base = latest[baseline].get((metric, s))
                delta = None if base is None or name == baseline else record["value"] - base["value"]
                row = {"artifact": name, "metric": metric, "slice": s, "value": record["value"],
                       "delta_vs_baseline": delta, "evidence": record["evidence"],
                       "mixed": record["manifest_sha256"] != current_digest}
                if supplied and metric in TIMING_STATS and record.get("stats"):
                    row["stats"] = {k: record["stats"].get(k) for k in ("n", "median", "p95", "min", "max")}
                rows.append(row)
        get = lambda m, s=None: latest[name].get((m, s))
        recall = get("recall_at_5")
        encoder = re.search(r"encoder=([^,]+)", recall["note"] or "") if recall else None
        summary.append({"artifact": name, "file_bytes": get("file_bytes"), "latency_ms": get("latency_ms"),
                        "accuracy": get("accuracy"), "recall_at_5": recall, "index_bytes": get("index_bytes"),
                        "encode_ms": get("encode_ms", "query"), "encoder": encoder.group(1) if encoder else "-",
                        "worst": worst[name], "float_layers": (float_layers or {}).get(name),
                        "worst_accuracy": get("accuracy", worst[name]) if worst[name] else None,
                        "bits_per_weight": get("bits_per_weight"), "peak_rss_bytes": get("peak_rss_bytes"),
                        "prompt": next((r for (m, s), r in latest[name].items() if m == "prompt_tokens_per_s"), None),
                        "gen": next((r for (m, s), r in latest[name].items() if m == "gen_tokens_per_s"), None),
                        "exact_field": get("exact_field"), "unwrapped": get("exact_field", "unwrapped"),
                        "worst_template": worst_template(name),
                        "worst_template_value": get("exact_field", worst_template(name)) if worst_template(name) else None,
                        "perplexity": get("perplexity")})
    comparison = {"schema": "comparison/1", "baseline": baseline, "candidates": list(candidates),
                  "rows": [{k: v for k, v in row.items() if k != "mixed" or (allow_mixed and v)} for row in rows]}
    if allow_mixed:
        comparison["allow_mixed"] = True        # module 13: `qk decide` reads this mark with the per-row `mixed`
    if failure_example is not None:
        comparison["failure_example"] = failure_example
    if float_layers and any(float_layers.get(n) for n in latest):
        comparison["float_layers"] = {n: float_layers.get(n) for n in [baseline, *candidates]}
    return comparison, summary, rows


def format_index_table(summary, rows):
    """Text lines for search indexes: one row per index file."""
    base = summary[0]
    width = max(len(s["artifact"]) for s in summary) + 4
    wide = max(len(s["encoder"]) for s in summary) + 2
    lines = [f"  {'index':<{width}}{'encoder':<{wide}}{'index_bytes':>12}{'smaller':>9}{'recall_at_5':>13}"
             f"{'delta':>9}{'encode_ms':>11}"]
    mixed = {r["artifact"] for r in rows if r["mixed"]}
    value = lambda rec, fmt: fmt.format(rec["value"]) if rec else "-"      # noqa: E731
    for s in summary:
        first = s is base
        size, recall = s["index_bytes"], s["recall_at_5"]
        smaller = f"{base['index_bytes']['value'] / size['value']:.2f}x" if size and base["index_bytes"] and not first else ""
        delta = (f"{recall['value'] - base['recall_at_5']['value']:+.4f}"
                 if recall and base["recall_at_5"] and not first else "")
        name = s["artifact"] + (" *" if s["artifact"] in mixed else "")
        lines.append(f"  {name:<{width}}{s['encoder']:<{wide}}{value(size, '{:.0f}'):>12}{smaller:>9}"
                     f"{value(recall, '{:.4f}'):>13}{delta:>9}{value(s['encode_ms'], '{:.2f}'):>11}")
    if mixed:
        lines.append("  * measured under a different manifest than the current one")
    return lines


def format_llm_table(summary, rows):
    """Text lines for GGUF files: one row per file."""
    base = summary[0]
    mixed = {r["artifact"] for r in rows if r["mixed"]}
    width = max(len(s["artifact"]) for s in summary) + 4
    worst = [f"{s['worst_template']}".replace("template:", "") for s in summary]
    wide = max([len("worst template")] + [len(w) + 8 for w in worst]) + 2

    def cell(rec, fmt):
        return fmt.format(rec["value"]) if rec else "-"

    lines = [f"  {'artifact':<{width}}{'file_bytes':>11}{'bits':>7}{'peak MiB':>9}{'prompt t/s':>11}{'gen t/s':>9}"
             f"{'fields':>8}{'delta':>8}{'unwrapped':>10}  {'worst template':<{wide}}{'perplexity':>11}"]
    for s, w in zip(summary, worst):
        exact = s["exact_field"]
        delta = f"{exact['value'] - base['exact_field']['value']:+.4f}" if exact and s is not base else ""
        peak = f"{s['peak_rss_bytes']['value'] / (1024 * 1024):.0f}" if s["peak_rss_bytes"] else "-"
        template = f"{w} {s['worst_template_value']['value']:.2f}" if s["worst_template_value"] else "-"
        name = s["artifact"] + (" *" if s["artifact"] in mixed else "")
        lines.append(f"  {name:<{width}}{cell(s['file_bytes'], '{:.0f}'):>11}{cell(s['bits_per_weight'], '{:.2f}'):>7}"
                     f"{peak:>9}{cell(s['prompt'], '{:.1f}'):>11}{cell(s['gen'], '{:.1f}'):>9}"
                     f"{cell(exact, '{:.4f}'):>8}{delta:>8}{cell(s['unwrapped'], '{:.4f}'):>10}  {template:<{wide}}"
                     f"{cell(s['perplexity'], '{:.2f}'):>11}")
    if mixed:
        lines.append("  * measured under a different manifest than the current one")
    return lines


def _float_cell(layers):
    return "-" if layers is None else "none" if not layers else f"{len(layers)} ({', '.join(layers)})"


def format_table(comparison, summary, rows):
    """Text lines: one row per artifact."""
    base = summary[0]
    if base["recall_at_5"]:
        return format_index_table(summary, rows)
    if base["exact_field"]:
        return format_llm_table(summary, rows)
    with_layers = "float_layers" in comparison
    cells = [_float_cell(s["float_layers"]) for s in summary]
    wide = max([len("float layers")] + [len(c) for c in cells])
    head = f"  {'float layers':<{wide}}" if with_layers else ""
    lines = [f"  {'artifact':<26}{'file_bytes':>11}{'smaller':>9}{head}{'latency_ms':>11}{'accuracy':>9}{'delta pp':>9}"
             f"  {'worst class':<12}{'class acc':>10}{'delta pp':>9}"]
    base_classes = {r["slice"]: r["value"] for r in comparison["rows"]
                    if r["artifact"] == base["artifact"] and r["metric"] == "accuracy"}
    mixed = {r["artifact"] for r in rows if r["mixed"]}

    def value(rec, fmt):
        return fmt.format(rec["value"]) if rec else "-"

    for s, cell in zip(summary, cells):
        size, acc, wa = s["file_bytes"], s["accuracy"], s["worst_accuracy"]
        smaller = (f"{base['file_bytes']['value'] / size['value']:.2f}x"
                   if size and base["file_bytes"] and s is not base else "")
        d_acc = f"{100 * (acc['value'] - base['accuracy']['value']):+.1f}" if acc and base["accuracy"] and s is not base else ""
        d_worst = ""
        if wa and s["worst"] in base_classes and s is not base:
            d_worst = f"{100 * (wa['value'] - base_classes[s['worst']]):+.1f}"
        worst_name = s["worst"].split(":", 1)[1] if s["worst"] else "-"
        lines.append(f"  {s['artifact'] + (' *' if s['artifact'] in mixed else ''):<26}"
                     f"{value(size, '{:.0f}'):>11}{smaller:>9}{f'  {cell:<{wide}}' if with_layers else ''}"
                     f"{value(s['latency_ms'], '{:.4f}'):>11}"
                     f"{value(acc, '{:.4f}'):>9}{d_acc:>9}  {worst_name:<12}{value(wa, '{:.4f}'):>9}{d_worst:>9}")
    if mixed:
        lines.append("  * measured under a different manifest than the current one")
    return lines


# ---- one layer, several methods (module 9) ----------------------------------------------------------------------

METHOD_ORDER = ("w4-rtn", "w4-gptq", "w4-awq")
OUTPUT_COLUMNS = (("output:tuning-invoice", "held-out invoice"), ("output:tuning-wiki", "held-out wiki"))


def build_layer_comparison(records, layer):
    """Join the latest `simulated` records of one layer across methods and calibration texts.

    Returns the comparison/1 dict: baseline `w4-rtn`, rows with precision, fit, metric, slice, value,
    delta_vs_baseline (against the w4-rtn row of the same slice) and evidence. Raises KitError when the layer has
    no records, or has both simulated and measured ones (a table never mixes them).
    """
    mine = [r for r in records if r["artifact"]["name"] == layer and r["artifact"]["precision"].startswith(("w4-", "w8a8"))]
    if not mine:
        raise KitError(f"no records for {layer}: run `qk ref methods` first")
    kinds = {r["evidence"] for r in mine}
    if len(kinds) > 1:
        raise KitError(f"{layer} has records with different evidence ({', '.join(sorted(kinds))}); one table holds "
                       "simulated rows or measured rows, not both")
    latest = {}
    for r in mine:
        if r["metric"] in ("weight_mse", "sqnr_db") and (r["slice"] or "").startswith("fit:"):
            latest[(r["artifact"]["precision"], r["metric"], r["slice"])] = r
    if not latest:
        raise KitError(f"no layer records for {layer}: run `qk ref methods --fit invoice` and `--fit wiki` first")
    rows = []
    for (precision, metric, slice_), r in sorted(latest.items(), key=lambda kv: (kv[0][2], METHOD_ORDER.index(kv[0][0])
                                                 if kv[0][0] in METHOD_ORDER else 9, kv[0][1])):
        base = latest.get(("w4-rtn", metric, slice_))
        rows.append({"artifact": layer, "precision": precision, "fit": slice_.split("/")[0], "metric": metric,
                     "slice": slice_, "value": r["value"],
                     "delta_vs_baseline": None if base is None else r["value"] - base["value"],
                     "evidence": r["evidence"]})
    return {"schema": "comparison/1", "baseline": "w4-rtn", "layer": layer, "rows": rows}


def format_layer_table(comparison):
    """Text lines: methods as rows (RTN once, it reads no data), the output slices as columns."""
    rows = comparison["rows"]
    value = {(r["precision"], r["fit"], r["metric"], r["slice"].split("/", 1)[1] if "/" in r["slice"] else None): r
             for r in rows}
    fits = sorted({r["fit"] for r in rows})
    evidence = sorted({r["evidence"] for r in rows})
    lines = [f"  {comparison['layer']}: output SQNR in dB (higher is better) on text the methods never saw; "
             f"every row evidence: {', '.join(evidence)}",
             f"  {'method':<9}{'fitted on':<14}" + "".join(f"{label:>18}{'vs rtn':>8}" for _, label in OUTPUT_COLUMNS)
             + f"{'weight_mse':>12}"]
    ordered = [("w4-rtn", fits[0])] + [(p, f) for f in fits for p in METHOD_ORDER[1:]]
    for precision, fit in ordered:
        cells = ""
        for tail, _ in OUTPUT_COLUMNS:
            r = value.get((precision, fit, "sqnr_db", tail))
            cells += (f"{r['value']:>18.2f}{r['delta_vs_baseline']:>+8.2f}" if r else f"{'-':>18}{'':>8}")
        w = value.get((precision, fit, "weight_mse", None))
        label = "no data" if precision == "w4-rtn" else fit.replace("fit:", "") + " text"
        lines.append(f"  {precision:<9}{label:<14}{cells}{(f'{w['value']:.2e}' if w else '-'):>12}")
    return lines


def build_supplied_comparison(records, folder):
    """Join records supplied with the course (evidence supplied-trace). Each must name the sha256 of the folder's
    manifest.json; the evidence label is kept."""
    import hashlib
    from pathlib import Path
    manifest = Path(folder) / "manifest.json"
    if not manifest.is_file():
        raise KitError(f"{folder}/manifest.json is missing: the supplied records name no manifest to check")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    wrong = [r for r in records if r["manifest_sha256"] != digest]
    if wrong:
        raise KitError(f"{len(wrong)} of {len(records)} supplied records do not match the sha256 of their manifest "
                       f"({manifest.name}); download the supplied files again")
    rows = [{"artifact": r["artifact"]["name"], "precision": r["artifact"]["precision"], "metric": r["metric"],
             "slice": r["slice"], "value": r["value"], "evidence": r["evidence"]} for r in records]
    return {"schema": "comparison/1", "supplied": True, "manifest_sha256": digest, "rows": rows}


ARM_OF_PRECISION = re.compile(r"^(?:(fp32)|(fp32-ft)|w\d+a\d+-(ptq|ftptq|qat))$")
ARM_ORDER = ("float", "float-ft", "ptq", "ftptq", "qat")
ARM_TITLE = {"float": "float pretrained", "float-ft": "float fine-tuned", "ptq": "A  PTQ",
             "ftptq": "B  fine-tune, then PTQ", "qat": "C  QAT, converted"}


def _arm(precision):
    m = ARM_OF_PRECISION.match(precision)
    if not m:
        return None
    return "float" if m.group(1) else "float-ft" if m.group(2) else m.group(3)


def build_arms_comparison(records, widths, digest):
    """Join the accuracy records of matched runs into one row per width and arm (comparison/1, `arms`).

    The newest record of each run wins, so measuring again replaces the earlier value instead of adding a run.
    """
    import statistics
    latest = {}
    for r in records:
        if r["metric"] != "accuracy" or not (r["slice"] or "").startswith("width:"):
            continue
        latest[(r["artifact"]["name"], r["slice"])] = r
    rows = []
    for width in widths:
        mine = [r for (name, slice_), r in latest.items() if slice_.split("/")[0] == f"width:{width}"]
        for arm in ARM_ORDER:
            runs = [r for r in mine if _arm(r["artifact"]["precision"]) == arm]
            if not runs:
                continue
            values = [r["value"] for r in runs]
            rows.append({
                "width": width, "arm": arm, "precision": runs[0]["artifact"]["precision"], "metric": "accuracy",
                "value": statistics.mean(values),
                "stats": {"n": len(values), "mean": statistics.mean(values), "min": min(values), "max": max(values),
                          "stdev": statistics.stdev(values) if len(values) > 1 else 0.0},
                "values": values, "evidence": runs[0]["evidence"]})
    if not rows:
        raise KitError("no accuracy records for any run folder: run `qk measure quality --runs DIR` first")
    return {"schema": "comparison/1", "arms": True, "manifest_sha256": digest, "rows": rows}


def format_arms_table(comparison):
    lines = []
    for width in sorted({r["width"] for r in comparison["rows"]}):
        rows = {r["arm"]: r for r in comparison["rows"] if r["width"] == width}
        lines.append(f"w{width}  accuracy on the test split (quantized rows are simulated)")
        lines.append(f"  {'arm':<26}{'precision':<14}{'mean':>8}{'min':>8}{'max':>8}{'n':>3}  evidence")
        for arm in ARM_ORDER:
            if arm not in rows:
                continue
            r, st = rows[arm], rows[arm]["stats"]
            spread = f"{st['min']:>8.4f}{st['max']:>8.4f}{st['n']:>3}" if st["n"] > 1 else f"{'n 1: no spread':>19}"
            lines.append(f"  {ARM_TITLE[arm]:<26}{r['precision']:<14}{st['mean']:>8.4f}{spread}  {r['evidence']}")
        a, b, c = rows.get("ptq"), rows.get("ftptq"), rows.get("qat")
        if a and b and c:
            ab_max = max(a["stats"]["max"], b["stats"]["max"])
            lines.append(f"  C - max(A, B)  {c['stats']['min'] - ab_max:+.4f}  "
                         f"(smallest C run {c['stats']['min']:.4f} minus the largest A or B run {ab_max:.4f})")
            if "float" in rows:
                lines.append(f"  C mean - float  {c['stats']['mean'] - rows['float']['stats']['mean']:+.4f}")
            overlap = a["stats"]["min"] <= b["stats"]["max"] and b["stats"]["min"] <= a["stats"]["max"]
            lines.append("  A and B: ranges overlap" if overlap else "  A and B: ranges do not overlap")
        lines.append("")
    return lines[:-1]


# ---- module 11: which change saves more memory ----------------------------------------------------------

MEMORY_FILES = {"weights_from": "llm-q8_0.gguf", "weights_to": "llm-q4_k_m.gguf"}
SLICE_CTX = re.compile(r"^ctx:(\d+)/k:(\w+)/v:(\w+)$")
MiB = 1024 * 1024


def _gib_or_mib(n):
    return f"{n / 1024**3:.2f} GiB" if n >= 1024**3 else f"{n / MiB:.2f} MiB"


def build_memory_comparison(records, digest):
    """Join the measured memory records of `qk measure cache` into the saving table (report/memory.json).

    Returns (report, lines, problems). `problems` is a list of what is missing; when it is not empty the report
    is None. Estimated records are listed apart and never enter a saving.
    """
    latest = {}
    for r in records:
        if r["evidence"] != "measured":
            continue
        m = SLICE_CTX.match(r["slice"] or "")
        if m and r["metric"] in ("kv_cache_bytes", "runtime_weights_bytes", "compute_buffer_bytes", "peak_rss_bytes"):
            latest[(r["artifact"]["name"], r["metric"], int(m.group(1)), m.group(2), m.group(3))] = r["value"]
    contexts = sorted({key[2] for key in latest})
    if not contexts:
        return None, [], ["no measured memory records: run `qk measure cache --runs m11/starter/cache-runs.toml "
                          "--module m11` first"]
    wf, wt = MEMORY_FILES["weights_from"], MEMORY_FILES["weights_to"]
    needed = [(wf, "f16"), (wt, "f16"), (wt, "q8_0")]
    problems = []
    for context in contexts:
        for file, cache in needed:
            for metric in ("kv_cache_bytes", "runtime_weights_bytes", "peak_rss_bytes"):
                if (file, metric, context, cache, cache) not in latest:
                    problems.append(f"context {context}: no {metric} record for {file} with a {cache} cache")
    if problems:
        return None, [], problems

    def get(file, metric, context, cache):
        return latest[(file, metric, context, cache, cache)]

    rows = []
    for context in contexts:
        w_rss = get(wf, "peak_rss_bytes", context, "f16") - get(wt, "peak_rss_bytes", context, "f16")
        w_rep = get(wf, "runtime_weights_bytes", context, "f16") - get(wt, "runtime_weights_bytes", context, "f16")
        c_rss = get(wt, "peak_rss_bytes", context, "f16") - get(wt, "peak_rss_bytes", context, "q8_0")
        c_rep = get(wt, "kv_cache_bytes", context, "f16") - get(wt, "kv_cache_bytes", context, "q8_0")
        rows.append({"context": context,
                     "weights_change": {"from": "q8_0", "to": "q4_k_m", "cache": "f16",
                                        "peak_rss_saving_bytes": round(w_rss), "reported_weights_saving_bytes": round(w_rep)},
                     "cache_change": {"from": "f16", "to": "q8_0", "weights": "q4_k_m",
                                      "peak_rss_saving_bytes": round(c_rss), "reported_kv_saving_bytes": round(c_rep)},
                     "larger_by_reported_parts": "weights" if w_rep >= c_rep else "cache",
                     "larger_by_peak_rss": "weights" if w_rss >= c_rss else "cache"})
    last = rows[-1]
    first = rows[0]
    per_token = last["cache_change"]["reported_kv_saving_bytes"] / (-(-last["context"] // 256) * 256)
    crossover = {"evidence": "calculation", "bytes_saved_per_token": per_token,
                 "weights_saving_bytes": first["weights_change"]["peak_rss_saving_bytes"],
                 "tokens": round(first["weights_change"]["peak_rss_saving_bytes"] / per_token) if per_token > 0 else None,
                 "note": "peak-RSS weights saving at the shortest context, divided by the reported cache bytes a q8_0 "
                         "cache saves per cached token; not measured"}
    estimated = [{"artifact": r["artifact"]["name"], "slice": r["slice"], "value": r["value"], "evidence": "estimated"}
                 for r in records if r["evidence"] == "estimated" and r["metric"] == "kv_cache_bytes"
                 and not r["artifact"]["name"].endswith(".gguf")]
    report = {"schema": "memory/1", "manifest_sha256": digest, "contexts": rows, "crossover": crossover,
              "estimated": [{"artifact": e["artifact"], "slice": e["slice"], "value": e["value"], "evidence": "estimated"}
                            for e in estimated], "cache_quality": []}
    lines = ["memory saved by each change, in MiB: the peak-RSS medians, then the runtime's own parts in brackets",
             f"  {'context':>8}  {'weights q8_0 to q4_k_m':>24}  {'cache f16 to q8_0':>20}  larger by parts / by peak RSS"]
    for r in rows:
        w, c = r["weights_change"], r["cache_change"]
        weights = f"{w['peak_rss_saving_bytes'] / MiB:.1f} [{w['reported_weights_saving_bytes'] / MiB:.0f}]"
        cache = f"{c['peak_rss_saving_bytes'] / MiB:.1f} [{c['reported_kv_saving_bytes'] / MiB:.1f}]"
        lines.append(f"  {r['context']:>8}  {weights:>24}  {cache:>20}  "
                     f"{r['larger_by_reported_parts']} / {r['larger_by_peak_rss']}")
    if crossover["tokens"]:
        lines.append(f"crossover (calculation, not measured): a q8_0 cache saves as much as the weights step at about "
                     f"{crossover['tokens']:,} cached tokens ({per_token:.0f} bytes saved per token)")
    if estimated:
        lines.append("estimated rows (from a configuration file, nothing measured):")
        for e in estimated:
            lines.append(f"  {e['artifact']}  {e['slice']}  {_gib_or_mib(e['value'])}  estimated")
    return report, lines, []


CACHE_ORDER = ("f16/f16", "q8_0/q8_0", "q4_0/q4_0", "q4_0/f16", "f16/q4_0")
_REPLY_NAME = re.compile(r"^(?P<stem>.+)-k(?P<k>[a-z0-9_]+)-v(?P<v>[a-z0-9_]+)\.jsonl$")


def build_cache_quality(replies_dir, stem):
    """One row per cache pair that has a reply file `<stem>-k<K>-v<V>.jsonl`, against the f16/f16 replies.

    Returns (rows, lines, problems). A row: cache, fields_correct, fields_total, records_correct, records_total,
    same_reply_as_f16, new_failures.
    """
    from pathlib import Path
    import json
    folder = Path(replies_dir)
    found = {}
    for path in sorted(folder.glob(f"{stem}-k*-v*.jsonl")):
        m = _REPLY_NAME.match(path.name)
        if m and m.group("stem") == stem:
            found[f"{m.group('k')}/{m.group('v')}"] = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if "f16/f16" not in found:
        return [], [], [f"no replies for the f16 cache of {stem}: run `qk measure extraction ... --cache f16` first"]
    base = found["f16/f16"]
    base_reply = {r["id"]: r["reply"] for r in base}
    base_ok = {r["id"]: all(r["flags"].values()) for r in base}
    order = [p for p in CACHE_ORDER if p in found] + sorted(p for p in found if p not in CACHE_ORDER)
    rows = []
    for pair in order:
        replies = found[pair]
        rows.append({"cache": pair.split("/")[0] if pair.split("/")[0] == pair.split("/")[1] else pair,
                     "k": pair.split("/")[0], "v": pair.split("/")[1],
                     "fields_correct": sum(sum(r["flags"].values()) for r in replies),
                     "fields_total": sum(len(r["flags"]) for r in replies),
                     "records_correct": sum(all(r["flags"].values()) for r in replies), "records_total": len(replies),
                     "same_reply_as_f16": sum(base_reply.get(r["id"]) == r["reply"] for r in replies),
                     "new_failures": [r["id"] for r in replies
                                      if not all(r["flags"].values()) and base_ok.get(r["id"]) is True]})
    lines = [f"{'cache K/V':<12}{'fields correct':>16}{'records correct':>17}{'same reply as f16':>20}  new failures against f16"]
    for r in rows:
        lines.append(f"{r['cache']:<12}{r['fields_correct']:>10} of {r['fields_total']:<3}{r['records_correct']:>11} of "
                     f"{r['records_total']:<3}{r['same_reply_as_f16']:>14} of {r['records_total']:<3}  "
                     f"{', '.join(map(str, r['new_failures'])) or 'none'}")
    return rows, lines, []
