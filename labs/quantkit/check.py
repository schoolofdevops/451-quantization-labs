"""Check a module's work folder: manifest, result records, predictions and the written artifact."""

import json
import re
from pathlib import Path

from quantkit.manifest import manifest_sha256
from quantkit.predictions import read_predictions, steps_for
from quantkit.results import read_records
from quantkit.schemas import validate

FORMAT_LABELS = ("int4", "nf4", "fp4-e2m1", "mxfp4", "mxfp4-roundup", "nvfp4", "int8", "fp8-e4m3", "fp8-e5m2", "mxfp8",
                 "int8-tensor", "fp8-e4m3-tensor", "fp8-e5m2-tensor", "fp8-e4m3-noscale")
AUDIT_VERDICTS = ("runs-low-precision", "runs-fallback", "does-not-run", "unknown")

# The written artifact each module must produce, with its required headings.
REPORTS = {
    "m1": ("baseline-card.md", ["Model", "Workload", "Hardware", "Three measurements"]),
    "m7": ("incident-report.md", ["First divergent layer", "Affected class", "Evidence", "Fixes tried",
                                  "Fix chosen"]),
    "m9": ("method-note.md", ["Question", "Layer and data", "Results", "Calibration", "Recommendation"]),
    "m10": ("qat-note.md", ["Question", "Arms and settings", "Results", "The control", "Speed and size",
                            "Recommendation"]),
    "m11": ("serving-note.md", ["Question", "Memory breakdown", "Which change saves more",
                                "Cache precision and quality", "Serving trace", "Recommendation"]),
    "m12": ("audit.md", ["Dtype", "Packing", "Operators", "Execution evidence", "Verdict"]),
    "m13": ("decision.md", ["Brief", "Thresholds", "Baseline and alternatives", "Measurements",
                            "Failure example", "Decision", "Rollback condition"]),
}


def _sections(markdown):
    """Map each heading (lower case) to the text under it, up to the next heading."""
    sections, current = {}, None
    for line in markdown.splitlines():
        m = re.match(r"^#{1,6}\s+(.*?)\s*$", line)
        if m:
            current = m.group(1).lower()
            sections[current] = ""
        elif current is not None:
            sections[current] += line.strip()
    return sections


M8_METRICS = ("bits_per_weight", "peak_rss_bytes", "prompt_tokens_per_s", "gen_tokens_per_s", "exact_field")
M8_REASONS = ("value", "nested", "missing-key", "not-json")


def _check_m8(work, manifest, records):
    """Module 8: a decoding block, five metrics for four files, four reply files, a comparison with a failure example."""
    problems = []
    if not manifest.get("decoding"):
        problems.append("manifest.json: no decoding block; run `qk manifest init --module m8 ... --runtime llama.cpp`")
    for metric in M8_METRICS:
        artifacts = {r["artifact"]["name"] for r in records
                     if r.get("metric") == metric and r.get("evidence") == "measured"
                     and (metric != "exact_field" or r.get("slice") is None)}
        if len(artifacts) < 4:
            how = {"bits_per_weight": "qk measure size", "peak_rss_bytes": "qk measure memory",
                   "prompt_tokens_per_s": "qk measure speed", "gen_tokens_per_s": "qk measure speed",
                   "exact_field": "qk measure extraction"}[metric]
            problems.append(f"results.jsonl: {metric} records for four files are needed (found {len(artifacts)}); "
                            f"run `{how}` on each file")
    replies = sorted((work / "replies").glob("*.jsonl")) if (work / "replies").is_dir() else []
    if len(replies) < 4:
        problems.append(f"replies: reply files for four files are needed (found {len(replies)}); "
                        "run `qk measure extraction` on each file")
    for path in replies:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(row.get("flags", {}).values()) and row.get("reason") not in M8_REASONS:
                problems.append(f"replies/{path.name}: record {row.get('id')} fails with no reason from "
                                f"{', '.join(M8_REASONS)}")
    comparison = work / "report" / "comparison.json"
    if not comparison.is_file():
        problems.append("report/comparison.json: missing; run `qk compare ... --failure-example ID:FILE`")
    elif "failure_example" not in json.loads(comparison.read_text()):
        problems.append("report/comparison.json: no failure_example; run `qk compare ... --failure-example ID:FILE` "
                        "with a record that fails for that file")
    return problems


M9_METHODS = ("w4-rtn", "w4-gptq", "w4-awq")
M9_FITS = ("invoice", "wiki")


def _check_m9(work, records):
    """Module 9: three methods fitted on two texts for one layer, the two-input example, SmoothQuant at W8A8, a comparison."""
    problems = []
    layer = [r for r in records if r["artifact"]["name"].startswith("layer") and r.get("evidence") == "simulated"]
    for precision in M9_METHODS:
        for fit in M9_FITS:
            mine = [r for r in layer if r["artifact"]["precision"] == precision
                    and (r["slice"] or "").startswith(f"fit:{fit}")]
            slices = {r["slice"] for r in mine if r["metric"] == "sqnr_db"}
            if not any(r["metric"] == "weight_mse" for r in mine) or not {
                    f"fit:{fit}/output:tuning-invoice", f"fit:{fit}/output:tuning-wiki"} <= slices:
                problems.append(f"results.jsonl: no {precision} records for fit:{fit}; "
                                f"run `qk ref methods <layer file> --fit {fit} --module m9`")
    for precision in ("w4-rtn", "w4-gptq"):
        if not any(r["artifact"]["name"] == "two-input" and r["artifact"]["precision"] == precision
                   and r["metric"] == "output_mse" for r in records):
            problems.append(f"results.jsonl: no two-input {precision} record; run `qk ref two-input --module m9`")
    for precision in ("w8a8", "w8a8-smooth"):
        if not any(r["artifact"]["precision"] == precision and r["metric"] == "sqnr_db" for r in layer):
            problems.append(f"results.jsonl: no {precision} record; run `qk ref smooth <layer file> --alpha 0.5 --module m9`")
    comparison = work / "report" / "comparison.json"
    if not comparison.is_file():
        problems.append("report/comparison.json: missing; run `qk compare --layer layer12.q_proj --module m9`")
    else:
        rows = json.loads(comparison.read_text()).get("rows", [])
        found = {(r.get("precision"), r.get("fit")) for r in rows if r.get("evidence") == "simulated"}
        wanted = {(p, f"fit:{f}") for p in M9_METHODS for f in M9_FITS}
        if wanted - found or any(r.get("evidence") != "simulated" for r in rows):
            problems.append("report/comparison.json: rows for three methods and two calibration texts, all "
                            "simulated, are needed; run `qk compare --layer layer12.q_proj --module m9` again")
    return problems


M10_WIDTHS = (2, 3, 4)
M10_SEEDS = (1, 2, 3, 4, 5)
M10_ARMS = ("ptq", "ftptq", "qat", "float-ft")


def _check_m10(work, records):
    """Module 10: matched runs for three widths, their records, one speed and one size pair, the comparison."""
    problems = []
    for width in M10_WIDTHS:
        folder = work / "runs" / f"w{width}"
        wanted = ["float", "ptq"] + [f"{arm}-seed{seed}" for arm in ("float-ft", "ftptq", "qat") for seed in M10_SEEDS]
        missing = [name for name in wanted if not (folder / name / "run.json").is_file()]
        if missing:
            problems.append(f"runs/w{width}: no run for {', '.join(missing)}; "
                            f"run `qk arms run --recipe m10/starter/recipe.py --bits {width} --seeds 1,2,3,4,5 --module m10`")
        accuracy = {}
        wall = set()
        for r in records:
            if (r.get("slice") or "").split("/")[0] != f"width:{width}":
                continue
            if r["metric"] == "accuracy":
                accuracy.setdefault(r["artifact"]["precision"], set()).add(r["slice"])
            if r["metric"] == "train_wall_s":
                wall.add((r["artifact"]["precision"], r["slice"]))
        for precision, count in (("fp32", 1), ("fp32-ft", 5), (f"w{width}a8-ptq", 1), (f"w{width}a8-ftptq", 5),
                                 (f"w{width}a8-qat", 5)):
            if len(accuracy.get(precision, ())) < count:
                problems.append(f"results.jsonl: {count} accuracy record(s) for {precision} at width {width} are "
                                f"needed (found {len(accuracy.get(precision, ()))}); run "
                                f"`qk measure quality --runs m10/work/runs/w{width} --module m10`")
        if len([w for w in wall if w[0] == f"w{width}a8-qat"]) < len(M10_SEEDS):
            problems.append(f"results.jsonl: train_wall_s records for w{width}a8-qat are needed; run "
                            f"`qk measure quality --runs m10/work/runs/w{width} --module m10`")
    for metric, how in (("latency_ms", "qk arms speed m10/work/runs/w2 --threads 1"),
                        ("file_bytes", "qk measure size m10/work/runs/w2/<run>/model.pt")):
        found = {r["artifact"]["precision"] for r in records if r["metric"] == metric and r["evidence"] == "measured"}
        for precision in ("fp32", "w2a8-qat"):
            if precision not in found:
                problems.append(f"results.jsonl: no {metric} record for {precision}; run `{how} --module m10`")
    comparison = work / "report" / "comparison.json"
    if not comparison.is_file():
        problems.append("report/comparison.json: missing; run `qk compare --arms m10/work/runs --module m10`")
    else:
        rows = json.loads(comparison.read_text()).get("rows", [])
        wrong = [r for r in rows if r.get("arm") in ("ptq", "ftptq", "qat") and r.get("evidence") != "simulated"]
        if len(rows) != 15 or wrong:
            problems.append("report/comparison.json: 15 rows (three widths, five arms), quantized rows simulated, are "
                            "needed; run `qk compare --arms m10/work/runs --module m10` again")
    return problems


M11_FILES = ("llm-q8_0.gguf", "llm-q4_k_m.gguf")
M11_CACHES = ("f16", "q8_0")
M11_CONTEXTS = (512, 32768)
M11_PAIRS = ("f16/f16", "q8_0/q8_0", "q4_0/q4_0", "q4_0/f16", "f16/q4_0")
M11_METRICS = ("kv_cache_bytes", "runtime_weights_bytes", "compute_buffer_bytes", "peak_rss_bytes")
M11_TOLERANCE_BYTES = 5243                       # 0.005 MiB: the runtime prints MiB with two decimals


def _check_m11(work, records):
    """Module 11: eight memory rows with their estimates, the saving table, five cache pairs, two CPU traces."""
    problems = []
    measured = {(r["artifact"]["name"], r["metric"], r["slice"]): r for r in records if r.get("evidence") == "measured"}
    estimated = {(r["artifact"]["name"], r["slice"]): r for r in records
                 if r.get("evidence") == "estimated" and r["metric"] == "kv_cache_bytes"}
    for file in M11_FILES:
        for cache in M11_CACHES:
            for context in M11_CONTEXTS:
                slice_ = f"ctx:{context}/k:{cache}/v:{cache}"
                for metric in M11_METRICS:
                    r = measured.get((file, metric, slice_))
                    if r is None:
                        problems.append(f"results.jsonl: no {metric} record for {file} ({slice_}); run "
                                        "`qk measure cache --runs m11/starter/cache-runs.toml --module m11`: "
                                        "all eight rows must succeed in one run")
                    elif metric == "peak_rss_bytes" and (r.get("stats") or {}).get("n") != 3:
                        problems.append(f"results.jsonl: peak_rss_bytes for {file} ({slice_}) needs stats.n 3 "
                                        "(three repetitions); run `qk measure cache` with repetitions = 3")
                kv, est = measured.get((file, "kv_cache_bytes", slice_)), estimated.get((file, slice_))
                if kv and est is None:
                    problems.append(f"results.jsonl: no estimated kv_cache_bytes for {file} ({slice_}); run "
                                    "`qk estimate memory ... --impl m11/starter/estimate.py --module m11`")
                elif kv and abs(kv["value"] - est["value"]) > M11_TOLERANCE_BYTES:
                    problems.append(f"{file} ({slice_}): estimate and report differ ({est['value']} against "
                                    f"{kv['value']} bytes); compare the cells in the runtime's llama_kv_cache line with "
                                    "the context your estimator rounds to")
    memory = work / "report" / "memory.json"
    if not memory.is_file():
        problems.append("report/memory.json: missing; run `qk compare --memory --module m11`")
    else:
        report = json.loads(memory.read_text())
        if len(report.get("contexts", [])) < 2:
            problems.append("report/memory.json: the saving table for two contexts is missing; run `qk compare --memory --module m11`")
        if len(report.get("cache_quality", [])) < 5:
            problems.append(f"report/memory.json: five cache_quality rows are needed (found {len(report.get('cache_quality', []))}); "
                            "run `qk compare --cache-quality m11/work/llm-q4_k_m.gguf --module m11`")
    for pair in M11_PAIRS:
        k, v = pair.split("/")
        if ("llm-q4_k_m.gguf", "exact_field", f"k:{k}/v:{v}") not in measured:
            problems.append(f"results.jsonl: no exact_field record for llm-q4_k_m.gguf at cache {pair}; run "
                            f"`qk measure extraction m11/work/llm-q4_k_m.gguf --precision q4_k_m --cache {pair if k != v else k} --module m11`")
    for level in (1, 4):
        path = work / "traces" / f"cpu-conc{level}.json"
        if not path.is_file():
            problems.append(f"traces/cpu-conc{level}.json: missing; run `qk trace run --requests m11/work/requests-16.jsonl "
                            "--weights m11/work/llm-q4_k_m.gguf --slots 4 --context 8192 --cache f16 --concurrency 1 4 --module m11`")
            continue
        trace = json.loads(path.read_text())
        for p in validate("trace", trace):
            problems.append(f"traces/{path.name}: {p}")
        if len(trace.get("requests", [])) != 16:
            problems.append(f"traces/{path.name}: 16 requests are needed (found {len(trace.get('requests', []))})")
        for metric in ("ttft_ms", "itl_ms", "throughput_rps", "throughput_tokens_per_s"):
            if not any(r["metric"] == metric and r["slice"] == f"conc:{level}" for r in records):
                problems.append(f"results.jsonl: no {metric} record for conc:{level}; run `qk trace read "
                                "m11/work/traces/cpu-conc1.json m11/work/traces/cpu-conc4.json --module m11`")
    return problems


M12_AUDITS = ("llm-q4_k_m@cpu.json", "llm-q4_k_m@apple-m4-gpu.json", "cnn-int8-narrow@cpu.json", "fp8-layer@cpu.json",
              "qwen2.5-0.5b-fp8-dynamic@cpu.json")
M12_TENSORS = ("q_proj", "down_proj")


def _check_m12(work, records):
    """Module 12: format records for two tensors, five audit files, the audit report with a verdict for each, no TODO."""
    problems = []
    for key in M12_TENSORS:
        for label in FORMAT_LABELS:
            for metric in ("sqnr_db", "weight_mse", "bits_per_weight"):
                if not any(r.get("evidence") == "simulated" and r["metric"] == metric and r["artifact"]["precision"] == label
                           and (r["slice"] or "").startswith(f"weight:{key}/") for r in records):
                    problems.append(f"results.jsonl: no {metric} record for {label} on {key}; run "
                                    "`qk ref formats m12/supplied/layer12.npz --key q_proj down_proj --impl "
                                    "m12/starter/formats.py --module m12`")
                    break
            else:
                continue
            break
        else:
            continue
        break
    audits = {}
    for name in M12_AUDITS:
        path = work / "audit" / name
        if not path.is_file():
            problems.append(f"audit/{name}: missing; run the `qk audit` step for {name.split('@')[0]}")
            continue
        audit = json.loads(path.read_text())
        for p in validate("audit", audit):
            problems.append(f"audit/{name}: {p}")
        audits[name] = audit
    report = work / "report" / "audit.md"
    if report.is_file():
        text = report.read_text()
        if "## Verdict" in text:
            lines = [l.strip() for l in text.split("## Verdict", 1)[1].splitlines() if l.strip().startswith("- ")]
            if not lines:
                problems.append("report/audit.md: no verdict lines under '## Verdict'; run `qk audit --report --module m12`")
            for line in lines:
                m = re.match(r"^- (.+?): ([A-Za-z-]+)", line)
                if m is None:
                    problems.append(f"report/audit.md: cannot read the verdict line '{line}'")
                elif m.group(2) == "TODO":
                    problems.append(f"report/audit.md: the verdict of '{m.group(1)}' is still TODO; replace it with "
                                    "runs-low-precision, runs-fallback, does-not-run or unknown")
                elif m.group(2) not in AUDIT_VERDICTS:
                    problems.append(f"report/audit.md: the verdict of '{m.group(1)}' is '{m.group(2)}', which is not one of "
                                    "runs-low-precision, runs-fallback, does-not-run, unknown")
    return problems


def parts_checked(module):
    """What `check_work` looks at for this module, in words."""
    parts = ["manifest", "result records"]
    if module == "m8":
        parts.append("replies and comparison")
    if module in ("m9", "m10"):
        parts.append("comparison")
    if module == "m11":
        parts.append("memory report and traces")
    if module == "m12":
        parts.append("format records and audit files")
    if module in REPORTS:
        parts.append("report")
    if module == "m13":
        parts.append("decision record")
    if steps_for(module):
        parts.append("predictions")
    return parts


def check_work(work, module):
    """Return a list of problems found in `work` (empty when everything is in place)."""
    work = Path(work)
    problems = []

    manifest_path = work / "manifest.json"
    if not manifest_path.is_file():
        return [f"{manifest_path.name}: missing; run `qk manifest init` first"]
    try:
        manifest = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as e:
        return [f"manifest.json: not valid JSON ({e})"]
    problems += [f"manifest.json: {p}" for p in validate("manifest", manifest)]
    digest = manifest_sha256(manifest_path)

    results_path = work / "results.jsonl"
    records = read_records(results_path) if results_path.is_file() else []
    if not records:
        problems.append("results.jsonl: no result records yet")
    for n, record in enumerate(records, start=1):
        problems += [f"results.jsonl line {n}: {p}" for p in validate("result", record)]
        # module 9's layer records score arrays, not a runtime, so a rewritten manifest does not void them
        if module == "m13":                  # lineage is checked against work/manifests/ by the decision logic below
            continue
        if record.get("manifest_sha256") != digest and not (module == "m9" and record.get("evidence") == "simulated"):
            problems.append(f"results.jsonl line {n}: measured under a different manifest; "
                            "the manifest changed after this measurement")

    predictions_path = work / "predictions.jsonl"
    try:
        predictions = read_predictions(predictions_path)
    except json.JSONDecodeError as e:
        predictions = []
        problems.append(f"predictions.jsonl: not valid JSON ({e})")
    for n, record in enumerate(predictions, start=1):
        problems += [f"predictions.jsonl line {n}: {p}" for p in validate("prediction", record)]
    stored = {r.get("step") for r in predictions}
    brief_folder = work.parent.name == "briefs"
    required = [] if (module == "m13" and brief_folder) else steps_for(module)
    for step in required:
        if step not in stored:
            problems.append(f"predictions.jsonl: no prediction for step {step}; "
                            f"run `qk predict {step} --answer \"...\"`")

    if module == "m5":
        by_artifact = {r["artifact"]["name"] for r in records
                       if r.get("metric") == "accuracy" and r.get("slice") is None}
        if len(by_artifact) < 2:
            problems.append("results.jsonl: accuracy records for at least two artifacts are needed "
                            f"(found {len(by_artifact)}); run `qk measure quality` on the float and the INT8 file")

    if module == "m6":
        indexes = {r["artifact"]["name"] for r in records
                   if r.get("metric") == "recall_at_5" and r.get("slice") is None}
        if len(indexes) < 4:
            problems.append("results.jsonl: recall_at_5 records for four index files are needed "
                            f"(found {len(indexes)}); run `qk measure quality ... --data faq --index <file>` "
                            "on the four index files")

    if module == "m7":
        artifacts = {r["artifact"]["name"] for r in records
                     if r.get("metric") == "accuracy" and r.get("slice") is None}
        if len(artifacts) < 4:
            problems.append("results.jsonl: accuracy records for four artifacts are needed "
                            f"(found {len(artifacts)}); run `qk measure quality` on the float file, the "
                            "regressed file and the repaired files")
        compared = {r["artifact"]["name"] for r in records
                    if r.get("metric") == "sqnr_db" and (r.get("slice") or "").startswith("tensor:")}
        if len(compared) < 2:
            problems.append("results.jsonl: sqnr_db records with a tensor: slice for two quantized files are "
                            f"needed (found {len(compared)}); run `qk diff-layers` on the regressed file and "
                            "on a repaired one")

    if module == "m8":
        problems += _check_m8(work, manifest, records)

    if module == "m9":
        problems += _check_m9(work, records)

    if module == "m10":
        problems += _check_m10(work, records)

    if module == "m11":
        problems += _check_m11(work, records)

    if module == "m12":
        problems += _check_m12(work, records)

    if module == "m13":
        from quantkit.decide.verify import check_m13
        problems += check_m13(work, manifest, records, work / "report" / "comparison.json", not brief_folder)
        for step in required:
            seen = next((r for r in predictions if r.get("step") == step), None)
            if seen is not None and not seen.get("observed"):
                problems.append(f"predictions.jsonl: step {step} has no observed answer; "
                                f"run `qk predict {step} --observed \"...\"`")

    if module in REPORTS:
        name, headings = REPORTS[module]
        report = work / "report" / name
        if not report.is_file():
            problems.append(f"report/{name}: missing")
        else:
            sections = _sections(report.read_text())
            for heading in headings:
                if heading.lower() not in sections:
                    problems.append(f"report/{name}: heading '{heading}' is missing")
                elif not sections[heading.lower()]:
                    problems.append(f"report/{name}: nothing is written under '{heading}'")
    return problems
