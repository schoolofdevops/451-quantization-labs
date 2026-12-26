"""The `qk` command.

Exit codes, the same for every subcommand:
  0  the command ran and the result is acceptable
  1  the command ran correctly and the answer is no (a check or a threshold failed)
  2  the command could not do its job (bad arguments, a missing file or tool, no manifest)
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from quantkit import arms as arms_data
from quantkit import ref
from quantkit.compare import (build_arms_comparison, build_cache_quality, build_comparison, build_memory_comparison, build_layer_comparison,
                              build_supplied_comparison, format_arms_table, format_layer_table, format_table)
from quantkit.check import check_work, parts_checked
from quantkit.estimate import (bytes_per_token, cache_bytes, cells, compare_impl, human, pair_label, parse_bytes,
                               shape_of, split_pair)
from quantkit.manifest import build_manifest, manifest_sha256, write_manifest
from quantkit.paths import BRIEFS, work_dir
from quantkit.data import faq as faq_data, fashion_mnist, invoices
from quantkit.measure.layers import compare_files, float_layers_of, format_comparison
from quantkit.measure.gguf_info import (bits_per_weight, by_role, by_type, read_gguf, sampling_line,
                                         total_elements, unaligned_rows)
from quantkit.measure.cache import differs, format_rows, load_runs, measure_rows
from quantkit.measure.extraction import (ask_all, failure_example, new_failures, read_replies, score_all,
                                         supplied_replies, write_replies)
from quantkit.measure.llama import llama_version, run_bench, run_perplexity
from quantkit.measure.encode import Encoder, load_tokenizer
from quantkit.measure.latency import (measure_latency, measure_latency_by_length, profile_kernels,
                                       summarize)
from quantkit.measure.memory import peak_rss_bytes
from quantkit.measure.size import (file_bytes, group_tensors, onnx_node_counts, onnx_tensor_bytes, operator_rows,
                                   safetensors_files, safetensors_tensors)
from quantkit.measure.quality import class_report, macro_f1, predict_labels, predict_positive
from quantkit.measure.retrieval import Index, rank, recall_at_k, search
from quantkit import audit_cli, formats_cli
from quantkit.decide import cli as decide_cli
from quantkit import trace as trace_kit
from quantkit.pins import KitError, find_labs_root, load_pins, verify_model_file
from quantkit.predictions import record_observation, record_prediction, step_info
from quantkit.ref import methods as toy
from quantkit.ref import nf4 as nf4_ref
from quantkit.ref.numberline import number_line
from quantkit.ref.verify import kinds_in, load_implementation, load_module, verify
from quantkit.results import append_record, make_record, read_records
from quantkit.schemas import validate

PRECISIONS = ["fp32", "fp32-ft", "w2a8-ptq", "w2a8-ftptq", "w2a8-qat", "w3a8-ptq", "w3a8-ftptq", "w3a8-qat",
              "w4a8-ptq", "w4a8-ftptq", "w4a8-qat", "fp16", "bf16", "int8", "int8-dynamic", "int8-static", "int8-qat", "int4", "nf4", "fp8-e4m3",
              "fp8-e5m2", "mxfp4", "nvfp4", "fp4-e2m1", "mxfp4-roundup", "mxfp8", "fp8-e4m3-tensor", "fp8-e5m2-tensor",
              "int8-tensor", "fp8-e4m3-noscale", "fp8-dynamic", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k",
              "w4-rtn", "w4-gptq", "w4-awq", "w8a8", "w8a8-smooth"]
MIB = 1024 * 1024
BIT_PAIR = re.compile(r"^w(\d+)a(\d+)$")
LAYER_ARRAYS = ["weight", "stored_codes", "stored_scale", "stored_zero_point", "input", "input_codes",
                "input_scale", "input_zero_point", "bias"]


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise KitError(message)


def _module_number(module):
    return int(module[1:])


def _mib(n):
    return f"{n / MIB:.1f} MiB"


_BRIEF = None          # set by main() from --brief: the capstone brief whose folder every command works in


def _work(root, module):
    return work_dir(root, module, _BRIEF)


def _manifest_digest(root, module):
    path = _work(root, module) / "manifest.json"
    if not path.is_file():
        raise KitError(f"no manifest for {module}: run `qk manifest init --module {module} ...` first")
    return manifest_sha256(path)


def cmd_pins(args):
    root = find_labs_root()
    pins = load_pins(root)
    print(f"python    {pins['python']} (running {sys.version_info.major}.{sys.version_info.minor})")
    for key, model in pins.get("models", {}).items():
        print(f"model     {key}: {model['repo']} @ {model['revision']}")
        if verify_model_file(root, key):
            print(f"          file matches the pinned sha256")
    if args.module and _module_number(args.module) == 13:        # the capstone names the four files under review
        for key, model in pins.get("models", {}).items():
            for precision in ("f16", "q8_0", "q4_k_m", "q3_k_m"):
                if precision in model.get("gguf", {}):
                    print(f"gguf      {precision:<7} {model['gguf'][precision]}")
    for key, data in pins.get("datasets", {}).items():
        print(f"dataset   {key}: {data['source']} @ {data['revision']}")
    missing_now = []
    for name, tool in pins.get("tools", {}).items():
        program = tool["probe"].split()[0]
        if shutil.which(program):
            print(f"tool      {name}: found")
            if name == "llama.cpp":
                found = llama_version(program)["version"]
                print(f"llama.cpp {found} (pinned {tool['version']})" if tool.get("version")
                      else f"llama.cpp {found} (no version pinned)")
                if tool.get("version") and found != tool["version"]:
                    print(f"warning   llama.cpp {found} is not the pinned {tool['version']}: byte counts, file "
                          "checksums and replies may differ from the course's")
        else:
            print(f"tool      {name}: not found (needed from {tool['from']})")
            if args.module and _module_number(args.module) >= _module_number(tool["from"]):
                missing_now.append(name)
    if args.module:
        _print_environments(root, pins, args.module)
    if missing_now:
        raise KitError(f"missing tool needed for {args.module}: {', '.join(missing_now)}")
    return 0


def _print_environments(root, pins, module):
    """The module's own torch environments: what they pin, and whether each one is built."""
    for name, env in pins.get("environments", {}).items():
        if _module_number(module) < _module_number(env["from"]):
            continue
        label = f"environment {name}" + (" (optional)" if env.get("optional") else "")
        ready = root / env["path"] / ".ready"
        if ready.is_file():
            found = json.loads(ready.read_text())
            shown = "  ".join(f"{k} {found['versions'][k]}" for k in ("torch", "torchao", "bitsandbytes", "peft")
                              if k in found["versions"])
            engine = f"  engine {found['engine']}" if found.get("engine") not in (None, "none") else ""
            print(f"{label}: ready  {shown}{engine}")
        else:
            script = "m10/get-qlora.sh" if env.get("optional") else "m10/setup.sh"
            print(f"{label}: not built (run bash {script})")
        constraints = root / env["constraints"]
        if constraints.is_file():
            print(f"          {env['constraints']}: " + ", ".join(constraints.read_text().split()))


def cmd_manifest_init(args):
    root = find_labs_root()
    if args.from_trace:
        return _manifest_from_trace(root, args)
    if not args.model or not args.runtime or not args.data:
        raise KitError("give --model, --data and --runtime (or --from-trace DIR)")
    manifest = build_manifest(
        root, module=args.module, model_key=args.model, parameters=args.parameters, data_key=args.data,
        test_split=args.test_split, test_count=args.test_count, runtime=args.runtime,
        provider=args.provider, device_id=args.device_id, device_class=args.device_class,
        threads=args.threads, batch=args.batch, warmup=args.warmup, repetitions=args.repetitions,
        calibration_split=args.calibration_split, calibration_count=args.calibration_count,
        calibration_selection=args.calibration_selection, sequence_lengths=args.sequence_lengths,
        tuning_split=args.tuning_split, tuning_count=args.tuning_count, tuning_selection=args.tuning_selection,
        context=args.context, temperature=args.temperature, max_tokens=args.max_tokens,
        load_mode=args.load_mode, from_gguf=args.from_gguf)
    problems = validate("manifest", manifest)
    if problems:
        raise KitError("manifest is not valid: " + "; ".join(problems))
    work = _work(root, args.module)
    write_manifest(work, manifest)
    device = manifest["device"]
    print(f"wrote {work.relative_to(root).as_posix()}/manifest.json")
    print(f"model     {manifest['model']['repo']} @ {manifest['model']['revision'][:12]}")
    print(f"runtime   {manifest['runtime']['name']} {manifest['runtime']['version']}")
    print(f"device    {device['id']}: {device['cpu']}, {device['cores']} cores, {_mib(device['ram_bytes'])} RAM")
    return 0


def _manifest_from_trace(root, args):
    from quantkit.decide.thresholds import manifest_from_trace
    folder = Path(args.from_trace)
    count = trace_kit.check_sums(folder)
    manifest = manifest_from_trace(root, folder, args.module, args.test_count or 24)
    problems = validate("manifest", manifest)
    if problems:
        raise KitError("manifest is not valid: " + "; ".join(problems))
    work = _work(root, args.module)
    write_manifest(work, manifest)
    print(f"{folder.name}: all {count} files match SHA256SUMS")
    print(f"wrote {work.relative_to(root).as_posix()}/manifest.json")
    print(f"model     {manifest['model']['repo']} @ {manifest['model']['revision'][:12]}")
    print(f"runtime   {manifest['runtime']['name']} {manifest['runtime']['version']}")
    device = manifest["device"]
    print(f"device    {device['id']}: {device['accelerator']}, from the supplied capture (this machine is not recorded)")
    return 0


def cmd_estimate_memory(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    sources = [Path(f) for f in args.files] + ([Path(args.config)] if args.config else [])
    if not sources:
        raise KitError("give a GGUF file or --config FILE.json")
    pairs = [split_pair(c) for c in (args.cache or ["f16"])]
    budget = parse_bytes(args.cache_budget) if args.cache_budget else None
    shapes = [shape_of(p) for p in sources]
    records = []
    results = _work(root, args.module) / "results.jsonl"
    for shape in shapes:
        layers, kv, head_dim = shape["layers"], shape["kv_heads"], shape["head_dim"]
        size = f"{shape['bytes']:,} bytes in the file" if shape["bytes"] else "configuration file, no weights read"
        print(f"{shape['name']}  {size}")
        print(f"  read from the {'file' if shape['source'] == 'gguf' else 'configuration'}: layers {layers}, "
              f"KV heads {kv}, query heads {shape['heads']}, embedding {shape['embedding']}, "
              f"context limit {shape['context']:,}")
        print(f"  head dimension {head_dim} ({shape['head_note']})")
        contexts = args.context or ([] if budget else [shape["context"]])
        for k, v in pairs:
            per_token = bytes_per_token(layers, kv, head_dim, k, v)
            shown = []
            for tokens in contexts:
                total = cache_bytes(layers, kv, head_dim, k, v, tokens)
                slice_ = f"ctx:{tokens}/k:{k}/v:{v}"
                note = f"cells {cells(tokens)}, bytes per token {per_token}"
                records.append(make_record(digest, shape["name"], shape["precision"], "kv_cache_bytes", total, "bytes",
                                           slice=slice_, evidence="estimated", note=note))
                extra = f" ({cells(tokens):,} cells)" if cells(tokens) != tokens else ""
                shown.append(f"{tokens}{extra}: {human(total)}")
                if args.sequences:
                    many = total * args.sequences
                    records.append(make_record(digest, shape["name"], shape["precision"], "kv_cache_bytes", many,
                                               "bytes", slice=f"{slice_}/seqs:{args.sequences}",
                                               evidence="estimated", note=note))
                    shown.append(f"{args.sequences} sequences: {human(many)}")
            if shown:
                print(f"  {pair_label(k, v):<10}{per_token:>8,} bytes per token   " + "   ".join(shown) + "   estimated")
            if budget:
                fit = budget // per_token
                line = f"  {pair_label(k, v):<10}{per_token:>8,} bytes per token   {args.cache_budget} holds {fit:,} tokens"
                if args.request_tokens:
                    line += f", {fit // args.request_tokens} requests of {args.request_tokens:,} tokens at once"
                print(line + "   estimated")
                records.append(make_record(digest, shape["name"], shape["precision"], "kv_cache_bytes",
                                           fit * per_token, "bytes", slice=f"budget:{args.cache_budget}/k:{k}/v:{v}",
                                           evidence="estimated", note=f"{fit} tokens fit in {args.cache_budget}"))
    code = 0
    if args.impl:
        code, lines = compare_impl(args.impl)
        for line in lines:
            print(line)
    for record in records:
        append_record(results, record)
    return code


def cmd_trace_requests(args):
    root = find_labs_root()
    tokenizer_path = root / ".cache" / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise KitError("the checkpoint is not in .cache/models/qwen2.5-0.5b-instruct: run `bash m11/setup.sh` first")
    tokenizer = load_tokenizer(tokenizer_path)
    messages = invoices().load_messages(Path(args.messages) if args.messages else None)
    sets = trace_kit.build_request_sets(messages, lambda text: len(tokenizer.encode(text).ids))
    for path in trace_kit.write_request_sets(args.out, sets):
        print(f"{path.name}  {len(sets[path.stem])} requests  sha256 {_sha256_file(path)[:12]}")
    return 0


def cmd_trace_run(args):
    root = find_labs_root()
    _manifest_digest(root, args.module)
    manifest = _read_manifest(root, args.module)
    decoding = manifest.get("decoding")
    if not decoding:
        raise KitError(f"the manifest has no decoding block: run `qk manifest init --module {args.module} ... --runtime llama.cpp` first")
    weights = _gguf_artifact(args.weights)
    k, v = split_pair(args.cache)
    written = trace_kit.run_traces(Path(args.requests), weights, args.slots, args.context, k, v, args.concurrency,
                                   args.unified, _work(root, args.module) / "traces", manifest["protocol"]["threads"],
                                   decoding["temperature"], decoding["seed"], args.startup_timeout)
    for path, trace in written:
        groups = trace_kit.summarize_trace(trace)["all"]
        kinds = {}
        for r in trace["requests"]:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        mix = ", ".join(f"{n} {kind}" for kind, n in kinds.items())
        print(f"concurrency {trace['concurrency']}: {len(trace['requests'])} requests ({mix}), answered {groups['n']}, "
              f"rejected {groups['rejected']}, {trace['wall_s']:.1f} s  {args.module}/work/traces/{path.name}")
        for r in trace["requests"]:
            if r["status"] != "ok":
                print(f"  request {r['id']} ({r['kind']}) {r['status']}: {r['error']}")
    return 0


def _trace_records(digest, trace, evidence, artifact_name=None):
    records = []
    for group, g in trace_kit.summarize_trace(trace).items():
        slice_ = trace_kit.slice_for(trace, group)
        name, precision = trace["model"], trace["precision"]
        if artifact_name:
            name = artifact_name.replace("{kv}", str(trace.get("kv_label") or ""))
            slice_ = "/".join(part for part in slice_.split("/") if not part.startswith("kv:"))
        note = f"{trace['source']}, {g['n']} answered of {g['requests']} requests"
        for metric, key, unit in (("ttft_ms", "ttft", "ms"), ("itl_ms", "itl", "ms")):
            s = g[key]
            if s is not None:
                records.append(make_record(digest, name, precision, metric, s["median"], unit, stats=s, slice=slice_,
                                           evidence=evidence, note=note))
        records.append(make_record(digest, name, precision, "throughput_rps", g["rps"], "requests/s", slice=slice_,
                                   evidence=evidence, note=note))
        records.append(make_record(digest, name, precision, "throughput_tokens_per_s", g["tokens_per_s"], "tokens/s",
                                   slice=slice_, evidence=evidence, note=note))
    return records


def _read_one_trace(path, fmt):
    if fmt == "vllm-bench":
        return trace_kit.read_vllm_bench(path)
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise KitError(f"{Path(path).name} is not a readable JSON file ({e})")
    if fmt == "auto" and isinstance(doc, dict) and "ttfts" in doc and "requests" not in doc:
        return trace_kit.read_vllm_bench(path)
    problems = validate("trace", doc)
    if problems:
        raise KitError(f"{Path(path).name} is not a valid trace/1 file: " + "; ".join(problems))
    return doc


def cmd_trace_read(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    results = _work(root, args.module) / "results.jsonl"
    targets = [Path(p) for p in args.files]
    entries = []                                        # (label, trace, evidence)
    for target in targets:
        if target.is_dir():
            if not (target / "SHA256SUMS").is_file() and (target / "NOT-CAPTURED.md").is_file():
                print(f"not captured: {target.name} holds only NOT-CAPTURED.md")
                print((target / "NOT-CAPTURED.md").read_text().strip())
                continue
            count = trace_kit.check_sums(target)
            print(f"{target.name}: all {count} files match SHA256SUMS")
            lines, _ = trace_kit.manifest_lines(target)
            for line in lines:
                print(line)
            for cap in sorted(target.glob("capacity-*.txt")):
                print(f"{cap.name}:")
                for line in cap.read_text().splitlines():
                    print(f"  {line}")
            bench = sorted((target / "bench").glob("*.json")) if (target / "bench").is_dir() else []
            entries += [(p.name, trace_kit.read_vllm_bench(p), "supplied-trace") for p in bench]
        elif not target.is_file():
            raise KitError(f"file not found: {target}")
        else:
            trace = _read_one_trace(target, args.format)
            evidence = "supplied-trace" if trace["source"] == "vllm-bench" or "supplied" in target.resolve().parts else "measured"
            entries.append((target.name, trace, evidence))
    records = []
    for label, trace, evidence in entries:
        for line in trace_kit.format_trace(label, trace, trace_kit.summarize_trace(trace), evidence):
            print(line)
        records += _trace_records(digest, trace, evidence, args.artifact_name)
    for record in records:
        append_record(results, record)
    return 0


def _score_needle_replies(args):
    """`qk measure needle --score-replies FILE`: one needle_found record from replies made elsewhere."""
    from quantkit.measure.needle import needle_found
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    path = Path(args.score_replies)
    found = needle_found(path)
    if found is None:
        raise KitError(f"file not found: {path}")
    if not found["of"]:
        raise KitError(f"{path.name} holds no replies")
    name = args.artifact_name or path.stem
    note = f"{found['found']} of {found['of']} codes found in the replies of {path.name}"
    append_record(_work(root, args.module) / "results.jsonl",
                  make_record(digest, name, args.precision, "needle_found", found["found"] / found["of"], "fraction",
                              stats={"n": found["of"]}, evidence=args.evidence, note=note,
                              artifact_sha256=_sha256_file(path)))
    print(f"{name}  {args.precision}  needle {found['found']} of {found['of']}  evidence {args.evidence}")
    return 0


def cmd_measure_needle(args):
    from quantkit.measure.needle import build_prompts, run_needle
    if args.score_replies:
        return _score_needle_replies(args)
    if not (args.weights and args.cache and args.tokens and args.count):
        raise KitError("give --weights, --cache, --tokens and --count, or --score-replies FILE")
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    manifest = _read_manifest(root, args.module)
    decoding = manifest.get("decoding")
    if not decoding:
        raise KitError(f"the manifest has no decoding block: run `qk manifest init --module {args.module} ... --runtime llama.cpp` first")
    weights = _gguf_artifact(args.weights)
    pairs = [split_pair(c) for c in args.cache]
    text_path = Path(args.text) if args.text else root / ".cache" / "text" / "wiki.test.raw"
    if not text_path.is_file():
        raise KitError(f"{text_path.name} not found: run `uv run python shared/data/get_wikitext.py wiki.test.raw` first")
    tokenizer_path = root / ".cache" / "models" / "qwen2.5-0.5b-instruct" / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise KitError("the checkpoint is not in .cache/models/qwen2.5-0.5b-instruct: run `bash m11/setup.sh` first")
    tokenizer = load_tokenizer(tokenizer_path)
    prompts = build_prompts(text_path.read_text(), args.tokens, args.count, decoding["seed"],
                            lambda t: len(tokenizer.encode(t).ids))
    shortest, longest = min(p["tokens"] for p in prompts), max(p["tokens"] for p in prompts)
    print(f"{args.count} prompts of {shortest:,} to {longest:,} tokens, one code after the first tenth of the passage")
    ran = run_needle(weights, pairs, prompts, manifest["protocol"]["threads"], decoding["temperature"], decoding["seed"])
    sha = _sha256_file(weights)
    precision = weights.stem[4:] if weights.stem.startswith("llm-") else weights.stem
    for (k, v), result in ran.items():
        hits = sum(result["hits"])
        label = k if k == v else f"{k}/{v}"
        median_s = sorted(result["seconds"])[len(result["seconds"]) // 2]
        print(f"cache {label}: found {hits} of {len(prompts)}  (context {result['context']:,}, {median_s:.1f} s median per prompt)")
        for n, (ok, answer) in enumerate(zip(result["hits"], result["answers"]), start=1):
            if not ok:
                print(f"  prompt {n}: not found, answer was {answer[:50]!r}")
        stats = trace_kit.latency_stats([1.0 if h else 0.0 for h in result["hits"]])
        append_record(_work(root, args.module) / "results.jsonl",
                      make_record(digest, weights.name, precision, "needle_found", hits / len(prompts), "fraction",
                                  stats=stats, slice=f"k:{k}/v:{v}/tokens:{args.tokens}",
                                  note=f"{hits} of {len(prompts)} codes found; prompts of {shortest} to {longest} tokens",
                                  artifact_sha256=sha))
    return 0


def cmd_gguf(args):
    path = Path(args.file)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    info = read_gguf(path)
    roles = by_role(info["tensors"]) if args.by_role else None
    if args.json:
        summary = {k: v for k, v in info.items() if k != "tensors"}
        summary["types"] = by_type(info["tensors"])
        if roles is not None:
            summary["roles"] = roles
        print(json.dumps(summary))
        return 0
    print(f"{info['name']}  {info['bytes']} bytes  GGUF version {info['version']}  tensors {info['tensor_count']}  "
          f"keys {info['key_count']}")
    print(f"  architecture {info['architecture']}  file_type {info['file_type']}  blocks {info['block_count']}  "
          f"context {info['context_length']}  embedding {info['embedding_length']}  "
          f"heads {info['head_count']}  kv heads {info['head_count_kv']}")
    print(f"  tokenizer {info['tokenizer_model']}  tokens {info['token_count']}  chat template sha256 "
          f"{(info['chat_template_sha256'] or 'none')[:12]}")
    line = sampling_line(info["sampling"])
    if line:
        print(f"  sampling defaults stored in the file: {line}")
    if roles is not None:
        for row in roles:
            types = ", ".join(f"{t} {n}" for t, n in row["types"].items())
            print(f"  {row['role']:<24}{row['count']:>4} tensors {row['elements']:>12} values  {types}")
    return 0


def _measure_size_gguf(root, digest, artifact, args):
    info = read_gguf(artifact)
    whole, weights = bits_per_weight(info)
    sha = _sha256_file(artifact)
    print(f"{artifact.name}  {args.precision}  file_bytes {info['bytes']} ({_mib(info['bytes'])})  "
          f"bits_per_weight {whole:.2f} (weights only {weights:.2f})")
    if args.by_dtype:
        for kind, row in by_type(info["tensors"]).items():
            print(f"  {kind:<8} {row['tensors']:>4} tensors {row['elements']:>12} values {row['bytes']:>12} bytes")
        count, lengths = unaligned_rows(info["tensors"])
        shown = ", ".join(str(n) for n in sorted(lengths))
        print(f"  tensors whose rows are not a multiple of 256: {count}" + (f" (row length {shown})" if count else ""))
    results = _work(root, args.module) / "results.jsonl"
    append_record(results, make_record(digest, artifact.name, args.precision, "file_bytes", info["bytes"], "bytes",
                                       artifact_sha256=sha))
    append_record(results, make_record(
        digest, artifact.name, args.precision, "bits_per_weight", whole, "bits", artifact_sha256=sha,
        note=f"whole file bytes x 8 / {total_elements(info['tensors'])} tensor values; tensors alone {weights:.4f}"))
    return 0


def _measure_size_safetensors(root, digest, artifact, args):
    """A checkpoint folder or .safetensors file: the sum of its files, and bytes by data type and by role."""
    if not artifact.exists():
        raise KitError(f"file not found: {artifact}")
    files = safetensors_files(artifact)
    if not files:
        raise KitError(f"no .safetensors files in {artifact}")
    size = sum(f.stat().st_size for f in files)
    print(f"{artifact.name}  {args.precision}  file_bytes {size} ({_mib(size)})  {len(files)} "
          f"safetensors file{'' if len(files) == 1 else 's'}")
    if args.by_dtype:
        tensors = safetensors_tensors(files)
        for dtype, row in sorted(group_tensors(tensors, "dtype").items()):
            print(f"  {dtype:<14} {row['tensors']:>4} tensors {row['elements']:>12} values {row['bytes']:>12} bytes")
        for role, row in sorted(group_tensors(tensors, "role").items(), key=lambda kv: -kv[1]["bytes"]):
            print(f"  {role:<14} {row['tensors']:>4} tensors {row['elements']:>12} values {row['bytes']:>12} bytes")
    append_record(_work(root, args.module) / "results.jsonl",
                  make_record(digest, artifact.name, args.precision, "file_bytes", size, "bytes"))
    return 0


def _measure_size_pt(root, digest, artifact, args):
    """A torch state dict: bytes on disk only. The precision comes from the run.json beside it."""
    run_json = artifact.parent / "run.json"
    if args.precision:
        precision = args.precision
    elif run_json.is_file():
        precision = arms_data.precision(json.loads(run_json.read_text()))
    else:
        raise KitError(f"{artifact.parent / 'run.json'} not found: it names the precision of {artifact.name}; "
                       "or give --precision")
    size = file_bytes(artifact)
    width = arms_data.width_of(artifact.parent.parent)
    name = f"w{width}/{artifact.parent.name}/{artifact.name}" if width is not None else artifact.name
    print(f"{name}  {precision}  file_bytes {size} ({_mib(size)})")
    append_record(_work(root, args.module) / "results.jsonl",
                  make_record(digest, name, precision, "file_bytes", size, "bytes"))
    return 0


def cmd_measure_size(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    artifact = Path(args.artifact)
    if artifact.suffix.lower() == ".pt" and artifact.is_file():
        return _measure_size_pt(root, digest, artifact, args)
    if args.precision is None:
        raise KitError("the following arguments are required: --precision")
    if artifact.is_dir() or artifact.suffix.lower() == ".safetensors":
        return _measure_size_safetensors(root, digest, artifact, args)
    if not artifact.is_file():
        raise KitError(f"file not found: {artifact}")
    if artifact.suffix.lower() == ".gguf":
        return _measure_size_gguf(root, digest, artifact, args)
    baseline = Path(args.baseline) if args.baseline else None
    if baseline and not baseline.is_file():
        raise KitError(f"file not found: {baseline}")
    ops = [name.strip() for name in args.ops.split(",") if name.strip()] if args.ops else None
    size = file_bytes(artifact)
    print(f"{artifact.name}  {args.precision}  file_bytes {size} ({_mib(size)})")
    results = _work(root, args.module) / "results.jsonl"
    if baseline:
        base_size = file_bytes(baseline)
        print(f"  baseline  {baseline.name}  {args.baseline_precision}  file_bytes {base_size} ({_mib(base_size)})"
              f"  {base_size / size:.2f}x smaller")
        append_record(results, make_record(digest, baseline.name, args.baseline_precision, "file_bytes",
                                           base_size, "bytes"))
        old, new = onnx_node_counts(baseline), onnx_node_counts(artifact)
        rows = operator_rows(old, new, ops)
        width = (max(len(baseline.name), 4), max(len(artifact.name), 4))
        print(f"  {'operator':<24}{baseline.name:>{width[0] + 2}}{artifact.name:>{width[1] + 2}}")
        for op, before, after in rows:
            print(f"  {op:<24}{before:>{width[0] + 2}}{after:>{width[1] + 2}}")
        print(f"  {sum(old.values())} nodes in {baseline.name}, {sum(new.values())} nodes in {artifact.name}")
    elif args.by_op or ops:
        counts = onnx_node_counts(artifact)
        for op, n in sorted(counts.items()):
            if ops is None or op in ops:
                print(f"  {op:<18}{n:>4}")
        print(f"  {sum(counts.values())} nodes")
    if args.by_dtype:
        for dtype, row in sorted(onnx_tensor_bytes(artifact).items()):
            print(f"  {dtype:<8} {row['tensors']:>4} tensors {row['elements']:>12} values {row['bytes']:>12} bytes")
    append_record(results, make_record(digest, artifact.name, args.precision, "file_bytes", size, "bytes",
                                       artifact_sha256=_sha256_file(artifact) if args.module == "m13" else None))
    return 0


MEMORY_PROMPT = "Extract the invoice id: Invoice INV-1234 is due 5 May 2026."


def cmd_measure_memory(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if args.file:                                       # the first word of the command landed in `file`
        command = [args.file, *command]
    artifact = args.artifact
    if args.artifact and not command:                   # the shorthand: the module 8 page's llama-completion command
        threads = _read_manifest(root, args.module)["protocol"]["threads"]
        command = ["llama-completion", "-m", args.artifact, "-p", MEMORY_PROMPT, "-n", "16", "-c", "512", "-t",
                   str(threads), "-dev", "none", "--temp", "0", "--seed", "451", "-no-cnv", "-lm", "none",
                   "--log-disable"]
    if not artifact or not command:
        raise KitError("give the command to measure after `--`, or one GGUF file")
    try:
        code, peak = peak_rss_bytes(command)
    except FileNotFoundError:
        raise KitError(f"command not found: {command[0]}")
    if code != 0:
        raise KitError(f"the measured command failed with exit code {code}; nothing was recorded")
    name = Path(artifact).name
    print(f"{name}  {args.precision}  peak_rss_bytes {peak} ({_mib(peak)})")
    sha = _sha256_file(Path(artifact)) if Path(artifact).is_file() else None
    append_record(_work(root, args.module) / "results.jsonl",
                  make_record(digest, name, args.precision, "peak_rss_bytes", peak, "bytes", artifact_sha256=sha))
    return 0


def _gguf_artifact(path):
    artifact = Path(path)
    if not artifact.is_file():
        raise KitError(f"file not found: {artifact}")
    read_gguf(artifact)                                  # raises KitError when it is not GGUF
    return artifact


def cmd_measure_speed(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    artifact = _gguf_artifact(args.artifact)
    manifest = _read_manifest(root, args.module)
    sha = _sha256_file(artifact)
    rows = run_bench(artifact, manifest["protocol"]["threads"], args.prompt_tokens, args.gen_tokens,
                     args.repetitions)
    results = _work(root, args.module) / "results.jsonl"
    for row in rows:
        info = row["info"]
        how = (f"mean of {args.repetitions} runs, stddev {row['stddev']:.2f} (this build printed no samples)"
               if row["mean"] else f"median of {args.repetitions} runs")
        note = (f"llama-bench {args.prompt_tokens} prompt and {args.gen_tokens} generated tokens, {how}; "
                f"cpu {info['cpu_info']}, backends {info['backends']}, build {info['build_number']} "
                f"{info['build_commit']}, threads {info['n_threads']}")
        append_record(results, make_record(digest, artifact.name, args.precision, row["metric"], row["value"],
                                           "tokens/s", stats=row["stats"], slice=row["slice"], note=note,
                                           artifact_sha256=sha))
        spread = (f"min {row['stats']['min']:.1f}  max {row['stats']['max']:.1f}  stdev {row['stats']['stdev']:.1f}  "
                  f"n {row['stats']['n']}" if row["stats"] else f"± {row['stddev']:.1f} (mean of {args.repetitions})")
        print(f"{artifact.name}  {args.precision}  {row['metric']} {row['value']:.1f} ± {row['stddev']:.1f}  "
              f"{row['slice']}  {spread}")
    print(f"  measured on {manifest['device']['id']}; speeds differ between machines and between runs")
    return 0


def cmd_measure_perplexity(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    artifact = _gguf_artifact(args.artifact)
    text = Path(args.text)
    if not text.is_file():
        raise KitError(f"file not found: {text}")
    threads = _read_manifest(root, args.module)["protocol"]["threads"]
    value, plus_minus = run_perplexity(artifact, text, threads, args.context, args.chunks)
    note = f"±{plus_minus}, {args.chunks} chunks of {args.context} tokens"
    append_record(_work(root, args.module) / "results.jsonl",
                  make_record(digest, artifact.name, args.precision, "perplexity", value, "ppl", note=note,
                              artifact_sha256=_sha256_file(artifact)))
    print(f"{artifact.name}  {args.precision}  perplexity {value} ± {plus_minus}  ({args.chunks} chunks of "
          f"{args.context} tokens)")
    return 0


def _extraction_entries(summary):
    """(slice, value, note) for every record the extraction score writes."""
    return ([(None, summary["overall"], f"{summary['fields_correct']}/{summary['fields_total']} fields, "
                                        f"{summary['records_correct']}/{summary['records_total']} records")]
            + [(f"field:{k}", v, None) for k, v in summary["by_field"].items()]
            + [(f"template:{k}", v, None) for k, v in summary["by_template"].items()]
            + [("unwrapped", summary["unwrapped"], "diagnostic: values read after lifting one level of nesting; "
                                                   "not the application's contract")])


def _score_supplied_replies(args):
    """`qk measure extraction --score-replies FILE`: score replies made elsewhere (for example by vLLM on a GPU).

    No model file and no server are needed. The records are labelled with the evidence the command line names
    (default supplied-trace) and the file's sha256."""
    if args.artifact:
        raise KitError("give either a GGUF file or --score-replies, not both")
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    replies_path = Path(args.score_replies)
    if not replies_path.is_file():
        raise KitError(f"file not found: {replies_path}")
    data = invoices()
    messages_path = Path(args.messages) if args.messages else data.MESSAGES
    if not messages_path.is_file():
        raise KitError(f"file not found: {messages_path}")
    messages = data.load_messages(messages_path)
    replies = supplied_replies(replies_path, messages)
    name = args.artifact_name or replies_path.stem
    scored = score_all(messages, replies)
    summary = data.summarize(scored)
    sha = _sha256_file(replies_path)
    write_replies(_work(root, args.module) / "replies" / f"{name}.jsonl", scored)
    results = _work(root, args.module) / "results.jsonl"
    for slice_, value, note in _extraction_entries(summary):
        append_record(results, make_record(digest, name, args.precision, "exact_field", value, "fraction",
                                           slice=slice_, note=note, artifact_sha256=sha, evidence=args.evidence))
    print(f"{name}  {args.precision}  replies from {replies_path.name}  fields correct "
          f"{summary['fields_correct']}/{summary['fields_total']} = {summary['overall']:.4f}, records "
          f"{summary['records_correct']}/{summary['records_total']}  evidence {args.evidence}")
    for reason in data.REASONS:
        failing = [r for r in scored if r["reason"] == reason]
        if failing:
            print(f"  {reason}: {len(failing)} record{'s' if len(failing) != 1 else ''}")
            for r in failing:
                print(f"    id {r['id']}  {reason}  {r['detail']}")
    print(f"  unwrapped (diagnostic, not the application's contract): {summary['unwrapped']:.4f}")
    if args.fields_at_least is not None and summary["overall"] < args.fields_at_least:
        print(f"  below the threshold: {summary['overall']:.4f} < {args.fields_at_least}")
        return 1
    return 0


def cmd_measure_extraction(args):
    if args.score_replies:
        return _score_supplied_replies(args)
    if not args.artifact:
        raise KitError("give a GGUF file, or --score-replies FILE to score replies made elsewhere")
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    artifact = _gguf_artifact(args.artifact)
    manifest = _read_manifest(root, args.module)
    decoding = manifest.get("decoding")
    if not decoding:
        raise KitError(f"the manifest has no decoding block: run `qk manifest init --module {args.module} ... "
                       "--runtime llama.cpp` first")
    data = invoices()
    messages_path = Path(args.messages) if args.messages else data.MESSAGES
    if not messages_path.is_file():
        raise KitError(f"file not found: {messages_path}")
    messages = data.load_messages(messages_path)
    pair = split_pair(args.cache) if args.cache else None
    options = {"k_type": pair[0], "v_type": pair[1], "host": "127.0.0.1"} if pair else {}
    replies = ask_all(artifact, messages, decoding, manifest["protocol"]["threads"], args.startup_timeout, **options)
    scored = score_all(messages, replies)
    summary = data.summarize(scored)
    sha = _sha256_file(artifact)
    tag = f"k:{pair[0]}/v:{pair[1]}" if pair else None
    replies_dir = _work(root, args.module) / "replies"
    if pair:
        replies_path = replies_dir / f"{artifact.stem}-k{pair[0]}-v{pair[1]}.jsonl"
        baseline_path = Path(args.baseline_replies) if args.baseline_replies else replies_dir / f"{artifact.stem}-kf16-vf16.jsonl"
    else:
        replies_path = replies_dir / f"{artifact.stem}.jsonl"
        baseline_path = Path(args.baseline_replies) if args.baseline_replies else replies_dir / "llm-f16.jsonl"
    baseline = read_replies(baseline_path) if baseline_path.is_file() and baseline_path.resolve() != replies_path.resolve() else None
    write_replies(replies_path, scored)
    results = _work(root, args.module) / "results.jsonl"
    for slice_, value, note in _extraction_entries(summary):
        if tag:
            slice_ = tag if slice_ is None else f"{slice_}/{tag}"
        append_record(results, make_record(digest, artifact.name, args.precision, "exact_field", value, "fraction",
                                           slice=slice_, note=note, artifact_sha256=sha))
    print(f"{artifact.name}  {args.precision}  " + (f"cache K {pair[0]}, V {pair[1]}  " if pair else "") + f"fields correct {summary['fields_correct']}/{summary['fields_total']} "
          f"= {summary['overall']:.4f}, records {summary['records_correct']}/{summary['records_total']}")
    for reason in data.REASONS:
        failing = [r for r in scored if r["reason"] == reason]
        if failing:
            print(f"  {reason}: {len(failing)} record{'s' if len(failing) != 1 else ''}")
            for r in failing:
                print(f"    id {r['id']}  {reason}  {r['detail']}")
    print(f"  unwrapped (diagnostic, not the application's contract): {summary['unwrapped']:.4f}")
    if baseline is not None:
        added = new_failures(scored, baseline)
        against = "the f16 cache" if pair else "f16"
        print(f"  new failures against {against}: {', '.join(str(i) for i in added) if added else 'none'}")
    if args.fields_at_least is not None and summary["overall"] < args.fields_at_least:
        print(f"  below the threshold: {summary['overall']:.4f} < {args.fields_at_least}")
        return 1
    return 0


def _protocol(root, module):
    return json.loads((_work(root, module) / "manifest.json").read_text())["protocol"]


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_measure_cache(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    manifest = _read_manifest(root, args.module)
    runs = load_runs(args.runs, manifest["protocol"]["threads"])
    rows = measure_rows(runs, manifest["protocol"]["seed"])
    for line in format_rows(rows):
        print(line)
    wrong = [r for r in rows if differs(r)]
    if wrong:
        for r in wrong:
            print(f"estimate and report differ: {r['weights'].name} cache {r['k']}/{r['v']} context {r['context']}: "
                  f"estimate {r['estimate_bytes'] / MIB:.2f} MiB, reported {r['kv_bytes'] / MIB:.2f} MiB "
                  f"({r['kv']['cells']} cells)")
        return 1
    flash = runs["flash_attn"]
    records = []
    for r in rows:
        slice_ = f"ctx:{r['context']}/k:{r['k']}/v:{r['v']}"
        sha = _sha256_file(r["weights"])

        def add(metric, value, note, stats=None):
            records.append(make_record(digest, r["weights"].name, r["precision"], metric, value, "bytes", stats=stats,
                                       slice=slice_, note=note, artifact_sha256=sha))
        add("kv_cache_bytes", r["kv_bytes"], f"runtime report, llama_kv_cache: size ({r['kv']['cells']} cells)")
        add("runtime_weights_bytes", r["weights_bytes"],
            f"memory breakdown: model {r['breakdown']['model_mib']} + repacked {r['breakdown']['repack_mib']} MiB")
        add("compute_buffer_bytes", r["compute_bytes"], "runtime report, compute buffer size, llama-completion")
        add("peak_rss_bytes", r["stats"]["median"], f"llama-completion, one token, flash_attn {flash}, "
            f"{runs['threads']} threads; median of {len(r['peaks'])} runs", stats=r["stats"])
    for record in records:
        append_record(_work(root, args.module) / "results.jsonl", record)
    print(f"wrote {len(records)} records to {args.module}/work/results.jsonl")
    return 0


def cmd_measure_latency(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    artifact = Path(args.artifact)
    if not artifact.is_file():
        raise KitError(f"file not found: {artifact}")
    protocol = _protocol(root, args.module)
    lengths = protocol.get("sequence_lengths")
    if args.opt_level and lengths:
        raise KitError("--opt-level is for files timed at one input size; this manifest times several sequence lengths")
    try:
        if lengths:
            load_ms, by_length = measure_latency_by_length(artifact, protocol["threads"], protocol["warmup"],
                                                           protocol["repetitions"], lengths)
        else:
            load_ms, stats = measure_latency(artifact, protocol["threads"], protocol["warmup"],
                                             protocol["repetitions"], opt_level=args.opt_level)
            by_length = {None: stats}
    except Exception as e:                          # the runtime could not load or run the file
        raise KitError(f"{artifact.name} could not be run: {e}")
    sha = _sha256_file(artifact)
    results = _work(root, args.module) / "results.jsonl"
    append_record(results, make_record(digest, artifact.name, args.precision, "load_ms", load_ms, "ms",
                                       artifact_sha256=sha))
    for length, stats in by_length.items():
        label = "" if length is None else f"  seq:{length}"
        label += f"  opt:{args.opt_level}" if args.opt_level else ""
        print(f"{artifact.name}  {args.precision}{label}  latency_ms median {stats['median']:.4f}  "
              f"min {stats['min']:.4f}  max {stats['max']:.4f}  stdev {stats['stdev']:.4f}  n {stats['n']}")
        append_record(results, make_record(digest, artifact.name, args.precision, "latency_ms", stats["median"],
                                           "ms", stats=stats,
                                           slice=f"opt:{args.opt_level}" if args.opt_level else
                                           (None if length is None else f"seq:{length}"),
                                           artifact_sha256=sha))
    n_runs = next(iter(by_length.values()))["n"]
    each = " per length" if lengths else ""
    print(f"  protocol  {protocol['threads']} thread, batch {protocol['batch']}, {protocol['warmup']} warm-up "
          f"runs, {n_runs} timed runs{each}; load {load_ms:.2f} ms measured apart")
    if args.profile:
        print("  kernel                runs per inference")
        for name, runs in profile_kernels(artifact, protocol["threads"]).items():
            print(f"  {name:<22}{runs:>6g}")
    return 0


def _quality_data(root, module, split="test"):
    manifest = json.loads((_work(root, module) / "manifest.json").read_text())
    fm = fashion_mnist()
    if split == "tuning":
        return _tuning_data(root, manifest, fm, per_class=None) + (manifest["protocol"]["threads"],)
    test = manifest["data"]["test"]
    if not test:
        raise KitError("the manifest names no test split; run `qk manifest init ... --test-split --test-count`")
    try:
        images, labels = fm.load(root / ".cache" / "fashion-mnist", test["split"])
    except fm.DataError as e:
        raise KitError(str(e))
    if len(images) < test["count"]:
        raise KitError(f"the manifest asks for {test['count']} test images but the split holds {len(images)}")
    return fm.CLASSES, images[:test["count"]], labels[:test["count"]], manifest["protocol"]["threads"]


def _tuning_data(root, manifest, fm, per_class):
    """(classes, images, labels) of the tuning set the manifest names; `per_class` None means all of it."""
    tuning = manifest["data"]["tuning"]
    if not tuning:
        raise KitError("the manifest names no tuning set; run `qk manifest init ... --tuning-split "
                       "--tuning-count --tuning-selection`")
    held = tuning["count"] // len(fm.CLASSES)
    if per_class is not None and per_class > held:
        raise KitError(f"--per-class {per_class} is more than the manifest's tuning set holds ({held} per class)")
    try:
        images, labels = fm.tuning_set(root / ".cache" / "fashion-mnist", per_class=per_class or held)
    except fm.DataError as e:
        raise KitError(str(e))
    return fm.CLASSES, images, labels


def cmd_quality_runs(args, root, digest):
    """Score every run folder under --runs: the matched rule first, then the test labels (the only place they are read)."""
    folder = Path(args.runs)
    runs = arms_data.load_runs(folder)
    try:
        arms_data.check_matched(runs)
    except arms_data.Mismatch as e:
        print(f"qk: {e}", file=sys.stderr)
        return 1
    pinned = fashion_mnist().FILES["t10k-images-idx3-ubyte.gz"]
    predictions = {run_folder.name: arms_data.check_predictions(run_folder, run, pinned) for run_folder, run in runs}
    _, _, labels, _ = _quality_data(root, args.module)
    width = arms_data.width_of(folder)
    results = _work(root, args.module) / "results.jsonl"
    by_arm = {}
    records = []
    for run_folder, run in runs:
        value = float(np.mean(predictions[run_folder.name] == labels))
        quantized = run["arm"] in arms_data.QUANTIZED
        name, label, slice_ = arms_data.artifact_name(folder, run_folder), arms_data.precision(run), \
            arms_data.slice_of(run, width)
        by_arm.setdefault(run["arm"], []).append(value)
        records.append(make_record(digest, name, label, "accuracy", value, "fraction", slice=slice_,
                                   evidence="simulated" if quantized else "measured",
                                   note=arms_data.NOTE if quantized else f"{len(labels)} test images"))
        if run["arm"] in ("float-ft", "qat"):
            records.append(make_record(digest, name, label, "train_wall_s", run["train_wall_s"], "s", slice=slice_,
                                       note=f"{run['updates']} updates, {run['threads']} threads"))
    for record in records:
        append_record(results, record)
    print(f"{folder.name}: accuracy on {len(labels)} test images")
    print(f"  {'arm':<26}{'mean':>8}{'min':>8}{'max':>8}{'n':>3}  evidence")
    for arm in ("float", "float-ft", "ptq", "ftptq", "qat"):
        if arm not in by_arm:
            continue
        stats = arms_data.summarize(by_arm[arm])
        example = next(run for _, run in runs if run["arm"] == arm)
        simulated = arm in arms_data.QUANTIZED
        print(f"  {arms_data.precision(example):<26}{stats['mean']:>8.4f}{stats['min']:>8.4f}{stats['max']:>8.4f}"
              f"{stats['n']:>3}  {'simulated' if simulated else 'measured'}")
    print(f"  simulated: {arms_data.NOTE}; no low-bit arithmetic ran")
    print(f"recorded {len(records)} results in {args.module}/work/results.jsonl")
    return 0


def cmd_measure_quality(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    if args.runs:
        return cmd_quality_runs(args, root, digest)
    missing = [f"--{n}" for n in ("precision", "data") if getattr(args, n) is None]
    if args.artifact is None:
        missing.insert(0, "artifact")
    if missing:
        raise KitError(f"the following arguments are required: {', '.join(missing)}")
    if args.data not in ("fashion-mnist", "faq", "reviews"):
        raise KitError(f"unknown data '{args.data}' (known: fashion-mnist, faq, reviews)")
    if args.data != "faq" and (args.index or args.baseline_index or args.show):
        raise KitError("--index, --baseline-index and --show belong to --data faq")
    if args.data == "faq":
        return _quality_faq(args, root, digest)
    if args.data == "reviews":
        return _quality_reviews(args, root, digest)
    if args.drop_at_most is not None and not args.baseline:
        raise KitError("--drop-at-most compares with a baseline: give --baseline <float model>")
    for path in (args.artifact, args.baseline):
        if path and not Path(path).is_file():
            raise KitError(f"file not found: {path}")
    if args.split not in ("test", "tuning"):
        raise KitError(f"unknown split '{args.split}' (test or tuning)")
    classes, images, labels, threads = _quality_data(root, args.module, args.split)
    artifact = Path(args.artifact)

    def run(path):
        try:
            return class_report(predict_labels(path, images, threads), labels, classes)
        except Exception as e:
            raise KitError(f"{Path(path).name} could not be run: {e}")

    overall, per_class, confusion = run(artifact)
    base_overall, base_classes = (run(args.baseline)[:2]) if args.baseline else (None, None)
    results = _work(root, args.module) / "results.jsonl"
    sha = _sha256_file(artifact)
    tuning = args.split == "tuning"
    note = f"{len(labels)} {args.split} images"
    names = ("split:tuning", [f"split:tuning/class:{c}" for c in classes]) if tuning else (None, [f"class:{c}" for c in classes])
    for slice_, value in [(names[0], overall)] + list(zip(names[1], per_class)):
        append_record(results, make_record(digest, artifact.name, args.precision, "accuracy", value, "fraction",
                                           slice=slice_, note=note, artifact_sha256=sha))
    deltas = [a - b for a, b in zip(per_class, base_classes)] if base_classes else None
    worst = int(np.argmin(deltas if deltas else per_class))
    failing = [c for c, d in zip(classes, deltas) if d < -args.drop_at_most - 1e-12] if args.drop_at_most is not None else []
    if args.json:
        print(json.dumps({
            "artifact": artifact.name, "precision": args.precision, "accuracy": overall,
            "baseline_accuracy": base_overall, "worst_class": classes[worst],
            "classes": [{"class": c, "accuracy": a, "baseline": None if base_classes is None else base_classes[i],
                         "delta": None if deltas is None else deltas[i]} for i, (c, a) in enumerate(zip(classes, per_class))],
            "confusion": confusion.tolist()}))
        return 1 if failing else 0
    print(f"{artifact.name}  {args.precision}  accuracy on {len(labels)} {args.split} images")
    if base_classes:
        print(f"  {'class':<12}{'accuracy':>9}{'baseline':>9}{'delta pp':>9}")
        print(f"  {'overall':<12}{overall:>9.4f}{base_overall:>9.4f}{100 * (overall - base_overall):>+9.1f}")
        for i, c in enumerate(classes):
            print(f"  {c:<12}{per_class[i]:>9.4f}{base_classes[i]:>9.4f}{100 * deltas[i]:>+9.1f}")
        print(f"  worst class  {classes[worst]}  {100 * deltas[worst]:+.1f} pp against the baseline")
    else:
        print(f"  {'class':<12}{'accuracy':>9}")
        print(f"  {'overall':<12}{overall:>9.4f}")
        for i, c in enumerate(classes):
            print(f"  {c:<12}{per_class[i]:>9.4f}")
        print(f"  worst class  {classes[worst]}  {per_class[worst]:.4f}")
    if args.drop_at_most is not None:
        limit = 100 * args.drop_at_most
        if failing:
            for c in failing:
                print(f"FAIL  {c} dropped {-100 * deltas[classes.index(c)]:.1f} pp (limit {limit:.1f} pp)")
            return 1
        print(f"PASS  no class dropped more than {limit:.1f} pp")
    return 0


def _read_manifest(root, module):
    return json.loads((_work(root, module) / "manifest.json").read_text())


def _tokenizer_for(root, key):
    return load_tokenizer(root / ".cache" / "models" / key / "tokenizer.json")


def _faq_files(loader, root):
    try:
        return loader(root)
    except faq_data().DataError as e:
        raise KitError(str(e))


def cmd_encode(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    if args.data != "faq":
        raise KitError(f"unknown data '{args.data}' (known: faq)")
    artifact, out = Path(args.artifact), Path(args.out)
    if not artifact.is_file():
        raise KitError(f"file not found: {artifact}")
    if out.suffix != ".npz":
        raise KitError("the output file name must end in .npz")
    manifest = _read_manifest(root, args.module)
    docs = _faq_files(faq_data().load_docs, root)
    encoder = Encoder(artifact, _tokenizer_for(root, manifest["model"]["key"]), manifest["protocol"]["threads"])
    vectors, times = encoder.embed_documents([d["text"] for d in docs])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, vectors=vectors, ids=np.array([d["id"] for d in docs]))
    index = Index(out)
    print(f"encoded {len(docs)} documents, {len(vectors[0])} values each, {index.index_bytes} bytes")
    results = _work(root, args.module) / "results.jsonl"
    note = f"encoder={artifact.name}, {len(docs)} documents"
    stats = summarize(times)
    append_record(results, make_record(digest, out.name, args.precision, "encode_ms", stats["median"], "ms",
                                       stats=stats, slice="doc", note=note, artifact_sha256=_sha256_file(artifact)))
    append_record(results, make_record(digest, out.name, index.storage, "index_bytes", index.index_bytes, "bytes",
                                       note=note, artifact_sha256=_sha256_file(out)))
    return 0


def _rank_lines(label, name, query, ids, scores):
    """The ranks and scores of a query's relevant entries, then ranks 5 and 6, for one run."""
    order = rank(scores)
    place = {ids[j]: r + 1 for r, j in enumerate(order)}
    lines = [f"  {label}  {name}"]
    for doc in query["relevant"]:
        lines.append(f"    {doc:<24} rank {place[doc]:>3}  score {scores[ids.index(doc)]:.4f}")
    for position in (5, 6):
        j = order[position - 1]
        lines.append(f"    rank {position}  {ids[j]:<24}        score {scores[j]:.4f}")
    return lines


def _quality_faq(args, root, digest):
    if not args.index:
        raise KitError("--data faq needs --index <file.npz>: the stored document vectors to search")
    if bool(args.baseline) != bool(args.baseline_index):
        raise KitError("--baseline and --baseline-index go together: the float encoder and the index it made")
    if args.drop_at_most is not None and not args.baseline:
        raise KitError("--drop-at-most compares with a baseline: give --baseline and --baseline-index")
    for path in (args.artifact, args.index, args.baseline, args.baseline_index):
        if path and not Path(path).is_file():
            raise KitError(f"file not found: {path}")
    manifest = _read_manifest(root, args.module)
    test = manifest["data"]["test"]
    if not test:
        raise KitError("the manifest names no test split; run `qk manifest init ... --test-split --test-count`")
    docs, queries = _faq_files(faq_data().load, root)
    if len(queries) < test["count"]:
        raise KitError(f"the manifest asks for {test['count']} queries but the file holds {len(queries)}")
    queries = queries[:test["count"]]
    if args.show and args.show not in {q["id"] for q in queries}:
        raise KitError(f"no query '{args.show}' (the first ones are {', '.join(q['id'] for q in queries[:3])})")
    protocol, artifact = manifest["protocol"], Path(args.artifact)
    tokenizer = _tokenizer_for(root, manifest["model"]["key"])
    texts = [q["text"] for q in queries]

    encoder = Encoder(artifact, tokenizer, protocol["threads"])
    index = Index(args.index)
    ids = index.doc_ids(docs)
    vectors, times = encoder.embed_queries(texts, protocol["warmup"])
    tops, scores = search(index, ids, vectors)
    recall = recall_at_k(tops, queries)
    stats = summarize(times)
    base = None
    if args.baseline:
        base_index = Index(args.baseline_index)
        base_ids = base_index.doc_ids(docs)
        base_vectors, _ = Encoder(args.baseline, tokenizer, protocol["threads"]).embed_queries(texts, 0)
        base_tops, base_scores = search(base_index, base_ids, base_vectors)
        base = {"recall": recall_at_k(base_tops, queries), "tops": base_tops, "scores": base_scores,
                "ids": base_ids, "cosine": (vectors * base_vectors).sum(axis=1)}
        base["lost"] = [q["id"] for q, a, b in zip(queries, base_tops, tops)
                        if (set(q["relevant"]) & set(a)) - set(b)]

    results = _work(root, args.module) / "results.jsonl"
    note = f"encoder={artifact.name}, {len(queries)} queries"
    sha = _sha256_file(args.index)
    index_name = index.path.name
    append_record(results, make_record(digest, index_name, index.storage, "recall_at_5", recall, "fraction",
                                       note=note, artifact_sha256=sha))
    append_record(results, make_record(digest, index_name, args.precision, "encode_ms", stats["median"], "ms",
                                       stats=stats, slice="query", note=note, artifact_sha256=sha))
    append_record(results, make_record(digest, index_name, index.storage, "index_bytes", index.index_bytes,
                                       "bytes", note=note, artifact_sha256=sha))
    failing = (args.drop_at_most is not None
               and base["recall"] - recall > args.drop_at_most + 1e-12)
    if args.json:
        print(json.dumps({
            "index": index_name, "encoder": artifact.name, "precision": args.precision, "queries": len(queries),
            "recall_at_5": recall, "baseline_recall_at_5": None if base is None else base["recall"],
            "encode_ms_median": stats["median"], "index_bytes": index.index_bytes,
            "storage": index.storage, "lost": None if base is None else base["lost"]}))
        return 1 if failing else 0
    print(f"{index_name}  {args.precision}  Recall@5 {recall:.4f} on {len(queries)} queries")
    print(f"  encoder   {artifact.name}: {stats['median']:.2f} ms per query (median; each query alone, "
          f"tokenizing included)")
    print(f"  index     {index.index_bytes} bytes, stored as {index.storage}")
    if base:
        n = len(queries)
        print(f"  baseline  {Path(args.baseline_index).name}  Recall@5 {base['recall']:.4f}  "
              f"change {recall - base['recall']:+.4f}")
        print(f"  query embeddings against the baseline encoder: cosine mean {base['cosine'].mean():.4f}  "
              f"min {base['cosine'].min():.4f}")
        print(f"  top-1 same {sum(a[0] == b[0] for a, b in zip(base['tops'], tops))} of {n}")
        print(f"  identical top-5 lists {sum(a == b for a, b in zip(base['tops'], tops))} of {n}")
        lost = base["lost"]
        shown = ", ".join(lost[:10]) + (f" and {len(lost) - 10} more" if len(lost) > 10 else "")
        print(f"  lost a relevant entry from the top 5: {shown or 'none'}")
    if args.show:
        query = next(q for q in queries if q["id"] == args.show)
        row = queries.index(query)
        print(f"{query['id']}  \"{query['text']}\"")
        print(f"  relevant  {', '.join(query['relevant'])}")
        if base:
            for line in _rank_lines("baseline", Path(args.baseline_index).name, query, base["ids"],
                                    base["scores"][row]):
                print(line)
        for line in _rank_lines("this run", index_name, query, ids, scores[row]):
            print(line)
    if args.drop_at_most is not None:
        limit = 100 * args.drop_at_most
        drop = 100 * (base["recall"] - recall)
        if failing:
            print(f"FAIL  Recall@5 dropped {drop:.1f} pp against the baseline (limit {limit:.1f} pp)")
            return 1
        print(f"PASS  Recall@5 dropped no more than {limit:.1f} pp against the baseline")
    return 0


def _quality_reviews(args, root, digest):
    if args.baseline or args.drop_at_most is not None or args.json:
        raise KitError("--data reviews takes no --baseline, --drop-at-most or --json: measure each file on its own")
    if not Path(args.artifact).is_file():
        raise KitError(f"file not found: {args.artifact}")
    manifest = _read_manifest(root, args.module)
    reviews = _faq_files(faq_data().load_reviews, root)
    labels = np.array([r["label"] for r in reviews])
    tokenizer = _tokenizer_for(root, "classifier")
    artifact = Path(args.artifact)
    try:
        positive = predict_positive(artifact, tokenizer, [r["text"] for r in reviews], manifest["protocol"]["threads"])
    except Exception as e:
        raise KitError(f"{artifact.name} could not be run: {e}")
    predicted = (positive > 0.5).astype(int)
    f1, accuracy = macro_f1(labels, predicted), float((predicted == labels).mean())
    results = _work(root, args.module) / "results.jsonl"
    sha, note = _sha256_file(artifact), f"{len(reviews)} review sentences"
    append_record(results, make_record(digest, artifact.name, args.precision, "macro_f1", f1, "fraction",
                                       note=note, artifact_sha256=sha))
    append_record(results, make_record(digest, artifact.name, args.precision, "accuracy", accuracy, "fraction",
                                       note=note, artifact_sha256=sha))
    print(f"{artifact.name}  {args.precision}  macro_f1 {f1:.4f}  accuracy {accuracy:.4f} on {len(reviews)} "
          f"review sentences")
    for r, p in zip(reviews, predicted):
        if p != r["label"]:
            print(f"  wrong  [{'positive' if r['label'] else 'negative'}] {r['text']}")
    return 0


def cmd_diff_layers(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    for path in (args.float_model, args.quantized):
        if not Path(path).is_file():
            raise KitError(f"file not found: {path}")
    if args.threshold <= 0 or args.per_class < 1:
        raise KitError("--threshold and --per-class must be positive")
    manifest = _read_manifest(root, args.module)
    if manifest["data"]["key"] != "fashion-mnist":
        raise KitError("qk diff-layers reads the Fashion-MNIST tuning set; the manifest names "
                       f"'{manifest['data']['key']}'")
    fm = fashion_mnist()
    classes, images, labels = _tuning_data(root, manifest, fm, args.per_class)
    pixels = images.astype(np.float32) / np.float32(255)
    try:
        result = compare_files(args.float_model, args.quantized, pixels, labels, classes, args.threshold,
                               args.by_class)
    except KitError:
        raise
    except Exception as e:
        raise KitError(f"{Path(args.quantized).name} could not be compared: {e}")
    artifact = Path(args.quantized)
    sha = _sha256_file(artifact)
    results = _work(root, args.module) / "results.jsonl"
    note = f"{len(labels)} tuning images"
    entries = ([(f"tensor:{r['tensor']}", r["sqnr"]) for r in result["rows"]]
               + [(f"weight:{k}", v) for k, v in result["weights"].items()]
               + [(f"output:class:{k}", v) for k, v in result["classes"].items()])
    for slice_, value in entries:
        append_record(results, make_record(digest, artifact.name, "int8-static", "sqnr_db", value, "dB",
                                           slice=slice_, note=note, artifact_sha256=sha))
    if args.json:
        print(json.dumps(result))
    else:
        per_class = len(labels) // len(set(int(v) for v in labels))
        for line in format_comparison(result, Path(args.float_model).name, artifact.name, len(labels), per_class):
            print(line)
    return 1 if result["first_below"] else 0


def _compare_layer(args, root):
    """qk compare --layer NAME: one table of the methods fitted to one layer, or --records FILE of supplied ones."""
    report = _work(root, args.module) / "report"
    if args.records:
        path = Path(args.records)
        if not path.is_file():
            raise KitError(f"file not found: {path}")
        comparison = build_supplied_comparison(read_records(path), path.parent)
        target = report / (args.comparison_name or "comparison-supplied.json")
        for r in comparison["rows"]:
            print(f"  {r['artifact']:<20}{r['precision']:<10}{r['metric']:<12}{str(r['slice'] or '-'):<24}"
                  f"{r['value']:>10.4g}  {r['evidence']}")
    else:
        results = _work(root, args.module) / "results.jsonl"
        if not results.is_file():
            raise KitError(f"{args.module}/work/results.jsonl does not exist yet: run `qk ref methods` first")
        comparison = build_layer_comparison(read_records(results), args.layer)
        target = report / "comparison.json"
        for line in format_layer_table(comparison):
            print(line)
    report.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(comparison, indent=2) + "\n")
    print(f"wrote {args.module}/work/report/{target.name}")
    return 0


def _comparison_name(module, files):
    """Module 9 keeps the layer comparison in comparison.json and writes the file comparison beside it."""
    return "comparison-files.json" if module == "m9" and files else "comparison.json"


def cmd_arms_run(args):
    root = find_labs_root()
    recipe = Path(args.recipe)
    if not recipe.is_file():
        raise KitError(f"file not found: {recipe}")
    seeds = arms_data.parse_seeds(args.seeds)
    python = arms_data.torch_python(root)
    runner = root / args.module / "run_arms.py"
    if not runner.is_file():
        raise KitError(f"{runner} is missing")
    out = _work(root, args.module) / "runs" / f"w{args.bits}"
    where = recipe.resolve()
    shown = str(where.relative_to(root)) if root in where.parents else str(where)
    command = [str(python), "-I", str(runner), "--recipe", shown, "--bits", str(args.bits),
               "--seeds", ",".join(str(s) for s in seeds), "--out", str(out)]
    code, _ = arms_data.stream(command, cwd=root)
    if code not in (0, 2):
        print(f"qk: the runner stopped with exit code {code}", file=sys.stderr)
        return 2
    return code


def cmd_arms_speed(args):
    """Time batch 1 on the float file and on one converted file. A prepared (fake-quantized) run is refused."""
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    folder = Path(args.run_dir)
    python = arms_data.torch_python(root)
    runner = root / args.module / "speed.py"
    if not runner.is_file():
        raise KitError(f"{runner} is missing")
    runs = {}
    for name in ("float", f"qat-seed{args.seed}"):
        path = folder / name / "run.json"
        if not path.is_file():
            raise KitError(f"{path} is missing: run `qk arms run` first")
        runs[name] = json.loads(path.read_text())
    converted_name = f"qat-seed{args.seed}"
    if runs[converted_name]["state"] != "converted":
        raise KitError("a fake-quantized model is not a deployable artifact: time the converted file "
                       f"({converted_name} is {runs[converted_name]['state']})")
    protocol = _protocol(root, args.module)
    command = [str(python), "-I", str(runner), "--runs", str(folder), "--seed", str(args.seed),
               "--threads", str(args.threads), "--warmup", str(protocol["warmup"]),
               "--repetitions", str(protocol["repetitions"])]
    code, lines = arms_data.stream(command, cwd=root)
    if code != 0:
        print(f"qk: the timing script stopped with exit code {code}", file=sys.stderr)
        return 2
    result = next((json.loads(l[len("RESULT "):]) for l in reversed(lines) if l.startswith("RESULT ")), None)
    if result is None:
        raise KitError("the timing script printed no RESULT line")
    width = arms_data.width_of(folder)
    notes = {"float": f"batch 1, threads {args.threads}",
             "converted": f"batch 1, threads {args.threads}, int8 container, float matmul"}
    target = _work(root, args.module) / "results.jsonl"
    for key, name in (("float", "float"), ("converted", converted_name)):
        stats = result[key]
        append_record(target, make_record(digest, f"{'' if width is None else f'w{width}/'}{name}/model.pt",
                                          arms_data.precision(runs[name]), "latency_ms", stats["median"], "ms",
                                          stats=stats, note=notes[key]))
    print(f"recorded 2 latency_ms results in {args.module}/work/results.jsonl (evidence: measured)")
    return 0


def _compare_arms(args, root, digest):
    """qk compare --arms DIR: one table per weight width from the accuracy records of the matched runs."""
    folder = Path(args.arms)
    widths = sorted(w for w in (arms_data.width_of(p) for p in folder.glob("w*") if p.is_dir()) if w is not None)
    if not widths:
        raise KitError(f"no run folders w2, w3 or w4 under {folder}: run `qk arms run` first")
    results = _work(root, args.module) / "results.jsonl"
    if not results.is_file():
        raise KitError(f"{args.module}/work/results.jsonl does not exist yet: run `qk measure quality --runs` first")
    comparison = build_arms_comparison(read_records(results), widths, digest)
    report = _work(root, args.module) / "report"
    report.mkdir(parents=True, exist_ok=True)
    (report / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    for line in format_arms_table(comparison):
        print(line)
    print(f"wrote {args.module}/work/report/comparison.json")
    return 0


def _compare_memory(args, root, digest):
    results = _work(root, args.module) / "results.jsonl"
    records = read_records(results) if results.is_file() else []
    report, lines, problems = build_memory_comparison(records, digest)
    if problems:
        for problem in problems:
            print(f"missing  {problem}")
        return 1
    path = _work(root, args.module) / "report" / "memory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():                                   # keep the cache-quality rows an earlier run wrote
        report["cache_quality"] = json.loads(path.read_text()).get("cache_quality", [])
    path.write_text(json.dumps(report, indent=2) + "\n")
    for line in lines:
        print(line)
    print(f"wrote {args.module}/work/report/memory.json")
    return 0


def _compare_cache_quality(args, root, digest):
    artifact = _gguf_artifact(args.cache_quality)
    rows, lines, problems = build_cache_quality(_work(root, args.module) / "replies", artifact.stem)
    if problems:
        for problem in problems:
            print(f"missing  {problem}")
        return 1
    path = _work(root, args.module) / "report" / "memory.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads(path.read_text()) if path.is_file() else {"schema": "memory/1", "manifest_sha256": digest}
    report["cache_quality"] = rows
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"extraction score of {artifact.name} at each cache type (24 invoice messages, 96 fields)")
    for line in lines:
        print(line)
    print(f"wrote {args.module}/work/report/memory.json")
    return 0


def _first_wrong_class_example(root, args, names):
    """`--failure-example first:FILE` for ONNX classifiers: the first test image FILE gets wrong that the baseline gets right."""
    from quantkit.measure.quality import first_wrong_class
    name = args.failure_example.partition(":")[2]
    paths = {Path(p).name: Path(p) for p in [args.baseline, *args.candidates]}
    if name == names[0]:
        raise KitError("a failure example is an image the baseline gets right and the candidate gets wrong: "
                       "name a candidate, not the baseline")
    if name not in paths:
        raise KitError(f"{name} is not one of the compared files ({', '.join(names[1:])})")
    classes, images, labels, threads = _quality_data(root, args.module, "test")
    example = first_wrong_class(paths[names[0]], paths[name], images, labels, classes, threads)
    if example is None:
        raise KitError(f"no test image is right for {names[0]} and wrong for {name}: there is no failure example to show")
    return example


def cmd_compare(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    if args.arms:
        return _compare_arms(args, root, digest)
    if args.layer or args.records:
        return _compare_layer(args, root)
    if args.memory:
        return _compare_memory(args, root, digest)
    if args.cache_quality:
        return _compare_cache_quality(args, root, digest)
    if not args.baseline or not args.candidates:
        raise KitError("give the baseline file and at least one candidate, or --layer NAME, or --records FILE")
    results = _work(root, args.module) / "results.jsonl"
    if not results.is_file():
        raise KitError(f"{args.module}/work/results.jsonl does not exist yet: measure the artifacts first")
    names = [Path(p).name for p in [args.baseline, *args.candidates]]
    manifest = _read_manifest(root, args.module)
    supplied = (manifest.get("source") or {}).get("kind") == "supplied-trace"
    layers = {n: None for n in names} if supplied else {Path(p).name: float_layers_of(p) for p in [args.baseline, *args.candidates]}
    if args.failure_example and args.failure_example.startswith("first:"):
        example = _first_wrong_class_example(root, args, names)
    else:
        example = failure_example(_work(root, args.module), args.failure_example, names[0], names[1:]) \
            if args.failure_example else None
    comparison, summary, rows = build_comparison(read_records(results), names[0], names[1:], digest,
                                                 args.allow_mixed, layers, example,
                                                 "supplied-trace" if supplied else "measured")
    report = _work(root, args.module) / "report"
    report.mkdir(parents=True, exist_ok=True)
    name = _comparison_name(args.module, files=True)
    (report / name).write_text(json.dumps(comparison, indent=2) + "\n")
    for line in (_format_supplied(comparison) if supplied else format_table(comparison, summary, rows)):
        print(line)
    print(f"wrote {args.module}/work/report/{name}")
    return 0


def _format_supplied(comparison):
    """One line per row of a supplied-trace comparison; each timing value is printed with its n."""
    lines = [f"  {'artifact':<22}{'metric':<24}{'slice':<22}{'value':>12}{'delta':>12}  evidence"]
    for r in comparison["rows"]:
        delta = "" if r["delta_vs_baseline"] is None else f"{r['delta_vs_baseline']:+.4g}"
        n = f"  n {r['stats']['n']}, p95 {r['stats']['p95']:.1f}" if r.get("stats") else ""
        lines.append(f"  {r['artifact']:<22}{r['metric']:<24}{r['slice'] or 'all':<22}{r['value']:>12.4g}{delta:>12}  "
                     f"{r['evidence']}{n}")
    if comparison.get("failure_example"):
        lines.append(f"failure example: {comparison['failure_example']['reason']}")
    return lines


def cmd_check(args):
    root = find_labs_root()
    work = _work(root, args.module)
    if not work.is_dir():
        raise KitError(f"{args.module}/work does not exist yet")
    problems = check_work(work, args.module)
    for p in problems:
        print(f"FAIL  {p}")
    if problems:
        return 1
    parts = parts_checked(args.module)
    print(f"PASS  {args.module}/work: {', '.join(parts[:-1])} and {parts[-1]} are in place")
    return 0


def cmd_predict(args):
    root = find_labs_root()
    info = step_info(args.step)
    if (args.answer is None) == (args.observed is None):
        raise KitError("give exactly one of --answer (before the run) and --observed (after it)")
    path = _work(root, info["module"]) / "predictions.jsonl"
    if args.answer is not None:
        record = record_prediction(path, args.step, args.answer)
        print(f"question   {record['question']}")
        print(f"predicted  {record['predicted']}")
        print(f"wrote {info['module']}/work/predictions.jsonl")
    else:
        record = record_observation(path, args.step, args.observed)
        print(f"predicted  {record['predicted']}")
        print(f"observed   {record['observed']}")
        print(f"matched    {'yes' if record['matched'] else 'no'}")
    return 0


def _load_tensor(args):
    """The tensor named by <file> --key [--row], and a short label for it."""
    path = Path(args.tensor_file)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    with np.load(path) as arrays:
        if args.key not in arrays.files:
            raise KitError(f"{path.name} has no array '{args.key}' (it has: {', '.join(sorted(arrays.files))})")
        x = arrays[args.key]
    label = f"{path.name}[{args.key}]"
    if args.row is not None:
        if x.ndim < 2 or not 0 <= args.row < x.shape[0]:
            raise KitError(f"'{args.key}' has no row {args.row}")
        x, label = x[args.row], f"{path.name}[{args.key} row {args.row}]"
    return path, np.asarray(x, dtype=np.float32), label


def _quantize_with(impl, x, args):
    """Run choose_qparams, quantize and error_report from `impl` with the settings on the command line."""
    try:
        qparams = impl.choose_qparams(x, bits=args.bits, scheme=args.scheme, signed=not args.unsigned,
                                      clip=tuple(args.clip) if args.clip else None)
        codes = impl.quantize(x, *qparams)
        report = impl.error_report(x, *qparams)
    except ValueError as e:
        raise KitError(str(e))
    return qparams, codes, report


def cmd_ref_quantize(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module) if args.module else None
    path, x, label = _load_tensor(args)
    impl = load_implementation(args.impl) if args.impl else ref
    (scale, zero_point, qmin, qmax), codes, report = _quantize_with(impl, x, args)
    distinct = len(np.unique(codes))
    precision = f"int{args.bits}"
    sqnr = f"{report['sqnr_db']:.2f}"
    if args.brief:
        print(f"bits {args.bits}  scale {scale:.6f}  distinct codes {distinct}  "
              f"clipped_count {report['clipped_count']}  rounding_error_max {report['rounding_error_max']:.6f}  "
              f"sqnr_db {sqnr}")
    else:
        print(f"{label}  {precision}  {args.scheme}  using {args.impl or 'the reference in the kit'}")
        print(f"  scale {scale:.6g}  zero point {zero_point}  codes {qmin} to {qmax}  distinct codes used {distinct}")
        print(f"  rounding_error_max {report['rounding_error_max']:.6f}  clipped_count {report['clipped_count']}")
        print(f"  mse {report['mse']:.3e}  sqnr_db {sqnr}")
    if not args.module:
        return 0
    clip = f"{args.clip[0]}..{args.clip[1]}" if args.clip else "none"
    note = f"key={args.key} scheme={args.scheme} clip={clip} impl={args.impl or 'quantkit.ref'}"
    values = [("weight_mse", report["mse"], "mse"), ("sqnr_db", report["sqnr_db"], "dB"),
              ("clipped_count", report["clipped_count"], "count"),
              ("rounding_error_max", report["rounding_error_max"], "value")]
    _record_simulated(root, args.module, digest, path.name, precision, values, note)
    return 0


def _record_simulated(root, module, digest, artifact, precision, values, note):
    """Append one `simulated` record per (metric, value, unit) and say how many were written."""
    written = 0
    for metric, value, unit in values:
        if not math.isfinite(value):
            continue                      # an exact result has no finite SQNR to record
        append_record(_work(root, module) / "results.jsonl",
                      make_record(digest, artifact, precision, metric, value, unit, evidence="simulated",
                                  note=note))
        written += 1
    print(f"recorded {written} result{'' if written == 1 else 's'} in {module}/work/results.jsonl "
          "(evidence: simulated)")


def _signed_bits(value):
    """How many bits a signed integer needs to hold `value`."""
    return int(abs(int(value))).bit_length() + 1


def _output_error(reference, got):
    """(mse, sqnr in dB) of `got` against `reference`."""
    reference = np.asarray(reference, dtype=np.float64)
    mse = float(np.mean((reference - np.asarray(got, dtype=np.float64)) ** 2))
    return mse, float(10 * np.log10(np.mean(reference ** 2) / mse)) if mse > 0 else float("inf")


def _run(source, function, *arguments, **keywords):
    """Call one function of an implementation; an exception in a learner's file is a setup problem."""
    try:
        return function(*arguments, **keywords)
    except Exception as e:
        if source is None:
            raise
        raise KitError(f"{source}: {function.__name__} raised {type(e).__name__}: {e}")


def cmd_ref_linear(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module) if args.module else None
    pair = BIT_PAIR.match(args.precision)
    w_bits, a_bits = (int(pair.group(1)), int(pair.group(2))) if pair else (0, 0)
    if not 2 <= w_bits <= 8 or a_bits not in (8, 16, 32):
        raise KitError(f"cannot run '{args.precision}': give the weight bits (2 to 8) and the activation bits "
                       "(8, 16 or 32), for example w8a8 or w4a16")
    path = Path(args.tensor_file)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    with np.load(path) as arrays:
        missing = [name for name in LAYER_ARRAYS if name not in arrays.files]
        if missing:
            raise KitError(f"{path.name} has no array named {', '.join(missing)}; "
                           "this command needs a layer file written by a module's setup.sh")
        layer = {name: arrays[name] for name in arrays.files}
    impl = load_implementation(args.impl, "integer") if args.impl else ref
    weight, x, bias = layer["weight"], layer["input"], layer["bias"]
    outputs, inputs = weight.shape
    y_float = x @ weight.T + bias                      # what float arithmetic gives for the same input

    as_stored = w_bits == 8 and not args.clip          # the codes the INT8 file itself stores
    if as_stored:
        w_codes, w_scale, w_zp = layer["stored_codes"], float(layer["stored_scale"]), int(layer["stored_zero_point"])
    else:
        w_scale, w_zp, qmin, qmax = ref.choose_qparams(weight, bits=w_bits, scheme="symmetric",
                                                       clip=tuple(args.clip) if args.clip else None)
        w_codes = ref.quantize(weight, w_scale, w_zp, qmin, qmax)
    if w_bits <= 4:
        packed = bytes(_run(args.impl, impl.pack_int4, w_codes.reshape(-1)))
        w_codes = np.asarray(_run(args.impl, impl.unpack_int4, packed, w_codes.size)).reshape(outputs, inputs)
        storage = f"INT4 codes packed two to a byte, scale {w_scale:.6g}  {len(packed)} bytes"
    else:
        storage = f"INT8 codes, zero point {w_zp}  {w_codes.size} bytes"

    print(f"{path.name}  {args.precision}  using {args.impl or 'the reference in the kit'}")
    print(f"  weights      {outputs} x {inputs}  {storage}")
    status = 0
    if a_bits == 8:
        x_codes, x_scale, x_zp = layer["input_codes"], float(layer["input_scale"]), int(layer["input_zero_point"])
        sums = np.asarray(_run(args.impl, impl.accumulate, x_codes, w_codes, 0, x_zp, w_zp))
        largest = int(np.abs(sums.astype(np.int64)).max())
        worst = inputs * 255 * (2 ** (w_bits - 1) - 1)
        print(f"  activations  {x.shape[0]} x {inputs}  UINT8 codes, zero point {x_zp}")
        print(f"  accumulator  INT32  largest sum {largest} ({_signed_bits(largest)} bits)  "
              f"worst case {worst} ({_signed_bits(worst)} bits)")
        if as_stored and "runtime_sums" in layer:
            runtime = layer["runtime_sums"]
            same = int((sums.astype(np.int64) == runtime).sum()) if sums.shape == runtime.shape else 0
            print(f"  identical sums  {same} of {runtime.size}  compared with the sums ONNX Runtime computed")
            status = 0 if same == runtime.size else 1
        unit = x_scale * w_scale                       # the real value of one accumulator unit
        mse, sqnr = _output_error(y_float, sums * unit + bias)
        print(f"  output FP32  sums times {unit:.6g}, plus the FP32 bias  sqnr_db {sqnr:.2f}")
        y_scale, y_zp, _, _ = ref.choose_qparams(y_float, bits=8, scheme="asymmetric")
        bias_q = np.round(bias / unit).astype(np.int32)
        q_y = _run(args.impl, impl.int_linear, x_codes, w_codes, bias_q, x_zp, w_zp, unit / y_scale, y_zp)
        print(f"  output INT8  int_linear, bias as INT32  "
              f"sqnr_db {_output_error(y_float, ref.dequantize(q_y, y_scale, y_zp))[1]:.2f}")
    else:
        float_type, name = (np.float16, "FP16") if a_bits == 16 else (np.float32, "FP32")
        w_real = ref.dequantize(w_codes, w_scale, w_zp).astype(float_type)
        mse, sqnr = _output_error(y_float, x.astype(float_type) @ w_real.T + bias.astype(float_type))
        how = "unpacked, multiplied" if w_bits <= 4 else "multiplied"
        print(f"  activations  {x.shape[0]} x {inputs}  {name} values")
        print(f"  accumulator  none: the codes are {how} by the scale and computed in {name}")
        print(f"  output {name}  sqnr_db {sqnr:.2f}")
    if args.module:
        clip = f"{args.clip[0]}..{args.clip[1]}" if args.clip else "none"
        note = f"layer output against float arithmetic; clip={clip} impl={args.impl or 'quantkit.ref'}"
        _record_simulated(root, args.module, digest, path.name, args.precision,
                          [("output_mse", mse, "mse"), ("sqnr_db", sqnr, "dB")], note)
    return status


def cmd_ref_pack(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module) if args.module else None
    if args.bits > 4:
        raise KitError("pack stores each code in 4 bits; give --bits 2, 3 or 4")
    path, x, label = _load_tensor(args)
    impl = load_implementation(args.impl, "integer") if args.impl else ref
    _, codes, _ = _quantize_with(ref, x, args)
    flat = codes.reshape(-1)
    try:
        packed = bytes(_run(args.impl, impl.pack_int4, flat))
    except ValueError as e:                             # unsigned codes do not fit a signed 4-bit code
        raise KitError(str(e))
    back = np.asarray(_run(args.impl, impl.unpack_int4, packed, flat.size)).reshape(-1)
    same = int((back.astype(np.int64) == flat).sum()) if back.size == flat.size else 0
    bits_per_weight = 8 * len(packed) / flat.size
    print(f"{label}  int4  {args.scheme}  packed with {args.impl or 'the reference in the kit'}")
    print(f"  codes {flat.size}  packed bytes {len(packed)}  bits per weight {bits_per_weight:.2f}")
    print(f"  unpacked and compared  {same} of {flat.size} identical")
    print(f"  the same weights  FP32 {4 * flat.size} bytes  FP16 or BF16 {2 * flat.size} bytes  "
          f"INT8 {flat.size} bytes")
    if args.module:
        clip = f"{args.clip[0]}..{args.clip[1]}" if args.clip else "none"
        note = f"key={args.key} packed payload only; clip={clip} impl={args.impl or 'quantkit.ref'}"
        _record_simulated(root, args.module, digest, path.name, "int4",
                          [("bits_per_weight", bits_per_weight, "bits")], note)
    return 0 if same == flat.size else 1


SWEEP_KEYS = ["granularity", "group_size", "payload_bytes", "metadata_bytes", "weight_mse", "output_mse"]


def _layer_arrays(args):
    """The weight matrix, the input batch and the bias (or None) named on the command line."""
    path = Path(args.tensor_file)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    with np.load(path) as arrays:
        for key in (args.key, args.inputs):
            if key not in arrays.files:
                raise KitError(f"{path.name} has no array '{key}' (it has: {', '.join(sorted(arrays.files))})")
        weight = np.asarray(arrays[args.key], dtype=np.float32)
        x = np.asarray(arrays[args.inputs], dtype=np.float32)
        bias = np.asarray(arrays["bias"], dtype=np.float32) if "bias" in arrays.files else None
    if weight.ndim != 2 or x.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise KitError(f"'{args.key}' must be [outputs, inputs] and '{args.inputs}' [batch, inputs]; "
                       f"got {weight.shape} and {x.shape}")
    if bias is not None and bias.shape != (weight.shape[0],):
        bias = None
    return path, weight, x, bias


def _group_sizes(words, weight):
    """Group sizes from the command line: a number, 'tensor' (every weight) or 'channel' (one row)."""
    sizes = []
    for word in words:
        if word == "tensor":
            sizes.append(int(weight.size))
        elif word == "channel":
            sizes.append(int(weight.shape[1]))
        elif word.isdigit():
            sizes.append(int(word))
        else:
            raise KitError(f"cannot read the group size '{word}': give a number, 'tensor' or 'channel'")
    return sizes


def _sqnr(signal, mse):
    return float(10 * np.log10(signal / mse)) if mse > 0 else float("inf")


def cmd_ref_sweep(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module) if args.module else None
    if args.budget is not None and args.budget <= 0:
        raise KitError("the budget is a number of bytes above 0")
    path, weight, x, bias = _layer_arrays(args)
    sizes = _group_sizes(args.groups, weight)
    impl = load_implementation(args.impl, "granularity") if args.impl else ref
    try:
        rows = _run(args.impl, impl.sweep_granularity, weight, x, args.bits, sizes)
    except ValueError as e:
        raise KitError(str(e))
    source = args.impl or "the reference in the kit"
    for row in rows:
        for key in SWEEP_KEYS:
            if key not in row:
                raise KitError(f"{source}: a row of sweep_granularity has no '{key}'")
    y = x @ weight.T + (bias if bias is not None else 0)
    signal = float(np.mean(y ** 2))
    outputs, inputs = weight.shape
    precision = f"int{args.bits}"
    print(f"{path.name}[{args.key}]  {precision}  symmetric  {outputs} x {inputs}  using {source}")
    print(f"  {'granularity':<12}{'group size':>10}{'payload':>9}{'metadata':>9}{'total':>9}{'bits/weight':>12}"
          f"{'weight_mse':>11}{'output_mse':>11}{'output_sqnr_db':>15}" + (f"{'budget':>7}" if args.budget else ""))
    fitting = []
    for row in rows:
        total = row["payload_bytes"] + row["metadata_bytes"]
        row["total_bytes"], row["bits_per_weight"] = total, 8 * total / weight.size
        fits = args.budget is None or total <= args.budget
        if fits:
            fitting.append(row)
        print(f"  {row['granularity']:<12}{row['group_size']:>10}{row['payload_bytes']:>9}{row['metadata_bytes']:>9}"
              f"{total:>9}{row['bits_per_weight']:>12.2f}{row['weight_mse']:>11.3e}{row['output_mse']:>11.3e}"
              f"{_sqnr(signal, row['output_mse']):>15.2f}" + (f"{'fits' if fits else 'over':>7}" if args.budget else ""))
    print(f"  the same weights as FP32  {4 * weight.size} bytes")
    if args.budget:
        line = f"  budget {args.budget} bytes  {len(fitting)} of {len(rows)} settings fit"
        if fitting:
            best = min(fitting, key=lambda row: row["output_mse"])
            line += (f"  lowest output_mse within budget: group size {best['group_size']} "
                     f"({best['total_bytes']} bytes)")
        print(line)
    if args.module:
        written = 0
        for row in rows:
            note = (f"granularity={row['granularity']} group_size={row['group_size']} "
                    f"payload_bytes={row['payload_bytes']} metadata_bytes={row['metadata_bytes']} "
                    f"key={args.key} inputs={args.inputs} impl={args.impl or 'quantkit.ref'}")
            for metric, value, unit in (("bits_per_weight", row["bits_per_weight"], "bits"),
                                        ("weight_mse", row["weight_mse"], "mse"),
                                        ("output_mse", row["output_mse"], "mse")):
                append_record(_work(root, args.module) / "results.jsonl",
                              make_record(digest, path.name, precision, metric, value, unit,
                                          slice=f"group:{row['group_size']}", evidence="simulated", note=note))
                written += 1
        print(f"recorded {written} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 1 if args.budget and not fitting else 0


def cmd_ref_tokens(args):
    find_labs_root()
    path, weight, x, bias = _layer_arrays(args)
    y = x @ weight.T
    y_ref = y + (bias if bias is not None else 0)
    tokens, features = x.shape
    print(f"{path.name}[{args.inputs}]  uint{args.bits}  asymmetric  {tokens} tokens x {features} values")
    print(f"  {'granularity':<12}{'scales':>7}{'input_mse':>11}{'output_mse':>11}{'output_sqnr_db':>15}")
    by_token = []
    for name, per_token in (("per-tensor", False), ("per-token", True)):
        try:
            rebuilt, count = ref.quantize_tokens(x, args.bits, per_token)
        except ValueError as e:
            raise KitError(str(e))
        error = y - rebuilt @ weight.T
        mse = float(np.mean(error ** 2))
        print(f"  {name:<12}{count:>7}{float(np.mean((x - rebuilt) ** 2)):>11.3e}{mse:>11.3e}"
              f"{_sqnr(float(np.mean(y_ref ** 2)), mse):>15.2f}")
        by_token.append([_sqnr(float(np.mean(y_ref[i] ** 2)), float(np.mean(error[i] ** 2))) for i in range(tokens)])
    print(f"  {'token':<6}{'largest magnitude':>18}{'per-tensor sqnr_db':>20}{'per-token sqnr_db':>19}")
    for i in range(tokens):
        print(f"  {i:<6}{float(np.abs(x[i]).max()):>18.2f}{by_token[0][i]:>20.2f}{by_token[1][i]:>19.2f}")
    return 0


def cmd_ref_verify(args):
    root = find_labs_root()
    results = []
    for kind in kinds_in(load_module(args.file)):
        results += verify(load_implementation(args.file, kind), root, kind)
    for name, problem in results:
        print(f"FAIL  {name}: {problem}" if problem else f"PASS  {name}")
    agree = sum(1 for _, problem in results if problem is None)
    print(f"{agree} of {len(results)} cases agree with the reference")
    return 0 if agree == len(results) else 1


def cmd_ref_line(args):
    find_labs_root()
    _, x, _ = _load_tensor(args)
    (scale, zero_point, qmin, qmax), _, report = _quantize_with(ref, x, args)
    print(f"bits {args.bits}  {args.scheme}  scale {scale:.6f}  zero point {zero_point}  "
          f"codes {qmin} to {qmax}  ({qmax - qmin + 1} grid points)")
    for line in number_line(x, scale, zero_point, qmin, qmax):
        print(line)
    print(f"clipped_count {report['clipped_count']}  rounding_error_max {report['rounding_error_max']:.6f}  "
          f"sqnr_db {report['sqnr_db']:.2f}")
    return 0


LAYER_NOTE = "group 128, codes -8..7, scale max/7.5, float32 rounding"
LAYER_ARRAYS_M9 = ["W", "x_invoice", "x_wiki", "x_tuning_invoice", "x_tuning_wiki"]
OUTPUT_SLICES = {"fit": "output:fit", "x_tuning_invoice": "output:tuning-invoice", "x_tuning_wiki": "output:tuning-wiki"}


def cmd_ref_two_input(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module) if args.module else None
    impl = load_module(args.impl) if args.impl else None
    if impl is not None and not callable(getattr(impl, "gptq", None)):
        raise KitError(f"{args.impl} has no function named gptq")
    x, w = toy.two_input()
    y = x @ w[0]
    print(f"corr(x1, x2) = {float(np.corrcoef(x.T)[0, 1]):.3f}")
    rtn = toy.rtn_step(w, 1.0)
    mse_rtn = toy.output_mse(w, rtn, x)
    print(f"RTN   weights {rtn[0]}  output MSE {mse_rtn:.4f} (output variance {float(y.var()):.4f})")
    print("GPTQ on a grid of whole numbers, one column at a time:")
    trace = []
    reference = toy.gptq(w, x, group_size=2, damp=0.0, step=1.0, trace=trace)
    for column, rounded, error, remaining in trace:
        print(f"  column {column}: rounded to {rounded:.0f}, error {error:+.3f}; "
              f"remaining weights now {np.round(remaining + 0.0, 3)}")
    mine = reference
    agrees = True
    if impl is not None:
        mine = np.asarray(_run(args.impl, impl.gptq, w, x, group_size=2, damp=0.0, step=1.0),
                          dtype=np.float32).reshape(reference.shape)
        differing = np.flatnonzero(mine[0] != reference[0])
        agrees = not differing.size
    mse = toy.output_mse(w, mine, x)
    print(f"GPTQ  weights {mine[0]}  output MSE {mse:.4f}" + (f"  ({mse_rtn / mse:.1f} times smaller than RTN's)" if mse > 0 else ""))
    if impl is not None:
        if agrees:
            print("your gptq gives the reference's weights")
        else:
            j = int(differing[0])
            print(f"your gptq does not give the reference's weights: column {j} is {mine[0, j]:.0f}, "
                  f"the reference has {reference[0, j]:.0f}")
    if digest:
        note = f"whole-number grid (scale 1), 2000 samples, seed 451, correlation 0.995, impl={args.impl or 'quantkit.ref'}"
        written = 0
        for precision, wq in (("w4-rtn", rtn), ("w4-gptq", mine)):
            if precision == "w4-gptq" and not agrees:
                continue
            for metric, value in (("weight_mse", toy.weight_mse(w, wq)), ("output_mse", toy.output_mse(w, wq, x))):
                append_record(_work(root, args.module) / "results.jsonl",
                              make_record(digest, "two-input", precision, metric, value, "mse", evidence="simulated",
                                          note=note))
                written += 1
        print(f"recorded {written} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 0 if agrees else 1


def _layer_acts(path):
    """(arrays, layer name, sha256) of a layer file written by a module's setup."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    with np.load(path) as found:
        for key in LAYER_ARRAYS_M9:
            if key not in found.files:
                raise KitError(f"{path.name} has no array '{key}' (it has: {', '.join(sorted(found.files))})")
        arrays = {k: np.asarray(found[k], dtype=np.float32) for k in LAYER_ARRAYS_M9}
        meta = json.loads(str(found["meta"])) if "meta" in found.files else {}
    match = re.search(r"layers\.(\d+)\.(?:\w+\.)*(\w+)$", meta.get("layer", ""))
    name = f"layer{match.group(1)}.{match.group(2)}" if match else path.stem
    return arrays, name, hashlib.sha256(path.read_bytes()).hexdigest()


def _toy_methods(path):
    """The toy mechanisms in the kit, or the functions of a learner's file."""
    if not path:
        return toy
    module = load_module(path)
    missing = [n for n in ("rtn", "gptq", "awq", "apply_scale") if not callable(getattr(module, n, None))]
    if missing:
        raise KitError(f"{path} has no function named {', '.join(missing)}")
    return module


def cmd_ref_methods(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    arrays, name, sha = _layer_acts(args.tensor_file)
    chosen = [m.strip() for m in args.methods.split(",") if m.strip()]
    for m in chosen:
        if m not in ("rtn", "gptq", "awq"):
            raise KitError(f"unknown method '{m}': use rtn, gptq or awq")
    impl = _toy_methods(args.impl)
    w, x_fit = arrays["W"], arrays[f"x_{args.fit}"]
    print(f"{name}  W {w.shape[0]} x {w.shape[1]}  fitted on {args.fit} text, {x_fit.shape[0]} rows  ({LAYER_NOTE})")
    if "awq" in chosen:
        s = toy.awq_scales(x_fit, 0.5)
        difference, relative = _run(args.impl, toy.equivalence, w, x_fit, s, impl.apply_scale)
        if not relative <= 1e-6:
            print(f"float check failed: (x/s)(w*s)^T differs from x w^T by {relative:.1e}; the rescaled layer is a "
                  "different layer. Divide the input by s when you multiply the weight by s.")
            return 1
        print(f"float check: largest difference {difference:.1e}, relative {relative:.1e}: "
              "the rescaled layer is the same layer")
    scored = {"fit": x_fit, "x_tuning_invoice": arrays["x_tuning_invoice"], "x_tuning_wiki": arrays["x_tuning_wiki"]}
    print("output SQNR in dB (output energy over output-error energy; higher is better)")
    print(f"  {'method':<7}{'weight_mse':>12}{'fit set':>9}{'held-out invoice':>18}{'held-out wiki':>15}{'alpha':>7}{'fit seconds':>13}")
    done, problems, notes = [], 0, []
    for method in chosen:
        started = time.perf_counter()
        alpha = None
        if method == "rtn":
            wq = _run(args.impl, impl.rtn, w)
        elif method == "gptq":
            wq = _run(args.impl, impl.gptq, w, x_fit)
        else:
            wq, alpha, _ = _run(args.impl, impl.awq, w, x_fit)
        seconds = time.perf_counter() - started
        wq = np.asarray(wq, dtype=np.float32)
        values = {"weight_mse": toy.weight_mse(w, wq)}
        values.update({key: toy.output_sqnr_db(w, wq, x) for key, x in scored.items()})
        print(f"  {method:<7}{values['weight_mse']:>12.2e}{values['fit']:>9.2f}{values['x_tuning_invoice']:>18.2f}"
              f"{values['x_tuning_wiki']:>15.2f}{'-' if alpha is None else f'{alpha:.2f}':>7}{seconds:>13.2f}")
        if method == "gptq" and args.impl:
            reference = toy.gptq(w, x_fit)
            off = float(np.mean(~np.isclose(wq, reference, rtol=1e-4, atol=1e-7)))
            if off > 0.001:
                notes.append(f"your gptq does not agree with the reference: {100 * off:.1f}% of the weights differ "
                             "(at most 0.1% may); the GPTQ row is not recorded")
                problems += 1
                continue
            notes.append("your gptq agrees with the reference")
        done.append((method, alpha, values))
    for note in notes:
        print(note)
    print("toy mechanism on one layer: evidence simulated")
    for method, alpha, values in done:
        note = LAYER_NOTE + ("" if alpha is None else f", alpha {alpha:.2f}")
        precision = f"w4-{method}"
        out = [("weight_mse", f"fit:{args.fit}", values["weight_mse"], "mse")]
        out += [("sqnr_db", f"fit:{args.fit}/{OUTPUT_SLICES[key]}", values[key], "dB") for key in scored]
        for metric, slice_, value, unit in out:
            append_record(_work(root, args.module) / "results.jsonl",
                          make_record(digest, name, precision, metric, float(value), unit, slice=slice_,
                                      evidence="simulated", note=note, artifact_sha256=sha))
    print(f"recorded {4 * len(done)} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 1 if problems else 0


def _nf4_tensor(path):
    """(W as float32, layer name, sha256) of a tensor file with an array W."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    with np.load(path) as found:
        if "W" not in found.files:
            raise KitError(f"{path.name} has no array 'W' (it has: {', '.join(sorted(found.files))})")
        w = np.asarray(found["W"], dtype=np.float32)
        meta = json.loads(str(found["meta"])) if "meta" in found.files else {}
    match = re.search(r"layers\.(\d+)\.(?:\w+\.)*(\w+)$", re.sub(r"\.weight$", "", meta.get("layer", "")))
    name = f"layer{match.group(1)}.{match.group(2)}" if match else path.stem
    if w.size % nf4_ref.BLOCK:
        raise KitError(f"{path.name}: {w.size} values do not divide into blocks of {nf4_ref.BLOCK}")
    return w, name, hashlib.sha256(path.read_bytes()).hexdigest()


def _record_pair(root, digest, name, sha, precision, slice_, w, wq, note):
    return [make_record(digest, name, precision, metric, value, unit, slice=slice_, evidence="simulated", note=note,
                        artifact_sha256=sha)
            for metric, value, unit in (("weight_mse", nf4_ref.mse(w, wq), "mse"),
                                        ("sqnr_db", nf4_ref.sqnr_db(w, wq), "dB"))]


def cmd_ref_nf4(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    w, name, sha = _nf4_tensor(args.tensor_file)
    impl = None
    if args.impl:
        impl = load_module(args.impl)
        if not callable(getattr(impl, "codebook", None)):
            raise KitError(f"{args.impl} has no function named codebook")
    book = np.asarray(_run(args.impl, impl.codebook) if impl else nf4_ref.codebook(), dtype=np.float64)
    (negative, zero, positive), diff = nf4_ref.codebook_report(book)
    print(f"{name}  W {w.shape[0]} x {w.shape[1]}  blocks of {nf4_ref.BLOCK}: {w.size // nf4_ref.BLOCK} blocks")
    print(f"codebook: {book.size} values, {negative} negative, {zero} zero, {positive} positive; largest difference "
          f"from the paper's Appendix E list {'n/a' if diff is None else f'{diff:.2e}'}")
    if impl is not None:
        if diff is None or diff > 1e-6 or (negative, zero, positive) != (7, 1, 8):
            print("your codebook does not match the paper's list: it needs 7 negative values, one zero and 8 positive "
                  "ones, each within 1e-6; use `linspace(offset, 0.5, 9)` for the positive side and "
                  "`linspace(offset, 0.5, 8)` for the negative side")
            return 1
        print("your codebook matches the paper's list")
    note = f"blocks of {nf4_ref.BLOCK}, float32 NumPy, impl={args.impl or 'quantkit.ref'}"
    rows = [("nf4", "block:64", nf4_ref.quantize_nf4(w, book)), ("int4", "block:64", nf4_ref.quantize_int4(w))]
    records = []
    print(f"  {'grid':<42}{'weight_mse':>12}{'SQNR dB':>9}")
    for precision, slice_, wq in rows:
        print(f"  {precision:<42}{nf4_ref.mse(w, wq):>12.4e}{nf4_ref.sqnr_db(w, wq):>9.2f}")
        records += _record_pair(root, digest, name, sha, precision, slice_, w, wq, note)
    single, double = nf4_ref.constant_bits(w.size)
    print(f"constants cost {single:.3f} bit per parameter with 32-bit constants per block of {nf4_ref.BLOCK}, "
          f"{double:.3f} with 8-bit constants in blocks of {nf4_ref.SECOND_LEVEL_BLOCK} (the paper's formula)")
    if args.bnb:
        bnb = Path(args.bnb)
        if not bnb.is_file():
            raise KitError(f"file not found: {bnb}")
        with np.load(bnb) as found:
            for key in ("nf4", "nf4_double"):
                if key not in found.files:
                    raise KitError(f"{bnb.name} has no array '{key}' (it has: {', '.join(sorted(found.files))})")
            single_q = np.asarray(found["nf4"], dtype=np.float32).reshape(w.shape)
            double_q = np.asarray(found["nf4_double"], dtype=np.float32).reshape(w.shape)
            facts = json.loads(str(found["meta"])) if "meta" in found.files else {}
        bnote = f"bitsandbytes {facts.get('bnb_version', '?')}, blocks of {nf4_ref.BLOCK}"
        for label, slice_, wq in (("nf4 (bitsandbytes)", "block:64/bitsandbytes", single_q),
                                  ("nf4, double quantization (bitsandbytes)", "block:64/bitsandbytes-double", double_q)):
            print(f"  {label:<42}{nf4_ref.mse(w, wq):>12.4e}{nf4_ref.sqnr_db(w, wq):>9.2f}")
            records += _record_pair(root, digest, name, sha, "nf4", slice_, w, wq, bnote)
        if "second_level_dtype" in facts:
            print(f"bitsandbytes stores the second-level constants as {facts['second_level_dtype']} in blocks of "
                  f"{facts.get('second_level_blocksize')}, not as FP8 floats as the paper's text says")
    for record in records:
        append_record(_work(root, args.module) / "results.jsonl", record)
    print(f"recorded {len(records)} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 0


def cmd_ref_merge(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    for ratio in args.delta_ratio:
        if ratio < 0:
            raise KitError(f"--delta-ratio must not be negative, got {ratio}")
    w, name, sha = _nf4_tensor(args.tensor_file)
    book = nf4_ref.codebook()
    stored = nf4_ref.quantize_nf4(w, book)          # the 4-bit base, as the adapter would see it
    print(f"{name}  W {w.shape[0]} x {w.shape[1]}: a rank-16 update added to the stored 4-bit weight")
    print("toy mechanism: evidence simulated; the update is seeded noise, not a trained adapter")
    note = "rank-16 seeded update; size set as a multiple of the rough NF4 step (mean block absmax / 7.5)"
    records = []
    for ratio in args.delta_ratio:
        delta = nf4_ref.merge_update(w, ratio)
        exact = stored + delta
        requantized = nf4_ref.quantize_nf4(exact, book)
        size = nf4_ref.mse(np.zeros_like(delta), delta)
        error = nf4_ref.mse(exact, requantized)
        changed = int(np.count_nonzero(requantized != stored))
        print(f"  update {ratio:g} of a step: {changed} of {w.size} stored weights changed after requantizing")
        if size > 0:
            print(f"    distance from the exact sum, in units of the update's size: merged in float 0.00, "
                  f"merged then requantized {error / size:.2f}")
        for precision, value in (("update", size), ("nf4-merge-float", 0.0), ("nf4-merge-requantized", error)):
            records.append(make_record(digest, name, precision, "weight_mse", value, "mse", slice=f"delta:{ratio:g}",
                                       evidence="simulated", note=note, artifact_sha256=sha))
    for record in records:
        append_record(_work(root, args.module) / "results.jsonl", record)
    print(f"recorded {len(records)} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 0


def cmd_ref_smooth(args):
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    for alpha in args.alpha:
        if not 0.0 <= alpha <= 1.0:
            raise KitError(f"alpha must be between 0 and 1, got {alpha}")
    arrays, name, sha = _layer_acts(args.tensor_file)
    w = arrays["W"].astype(np.float64)
    fit, held = arrays["x_invoice"].astype(np.float64), arrays["x_tuning_invoice"].astype(np.float64)

    def ratio(a):
        peaks = np.abs(a).max(axis=0)
        return float(peaks.max() / np.median(peaks))

    w_peaks = np.abs(w).max(axis=0)
    x_peaks = np.abs(fit).max(axis=0)
    print(f"{name}  W8A8: int8 activations (one scale per token), int8 weights (one scale per output channel)")
    print(f"smoothing fitted on x_invoice ({fit.shape[0]} rows), scored on x_tuning_invoice ({held.shape[0]} rows)")
    print(f"activation channel max|x_j|: median {np.median(x_peaks):.2f}, largest {x_peaks.max():.2f}, "
          f"ratio largest/median {ratio(fit):.1f}; weight column max|w_j|: median {np.median(w_peaks):.3f}, "
          f"largest {w_peaks.max():.3f}")
    base = toy.w8a8_sqnr_db(w, held)
    print(f"  no smoothing       : act ratio largest/median {ratio(fit):5.1f}, weight col max largest {w_peaks.max():.3f}; "
          f"W8A8 SQNR {base:6.2f} dB")
    records = [("w8a8", None, base, f"activation ratio {ratio(fit):.1f}; weight column max {w_peaks.max():.3f}")]
    for alpha in args.alpha:
        s = toy.smooth_scales(w, fit, alpha)
        difference, relative = toy.equivalence(w, held, s)
        ws = w * s
        sqnr = toy.w8a8_sqnr_db(ws, held / s, held, w)
        print(f"  smoothing alpha={alpha:g}: act ratio largest/median {ratio(fit / s):5.1f}, weight col max largest "
              f"{np.abs(ws).max():.3f}; float check max|diff| {difference:.1e}; W8A8 SQNR {sqnr:6.2f} dB")
        records.append(("w8a8-smooth", f"alpha:{alpha:g}", sqnr,
                        f"activation ratio {ratio(fit / s):.1f}; weight column max {np.abs(ws).max():.3f}"))
    for precision, slice_, value, note in records:
        append_record(_work(root, args.module) / "results.jsonl",
                      make_record(digest, name, precision, "sqnr_db", float(value), "dB", slice=slice_,
                                  evidence="simulated", note=f"W8A8, per-token int8 activations, per-channel int8 "
                                  f"weights; {note}", artifact_sha256=sha))
    print(f"recorded {len(records)} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 0


def build_parser():
    parser = _Parser(prog="qk", description="The evidence kit: manifest, measurements, checks.")
    sub = parser.add_subparsers(dest="command_name", required=True, parser_class=_Parser)

    p = sub.add_parser("pins", help="print the pinned versions and look for the tools")
    p.add_argument("--module", help="fail when a tool this module needs is missing, for example m8")
    p.set_defaults(func=cmd_pins)

    manifest = sub.add_parser("manifest", help="write the manifest").add_subparsers(
        dest="manifest_command", required=True, parser_class=_Parser)
    p = manifest.add_parser("init", help="write <module>/work/manifest.json")
    p.add_argument("--module", required=True)
    p.add_argument("--model", default=None, help="a model key from pins.json (not needed with --from-trace)")
    p.add_argument("--parameters", type=int, default=None, help="parameter count, when the whole model is run")
    p.add_argument("--data", default=None, help="a name for the data the workload uses (not needed with --from-trace)")
    p.add_argument("--from-trace", default=None, metavar="DIR",
                   help="module 13: take the device, runtime and model from a supplied capture folder")
    p.add_argument("--test-split", default=None, help="the split the quality metric is read from, if any")
    p.add_argument("--test-count", type=int, default=None)
    p.add_argument("--runtime", default=None, help="the package that runs the model, for example onnxruntime")
    p.add_argument("--provider", default=None)
    p.add_argument("--device-id", default=None, help="a short name for this machine")
    p.add_argument("--device-class", default="cpu", choices=["cpu", "apple-silicon-gpu", "cuda-gpu"])
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repetitions", type=int, default=200)
    p.add_argument("--calibration-split", default=None, help="the split the calibration images come from")
    p.add_argument("--calibration-count", type=int, default=None, help="how many calibration images")
    p.add_argument("--calibration-selection", default=None, choices=["balanced", "narrow", "random"],
                   help="how the calibration images were chosen")
    p.add_argument("--sequence-lengths", type=int, nargs="+", default=None, metavar="N",
                   help="input lengths in tokens that `qk measure latency` times one by one, for a text model")
    p.add_argument("--tuning-split", default=None, help="the split the tuning images come from")
    p.add_argument("--tuning-count", type=int, default=None, help="how many tuning images")
    p.add_argument("--tuning-selection", default=None, choices=["balanced", "narrow", "random"],
                   help="how the tuning images were chosen")
    p.add_argument("--context", type=int, default=None, help="llama.cpp: context length in tokens (default 2048)")
    p.add_argument("--temperature", type=float, default=None, help="llama.cpp: sampling temperature (default 0)")
    p.add_argument("--max-tokens", type=int, default=None, help="llama.cpp: tokens a reply may use (default 96)")
    p.add_argument("--load-mode", default=None, help="llama.cpp: none (read the file into the process) or mmap "
                                                      "(map it); default none")
    p.add_argument("--from-gguf", default=None, metavar="FILE",
                   help="llama.cpp: take the parameter count and the chat template hash from this GGUF file")
    p.set_defaults(func=cmd_manifest_init)

    p = sub.add_parser("gguf", help="read a GGUF file: metadata, tensor types, bits per weight")
    p.add_argument("file")
    p.add_argument("--by-role", action="store_true", help="one row per tensor role with the types it uses")
    p.add_argument("--json", action="store_true", help="print one JSON object")
    p.set_defaults(func=cmd_gguf)

    estimate = sub.add_parser("estimate", help="estimate memory from a model file or configuration").add_subparsers(
        dest="estimate_command", required=True, parser_class=_Parser)
    p = estimate.add_parser("memory", help="the KV cache from layers, KV heads, head dimension, tokens and cache type")
    p.add_argument("files", nargs="*", help="GGUF files to read the model shape from")
    p.add_argument("--config", default=None, metavar="JSON", help="a Hugging Face config.json instead of (or beside) a GGUF file")
    p.add_argument("--context", type=int, nargs="+", default=None, metavar="N", help="cached tokens (default: the model's limit)")
    p.add_argument("--cache", nargs="+", default=None, metavar="TYPE",
                   help="cache types; `k/v` sets them apart, for example q4_0/f16 (default f16)")
    p.add_argument("--sequences", type=int, default=None, metavar="N", help="also give the total for N sequences")
    p.add_argument("--cache-budget", default=None, metavar="BYTES", help="how many tokens fit in this many bytes, for example 4GiB")
    p.add_argument("--request-tokens", type=int, default=None, metavar="N",
                   help="with --cache-budget: how many requests of N tokens fit at once")
    p.add_argument("--impl", default=None, metavar="FILE", help="your estimate.py: compare its three functions with the kit's")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_estimate_memory)

    trace = sub.add_parser("trace", help="run and read serving traces").add_subparsers(
        dest="trace_command", required=True, parser_class=_Parser)
    p = trace.add_parser("requests", help="write the fixed request files the trace commands send")
    p.add_argument("--out", required=True, metavar="DIR")
    p.add_argument("--messages", default=None, help="a messages file (default labs/shared/data/invoices.jsonl)")
    p.set_defaults(func=cmd_trace_requests)
    p = trace.add_parser("run", help="send a request file to llama-server at one or more concurrency levels")
    p.add_argument("--requests", required=True, metavar="FILE")
    p.add_argument("--weights", required=True, metavar="GGUF")
    p.add_argument("--slots", type=int, required=True, help="parallel slots (llama-server -np)")
    p.add_argument("--context", type=int, required=True, help="total context in tokens; each slot gets an equal share")
    p.add_argument("--cache", default="f16", metavar="K/V", help="cache types: q8_0 (K and V) or q4_0/f16 (default f16)")
    p.add_argument("--unified", action="store_true", help="one cache pool shared by all slots (-kvu)")
    p.add_argument("--concurrency", type=int, nargs="+", required=True, metavar="N")
    p.add_argument("--startup-timeout", type=int, default=300)
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_trace_run)
    p = trace.add_parser("read", help="print counted statistics from trace files or a folder of supplied files")
    p.add_argument("files", nargs="+", metavar="FILE_OR_DIR")
    p.add_argument("--format", choices=["auto", "trace", "vllm-bench"], default="auto")
    p.add_argument("--artifact-name", default=None, metavar="TEMPLATE",
                   help="module 13: name records by TEMPLATE; {kv} becomes the cell's cache type and leaves the slice")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_trace_read)

    measure = sub.add_parser("measure", help="measure and record").add_subparsers(
        dest="measure_command", required=True, parser_class=_Parser)
    p = measure.add_parser("size", help="bytes on disk")
    p.add_argument("artifact")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", default=None, choices=PRECISIONS,
                   help="the precision label; a .pt file takes it from the run.json beside it")
    p.add_argument("--by-dtype", action="store_true", help="also print the stored tensors by data type")
    p.add_argument("--by-op", action="store_true", help="also print the graph's nodes counted by operator")
    p.add_argument("--baseline", default=None,
                   help="a second file: print both files' node counts side by side and record its size too")
    p.add_argument("--baseline-precision", default="fp32", choices=PRECISIONS,
                   help="the precision label recorded for the baseline file (default fp32)")
    p.add_argument("--ops", default=None, metavar="A,B,...",
                   help="count only these operators, for example MatMul,MatMulInteger")
    p.set_defaults(func=cmd_measure_size)
    p = measure.add_parser("speed", help="prompt and generation speed of a GGUF file (llama-bench, CPU only)")
    p.add_argument("artifact")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--prompt-tokens", type=int, default=128, help="tokens in the prompt test (default 128)")
    p.add_argument("--gen-tokens", type=int, default=32, help="tokens in the generation test (default 32)")
    p.add_argument("--repetitions", type=int, default=3, help="runs per test (default 3)")
    p.set_defaults(func=cmd_measure_speed)
    p = measure.add_parser("perplexity", help="perplexity of a GGUF file on held-out text (llama-perplexity)")
    p.add_argument("artifact")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--text", required=True, help="the held-out text file")
    p.add_argument("--chunks", type=int, default=40, help="chunks of text to score (default 40)")
    p.add_argument("--context", type=int, default=512, help="tokens per chunk (default 512)")
    p.set_defaults(func=cmd_measure_perplexity)
    p = measure.add_parser("extraction", help="exact field correctness on the invoice messages (llama-server)",
                           description="Ask the model for the four invoice fields of each message and score "
                                       "the replies. Scoring rules, the same for every file:\n\n" + invoices().RULES,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("artifact", nargs="?", default=None, help="the GGUF file (not used with --score-replies)")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--messages", default=None, help="a messages file (default labs/shared/data/invoices.jsonl)")
    p.add_argument("--score-replies", default=None, metavar="FILE",
                   help="score replies made elsewhere instead of asking a model: one JSON line per message with "
                        "`id` and `reply` (what a GPU capture saves); no GGUF file and no server are used")
    p.add_argument("--artifact-name", default=None,
                   help="with --score-replies: the name the records carry (default: the replies file's name)")
    p.add_argument("--evidence", choices=["measured", "supplied-trace"], default="supplied-trace",
                   help="with --score-replies: the evidence label of the records (default supplied-trace)")
    p.add_argument("--cache", default=None, metavar="K/V",
                   help="KV cache types for the server, for example q8_0 (K and V) or q4_0/f16 (K, then V); "
                        "replies go to replies/<file>-k<K>-v<V>.jsonl")
    p.add_argument("--fields-at-least", type=float, default=None, metavar="X",
                   help="exit 1 when the share of correct fields is below X")
    p.add_argument("--baseline-replies", default=None,
                   help="replies of the baseline to list new failures against (default <module>/work/replies/llm-f16.jsonl)")
    p.add_argument("--startup-timeout", type=int, default=300, help="seconds to wait for the server (default 300)")
    p.set_defaults(func=cmd_measure_extraction)
    p = measure.add_parser("memory", help="peak memory of a command, in a fresh process")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--artifact", default=None, help="the model file the command loads")
    p.add_argument("file", nargs="?", default=None, help="shorthand: one GGUF file, measured with the module 8 command")
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- <command to run>")
    p.set_defaults(func=cmd_measure_memory)

    p = measure.add_parser("cache", help="memory of runs at each weights file, cache type and context (llama-completion)")
    p.add_argument("--runs", required=True, metavar="TOML", help="the runs file: weights, cache, context, flash_attn, threads")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_measure_cache)
    p = measure.add_parser("needle", help="can the model find one early fact in a long prompt, at each cache type")
    p.add_argument("--weights", default=None, metavar="GGUF")
    p.add_argument("--cache", nargs="+", default=None, metavar="TYPE", help="cache types, for example f16 q8_0 q4_0")
    p.add_argument("--tokens", type=int, default=None, help="about this many tokens in each prompt")
    p.add_argument("--count", type=int, default=None, help="how many prompts (codes) per cache type")
    p.add_argument("--score-replies", default=None, metavar="FILE", help="module 13: score replies made elsewhere")
    p.add_argument("--artifact-name", default=None, help="with --score-replies: the name the record carries")
    p.add_argument("--precision", default="bf16", help="with --score-replies: the precision label")
    p.add_argument("--evidence", default="supplied-trace", help="with --score-replies: the evidence label")
    p.add_argument("--text", default=None, metavar="FILE", help="the passage source (default .cache/text/wiki.test.raw)")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_measure_needle)
    p = measure.add_parser("latency", help="time the model: warm-up, repeated runs, the median")
    p.add_argument("artifact")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--profile", action="store_true", help="also list the kernels the runtime ran")
    p.add_argument("--opt-level", default=None, choices=["none", "basic", "all"],
                   help="ONNX Runtime graph optimization level (default: the runtime's own, which is all)")
    p.set_defaults(func=cmd_measure_latency)
    p = measure.add_parser("quality", help="accuracy on the test split, overall and by class")
    p.add_argument("artifact", nargs="?")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", default=None, choices=PRECISIONS)
    p.add_argument("--data", default=None, help="the dataset: fashion-mnist, faq or reviews")
    p.add_argument("--runs", default=None, metavar="DIR",
                   help="instead of a file: score the run folders (run.json and pred.npy) under DIR, one row per arm")
    p.add_argument("--split", default="test", choices=["test", "tuning"],
                   help="the images to measure on: the test split (default) or the tuning set")
    p.add_argument("--baseline", default=None, help="the float model to compare each class with")
    p.add_argument("--drop-at-most", type=float, default=None, metavar="X",
                   help="exit 1 when any class (faq: Recall@5) loses more than X (a fraction, 0.02 is 2 points) "
                        "against the baseline")
    p.add_argument("--json", action="store_true", help="print one JSON object, with the confusion matrix")
    p.add_argument("--index", default=None, help="faq: the .npz file of stored document vectors to search")
    p.add_argument("--baseline-index", default=None, help="faq: the index the baseline encoder made")
    p.add_argument("--show", default=None, metavar="QUERY_ID",
                   help="faq: print the ranks of one query's relevant entries, for example q05")
    p.set_defaults(func=cmd_measure_quality)
    p = sub.add_parser("encode", help="turn the FAQ documents into one vector each and store them")
    p.add_argument("artifact", help="the encoder, an .onnx file")
    p.add_argument("--module", required=True)
    p.add_argument("--precision", required=True, choices=PRECISIONS)
    p.add_argument("--data", required=True, help="the documents to encode: faq")
    p.add_argument("--out", required=True, help="the .npz file to write (vectors and ids)")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("diff-layers", help="compare an INT8 QDQ file with its float source, tensor by tensor")
    p.add_argument("float_model", metavar="float.onnx")
    p.add_argument("quantized", metavar="quantized.onnx")
    p.add_argument("--module", required=True)
    p.add_argument("--threshold", type=float, default=20.0, metavar="DB",
                   help="mark the first tensor below this SQNR (default 20)")
    p.add_argument("--per-class", type=int, default=20, metavar="N", help="tuning images per class (default 20)")
    p.add_argument("--by-class", action="store_true", help="also print the output SQNR of each class")
    p.add_argument("--json", action="store_true", help="print one JSON object")
    p.set_defaults(func=cmd_diff_layers)

    p = sub.add_parser("compare", help="join the measurements of several files into one table")
    p.add_argument("baseline", nargs="?", help="the file the others are compared with")
    p.add_argument("candidates", nargs="*", help="the files to compare")
    p.add_argument("--module", required=True)
    p.add_argument("--layer", default=None, metavar="NAME",
                   help="instead of files: join the simulated records of one layer across methods and calibration texts")
    p.add_argument("--records", default=None, metavar="FILE",
                   help="instead of files: join supplied-trace records from a file (its folder holds manifest.json)")
    p.add_argument("--comparison-name", default=None, metavar="NAME",
                   help="with --records: the file written under <module>/work/report/ (default comparison-supplied.json); "
                        "a second name keeps one supplied table from overwriting another")
    p.add_argument("--arms", default=None, metavar="DIR",
                   help="instead of files: one table per weight width from the matched runs under DIR")
    p.add_argument("--memory", action="store_true",
                   help="instead of files: which saves more peak memory, the weights step or the cache step (module 11)")
    p.add_argument("--cache-quality", default=None, metavar="FILE",
                   help="instead of files: the extraction score of one GGUF file at each cache type that has replies")
    p.add_argument("--allow-mixed", action="store_true", help="join records measured under different manifests")
    p.add_argument("--failure-example", default=None, metavar="ID:FILE",
                   help="GGUF files: write one failing reply (message id and the candidate file's name) into "
                        "comparison.json, with the baseline's reply beside it")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("audit", help="what an artifact stores, how it is packed, which operators run it and what the runtime showed")
    p.add_argument("artifact", nargs="?", default=None, help="a .gguf or .onnx file, a .toml layer spec, or a checkpoint folder")
    p.add_argument("--device", default=None, help="cpu, apple-m4-gpu, nvidia-l4 or nvidia-rtx-pro-6000")
    p.add_argument("--run", action="store_true", help="run it on this machine (the CPU)")
    p.add_argument("--trace", default=None, metavar="DIR", help="read a supplied recording instead of running")
    p.add_argument("--prompt-tokens", type=int, default=None, help="llama.cpp: a prompt of this many tokens, with the scheduler's placement")
    p.add_argument("--opt-level", nargs="+", default=None, choices=["none", "basic", "all"], help="ONNX Runtime graph optimization level(s)")
    p.add_argument("--report", action="store_true", help="write report/audit.md from every audit file")
    p.add_argument("--matrix", action="store_true", help="print the dated support matrix and your own live rows")
    p.add_argument("--module", default=None, help="the module whose work folder holds the audit files")
    p.set_defaults(func=audit_cli.cmd_audit)

    p = sub.add_parser("decide", help="the capstone: declare thresholds, then decide which file ships (module 13)")
    p.add_argument("--module", default=None, help="m13")
    p.add_argument("--declare", default=None, metavar="FILE", help="write a thresholds file (TOML) into the manifest, "
                                                                   "before the first measurement")
    p.add_argument("--draft", action="store_true", help="evaluate the declared rules and write report/decision.md")
    p.add_argument("--verify", default=None, metavar="DIR", help="read a submission folder and print findings under "
                                                                 "the four rubric headings (read-only)")
    p.add_argument("--allow-mixed", action="store_true", help="accept records measured under another manifest "
                                                              "(same thresholds)")
    p.add_argument("--decision-file", default=None, metavar="FILE", help="read the Decision and Rollback condition "
                                                                         "from FILE; nothing is written")
    p.set_defaults(func=decide_cli.cmd_decide)

    p = sub.add_parser("check", help="check a module's work folder")
    p.add_argument("module")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("predict", help="store a prediction before a run, and the result after it")
    p.add_argument("step", help="the step id the lab page gives, for example m2-collide")
    p.add_argument("--answer", help="your prediction, written before you run the step")
    p.add_argument("--observed", help="what you saw, written after the run")
    p.set_defaults(func=cmd_predict)

    arms = sub.add_parser("arms", help="train and time the matched arms in the module's torch environment").add_subparsers(
        dest="arms_command", required=True, parser_class=_Parser)
    p = arms.add_parser("run", help="run the arms of one weight width: A (PTQ), B (fine-tune, PTQ), C (QAT) and the floats")
    p.add_argument("--recipe", required=True, help="your recipe.py")
    p.add_argument("--bits", type=int, required=True, choices=[2, 3, 4], help="weight bits of the quantized layers")
    p.add_argument("--seeds", required=True, help="comma-separated seeds, for example 1,2,3,4,5")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_arms_run)

    p = arms.add_parser("speed", help="time batch 1 on the float file and one converted file (a prepared model is refused)")
    p.add_argument("run_dir", help="a width folder, for example m10/work/runs/w2")
    p.add_argument("--threads", type=int, required=True, help="threads for this timing only; the manifest keeps its own")
    p.add_argument("--seed", type=int, default=1, help="which QAT run to time (default 1)")
    p.add_argument("--module", required=True)
    p.set_defaults(func=cmd_arms_speed)

    refs = sub.add_parser("ref", help="run the reference quantizer, integer layer or grouping sweep on a tensor").add_subparsers(
        dest="ref_command", required=True, parser_class=_Parser)

    def tensor_arguments(p, bits=8):
        p.add_argument("tensor_file", metavar="file", help="an .npz file")
        p.add_argument("--key", required=True, help="the array inside the file")
        p.add_argument("--row", type=int, default=None, help="use one row of the array")
        p.add_argument("--bits", type=int, default=bits)
        p.add_argument("--scheme", default="symmetric", choices=["symmetric", "asymmetric"])
        p.add_argument("--unsigned", action="store_true", help="codes from 0 up instead of signed codes")
        p.add_argument("--clip", type=float, nargs=2, metavar=("LOW", "HIGH"),
                       help="use this range instead of the min and max of the data")

    p = refs.add_parser("quantize", help="quantize a tensor and report the error")
    tensor_arguments(p)
    p.add_argument("--impl", default=None, help="a Python file with your own four functions, used instead")
    p.add_argument("--module", default=None, help="record the results in this module's work folder")
    p.add_argument("--brief", action="store_true", help="print one line")
    p.set_defaults(func=cmd_ref_quantize)
    p = refs.add_parser("verify", help="compare your quantizer, integer layer or grouping file with the reference")
    p.add_argument("file", help="a Python file with the functions of module 2, module 3 or module 4")
    p.set_defaults(func=cmd_ref_verify)
    p = refs.add_parser("line", help="draw the grid, the values and where they are stored")
    tensor_arguments(p)
    p.set_defaults(func=cmd_ref_line)
    p = refs.add_parser("linear", help="run one real layer on its codes and compare with float arithmetic")
    p.add_argument("tensor_file", metavar="file", help="a layer file written by a module's setup.sh")
    p.add_argument("--precision", default="w8a8", help="weight bits and activation bits: w8a8, w4a16, w8a16")
    p.add_argument("--clip", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="quantize the weights again with this range instead of using the stored codes")
    p.add_argument("--impl", default=None, help="a Python file with your own integer functions, used instead")
    p.add_argument("--module", default=None, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_linear)
    p = refs.add_parser("pack", help="store a tensor as packed 4-bit codes and read it back")
    tensor_arguments(p, bits=4)
    p.add_argument("--impl", default=None, help="a Python file with your own integer functions, used instead")
    p.add_argument("--module", default=None, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_pack)

    def layer_arguments(p):
        p.add_argument("tensor_file", metavar="file", help="a layer file written by a module's setup.sh, or any .npz")
        p.add_argument("--key", default="weight", help="the weight matrix inside the file, [outputs, inputs]")
        p.add_argument("--inputs", default="input", help="the input batch inside the file, [batch, inputs]")

    p = refs.add_parser("sweep", help="sweep who shares a scale: storage with metadata, weight error, output error")
    layer_arguments(p)
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--groups", nargs="+", required=True, metavar="SIZE",
                   help="how many weights share one scale: numbers, 'tensor' or 'channel'")
    p.add_argument("--budget", type=int, default=None, metavar="BYTES",
                   help="mark the settings that fit and name the lowest output error among them")
    p.add_argument("--impl", default=None, help="a Python file with your own grouping functions, used instead")
    p.add_argument("--module", default=None, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_sweep)
    p = refs.add_parser("tokens", help="one activation scale for a batch against one scale per token")
    layer_arguments(p)
    p.add_argument("--bits", type=int, default=8)
    p.set_defaults(func=cmd_ref_tokens)
    p = refs.add_parser("two-input", help="the GPTQ idea on two inputs that move together, printed step by step")
    p.add_argument("--impl", default=None, help="a Python file with your own gptq, compared with the reference")
    p.add_argument("--module", default=None, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_two_input)
    p = refs.add_parser("methods", help="quantize one real layer by round-to-nearest, GPTQ and AWQ and compare them")
    p.add_argument("tensor_file", metavar="file", help="a layer file written by a module's setup.sh")
    p.add_argument("--fit", required=True, choices=["invoice", "wiki"], help="the calibration text GPTQ and AWQ use")
    p.add_argument("--methods", default="rtn,gptq,awq", help="comma-separated: rtn, gptq, awq")
    p.add_argument("--impl", default=None, help="a Python file with your own rtn, gptq, awq and apply_scale")
    p.add_argument("--module", required=True, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_methods)
    p = refs.add_parser("nf4", help="the NF4 codebook and NF4 against a plain 4-bit grid on one real tensor")
    p.add_argument("tensor_file", metavar="file", help="an .npz file with the array W")
    p.add_argument("--impl", default=None, help="a Python file with your own codebook(offset) function")
    p.add_argument("--bnb", default=None, metavar="FILE", help="the .npz file bitsandbytes' dequantized tensors were saved to")
    p.add_argument("--module", required=True, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_nf4)
    p = refs.add_parser("grid", help="the value grids of INT4, NF4, FP4, FP8 E4M3 and E5M2, and your decoder against them")
    p.add_argument("--impl", default=None, help="a Python file with your own decode(code, exp_bits, man_bits, bias)")
    p.set_defaults(func=formats_cli.cmd_ref_grid)
    p = refs.add_parser("formats", help="one tensor quantized to every format at matched bits, with the error of each")
    p.add_argument("tensor_file", metavar="file", help="an .npz file")
    p.add_argument("--key", nargs="+", required=True, help="the arrays inside the file")
    p.add_argument("--impl", default=None, help="a Python file with your own mx_scale_exponent and nvfp4_scales")
    p.add_argument("--decode", default=None, metavar="FILE", help="an .npz file with the stored bytes of a real checkpoint tensor")
    p.add_argument("--module", required=True, help="record the results in this module's work folder")
    p.set_defaults(func=formats_cli.cmd_ref_formats)
    p = refs.add_parser("merge", help="merge a small update into a 4-bit weight, in float and then requantized")
    p.add_argument("tensor_file", metavar="file", help="an .npz file with the array W")
    p.add_argument("--delta-ratio", type=float, nargs="+", required=True, metavar="R",
                   help="the update's mean size as a multiple of the rough NF4 step")
    p.add_argument("--module", required=True, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_merge)
    p = refs.add_parser("smooth", help="SmoothQuant on one real layer at W8A8: ranges before and after")
    p.add_argument("tensor_file", metavar="file", help="a layer file written by a module's setup.sh")
    p.add_argument("--alpha", type=float, nargs="+", required=True, help="migration strength, between 0 and 1")
    p.add_argument("--module", required=True, help="record the results in this module's work folder")
    p.set_defaults(func=cmd_ref_smooth)
    return parser


def _add_brief(parser, path=()):
    """Give the commands that read or write a work folder the --brief option (module 13 briefs)."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                _add_brief(child, (*path, name))
            return
    if path[:1] in (("compare",), ("check",), ("decide",)) or path[:2] in (
            ("manifest", "init"), ("trace", "read")) or path[:1] == ("measure",):
        parser.add_argument("--brief", default=None, choices=BRIEFS, metavar="NAME",
                            help="module 13 only: work in m13/work/briefs/NAME/ (one of " + ", ".join(BRIEFS) + ")")


def main(argv=None):
    global _BRIEF
    _BRIEF = None
    try:
        parser = build_parser()
        _add_brief(parser)
        argv = list(sys.argv[1:] if argv is None else argv)
        if argv[:2] == ["measure", "memory"] and argv[2:3] and not argv[2].startswith("-"):
            argv[2:3] = ["--artifact", argv[2]]          # the shorthand `memory FILE.gguf ...`: FILE is the artifact
        args = parser.parse_args(argv)
        brief = getattr(args, "brief", None)
        _BRIEF = brief if isinstance(brief, str) else None     # `qk ref line --brief` is a different flag
        return args.func(args)
    except KitError as e:
        print(f"qk: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
