"""`qk audit`: dtype, packing, operator support and execution evidence for one artifact on one device."""

import json
from pathlib import Path

from quantkit import audit as audit_kit
from quantkit.audit import DEVICES, build_audit, executed, run, stored
from quantkit.measure.llama import llama_version
from quantkit.pins import KitError, find_labs_root
from quantkit.schemas import validate

SECTIONS = (("dtype", "dtype"), ("packing", "packing"), ("operators", "operators"), ("execution", "execution"))


def _rel(root, path):
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(path)


def audit_dir(root, module):
    return Path(root) / module / "work" / "audit"


def audit_filename(stem, device, run_name=None):
    return f"{stem}@{device}" + (f"~{run_name}" if run_name else "") + ".json"


def trace_suffix(source, device_id):
    """The folder name that tells two audits of one artifact and device apart: a run inside a capture folder, or any
    supplied trace for the CPU (so it never replaces the audit you ran yourself)."""
    if source.get("kind") != "supplied-trace" or not source.get("trace"):
        return None
    parts = source["trace"].rstrip("/").split("/")
    inside_capture = "traces" in parts and len(parts) - parts.index("traces") > 2
    return parts[-1] if inside_capture or device_id == "cpu" else None


def label_of(audit):
    suffix = trace_suffix(audit["source"], audit["device"]["id"])
    return f"{audit['artifact']['name']} on {audit['device']['id']}" + (f" ({suffix})" if suffix else "")


def print_audit(audit, path):
    head = f"{audit['artifact']['name']} on {audit['device']['id']}"
    runtime = audit["runtime"]
    print(f"{head}  ({runtime['name']} {runtime['version'] or ''}".rstrip() + f", {audit['source']['kind']})")
    width = max([len(r["item"]) for r in audit["rows"]] + [10])
    for section, title in SECTIONS:
        rows = [r for r in audit["rows"] if r["section"] == section]
        if not rows:
            continue
        print(f"  {title}")
        for r in rows:
            print(f"    {r['item']:<{width}}  {r['value']}  [{r['class']}]")
    print(f"suggested verdict: {audit['suggested_verdict']}")
    print(f"  {audit['verdict_rule']}")
    print(f"wrote {path}")


def write_audit(root, module, filename, audit):
    problems = validate("audit", audit)
    if problems:
        raise KitError("the audit is not valid: " + "; ".join(problems))
    folder = audit_dir(root, module)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text(json.dumps(audit, indent=2) + "\n")
    return path


def _trace_summary(folder):
    """`qk audit --trace FOLDER` with no artifact: check the sums, print what the manifest says."""
    folder = Path(folder)
    if not folder.is_dir():
        raise KitError(f"trace folder not found: {folder}")
    base, _ = run.trace_root(folder)
    if not (base / "SHA256SUMS").is_file():
        if (folder / "NOT-CAPTURED.md").is_file():
            print(f"{folder}: not captured yet; see NOT-CAPTURED.md in the folder for what is here instead")
            return 0
        raise KitError(f"{folder}: no SHA256SUMS file")
    count = run.check_sums(base)
    print(f"SHA256SUMS: {count} files match")
    manifest = run.read_manifest(base)
    device = manifest.get("device") or {}
    runtime = manifest.get("runtime") or {}
    print(f"captured   {manifest.get('captured', 'unknown date')}")
    print(f"device     {device.get('name') or device.get('id')}" + (f", {device['os']}" if device.get("os") else ""))
    print(f"runtime    {runtime.get('name', '')} {runtime.get('version', '')} {runtime.get('build', '') or ''}".rstrip())
    for key, value in sorted(manifest.items()):
        if key in ("captured", "device", "runtime", "artifact", "evidence", "schema"):
            continue
        print(f"{key:<10} {json.dumps(value) if not isinstance(value, str) else value}")
    claimed = manifest.get("artifact") or {}
    if claimed:
        print(f"artifact   {claimed.get('name')}  sha256 {str(claimed.get('sha256'))[:12]}")
    return 0


def _trace_audit(args, root):
    folder = Path(args.trace)
    if not folder.is_dir():
        raise KitError(f"trace folder not found: {folder}")
    base, run_name = run.trace_root(folder)
    count = run.check_sums(base)
    print(f"SHA256SUMS: {count} files match")
    manifest = run.read_manifest(base)
    artifact_path = Path(args.artifact)
    rows, notes = [], []
    runtime = dict(manifest.get("runtime") or {"name": "unknown"})
    runtime.setdefault("version", None)
    runtime.setdefault("build", None)
    runtime.setdefault("flags", [])
    if artifact_path.is_file() and artifact_path.suffix == ".gguf":
        info_sha = audit_kit.sha256_file(artifact_path)
        from quantkit.measure.gguf_info import read_gguf
        table = stored.gguf_table_sha256(read_gguf(artifact_path))
        how, message = run.compare_artifact(info_sha, table, manifest)
        print(message if how == "file" else f"tensor table matches: {message}")
        log = (folder / "log.txt")
        if not log.is_file():
            raise KitError(f"{folder}: no log.txt")
        artifact, _, rows = run.gguf_audit(artifact_path, log.read_text(), version=None, from_trace=True)
    elif artifact_path.is_dir():
        artifact = run.folder_artifact(artifact_path)
        claimed = (manifest.get("artifacts") or {}).get(folder.name) or manifest.get("artifact")
        if claimed:
            how, message = run.compare_artifact(artifact["sha256"], artifact["tensor_table_sha256"],
                                                {"artifact": claimed})
            print(message if how == "file" else f"tensor table matches: {message}")
        rows = stored.folder_rows(artifact_path) + _vllm_rows(folder)
    else:
        artifact = {"name": artifact_path.name, "kind": "named", "sha256": None, "tensor_table_sha256": None}
        rows = _named_stored_rows(folder) + _vllm_rows(folder)
    for r in rows:
        if r["class"] in ("log", "profiler"):
            r["source"] += f", supplied trace {folder.name}"
    device = dict(manifest.get("device") or {})
    device["id"] = args.device
    audit = build_audit(artifact, device, runtime, {"kind": "supplied-trace", "trace": _rel(root, folder)}, rows)
    stem = Path(artifact["name"]).stem if artifact["kind"] != "safetensors-folder" else artifact["name"]
    return audit, audit_filename(stem, args.device, trace_suffix(audit["source"], args.device))


def _vllm_rows(folder):
    texts = {name: (folder / name).read_text() for name in ("backends.txt", "warnings.txt", "server.log")
             if (folder / name).is_file()}
    if not texts:
        raise KitError(f"{folder}: no log files (looked for backends.txt, warnings.txt and server.log)")
    started = (folder / "smoke.json").is_file()
    rows = []
    for name in ("backends.txt", "warnings.txt"):
        if name in texts:
            rows += executed.vllm_rows(texts[name], started=True)
    if "server.log" in texts:
        seen = {(r["item"], r["value"]) for r in rows}
        rows += [r for r in executed.vllm_rows(texts["server.log"], started=started) if (r["item"], r["value"]) not in seen]
    return rows


def _named_stored_rows(folder):
    from quantkit.audit import row
    rows = []
    header = folder / "header.json"
    if header.is_file():
        rows += stored.header_rows(header)
    for name in ("config.json", "hf_quant_config.json"):
        path = folder / name
        if path.is_file():
            data = json.loads(path.read_text())
            config = data.get("quantization_config") or data.get("quantization")
            if config:
                rows += [row("dtype", f"{name}: {k}", v if not isinstance(v, (dict, list)) else json.dumps(v),
                             "stored", f"{name} in the trace") for k, v in config.items()]
    return rows


def cmd_audit(args):
    root = find_labs_root()
    if args.matrix:
        from quantkit import matrix_cli
        return matrix_cli.cmd_matrix(args, root)
    if args.report:
        from quantkit import matrix_cli
        return matrix_cli.cmd_report(args, root)
    if args.artifact is None:
        if args.trace:
            return _trace_summary(args.trace)
        raise KitError("give an artifact (and --device with --run or --trace), or --trace FOLDER, --report or --matrix")
    if not args.module:
        raise KitError("--module is required")
    if args.device not in DEVICES:
        raise KitError(f"unknown device '{args.device}' (known: {', '.join(DEVICES)})")
    if bool(args.run) == bool(args.trace):
        raise KitError("give exactly one of --run or --trace")
    work = Path(root) / args.module / "work"
    if args.trace:
        audit, filename = _trace_audit(args, root)
    else:
        if args.device != "cpu":
            raise KitError(f"there is no local run for {args.device} in this lab: read a supplied recording with --trace")
        audit, filename = _run_audit(args, root, work)
    path = write_audit(root, args.module, filename, audit)
    print_audit(audit, _rel(root, path))
    return 0


def _run_audit(args, root, work):
    path = Path(args.artifact)
    levels = args.opt_level or ["all"]
    if args.prompt_tokens is not None and (args.prompt_tokens <= 0 or args.prompt_tokens % 10):
        raise KitError("--prompt-tokens must be a multiple of 10 (the fixed sentence is 10 tokens)")
    if not path.exists():
        raise KitError(f"not found: {path}")
    if path.is_file() and path.suffix == ".gguf":
        text, version = run.run_llama(path, args.prompt_tokens)
        artifact, runtime, rows = run.gguf_audit(path, text, version=version, prompt_tokens=args.prompt_tokens)
    elif path.is_file() and path.suffix == ".onnx":
        artifact, runtime, rows = run.onnx_audit(path, levels)
    elif path.is_file() and path.suffix == ".toml":
        artifact, runtime, rows = run.spec_audit(path, root, work)
    elif path.is_dir() and (path / "config.json").is_file():
        artifact, runtime, rows = run.ckpt_audit(root, path)
    else:
        raise KitError(f"{path}: not a .gguf, .onnx or .toml file, or a checkpoint folder")
    audit = build_audit(artifact, run_cpu_device(), runtime, {"kind": "run", "trace": None}, rows)
    stem = path.stem if path.is_file() else path.name
    return audit, audit_filename(stem, args.device)


def run_cpu_device():
    """The manifest's device block would be better, but one file per audit stays readable on its own."""
    import platform
    return {"id": "cpu", "machine": platform.machine(), "system": platform.system()}
