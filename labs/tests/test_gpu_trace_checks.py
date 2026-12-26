"""Kit tasks K3 and K6, the parts that need no real capture: m9 `verify.py opt-gpu-results`, m10 `verify.py
opt-gpu-trace`, and `qk compare --records ... --comparison-name`. Every folder here is SYNTHETIC test data written under
tmp_path in the layout scripts/gpu-capture/post/ writes; none of it is a capture and none lands under a supplied/ path
of the repository."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from quantkit.cli import main
from quantkit.results import make_record

LABS = Path(__file__).resolve().parents[1]


def load_verify(module):
    spec = importlib.util.spec_from_file_location(f"{module}_verify", LABS / module / "verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_sums(folder):
    folder = Path(folder)
    names = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text("".join(f"{sha(folder / n)}  {n}\n" for n in names))


def synthetic_m9_folder(folder):
    folder.mkdir(parents=True)
    manifest = {"schema": "trace-manifest/1", "kind": "supplied-trace", "synthetic": True, "gpu": "NVIDIA L4",
                "driver": "000.00", "cuda": "13.0", "torch": "2.15.0", "llm_compressor": "0.16.0",
                "transformers": "5.27.1", "vllm": "0.0.0"}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    digest = sha(folder / "manifest.json")
    rows = [make_record(digest, run, prec, "exact_field", 0.5, "fraction", slice=None, evidence="supplied-trace")
            for run, prec in (("rtn", "w4-rtn"), ("gptq-inv128", "w4-gptq"), ("awq-inv128", "w4-awq"))]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "runs").mkdir()
    (folder / "runs" / "note.txt").write_text("synthetic\n")
    write_sums(folder)


def synthetic_m10_folder(folder):
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"schema": "trace-manifest/1", "kind": "supplied-trace",
                                                      "synthetic": True}))
    digest = sha(folder / "manifest.json")
    rows = [make_record(digest, "qwen-nf4-l4", prec, "loss", 1.0, "nats", slice="val", evidence="supplied-trace")
            for prec in ("base", "attached", "merged", "float-sum")]
    rows += [make_record(digest, "qwen-nf4-l4", prec, "exact_field", 0.9, "fraction", evidence="supplied-trace")
             for prec in ("base", "attached")]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "log.txt").write_text("synthetic\n")
    write_sums(folder)


@pytest.fixture
def labs_dir(labs_root, monkeypatch):
    monkeypatch.chdir(labs_root)
    for module in ("m9", "m10"):                       # `qk compare` wants the module's manifest to exist
        (labs_root / module / "work").mkdir(parents=True)
        (labs_root / module / "work" / "manifest.json").write_text("{}")
    return labs_root


def run(mod, name, capsys):
    try:
        getattr(mod, "CHECKS")[name]()
        code = 0
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().out


# ---- qk compare --records --comparison-name -----------------------------------------------------------------

def test_compare_records_writes_the_default_name_unless_one_is_given(labs_dir, capsys):
    folder = labs_dir / "m10" / "supplied" / "traces" / "qlora-l4"
    synthetic_m10_folder(folder)
    assert main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m10"]) == 0
    assert (labs_dir / "m10/work/report/comparison-supplied.json").is_file()
    assert main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m10",
                 "--comparison-name", "comparison-supplied-l4.json"]) == 0
    assert json.loads((labs_dir / "m10/work/report/comparison-supplied-l4.json").read_text())["supplied"] is True


# ---- m10 opt-gpu-trace (K6) ---------------------------------------------------------------------------------

def test_m10_trace_skips_while_the_folder_is_missing_or_holds_only_not_captured(labs_dir, capsys):
    mod = load_verify("m10")
    code, out = run(mod, "opt-gpu-trace", capsys)
    assert code == 0 and out.startswith("skip opt-gpu-trace")
    folder = labs_dir / "m10/supplied/traces/qlora-l4"
    folder.mkdir(parents=True)
    (folder / "NOT-CAPTURED.md").write_text("not run yet\n")
    code, out = run(mod, "opt-gpu-trace", capsys)
    assert code == 0 and out.startswith("skip opt-gpu-trace")


def test_m10_trace_is_ok_on_a_synthetic_folder_with_its_comparison(labs_dir, capsys):
    folder = labs_dir / "m10/supplied/traces/qlora-l4"
    synthetic_m10_folder(folder)
    main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m10",
          "--comparison-name", "comparison-supplied-l4.json"])
    capsys.readouterr()
    code, out = run(load_verify("m10"), "opt-gpu-trace", capsys)
    assert code == 0 and out.startswith("ok opt-gpu-trace"), out


def test_m10_trace_fails_on_one_changed_byte(labs_dir, capsys):
    folder = labs_dir / "m10/supplied/traces/qlora-l4"
    synthetic_m10_folder(folder)
    (folder / "log.txt").write_text("synthetic!\n")
    code, out = run(load_verify("m10"), "opt-gpu-trace", capsys)
    assert code == 1 and out.startswith("FAIL opt-gpu-trace") and "log.txt" in out


def test_m10_trace_fails_when_a_record_names_another_manifest(labs_dir, capsys):
    folder = labs_dir / "m10/supplied/traces/qlora-l4"
    synthetic_m10_folder(folder)
    (folder / "manifest.json").write_text(json.dumps({"changed": True}))
    write_sums(folder)
    code, out = run(load_verify("m10"), "opt-gpu-trace", capsys)
    assert code == 1 and "manifest" in out


def test_m10_trace_fails_when_the_comparison_is_missing(labs_dir, capsys):
    synthetic_m10_folder(labs_dir / "m10/supplied/traces/qlora-l4")
    code, out = run(load_verify("m10"), "opt-gpu-trace", capsys)
    assert code == 1 and "comparison-supplied-l4.json" in out


# ---- m9 opt-gpu-results (K3) --------------------------------------------------------------------------------

def test_m9_results_skips_when_the_folder_is_absent(labs_dir, capsys):
    code, out = run(load_verify("m9"), "opt-gpu-results", capsys)
    assert code == 0 and out.startswith("skip opt-gpu-results")


def test_m9_results_is_ok_on_a_synthetic_folder_and_fails_on_one_changed_byte(labs_dir, capsys):
    folder = labs_dir / "m9/supplied/gpu"
    synthetic_m9_folder(folder)
    main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m9"])
    capsys.readouterr()
    mod = load_verify("m9")
    code, out = run(mod, "opt-gpu-results", capsys)
    assert code == 0 and out.startswith("ok opt-gpu-results"), out
    (folder / "runs" / "note.txt").write_text("synthetic?\n")
    code, out = run(mod, "opt-gpu-results", capsys)
    assert code == 1 and "note.txt" in out


def test_m9_results_wants_rows_for_rtn_gptq_and_awq(labs_dir, capsys):
    folder = labs_dir / "m9/supplied/gpu"
    synthetic_m9_folder(folder)
    rows = [json.loads(l) for l in (folder / "results.jsonl").read_text().splitlines()]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if not r["artifact"]["name"].startswith("awq")))
    write_sums(folder)
    main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m9"])
    capsys.readouterr()
    code, out = run(load_verify("m9"), "opt-gpu-results", capsys)
    assert code == 1 and "awq" in out


def test_m9_results_names_the_missing_manifest_key(labs_dir, capsys):
    folder = labs_dir / "m9/supplied/gpu"
    synthetic_m9_folder(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    del manifest["driver"]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    write_sums(folder)
    code, out = run(load_verify("m9"), "opt-gpu-results", capsys)
    assert code == 1 and "driver" in out
