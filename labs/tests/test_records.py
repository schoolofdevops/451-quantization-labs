import json

from quantkit.manifest import build_manifest, manifest_sha256
from quantkit.results import append_record, make_record, read_records
from quantkit.schemas import validate


def _manifest(labs_root):
    return build_manifest(
        labs_root,
        module="m1",
        model_key="classifier",
        parameters=66955010,
        data_key="five-sentences",
        test_split="sentences.txt",
        test_count=5,
        runtime="onnxruntime",
        provider="CPUExecutionProvider",
        device_id="test-machine",
    )


def test_manifest_takes_the_model_revision_from_pins(labs_root):
    m = _manifest(labs_root)
    assert m["schema"] == "manifest/1"
    assert m["model"]["revision"] == "0" * 40
    assert m["model"]["parameters"] == 66955010
    assert m["protocol"]["seed"] == 451
    assert m["device"]["class"] == "cpu"


def test_manifest_is_valid_against_its_schema(labs_root):
    assert validate("manifest", _manifest(labs_root)) == []


def test_manifest_with_a_bad_device_class_is_invalid(labs_root):
    m = _manifest(labs_root)
    m["device"]["class"] = "toaster"
    assert validate("manifest", m) != []


def test_manifest_hash_changes_when_the_manifest_changes(labs_root, tmp_path):
    p = tmp_path / "manifest.json"
    m = _manifest(labs_root)
    p.write_text(json.dumps(m))
    first = manifest_sha256(p)
    m["protocol"]["threads"] = 4
    p.write_text(json.dumps(m))
    assert manifest_sha256(p) != first and len(first) == 64


def test_record_is_valid_and_append_never_rewrites(tmp_path):
    path = tmp_path / "results.jsonl"
    a = make_record("a" * 64, "model.onnx", "fp32", "file_bytes", 100, "bytes")
    b = make_record("a" * 64, "model.onnx", "fp32", "peak_rss_bytes", 200, "bytes")
    assert validate("result", a) == []
    append_record(path, a)
    append_record(path, b)
    got = read_records(path)
    assert [r["metric"] for r in got] == ["file_bytes", "peak_rss_bytes"]
    assert got[0]["evidence"] == "measured" and got[0]["stats"] is None


def test_record_with_unknown_evidence_is_invalid():
    r = make_record("a" * 64, "model.onnx", "fp32", "file_bytes", 100, "bytes", evidence="guessed")
    assert validate("result", r) != []


def test_simulated_record_cannot_carry_a_speed_metric():
    r = make_record("a" * 64, "m.onnx", "int8-qat", "latency_ms", 1.0, "ms", evidence="simulated")
    assert validate("result", r) != []
