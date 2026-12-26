"""Kit additions first used in module 5: calibration fields, --by-op, latency, quality, compare, predictions."""

import gzip
import hashlib
import json
import struct

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from quantkit.cli import main
from quantkit.predictions import steps_for

CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle-boot"]


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    monkeypatch.chdir(labs_root)
    (labs_root / "m5").mkdir()
    return labs_root


def _init(extra=()):
    return main(["manifest", "init", "--module", "m5", "--model", "classifier", "--data", "fashion-mnist",
                 "--test-split", "test", "--test-count", "20", "--runtime", "onnxruntime",
                 "--device-id", "test-machine", "--warmup", "2", "--repetitions", "5", *extra])


def _model(path, swap=()):
    """image [batch,1,28,28] -> logits [batch,10]; class c is read from pixel (0, c). `swap` exchanges columns."""
    w = np.zeros((784, 10), dtype=np.float32)
    for c in range(10):
        w[c, c] = 1.0
    for a, b in swap:
        w[:, [a, b]] = w[:, [b, a]]
    nodes = [helper.make_node("Flatten", ["image"], ["flat"], name="flat"),
             helper.make_node("MatMul", ["flat", "w"], ["logits"], name="mm")]
    graph = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 1, 28, 28])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        initializer=[numpy_helper.from_array(w, name="w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


def _dataset(root):
    """A cache holding 20 test images (two per class, the class shown by the pixel at (0, class))."""
    cache = root / ".cache" / "fashion-mnist"
    cache.mkdir(parents=True)
    labels = np.tile(np.arange(10, dtype=np.uint8), 2)
    images = np.zeros((20, 28, 28), dtype=np.uint8)
    for i, c in enumerate(labels):
        images[i, 0, c] = 255
    for prefix in ("train", "t10k"):
        (cache / f"{prefix}-images-idx3-ubyte.gz").write_bytes(
            gzip.compress(struct.pack(">IIII", 2051, 20, 28, 28) + images.tobytes()))
        (cache / f"{prefix}-labels-idx1-ubyte.gz").write_bytes(
            gzip.compress(struct.pack(">II", 2049, 20) + labels.tobytes()))
    return cache


def _records(root):
    path = root / "m5" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---- manifest: calibration fields -------------------------------------------------------------

def test_manifest_records_the_calibration_set(in_labs):
    assert _init(["--calibration-split", "train", "--calibration-count", "200",
                  "--calibration-selection", "balanced"]) == 0
    data = json.loads((in_labs / "m5" / "work" / "manifest.json").read_text())["data"]
    assert data["calibration"] == {"split": "train", "count": 200, "selection": "balanced"}


def test_manifest_calibration_is_null_without_the_flags(in_labs):
    _init()
    assert json.loads((in_labs / "m5" / "work" / "manifest.json").read_text())["data"]["calibration"] is None


def test_manifest_calibration_needs_all_three_flags(in_labs):
    assert _init(["--calibration-split", "train"]) == 2


def test_manifest_refuses_an_unknown_selection(in_labs):
    assert _init(["--calibration-split", "train", "--calibration-count", "5",
                  "--calibration-selection", "everything"]) == 2


def test_manifest_accepts_a_file_hash_as_the_model_revision(in_labs):
    pins = json.loads((in_labs / "pins.json").read_text())
    pins["models"]["classifier"]["revision"] = "a" * 64
    (in_labs / "pins.json").write_text(json.dumps(pins))
    assert _init() == 0


# ---- pins: a model committed as a file is checked against its sha256 ------------------------------

def test_pins_checks_a_committed_model_file(in_labs, capsys):
    (in_labs / "shared" / "models").mkdir(parents=True)
    path = _model(in_labs / "shared" / "models" / "toy.onnx")
    pins = json.loads((in_labs / "pins.json").read_text())
    pins["models"]["toy"] = {"repo": "x", "revision": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "licence": "MIT", "files": ["toy.onnx"]}
    (in_labs / "pins.json").write_text(json.dumps(pins))
    assert main(["pins"]) == 0
    assert "file matches" in capsys.readouterr().out
    pins["models"]["toy"]["revision"] = "b" * 64
    (in_labs / "pins.json").write_text(json.dumps(pins))
    assert main(["pins"]) == 2


# ---- measure size --by-op ---------------------------------------------------------------------------

def test_size_by_op_counts_nodes_by_type(in_labs, tmp_path, capsys):
    _init()
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "size", str(path), "--module", "m5", "--precision", "fp32", "--by-op"]) == 0
    out = capsys.readouterr().out
    assert "Flatten" in out and "MatMul" in out and "2 nodes" in out


# ---- measure latency -------------------------------------------------------------------------------

def test_latency_records_load_and_latency_with_stats(in_labs, tmp_path, capsys):
    _init()
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "latency", str(path), "--module", "m5", "--precision", "fp32"]) == 0
    by_metric = {r["metric"]: r for r in _records(in_labs)}
    latency = by_metric["latency_ms"]
    assert latency["unit"] == "ms" and latency["evidence"] == "measured"
    assert latency["stats"]["n"] == 5 and latency["value"] == latency["stats"]["median"]
    assert latency["stats"]["p95"] is None                  # below 100 runs the contract leaves p95 null
    assert by_metric["load_ms"]["stats"] is None
    assert "median" in capsys.readouterr().out


def test_latency_without_a_manifest_exits_2(in_labs, tmp_path):
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "latency", str(path), "--module", "m5", "--precision", "fp32"]) == 2


def test_latency_profile_lists_the_kernels_that_ran(in_labs, tmp_path, capsys):
    _init()
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "latency", str(path), "--module", "m5", "--precision", "fp32", "--profile"]) == 0
    out = capsys.readouterr().out
    assert "MatMul" in out and "Flatten" in out
    assert not list(tmp_path.glob("*profile*.json")) and not list(in_labs.glob("*profile*.json"))


# ---- measure quality -------------------------------------------------------------------------------

def test_quality_records_overall_and_every_class(in_labs, tmp_path, capsys):
    _init()
    _dataset(in_labs)
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "quality", str(path), "--module", "m5", "--precision", "fp32",
                 "--data", "fashion-mnist"]) == 0
    records = [r for r in _records(in_labs) if r["metric"] == "accuracy"]
    assert len(records) == 11
    assert records[0]["slice"] is None and records[0]["value"] == 1.0 and records[0]["unit"] == "fraction"
    assert [r["slice"] for r in records[1:]] == [f"class:{c}" for c in CLASSES]
    assert "t-shirt" in capsys.readouterr().out


def test_quality_reads_only_the_manifest_count_of_test_images(in_labs, tmp_path):
    _init()
    _dataset(in_labs)
    main(["manifest", "init", "--module", "m5", "--model", "classifier", "--data", "fashion-mnist",
          "--test-split", "test", "--test-count", "30", "--runtime", "onnxruntime"])
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "quality", str(path), "--module", "m5", "--precision", "fp32",
                 "--data", "fashion-mnist"]) == 2                    # the split holds 20 images, not 30


def test_quality_without_the_dataset_exits_2(in_labs, tmp_path):
    _init()
    path = _model(tmp_path / "toy.onnx")
    assert main(["measure", "quality", str(path), "--module", "m5", "--precision", "fp32",
                 "--data", "fashion-mnist"]) == 2


@pytest.fixture
def pair(in_labs, tmp_path):
    _init()
    _dataset(in_labs)
    return _model(tmp_path / "base.onnx"), _model(tmp_path / "bad.onnx", swap=[(4, 3)])


def test_quality_with_a_baseline_names_the_worst_class(pair, in_labs, capsys):
    base, bad = pair
    assert main(["measure", "quality", str(bad), "--module", "m5", "--precision", "int8-static",
                 "--data", "fashion-mnist", "--baseline", str(base)]) == 0
    out = capsys.readouterr().out
    assert "worst class" in out and "dress" in out.split("worst class")[1] or "coat" in out.split("worst class")[1]


def test_quality_exits_1_when_a_class_drops_more_than_the_limit(pair, capsys):
    base, bad = pair
    assert main(["measure", "quality", str(bad), "--module", "m5", "--precision", "int8-static",
                 "--data", "fashion-mnist", "--baseline", str(base), "--drop-at-most", "0.02"]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_quality_exits_0_when_every_class_holds(pair):
    base, _ = pair
    assert main(["measure", "quality", str(base), "--module", "m5", "--precision", "fp32",
                 "--data", "fashion-mnist", "--baseline", str(base), "--drop-at-most", "0.02"]) == 0


def test_quality_drop_limit_needs_a_baseline(pair):
    base, _ = pair
    assert main(["measure", "quality", str(base), "--module", "m5", "--precision", "fp32",
                 "--data", "fashion-mnist", "--drop-at-most", "0.02"]) == 2


def test_quality_json_is_one_object_with_a_confusion_matrix(pair, capsys):
    base, bad = pair
    assert main(["measure", "quality", str(bad), "--module", "m5", "--precision", "int8-static",
                 "--data", "fashion-mnist", "--baseline", str(base), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["accuracy"] == 0.8
    assert len(result["confusion"]) == 10 and all(len(row) == 10 for row in result["confusion"])
    assert result["confusion"][4][3] == 2                     # both coats were called dresses
    assert result["worst_class"] in ("dress", "coat")
    assert [c["class"] for c in result["classes"]] == CLASSES


# ---- compare ------------------------------------------------------------------------------------------

def _measure_all(in_labs, base, bad):
    for path, precision in ((base, "fp32"), (bad, "int8-static")):
        main(["measure", "size", str(path), "--module", "m5", "--precision", precision])
        main(["measure", "latency", str(path), "--module", "m5", "--precision", precision])
        main(["measure", "quality", str(path), "--module", "m5", "--precision", precision,
              "--data", "fashion-mnist"])


def test_compare_writes_the_comparison_file(pair, in_labs, capsys):
    base, bad = pair
    _measure_all(in_labs, base, bad)
    capsys.readouterr()
    assert main(["compare", str(base), str(bad), "--module", "m5"]) == 0
    out = capsys.readouterr().out
    assert "base.onnx" in out and "bad.onnx" in out
    comparison = json.loads((in_labs / "m5" / "work" / "report" / "comparison.json").read_text())
    assert comparison["schema"] == "comparison/1" and comparison["baseline"] == "base.onnx"
    assert comparison["candidates"] == ["bad.onnx"]
    accuracy = [r for r in comparison["rows"] if r["artifact"] == "bad.onnx" and r["metric"] == "accuracy"]
    overall = next(r for r in accuracy if r["slice"] is None)
    assert overall["value"] == 0.8 and overall["delta_vs_baseline"] == pytest.approx(-0.2)
    assert any(r["slice"] in ("class:coat", "class:dress") and r["delta_vs_baseline"] == -1.0 for r in accuracy)
    assert {"file_bytes", "latency_ms"} <= {r["metric"] for r in comparison["rows"]}


def test_compare_exits_2_on_mixed_manifests_unless_allowed(pair, in_labs):
    base, bad = pair
    _measure_all(in_labs, base, bad)
    manifest = in_labs / "m5" / "work" / "manifest.json"
    manifest.write_text(manifest.read_text().replace("test-machine", "other-machine"))
    main(["measure", "size", str(bad), "--module", "m5", "--precision", "int8-static"])   # new digest
    assert main(["compare", str(base), str(bad), "--module", "m5"]) == 2
    assert main(["compare", str(base), str(bad), "--module", "m5", "--allow-mixed"]) == 0


def test_compare_exits_2_for_an_artifact_with_no_records(pair, in_labs, tmp_path):
    base, _ = pair
    main(["measure", "size", str(base), "--module", "m5", "--precision", "fp32"])
    assert main(["compare", str(base), str(tmp_path / "nothing.onnx"), "--module", "m5"]) == 2


# ---- predictions and the module check ----------------------------------------------------------------

def test_the_m5_prediction_steps_exist_and_only_the_core_one_is_required():
    from quantkit.predictions import STEPS
    assert {"m5-narrow-class", "m5-narrow-range"} <= set(STEPS)
    assert steps_for("m5") == ["m5-narrow-range"]


def test_check_m5_needs_accuracy_for_two_artifacts_and_both_predictions(pair, in_labs, capsys):
    base, bad = pair
    main(["measure", "size", str(base), "--module", "m5", "--precision", "fp32"])
    assert main(["check", "m5"]) == 1
    out = capsys.readouterr().out
    assert "accuracy" in out and "m5-narrow-range" in out
    _measure_all(in_labs, base, bad)
    main(["predict", "m5-narrow-range", "--answer", "1"])
    assert main(["check", "m5"]) == 0
