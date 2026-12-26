"""Kit additions first used in module 7: the tuning set, `qk diff-layers`, `--split tuning`, the
`float layers` column, the m7 prediction steps and the m7 check rules, and the shared INT8 builder.

Unit tests use a tiny generated float model (Conv, Relu, MaxPool, Flatten, Gemm) and its QDQ files made with
`quantize_static` on random images, plus a three-class toy split. Tests that need the Fashion-MNIST cache
are skipped when it is absent.
"""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_static)

from quantkit.cli import main
from quantkit.data import fashion_mnist
from quantkit.predictions import STEPS, steps_for

LABS = Path(__file__).resolve().parents[1]
CACHE = LABS / ".cache" / "fashion-mnist"
needs_cache = pytest.mark.skipif(not (CACHE / "train-images-idx3-ubyte.gz").is_file(),
                                 reason="the Fashion-MNIST cache is absent")
BANNED = re.compile(r"\b(rung|spine|shape)\b", re.IGNORECASE)
CALLS = []                             # what the patched data loader was asked for, cleared per test


# ---- a tiny float model and its QDQ files ---------------------------------------------------------------

def _float_model(path):
    """image [batch,1,8,8] -> Conv -> Relu -> MaxPool -> Flatten -> Gemm -> logits [batch,3]."""
    rng = np.random.default_rng(7)
    inits = [numpy_helper.from_array((rng.normal(size=(4, 1, 3, 3)) * 0.5).astype(np.float32), "conv.weight"),
             numpy_helper.from_array(np.zeros(4, np.float32), "conv.bias"),
             numpy_helper.from_array(rng.normal(size=(3, 36)).astype(np.float32) * 0.3, "fc.weight"),
             numpy_helper.from_array(np.zeros(3, np.float32), "fc.bias")]
    nodes = [helper.make_node("Conv", ["image", "conv.weight", "conv.bias"], ["conv_out"], name="/0/Conv"),
             helper.make_node("Relu", ["conv_out"], ["relu_out"], name="/1/Relu"),
             helper.make_node("MaxPool", ["relu_out"], ["pool_out"], name="/2/MaxPool", kernel_shape=[2, 2],
                              strides=[2, 2]),
             helper.make_node("Flatten", ["pool_out"], ["flat_out"], name="/3/Flatten"),
             helper.make_node("Gemm", ["flat_out", "fc.weight", "fc.bias"], ["logits"], name="/4/Gemm",
                              transB=1)]
    graph = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 1, 8, 8])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


class _Reader(CalibrationDataReader):
    def __init__(self, images):
        self.images, self.i = images, 0

    def get_next(self):
        if self.i == len(self.images):
            return None
        self.i += 1
        return {"image": self.images[self.i - 1:self.i]}


def _quantize(float_path, out, images, exclude=()):
    quantize_static(str(float_path), str(out), _Reader(images), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=list(exclude))
    return out


def _toy_images(n=30, seed=1):
    """uint8 images [n,1,8,8] over the full 0 to 255 range, and labels 0, 1, 2, 0, 1, 2, ..."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(n, 1, 8, 8), dtype=np.uint8), (np.arange(n) % 3).astype(np.uint8)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    d = tmp_path_factory.mktemp("toy")
    float_path = _float_model(d / "toy-fp32.onnx")
    x = _toy_images(40, seed=3)[0].astype(np.float32) / 255
    good = _quantize(float_path, d / "toy-good.onnx", x)                  # calibrated on the full range
    bad = _quantize(float_path, d / "toy-bad.onnx", x * np.float32(0.5))   # calibrated at half brightness
    mixed = _quantize(float_path, d / "toy-mixed.onnx", x * np.float32(0.5), exclude=["/0/Conv"])
    return {"float": float_path, "good": good, "bad": bad, "mixed": mixed}


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    monkeypatch.chdir(labs_root)
    (labs_root / "m7").mkdir()
    pins = json.loads((labs_root / "pins.json").read_text())
    pins["datasets"]["fashion-mnist"] = {"source": "test", "revision": "0" * 40}
    (labs_root / "pins.json").write_text(json.dumps(pins))
    fm = fashion_mnist()
    calls = CALLS
    calls.clear()
    toy_images, toy_labels = _toy_images(30)

    def tuning_set(cache, per_class=200):
        calls.append(("tuning", per_class))
        keep = np.concatenate([np.flatnonzero(toy_labels == c)[:per_class] for c in range(3)])
        keep.sort()
        return toy_images[keep], toy_labels[keep]

    def load(cache, split):
        calls.append(("load", split))
        if split == "test":
            raise AssertionError("the layer comparison must never read the test split")
        return toy_images, toy_labels

    monkeypatch.setattr(fm, "tuning_set", tuning_set)
    monkeypatch.setattr(fm, "load", load)
    return labs_root


def _init(extra=("--tuning-split", "train", "--tuning-count", "2000", "--tuning-selection", "balanced")):
    return main(["manifest", "init", "--module", "m7", "--model", "classifier", "--data", "fashion-mnist",
                 "--test-split", "test", "--test-count", "20", "--runtime", "onnxruntime",
                 "--device-id", "test-machine", "--warmup", "2", "--repetitions", "5", *extra])


def _records(root):
    path = root / "m7" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def _diff(toy, name, *extra):
    return main(["diff-layers", str(toy["float"]), str(toy[name]), "--module", "m7", *extra])


# ---- the tuning set -------------------------------------------------------------------------------------

def _fake_labels(per_class=40):
    return np.repeat(np.arange(10, dtype=np.uint8), per_class)


def test_tuning_indices_leave_out_the_calibration_images():
    fm = fashion_mnist()
    labels = _fake_labels()
    taken = set(fm.calibration_indices(labels, "balanced").tolist())
    drawn = fm.tuning_indices(labels, per_class=20)
    assert list(drawn) == list(range(10))                                  # class order
    for c, indices in drawn.items():
        assert len(indices) == 20 and len(set(indices.tolist())) == 20
        assert not taken & set(indices.tolist())
        assert (labels[indices] == c).all()


def test_tuning_indices_are_the_documented_draw():
    fm = fashion_mnist()
    labels = _fake_labels()
    taken = set(fm.calibration_indices(labels, "balanced").tolist())
    rng = np.random.default_rng(453)
    for c, indices in fm.tuning_indices(labels, per_class=20).items():
        pool = np.array([i for i in np.flatnonzero(labels == c) if i not in taken])
        assert np.array_equal(indices, rng.choice(pool, 20, replace=False))


def test_tuning_indices_refuse_a_class_too_small_to_draw_from():
    fm = fashion_mnist()
    with pytest.raises(fm.DataError):
        fm.tuning_indices(_fake_labels(30), per_class=20)                  # 30 - 20 calibration = 10 left


@needs_cache
def test_tuning_set_is_two_thousand_training_images_not_in_the_calibration_set():
    fm = fashion_mnist()
    images, labels = fm.tuning_set(CACHE, per_class=200)
    assert images.dtype == np.uint8 and images.shape == (2000, 1, 28, 28)
    assert np.bincount(labels, minlength=10).tolist() == [200] * 10
    train_images, train_labels = fm.load(CACHE, "train")
    chosen = np.sort(np.concatenate([v for v in fm.tuning_indices(train_labels).values()]))
    assert np.array_equal(images, train_images[chosen])
    assert not set(chosen.tolist()) & set(fm.calibration_indices(train_labels, "balanced").tolist())


@needs_cache
def test_tuning_set_takes_the_first_of_each_class_in_draw_order():
    fm = fashion_mnist()
    small, small_labels = fm.tuning_set(CACHE, per_class=20)
    _, train_labels = fm.load(CACHE, "train")
    expected = np.sort(np.concatenate([v[:20] for v in fm.tuning_indices(train_labels).values()]))
    assert len(small) == 200 and np.array_equal(small_labels, train_labels[expected])


@needs_cache
def test_tuning_command_writes_the_file(tmp_path):
    result = subprocess.run([sys.executable, str(LABS / "shared/data/fashion_mnist.py"), "tuning", str(tmp_path)],
                            capture_output=True, text=True, cwd=LABS, env={"PATH": "", "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    with np.load(tmp_path / "tuning.npz") as f:
        assert f["images"].dtype == np.uint8 and f["images"].shape == (2000, 1, 28, 28)
        assert f["labels"].shape == (2000,)
    assert "tuning.npz" in result.stdout and "2000" in result.stdout


# ---- manifest: the tuning fields ---------------------------------------------------------------------------

def test_manifest_records_the_tuning_set(in_labs):
    assert _init(["--tuning-split", "train", "--tuning-count", "2000", "--tuning-selection", "balanced"]) == 0
    data = json.loads((in_labs / "m7" / "work" / "manifest.json").read_text())["data"]
    assert data["tuning"] == {"split": "train", "count": 2000, "selection": "balanced"}


def test_manifest_tuning_is_null_without_the_flags(in_labs):
    assert _init([]) == 0
    assert json.loads((in_labs / "m7" / "work" / "manifest.json").read_text())["data"]["tuning"] is None


def test_manifest_tuning_needs_all_three_flags(in_labs):
    assert _init(["--tuning-split", "train"]) == 2
    assert _init(["--tuning-split", "train", "--tuning-count", "5"]) == 2


def test_manifest_refuses_an_unknown_tuning_selection(in_labs):
    assert _init(["--tuning-split", "train", "--tuning-count", "5", "--tuning-selection", "everything"]) == 2


# ---- qk measure quality --split ------------------------------------------------------------------------------

def _toy_classifier(path):
    """image [batch,1,28,28] -> logits [batch,10]; class c is read from pixel (0, c)."""
    w = np.zeros((784, 10), dtype=np.float32)
    for c in range(10):
        w[c, c] = 1.0
    nodes = [helper.make_node("Flatten", ["image"], ["flat"], name="flat"),
             helper.make_node("MatMul", ["flat", "w"], ["logits"], name="mm")]
    graph = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 1, 28, 28])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        initializer=[numpy_helper.from_array(w, name="w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)
    return path


@pytest.fixture
def quality_labs(in_labs, monkeypatch):
    """The toy split becomes 28 x 28 images whose pixel (0, class) is bright, two per class."""
    labels = np.tile(np.arange(10, dtype=np.uint8), 2)
    images = np.zeros((20, 1, 28, 28), dtype=np.uint8)
    for i, c in enumerate(labels):
        images[i, 0, 0, c] = 255
    fm = fashion_mnist()
    monkeypatch.setattr(fm, "tuning_set", lambda cache, per_class=200: (images[:per_class * 10], labels[:per_class * 10]))
    monkeypatch.setattr(fm, "load", lambda cache, split: (images, labels))
    return in_labs


def _quality(path, *extra):
    return main(["measure", "quality", str(path), "--module", "m7", "--precision", "fp32", "--data",
                 "fashion-mnist", *extra])


def test_quality_split_tuning_records_split_slices_and_says_so(quality_labs, tmp_path, capsys):
    _init(["--tuning-split", "train", "--tuning-count", "20", "--tuning-selection", "balanced"])
    model = _toy_classifier(tmp_path / "clf.onnx")
    assert _quality(model, "--split", "tuning") == 0
    out = capsys.readouterr().out
    assert "accuracy on 20 tuning images" in out
    records = [r for r in _records(quality_labs) if r["metric"] == "accuracy"]
    assert {r["slice"] for r in records} == {"split:tuning"} | {f"split:tuning/class:{c}" for c in
                                                                 fashion_mnist().CLASSES}
    assert all(r["note"] == "20 tuning images" for r in records)
    assert next(r for r in records if r["slice"] == "split:tuning")["value"] == 1.0


def test_quality_split_test_is_the_default_and_unchanged(quality_labs, tmp_path, capsys):
    _init()
    model = _toy_classifier(tmp_path / "clf.onnx")
    assert _quality(model) == 0
    assert "accuracy on 20 test images" in capsys.readouterr().out
    slices = {r["slice"] for r in _records(quality_labs)}
    assert None in slices and "class:coat" in slices and not any(s and s.startswith("split:") for s in slices)


def test_quality_split_tuning_needs_a_tuning_set_in_the_manifest(quality_labs, tmp_path):
    _init([])
    model = _toy_classifier(tmp_path / "clf.onnx")
    assert _quality(model, "--split", "tuning") == 2


def test_quality_refuses_an_unknown_split(quality_labs, tmp_path):
    _init()
    assert _quality(_toy_classifier(tmp_path / "clf.onnx"), "--split", "validation") == 2


def test_quality_split_tuning_keeps_the_class_limit(quality_labs, tmp_path, capsys):
    _init(["--tuning-split", "train", "--tuning-count", "20", "--tuning-selection", "balanced"])
    base = _toy_classifier(tmp_path / "base.onnx")
    # a model that always answers class 0
    w = np.zeros((784, 10), dtype=np.float32)
    w[0, 0] = 1.0
    always0 = tmp_path / "always0.onnx"
    graph = helper.make_graph(
        [helper.make_node("Flatten", ["image"], ["flat"]), helper.make_node("MatMul", ["flat", "w"], ["logits"])],
        "z", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 1, 28, 28])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 10])],
        initializer=[numpy_helper.from_array(w, name="w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), always0)
    assert _quality(always0, "--split", "tuning", "--baseline", str(base), "--drop-at-most", "0.02") == 1
    assert "FAIL" in capsys.readouterr().out


# ---- qk diff-layers: the layer comparison module ---------------------------------------------------------

def test_graph_order_and_read_by_walk_through_maxpool_and_flatten(toy):
    from quantkit.measure.layers import graph_order
    order, reads = graph_order(onnx.load(str(toy["float"])))
    assert order == ["image", "conv_out", "relu_out", "pool_out", "flat_out", "logits"]
    assert reads["image"] == "/0/Conv"
    assert reads["conv_out"] == "/4/Gemm"
    assert reads["relu_out"] == "/4/Gemm" and reads["pool_out"] == "/4/Gemm" and reads["flat_out"] == "/4/Gemm"
    assert reads["logits"] == "(model output)"


def test_float_layers_names_compute_nodes_whose_weight_is_not_dequantized(toy):
    from quantkit.measure.layers import float_layers
    assert float_layers(onnx.load(str(toy["good"]))) == []
    assert float_layers(onnx.load(str(toy["mixed"]))) == ["/0/Conv"]
    assert float_layers(onnx.load(str(toy["float"]))) is None            # not a quantized file


def test_activation_ranges_come_from_the_quantize_linear_scale(toy):
    from quantkit.measure.layers import activation_ranges
    bad, good = (activation_ranges(onnx.load(str(toy[k]))) for k in ("bad", "good"))
    assert good["image"] == pytest.approx(1.0, abs=0.01)
    assert bad["image"] == pytest.approx(0.5, abs=0.01)


# ---- qk diff-layers: the command --------------------------------------------------------------------------

def test_diff_layers_marks_the_first_tensor_below_the_threshold(in_labs, toy, capsys):
    _init()
    capsys.readouterr()
    assert _diff(toy, "bad") == 1
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == ("toy-bad.onnx against toy-fp32.onnx: 30 tuning images (10 per class), "
                        "SQNR in dB, higher is better")
    rows = [l for l in lines if l.startswith("  ") and "<- first below threshold" in l]
    assert len(rows) == 1 and rows[0].split()[0] == "image" and "/0/Conv" in rows[0]
    assert lines[-1] == "FAIL  first tensor below 20 dB: image (read by /0/Conv)"
    order = [l.split()[0] for l in lines if l.split() and l.split()[0] in
             ("image", "conv_out", "relu_out", "pool_out", "flat_out", "logits")]
    assert order == ["image", "relu_out", "pool_out", "flat_out", "logits"]      # conv_out is folded into relu_out
    assert "layers left in float: none" in out
    assert re.search(r"weights: conv\.weight [\d.]+, fc\.weight [\d.]+", out)


def test_diff_layers_clipped_share_shows_the_input_range(in_labs, toy, capsys):
    _init()
    _diff(toy, "bad")
    row = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("  image"))
    fields = row.split()
    assert float(fields[4]) == pytest.approx(0.5, abs=0.01)               # range max
    assert 35.0 < float(fields[5].rstrip("%")) < 65.0                     # about half the pixels are above 0.5


def test_diff_layers_passes_when_every_tensor_is_good(in_labs, toy, capsys):
    _init()
    assert _diff(toy, "good", "--threshold", "10") == 0
    assert capsys.readouterr().out.splitlines()[-1] == "PASS  every tensor at or above 10 dB"


def test_diff_layers_names_the_layers_left_in_float(in_labs, toy, capsys):
    _init()
    _diff(toy, "mixed")
    assert "layers left in float: /0/Conv" in capsys.readouterr().out


def test_diff_layers_never_prints_the_error_the_helper_calls_qdq_err(in_labs, toy, capsys):
    _init()
    _diff(toy, "bad", "--by-class")
    out = capsys.readouterr().out
    assert "qdq" not in out.lower() and not BANNED.search(out)


def test_diff_layers_by_class_lists_each_class_and_the_lowest(in_labs, toy, capsys):
    _init()
    _diff(toy, "bad", "--by-class")
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if "output SQNR by class:" in l)
    assert line.count(",") == 2 and "t-shirt " in line and "trouser " in line and "pullover " in line
    assert re.search(r"^  lowest: (t-shirt|trouser|pullover)$", out, re.MULTILINE)


def test_diff_layers_records_one_sqnr_per_tensor_weight_and_class(in_labs, toy):
    _init()
    _diff(toy, "bad", "--by-class")
    records = [r for r in _records(in_labs) if r["metric"] == "sqnr_db"]
    slices = [r["slice"] for r in records]
    assert {"tensor:image", "tensor:logits", "weight:conv.weight", "weight:fc.weight",
            "output:class:t-shirt"} <= set(slices)
    assert len(slices) == len(set(slices))
    image = next(r for r in records if r["slice"] == "tensor:image")
    assert image["unit"] == "dB" and image["evidence"] == "measured" and image["note"] == "30 tuning images"
    assert image["artifact"]["name"] == "toy-bad.onnx" and image["artifact"]["precision"] == "int8-static"
    assert image["artifact"]["sha256"] == hashlib.sha256(toy["bad"].read_bytes()).hexdigest()


def test_diff_layers_json_is_one_object(in_labs, toy, capsys):
    _init()
    capsys.readouterr()
    assert _diff(toy, "bad", "--json", "--by-class") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["first_below"] == "image" and result["threshold"] == 20.0
    assert [r["tensor"] for r in result["rows"]][0] == "image"
    assert set(result) >= {"rows", "weights", "classes", "float_layers", "first_below", "threshold"}
    assert result["rows"][0]["read_by"] == "/0/Conv" and result["float_layers"] == []


def test_diff_layers_per_class_chooses_how_many_images(in_labs, toy, capsys):
    _init()
    _diff(toy, "bad", "--per-class", "4")
    assert "12 tuning images (4 per class)" in capsys.readouterr().out
    assert ("tuning", 4) in CALLS


def test_diff_layers_never_reads_the_test_split(in_labs, toy):
    _init()
    _diff(toy, "bad", "--by-class")
    assert ("load", "test") not in CALLS


def test_diff_layers_needs_a_tuning_set_in_the_manifest(in_labs, toy, capsys):
    _init([])
    assert _diff(toy, "bad") == 2
    assert "tuning" in capsys.readouterr().err


def test_diff_layers_needs_a_manifest(in_labs, toy):
    assert _diff(toy, "bad") == 2


def test_diff_layers_exits_2_for_a_missing_file(in_labs, toy, tmp_path):
    _init()
    assert main(["diff-layers", str(toy["float"]), str(tmp_path / "nothing.onnx"), "--module", "m7"]) == 2


def test_diff_layers_exits_2_for_a_file_without_quantize_linear_pairs(in_labs, toy, capsys):
    _init()
    assert main(["diff-layers", str(toy["float"]), str(toy["float"]), "--module", "m7"]) == 2
    assert "no QuantizeLinear/DequantizeLinear pairs found" in capsys.readouterr().err


def test_diff_layers_refuses_more_images_per_class_than_the_manifest_holds(in_labs, toy):
    _init()
    assert _diff(toy, "bad", "--per-class", "201") == 2                   # the manifest names 2,000 images, 200 a class


# ---- qk compare: float layers -------------------------------------------------------------------------------

def _measure_sizes(in_labs, toy):
    main(["measure", "size", str(toy["float"]), "--module", "m7", "--precision", "fp32"])
    for name in ("bad", "mixed"):
        main(["measure", "size", str(toy[name]), "--module", "m7", "--precision", "int8-static"])


def test_compare_prints_a_float_layers_column_when_a_file_keeps_a_layer(in_labs, toy, capsys):
    _init()
    _measure_sizes(in_labs, toy)
    capsys.readouterr()
    assert main(["compare", str(toy["float"]), str(toy["bad"]), str(toy["mixed"]), "--module", "m7"]) == 0
    out = capsys.readouterr().out
    assert "float layers" in out
    rows = {l.split()[0]: l for l in out.splitlines() if l.strip().startswith("toy-")}
    assert "1 (/0/Conv)" in rows["toy-mixed.onnx"] and "none" in rows["toy-bad.onnx"]
    comparison = json.loads((in_labs / "m7" / "work" / "report" / "comparison.json").read_text())
    assert comparison["float_layers"] == {"toy-fp32.onnx": None, "toy-bad.onnx": [], "toy-mixed.onnx": ["/0/Conv"]}


def test_compare_has_no_extra_column_when_no_file_keeps_a_layer(in_labs, toy, capsys):
    _init()
    main(["measure", "size", str(toy["float"]), "--module", "m7", "--precision", "fp32"])
    main(["measure", "size", str(toy["bad"]), "--module", "m7", "--precision", "int8-static"])
    capsys.readouterr()
    assert main(["compare", str(toy["float"]), str(toy["bad"]), "--module", "m7"]) == 0
    out = capsys.readouterr().out
    assert "float layers" not in out
    assert "float_layers" not in json.loads((in_labs / "m7" / "work" / "report" / "comparison.json").read_text())


def test_compare_ignores_records_of_the_tuning_split(quality_labs, tmp_path, capsys):
    _init(["--tuning-split", "train", "--tuning-count", "20", "--tuning-selection", "balanced"])
    good = _toy_classifier(tmp_path / "clf.onnx")
    other = _toy_classifier(tmp_path / "clf2.onnx")
    for path in (good, other):
        main(["measure", "size", str(path), "--module", "m7", "--precision", "fp32"])
        assert _quality(path) == 0
    # tuning accuracy of the second file is poor; the table must still be built from test records only
    records = quality_labs / "m7" / "work" / "results.jsonl"
    digest = json.loads(records.read_text().splitlines()[0])["manifest_sha256"]
    bad = {"schema": "result/1", "manifest_sha256": digest,
           "artifact": {"name": "clf2.onnx", "precision": "fp32", "sha256": None}, "metric": "accuracy",
           "value": 0.0, "unit": "fraction", "stats": None, "slice": "split:tuning/class:coat",
           "evidence": "measured", "note": "20 tuning images"}
    with records.open("a") as f:
        f.write(json.dumps(bad) + "\n")
    capsys.readouterr()
    assert main(["compare", str(good), str(other), "--module", "m7"]) == 0
    out = capsys.readouterr().out
    assert "split:" not in out
    assert "clf2.onnx" in out


# ---- predictions and the module check -------------------------------------------------------------------------

def test_the_m7_prediction_steps_exist_and_only_the_core_ones_are_required():
    assert {"m7-first-divergent", "m7-one-layer", "m7-one-bright"} <= set(STEPS)
    assert steps_for("m7") == ["m7-first-divergent", "m7-one-layer"]
    assert STEPS["m7-one-bright"]["optional"] is True
    assert not any(BANNED.search(STEPS[s]["question"]) for s in STEPS if s.startswith("m7-"))
    assert "first to go wrong" in STEPS["m7-first-divergent"]["question"]
    assert "within 2 points" in STEPS["m7-one-layer"]["question"]


REPORT = "\n".join(f"## {h}\ntext\n" for h in
                   ["First divergent layer", "Affected class", "Evidence", "Fixes tried", "Fix chosen"])


def _write_report(root):
    path = root / "m7" / "work" / "report"
    path.mkdir(parents=True, exist_ok=True)
    (path / "incident-report.md").write_text("# Incident\n\n" + REPORT)


def test_check_m7_needs_accuracy_for_four_artifacts_and_tensor_records_for_two(in_labs, toy, tmp_path,
                                                                                monkeypatch, capsys):
    _init()
    _write_report(in_labs)
    main(["predict", "m7-first-divergent", "--answer", "the input"])
    main(["predict", "m7-one-layer", "--answer", "no"])
    main(["measure", "size", str(toy["float"]), "--module", "m7", "--precision", "fp32"])
    assert main(["check", "m7"]) == 1
    out = capsys.readouterr().out
    assert "accuracy records for four artifacts" in out and "sqnr_db" in out and "tensor:" in out
    _diff(toy, "bad")
    _diff(toy, "good")
    capsys.readouterr()
    assert main(["check", "m7"]) == 1
    out = capsys.readouterr().out
    assert "accuracy records for four artifacts" in out and "tensor:" not in out
    labels = np.tile(np.arange(10, dtype=np.uint8), 2)
    images = np.zeros((20, 1, 28, 28), dtype=np.uint8)
    for i, c in enumerate(labels):
        images[i, 0, 0, c] = 255
    monkeypatch.setattr(fashion_mnist(), "load", lambda cache, split: (images, labels))
    for i in range(4):
        path = _toy_classifier(tmp_path / f"m{i}.onnx")
        assert main(["measure", "quality", str(path), "--module", "m7", "--precision", "fp32", "--data",
                     "fashion-mnist"]) == 0
    capsys.readouterr()
    assert main(["check", "m7"]) == 0


def test_check_m7_does_not_count_tuning_accuracy_as_a_test_artifact(quality_labs, tmp_path, capsys):
    _init(["--tuning-split", "train", "--tuning-count", "20", "--tuning-selection", "balanced"])
    for i in range(4):
        _quality(_toy_classifier(tmp_path / f"t{i}.onnx"), "--split", "tuning")
    main(["check", "m7"])
    assert "found 0" in capsys.readouterr().out


# ---- the shared INT8 builder ----------------------------------------------------------------------------------

BUILDER = LABS / "shared" / "models" / "build_cnn_int8.py"


def _build(calibration, out):
    return subprocess.run([sys.executable, str(BUILDER), str(calibration), str(out)], capture_output=True,
                          text=True, cwd=LABS.parent)          # run from outside labs: paths must not depend on cwd


def test_builder_writes_a_file_and_prints_its_size_and_hash(tmp_path):
    calibration = tmp_path / "calib.npy"
    np.save(calibration, np.random.default_rng(0).random((20, 1, 28, 28)).astype(np.float32))
    result = _build(calibration, tmp_path / "out.onnx")
    assert result.returncode == 0, result.stderr
    data = (tmp_path / "out.onnx").read_bytes()
    assert result.stdout.strip() == f"wrote {tmp_path / 'out.onnx'}  {len(data)} bytes  sha256 " \
                                    f"{hashlib.sha256(data).hexdigest()[:12]}"
    assert "pre-processing" not in result.stdout + result.stderr and result.stderr == ""
    again = _build(calibration, tmp_path / "again.onnx")
    assert (tmp_path / "again.onnx").read_bytes() == data and again.stdout.split()[-1] == result.stdout.split()[-1]


def test_builder_exits_2_for_a_missing_calibration_file(tmp_path):
    result = _build(tmp_path / "nothing.npy", tmp_path / "out.onnx")
    assert result.returncode == 2 and "build_cnn_int8" in result.stderr


REFERENCE = LABS / "tests" / "fixtures" / "m7" / "narrow-reduce-range-predictions.json"


@needs_cache
def test_builder_rebuilds_the_regressed_file_of_module_5_the_same_way_twice(tmp_path):
    """Replaces the assertion of one machine's sha256 (`340e98956ed7`, 2026-12-24 morning).

    The diagnosis in planning/lab-tests/linux-x86-64.md (section 2a) proved the bytes of a statically quantized
    file differ between an arm64 and an x86-64 machine by one float32 step in some activation scales, while the
    predictions agree. What holds everywhere: the same machine writes the same bytes twice, and the file has the
    size the recipe fixes. The predictions are tested in the next test.
    """
    fm = fashion_mnist()
    np.save(tmp_path / "narrow.npy", fm.calibration_set(CACHE, "narrow"))
    first = _build(tmp_path / "narrow.npy", tmp_path / "first.onnx")
    second = _build(tmp_path / "narrow.npy", tmp_path / "second.onnx")
    assert first.returncode == 0 and second.returncode == 0, first.stderr + second.stderr
    assert (tmp_path / "first.onnx").read_bytes() == (tmp_path / "second.onnx").read_bytes()
    assert (tmp_path / "first.onnx").stat().st_size == 216610


@needs_cache
def test_the_regressed_file_predicts_the_stored_reference_within_the_evidenced_tolerance(tmp_path):
    """The file's predictions on a fixed batch (the first 1,000 test images) match the stored reference.

    With `reduce_range=True` the arm64 and x86-64 machines gave identical logits and predictions for the narrow
    file (linux-x86-64.md section 3, item 3, and section 4). The tolerance below is two images in 1,000: wider than
    the evidence needs, narrow enough that a recipe change (the old recipe moved 316 in 10,000 on x86-64) fails.
    """
    from quantkit.measure.quality import predict_labels
    fm = fashion_mnist()
    np.save(tmp_path / "narrow.npy", fm.calibration_set(CACHE, "narrow"))
    assert _build(tmp_path / "narrow.npy", tmp_path / "narrow.onnx").returncode == 0
    images, _ = fm.load(CACHE, "test")
    predicted = predict_labels(tmp_path / "narrow.onnx", images[:1000])
    reference = np.array(json.loads(REFERENCE.read_text())["predicted"])
    assert len(reference) == 1000
    assert int((predicted != reference).sum()) <= 2
