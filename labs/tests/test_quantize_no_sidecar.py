"""The quantizing scripts must not write beside the model they read.

ONNX Runtime's `quantize_static` and `quantize_dynamic`, given a model PATH, write `<model>-inferred.onnx` into the
model's own folder, load it, and delete it. Two runs at the same moment (two terminals, or the course gate running
the checks twice) then delete each other's file. The scripts quantize from a private temporary copy instead. (A
loaded `onnx.ModelProto` also avoids the file, but it adds `data_location: DEFAULT` to untouched weights and so
changes the bytes of the files that keep a layer in float.)
"""

import hashlib
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

LABS = Path(__file__).resolve().parents[1]
SHARED_MODELS = LABS / "shared" / "models"
BUILDER = SHARED_MODELS / "build_cnn_int8.py"


def _calibration(path, count=8):
    np.save(path, np.random.default_rng(3).random((count, 1, 28, 28)).astype(np.float32))
    return path


def _matmul_model(path):
    """image [batch,16] -> MatMul with a 16 x 8 weight -> logits [batch,8]: enough for dynamic quantization."""
    weight = numpy_helper.from_array(np.random.default_rng(1).normal(size=(16, 8)).astype(np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"], name="/0/MatMul")], "toy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 16])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 8])], initializer=[weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


@pytest.fixture
def written(monkeypatch):
    """Every path the ONNX inference step is asked to write, recorded while the real call still runs."""
    paths = []
    real = onnx.shape_inference.infer_shapes_path

    def record(model_path, output_path="", *args, **kwargs):
        paths.append(Path(output_path).resolve())
        return real(model_path, output_path, *args, **kwargs)

    monkeypatch.setattr(onnx.shape_inference, "infer_shapes_path", record)
    return paths


def _run(monkeypatch, script, *argv):
    monkeypatch.chdir(LABS)
    monkeypatch.setattr(sys, "argv", [str(script), *map(str, argv)])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(LABS / script), run_name="__main__")
    assert stop.value.code in (0, None)


def _beside(paths, folder):
    return [p for p in paths if p.parent == folder.resolve()]


@pytest.mark.parametrize("script", ["m5/solution/quantize.py", "m7/solution/requantize.py"])
def test_static_scripts_write_nothing_beside_the_shared_model(monkeypatch, tmp_path, written, script):
    _run(monkeypatch, script, _calibration(tmp_path / "calib.npy"), tmp_path / "out.onnx")
    assert (tmp_path / "out.onnx").is_file()
    assert written, "the inference step never ran: the test is not watching anything"
    assert _beside(written, SHARED_MODELS) == []


def test_the_shared_builder_writes_nothing_beside_the_shared_model(monkeypatch, tmp_path, written):
    _run(monkeypatch, "shared/models/build_cnn_int8.py", _calibration(tmp_path / "calib.npy"), tmp_path / "out.onnx")
    assert written
    assert _beside(written, SHARED_MODELS) == []


def test_the_dynamic_script_writes_nothing_beside_the_source_model(monkeypatch, tmp_path, written):
    source = tmp_path / "source"
    source.mkdir()
    _matmul_model(source / "model.onnx")
    _run(monkeypatch, "m6/solution/quantize.py", source / "model.onnx", tmp_path / "out.onnx")
    assert (tmp_path / "out.onnx").is_file()
    assert written
    assert _beside(written, source) == []


def _build(calibration, out):
    return subprocess.Popen([sys.executable, str(BUILDER), str(calibration), str(out)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def test_builds_started_at_the_same_moment_both_succeed_with_the_same_bytes(tmp_path):
    calibration = _calibration(tmp_path / "calib.npy", 20)
    for round_number in range(3):
        runs = [(_build(calibration, tmp_path / f"r{round_number}-{i}.onnx"), tmp_path / f"r{round_number}-{i}.onnx")
                for i in range(4)]
        digests = set()
        for process, out in runs:
            _, stderr = process.communicate(timeout=180)
            assert process.returncode == 0, stderr
            digests.add(hashlib.sha256(out.read_bytes()).hexdigest())
        assert len(digests) == 1
    assert not list(SHARED_MODELS.glob("*-inferred.onnx"))


def test_the_layer_comparison_writes_nothing_beside_either_file(tmp_path, written):
    from quantkit.measure.layers import compare_files
    from test_m7_kit import _float_model, _quantize, _toy_images
    for folder in ("float", "int8"):
        (tmp_path / folder).mkdir()
    images, labels = _toy_images(12)
    images = images.astype(np.float32) / 255
    float_path = _float_model(tmp_path / "float" / "toy.onnx")
    int8_path = _quantize(float_path, tmp_path / "int8" / "toy-int8.onnx", images)
    written.clear()                                    # building the toy files is not what is being watched
    result = compare_files(float_path, int8_path, images, labels, ["a", "b", "c"])
    assert result["rows"] and written
    assert _beside(written, tmp_path / "float") == [] and _beside(written, tmp_path / "int8") == []
