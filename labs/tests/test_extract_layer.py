import importlib.util
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

SCRIPT = Path(__file__).resolve().parents[1] / "shared" / "models" / "extract_layer.py"


@pytest.fixture
def extract_layer():
    spec = importlib.util.spec_from_file_location("extract_layer", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(path, initializers, weight_name):
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2])
    node = helper.make_node("MatMul", ["x", weight_name], ["y"], name="/layer.0/q_lin/MatMul")
    tensors = [numpy_helper.from_array(a, name=n) for n, a in initializers.items()]
    onnx.save(helper.make_model(helper.make_graph([node], "tiny", [x], [y], initializer=tensors)), path)
    return path


@pytest.fixture
def pair(tmp_path):
    """A float file and its quantized twin. The MatMul weight is stored [in_features, out_features]."""
    w = np.array([[0.5, -1.27], [0.1, 0.2], [-0.3, 0.0]], dtype=np.float32)       # 3 inputs, 2 outputs
    codes = np.array([[50, -127], [10, 20], [-30, 0]], dtype=np.int8)
    fp32 = _model(tmp_path / "model.onnx", {"w": w}, "w")
    int8 = _model(tmp_path / "model_int8.onnx", {
        "w_quantized": codes, "w_scale": np.array(0.01, dtype=np.float32),
        "w_zero_point": np.array(0, dtype=np.int8)}, "w_quantized")
    return fp32, int8, w, codes


def test_the_layer_comes_out_as_out_features_by_in_features(extract_layer, pair):
    fp32, int8, w, codes = pair
    layer = extract_layer.extract(fp32, int8, "w")
    assert layer["weight"].shape == (2, 3)
    np.testing.assert_array_equal(layer["weight"], w.T)
    np.testing.assert_array_equal(layer["stored_codes"], codes.T)
    assert layer["weight"].dtype == np.float32 and layer["stored_codes"].dtype == np.int8


def test_the_stored_scale_and_zero_point_come_with_it(extract_layer, pair):
    fp32, int8, _, _ = pair
    layer = extract_layer.extract(fp32, int8, "w")
    assert float(layer["stored_scale"]) == pytest.approx(0.01)
    assert int(layer["stored_zero_point"]) == 0


def test_an_unknown_tensor_is_an_error(extract_layer, pair):
    fp32, int8, _, _ = pair
    with pytest.raises(KeyError):
        extract_layer.extract(fp32, int8, "nope")


def test_main_writes_the_file_once_and_keeps_it(extract_layer, pair, tmp_path, capsys):
    fp32, int8, _, _ = pair
    out = tmp_path / "supplied" / "classifier-layer.npz"
    assert extract_layer.write(fp32, int8, "w", out) is True
    assert sorted(np.load(out).files) == ["stored_codes", "stored_scale", "stored_zero_point", "weight"]
    assert extract_layer.write(fp32, int8, "w", out) is False       # already there: nothing is rewritten


# ---------- one real input, and the sums the runtime computes from it ----------

def _dynamic_model(path, codes, bias):
    """The node chain a dynamically quantized file uses for one linear layer, with a [1, 2, 3] input."""
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 2, 3])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 2, 2])
    nodes = [
        helper.make_node("DynamicQuantizeLinear", ["x"], ["x_quantized", "x_scale", "x_zero_point"]),
        helper.make_node("MatMulInteger", ["x_quantized", "w_quantized", "x_zero_point", "w_zero_point"], ["sums"]),
        helper.make_node("Cast", ["sums"], ["sums_float"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Mul", ["sums_float", "both_scales"], ["scaled"]),
        helper.make_node("Add", ["b", "scaled"], ["y"]),
    ]
    tensors = [numpy_helper.from_array(a, name=n) for n, a in {
        "w_quantized": codes, "w_scale": np.array(0.01, dtype=np.float32),
        "w_zero_point": np.array(0, dtype=np.int8), "both_scales": np.array(0.0001, dtype=np.float32),
        "b": bias}.items()]
    model = helper.make_model(helper.make_graph(nodes, "tiny", [x], [y], initializer=tensors),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return path


@pytest.fixture
def dynamic_pair(tmp_path, pair):
    fp32, _, w, codes = pair
    bias = np.array([0.25, -0.5], dtype=np.float32)
    int8 = _dynamic_model(tmp_path / "dynamic_int8.onnx", codes, bias)
    feeds = {"x": np.array([[[0.5, -1.0, 2.0], [0.0, 0.25, -0.75]]], dtype=np.float32)}
    return fp32, int8, codes, bias, feeds


def test_the_runtime_input_codes_and_sums_are_read_from_one_run(extract_layer, dynamic_pair):
    _, int8, codes, bias, feeds = dynamic_pair
    got = extract_layer.activations(int8, "w", feeds)
    assert got["input"].shape == (2, 3) and got["input"].dtype == np.float32
    assert np.array_equal(got["input"], feeds["x"][0])
    assert got["input_codes"].dtype == np.uint8 and got["input_codes"].shape == (2, 3)
    assert got["runtime_sums"].dtype == np.int32 and got["runtime_sums"].shape == (2, 2)
    shifted = got["input_codes"].astype(np.int32) - int(got["input_zero_point"])
    assert np.array_equal(got["runtime_sums"], shifted @ codes.astype(np.int32))
    assert np.array_equal(got["bias"], bias)
    assert float(got["input_scale"]) == pytest.approx(3.0 / 255)


def test_a_layer_the_file_does_not_multiply_in_integers_is_an_error(extract_layer, pair):
    _, int8, _, _ = pair                                   # this file uses a float MatMul
    with pytest.raises(KeyError, match="MatMulInteger"):
        extract_layer.activations(int8, "w", {"x": np.zeros((1, 3), dtype=np.float32)})


def test_write_with_feeds_adds_the_six_arrays(extract_layer, dynamic_pair, tmp_path):
    fp32, int8, codes, _, feeds = dynamic_pair
    output = tmp_path / "supplied" / "layer.npz"
    assert extract_layer.write(fp32, int8, "w", output, feeds=feeds) is True
    saved = np.load(output)
    assert sorted(saved.files) == ["bias", "input", "input_codes", "input_scale", "input_zero_point",
                                   "runtime_sums", "stored_codes", "stored_scale", "stored_zero_point", "weight"]
    assert np.array_equal(saved["stored_codes"], codes.T)
    assert saved["runtime_sums"].shape == (2, 2)
    assert extract_layer.write(fp32, int8, "w", output, feeds=feeds) is False


def test_a_file_written_without_the_input_is_completed_when_the_input_is_asked_for(extract_layer, dynamic_pair,
                                                                                    tmp_path):
    fp32, int8, _, _, feeds = dynamic_pair
    output = tmp_path / "layer.npz"
    assert extract_layer.write(fp32, int8, "w", output) is True
    assert "runtime_sums" not in np.load(output).files
    assert extract_layer.write(fp32, int8, "w", output, feeds=feeds) is True
    assert "runtime_sums" in np.load(output).files
