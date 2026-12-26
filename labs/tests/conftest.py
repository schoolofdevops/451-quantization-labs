import json

import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper


@pytest.fixture
def labs_root(tmp_path):
    """A small labs tree: pins.json plus an empty module folder."""
    pins = {
        "python": "3.12",
        "packages": "see uv.lock",
        "tools": {"faketool": {"version": "1.0", "probe": "definitely-not-a-real-command --version", "from": "m8"}},
        "models": {
            "classifier": {
                "repo": "example/classifier",
                "revision": "0" * 40,
                "licence": "apache-2.0",
            }
        },
        "datasets": {},
    }
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    (tmp_path / "m1").mkdir()
    return tmp_path


@pytest.fixture
def tiny_onnx(tmp_path):
    """An ONNX file with 12 float32 values and 5 int8 values as initializers."""
    w = numpy_helper.from_array(np.zeros((3, 4), dtype=np.float32), name="w")
    q = numpy_helper.from_array(np.zeros((5,), dtype=np.int8), name="q")
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph([node], "tiny", [x], [y], initializer=[w, q])
    path = tmp_path / "tiny.onnx"
    onnx.save(helper.make_model(graph), path)
    return path
