"""Decision D22 (2026-12-24): every `quantize_static` call of the module 5 and 7 story passes `reduce_range=True`.

On x86-64 CPUs with AVX2 and no VNNI, ONNX Runtime's 8-bit kernels add two neighbouring products in a saturating
16-bit step; weights held to 7 bits cannot overflow it, so every machine gives the same predictions
(planning/lab-tests/linux-x86-64.md sections 3 and 4). Two kinds of test: the source of every call site
(starters included, because a learner types the call there), and the weights of a file each script writes.
"""

import ast
import runpy
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import numpy_helper

LABS = Path(__file__).resolve().parents[1]
CALL_SITES = ["m5/starter/quantize.py", "m5/solution/quantize.py", "m7/starter/requantize.py",
              "m7/solution/requantize.py", "shared/models/build_cnn_int8.py"]
WRITERS = ["m5/solution/quantize.py", "m7/solution/requantize.py", "shared/models/build_cnn_int8.py"]


def _quantize_static_calls(script):
    tree = ast.parse((LABS / script).read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == "quantize_static"]


@pytest.mark.parametrize("script", CALL_SITES)
def test_every_call_site_passes_reduce_range_true(script):
    calls = _quantize_static_calls(script)
    assert len(calls) == 1, f"{script} should call quantize_static once"
    keywords = {k.arg: k.value for k in calls[0].keywords}
    assert "reduce_range" in keywords, f"{script} does not pass reduce_range"
    assert isinstance(keywords["reduce_range"], ast.Constant) and keywords["reduce_range"].value is True


@pytest.mark.parametrize("script", WRITERS)
def test_the_file_a_script_writes_holds_7_bit_weights(monkeypatch, tmp_path, script):
    calibration = tmp_path / "calib.npy"
    np.save(calibration, np.random.default_rng(3).random((8, 1, 28, 28)).astype(np.float32))
    monkeypatch.chdir(LABS)
    monkeypatch.setattr(sys, "argv", [script, str(calibration), str(tmp_path / "out.onnx")])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(LABS / script), run_name="__main__")
    assert stop.value.code in (0, None)
    model = onnx.load(str(tmp_path / "out.onnx"))
    weights = [numpy_helper.to_array(i) for i in model.graph.initializer if i.name.endswith("weight_quantized")]
    assert len(weights) == 4
    assert all(w.dtype == np.int8 and int(np.abs(w.astype(np.int32)).max()) <= 64 for w in weights)


def test_the_optional_old_recipe_script_keeps_full_8_bit_weights(monkeypatch, tmp_path):
    """m7/starter/old_recipe.py is the one place the course still quantizes WITHOUT reduce_range, on purpose: the
    optional section 'the same file on another CPU' compares it with the stable recipe."""
    script = "m7/starter/old_recipe.py"
    calibration = tmp_path / "calib.npy"
    np.save(calibration, np.random.default_rng(3).random((8, 1, 28, 28)).astype(np.float32))
    monkeypatch.chdir(LABS)
    monkeypatch.setattr(sys, "argv", [script, str(calibration), str(tmp_path / "old.onnx")])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(LABS / script), run_name="__main__")
    assert stop.value.code in (0, None)
    model = onnx.load(str(tmp_path / "old.onnx"))
    weights = [numpy_helper.to_array(i) for i in model.graph.initializer if i.name.endswith("weight_quantized")]
    assert len(weights) == 4 and max(int(np.abs(w.astype(np.int32)).max()) for w in weights) > 64
    keywords = {k.arg: k.value for c in _quantize_static_calls(script) for k in c.keywords}
    assert isinstance(keywords["reduce_range"], ast.Constant) and keywords["reduce_range"].value is False
