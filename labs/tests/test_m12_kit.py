"""Kit additions first used in module 12: the reference value grids and block quantizers (`quantkit.ref.formats`),
`qk ref grid` and `qk ref formats`, the stored, executed and source readers of `qk audit`, the `audit/1` and
`matrix/1` schemas, `qk audit` itself (run, trace, report, matrix), the new predictions and precision labels,
`qk check m12`, and the shared model scripts.

No test here needs torch, llama.cpp or a model file. llama.cpp is a stub program first on PATH that prints log lines in
the format the real build printed (short excerpts in tests/fixtures/m12/, copied from the research probes). ONNX
Runtime runs for real: it is in the kit environment and loads in well under a second. Values in this file that look like
measurements are either definitions (code counts, maxima) or planted test data, never lab results.
"""

import hashlib
import json
import os
import stat
import sys
import textwrap
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from quantkit.cli import PRECISIONS, main

LABS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "m12"


def synthetic_gaussian():
    """The seeded stand-in tensor of research probe 03: NOT a course tensor."""
    return np.random.default_rng(451).normal(0, 0.0215, size=(896, 896)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# 1. quantkit.ref.formats: grids and block quantizers in numpy
# ---------------------------------------------------------------------------------------------------------------

from quantkit.ref import formats as fmt  # noqa: E402


def same_with_nan(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def test_every_code_equals_ml_dtypes():
    for name, dtype, codes in (("e4m3", ml_dtypes.float8_e4m3fn, 256), ("e5m2", ml_dtypes.float8_e5m2, 256),
                               ("e2m1", ml_dtypes.float4_e2m1fn, 16)):
        mine = fmt.minifloat_values(name)
        raw = np.arange(codes, dtype=np.uint8).view(dtype)
        assert len(mine) == codes
        assert same_with_nan(mine, raw.astype(np.float64)), name


def test_counts_maxima_and_smallest_values_are_the_definitions():
    for name, finite, largest, smallest in (("e4m3", 253, 448.0, 0.001953125), ("e5m2", 247, 57344.0, 1.52587890625e-05),
                                            ("e2m1", 15, 6.0, 0.5)):
        values = fmt.minifloat_values(name)
        distinct = np.unique(values[np.isfinite(values)])
        assert len(distinct) == finite
        assert distinct.max() == largest
        assert distinct[distinct > 0].min() == smallest


def test_special_codes():
    e4 = fmt.minifloat_values("e4m3")
    assert np.isnan(e4[0x7F]) and np.isnan(e4[0xFF]) and not np.isinf(e4).any()
    e5 = fmt.minifloat_values("e5m2")
    assert e5[0x7C] == np.inf and e5[0xFC] == -np.inf and np.isnan(e5[0x7D])
    e2 = fmt.minifloat_values("e2m1")
    assert np.isfinite(e2).all() and sorted(set(np.abs(e2))) == [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def test_e8m0_and_int4_grids():
    e8 = fmt.e8m0_values()
    assert len(e8) == 256 and e8[127] == 1.0 and e8[128] == 2.0 and np.isnan(e8[255])
    assert list(fmt.int4_values()) == list(range(-8, 8))


def test_cast_of_500_and_70000_in_both_modes():
    assert np.isnan(fmt.round_to("e4m3", 500.0, saturate=False))
    assert fmt.round_to("e4m3", 500.0, saturate=True) == 448.0
    assert fmt.round_to("e5m2", 70000.0, saturate=False) == np.inf
    assert fmt.round_to("e5m2", 70000.0, saturate=True) == 57344.0
    assert fmt.round_to("e4m3", -500.0, saturate=True) == -448.0


def test_round_to_matches_ml_dtypes_on_in_range_values():
    x = np.random.default_rng(1).normal(0, 3, 5000)
    for name, dtype in (("e4m3", ml_dtypes.float8_e4m3fn), ("e5m2", ml_dtypes.float8_e5m2), ("e2m1", ml_dtypes.float4_e2m1fn)):
        want = x.astype(np.float32).astype(dtype).astype(np.float64)
        assert np.array_equal(fmt.round_to(name, x, saturate=True), want), name


def test_relative_step_at_the_top_of_each_range():
    top = {name: fmt.relative_step_at_top(name) for name in ("e4m3", "e5m2", "e2m1")}
    assert round(top["e4m3"], 3) == 0.077 and round(top["e5m2"], 3) == 0.167 and top["e2m1"] == 0.5


def test_reference_scale_rules():
    assert fmt.mx_scale_exponent(np.array([6.0, 4.0, 5.9, 0.3])).tolist() == [0, 0, 0, -4]
    s_enc, block = fmt.nvfp4_scales(np.array([3.0, 6.0]), 12.0)
    assert s_enc == pytest.approx(6 * 448 / 12.0)
    assert block.tolist() == pytest.approx([3.0 / 6 * s_enc, 6.0 / 6 * s_enc])


def sqnr(w, wq):
    w, wq = np.asarray(w, np.float64), np.asarray(wq, np.float64)
    return float(10 * np.log10(np.mean(w ** 2) / np.mean((wq - w) ** 2)))


def test_four_bit_sqnr_on_the_synthetic_tensor_equals_the_research():
    w = synthetic_gaussian()
    got = {label: round(sqnr(w, fmt.quantize(w, label)[0]), 2)
           for label in ("int4", "nf4", "fp4-e2m1", "mxfp4", "nvfp4")}
    assert got == {"int4": 19.33, "nf4": 20.73, "fp4-e2m1": 19.53, "mxfp4": 18.75, "nvfp4": 20.44}


def test_bits_per_value_include_the_scales():
    w = synthetic_gaussian()
    bits = {label: fmt.quantize(w, label)[1] for label in fmt.LABELS}
    assert bits["int4"] == bits["nf4"] == bits["fp4-e2m1"] == 4.5
    assert bits["mxfp4"] == bits["mxfp4-roundup"] == 4.25
    assert bits["mxfp8"] == 8.25
    assert bits["int8"] == bits["fp8-e4m3"] == bits["fp8-e5m2"] == 8.5
    assert bits["nvfp4"] == 4.5 + 32 / w.size
    assert bits["fp8-e4m3-noscale"] == 8


def test_nf4_equals_the_kit_function_element_for_element():
    from quantkit.ref import nf4
    w = synthetic_gaussian()
    assert np.array_equal(fmt.quantize(w, "nf4")[0], nf4.quantize_nf4(w, nf4.codebook()).astype(np.float64))


def test_rounding_the_exponent_up_lowers_the_largest_error():
    w = np.full(64, 0.1, dtype=np.float32)
    w[0] = 7.5                      # a block maximum between 6 and 8: the OCP rule clamps it at 6
    spec = np.abs(fmt.quantize(w, "mxfp4")[0] - w).max()
    up = np.abs(fmt.quantize(w, "mxfp4-roundup")[0] - w).max()
    assert up < spec


def test_a_wrong_nibble_order_gives_a_different_array():
    packed = np.array([[0x21, 0x43]], dtype=np.uint8)
    low = fmt.decode_packed_e2m1(packed, low_nibble_first=True)
    high = fmt.decode_packed_e2m1(packed, low_nibble_first=False)
    assert low.shape == (1, 4) and low.tolist() == [[0.5, 1.0, 1.5, 2.0]]
    assert high.tolist() == [[1.0, 0.5, 2.0, 1.5]]


def test_nvfp4_and_mxfp4_decoders_follow_the_stored_layout():
    packed = np.array([[0x21] * 8], dtype=np.uint8)             # 16 values: 0.5, 1.0 repeated
    scale_bytes = np.array([[0x38]], dtype=np.uint8)            # E4M3 0x38 = 1.0
    out = fmt.decode_nvfp4(packed, scale_bytes, np.float32(4.0))
    assert out.shape == (1, 16) and out[0, :2].tolist() == [0.125, 0.25]      # value x block scale / global scale
    mx = fmt.decode_mxfp4(np.array([[0x21] * 16], dtype=np.uint8), np.array([[128]], dtype=np.uint8))
    assert mx.shape == (1, 32) and mx[0, :2].tolist() == [1.0, 2.0]           # code 128 is 2 ** (128 - 127)


def test_a_learner_scale_rule_changes_the_result():
    w = synthetic_gaussian()
    good = fmt.quantize(w, "mxfp4")[0]
    bad = fmt.quantize(w, "mxfp4", mx_scale_exponent=lambda amax: np.ceil(np.log2(amax)) - 2)[0]
    assert not np.array_equal(good, bad)


# ---------------------------------------------------------------------------------------------------------------
# 12. shared/models/extract_layer12.py: two real tensors out of the safetensors bytes, numpy only
# ---------------------------------------------------------------------------------------------------------------

import importlib.util  # noqa: E402
import struct  # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, LABS / "shared" / "models" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_safetensors(path, tensors):
    """tensors: {name: (dtype string, shape, raw bytes)}; a minimal writer so bfloat16 needs no library."""
    header, blobs, offset = {}, [], 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    text = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def bfloat16_bytes(a):
    return (np.asarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def test_layer12_arrays_are_exact_bfloat16_to_float32(tmp_path):
    q = np.array([[0.5, -1.0, 0.25], [2.0, 0.125, -0.0625]], dtype=np.float32)       # exactly representable
    d = np.array([[1.5, -3.0], [0.75, 8.0]], dtype=np.float32)
    path = tmp_path / "model.safetensors"
    write_safetensors(path, {
        "model.layers.12.self_attn.q_proj.weight": ("BF16", q.shape, bfloat16_bytes(q)),
        "model.layers.12.mlp.down_proj.weight": ("BF16", d.shape, bfloat16_bytes(d)),
        "model.layers.11.mlp.down_proj.weight": ("BF16", d.shape, bfloat16_bytes(d * 2))})
    script = load_script("extract_layer12")
    out = tmp_path / "layer12.npz"
    assert script.main([str(path), str(out)]) == 0
    with np.load(out) as found:
        assert sorted(found.files) == ["down_proj", "meta", "q_proj"]
        assert found["q_proj"].dtype == np.float32 and np.array_equal(found["q_proj"], q)
        assert np.array_equal(found["down_proj"], d)
        assert "layers.12" in json.loads(str(found["meta"]))["q_proj"]


def test_layer12_is_not_rewritten_when_it_exists(tmp_path):
    out = tmp_path / "layer12.npz"
    out.write_bytes(b"keep me")
    script = load_script("extract_layer12")
    assert script.main([str(tmp_path / "missing.safetensors"), str(out)]) == 0
    assert out.read_bytes() == b"keep me"


def test_layer12_missing_checkpoint_exits_2(tmp_path):
    assert load_script("extract_layer12").main([str(tmp_path / "missing.safetensors"), str(tmp_path / "o.npz")]) == 2


# ---------------------------------------------------------------------------------------------------------------
# 2 and 3. qk ref grid, qk ref formats
# ---------------------------------------------------------------------------------------------------------------

from quantkit.schemas import validate  # noqa: E402

M12 = LABS / "m12"


@pytest.fixture
def labs_root(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("labs")
    pins = {"python": "3.12", "packages": "see uv.lock",
            "tools": {"llama.cpp": {"version": "1.2.0", "probe": "llama-cli --version", "from": "m8"}},
            "models": {"qwen2.5-0.5b-instruct": {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7" * 40,
                                                  "licence": "apache-2.0"}},
            "datasets": {"invoices": {"source": "test", "revision": "1" * 64}}}
    (root / "pins.json").write_text(json.dumps(pins))
    (root / "m12").mkdir()
    monkeypatch.chdir(root)
    return root


def init_manifest(module="m12"):
    assert main(["manifest", "init", "--module", module, "--model", "qwen2.5-0.5b-instruct", "--data", "none",
                 "--runtime", "llama.cpp", "--device-id", "test-machine", "--threads", "4"]) == 0


def records_of(root, module="m12"):
    path = root / module / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


@pytest.fixture
def two_tensors(labs_root):
    rng = np.random.default_rng(7)
    path = labs_root / "m12" / "layer12.npz"
    np.savez(path, q_proj=rng.normal(0, 0.02, (64, 64)).astype(np.float32),
             down_proj=rng.normal(0, 0.02, (32, 128)).astype(np.float32))
    return path


def test_grid_prints_the_counts_the_maxima_and_the_casts(labs_root, capsys):
    assert main(["ref", "grid"]) == 0
    out = capsys.readouterr().out
    for want in ("253", "247", "448", "57344", "0.077", "0.167", "0.500", "0, 0.5, 1, 1.5, 2, 3, 4, 6"):
        assert want in out, want
    assert "500" in out and "70000" in out and "nan" in out.lower() and "inf" in out.lower()


def test_grid_with_the_solution_agrees_on_528_codes(labs_root, capsys):
    assert main(["ref", "grid", "--impl", str(M12 / "solution" / "formats.py")]) == 0
    assert "your decoder agrees on 528 of 528 codes" in capsys.readouterr().out


def test_grid_names_the_first_code_a_wrong_subnormal_rule_gets_wrong(labs_root, capsys):
    assert main(["ref", "grid", "--impl", str(M12 / "fixtures" / "formats-wrong-subnormal.py")]) == 1
    out = capsys.readouterr().out
    assert "e4m3" in out and "0x00" in out and "subnormal" in out


def test_grid_with_the_unwritten_starter_exits_2_and_says_so(labs_root, capsys):
    assert main(["ref", "grid", "--impl", str(M12 / "starter" / "formats.py")]) == 2
    assert "not written yet" in capsys.readouterr().err


def test_formats_prints_fourteen_rows_and_records_three_metrics_each(two_tensors, labs_root, capsys):
    init_manifest()
    assert main(["ref", "formats", str(two_tensors), "--key", "q_proj", "down_proj", "--module", "m12"]) == 0
    out = capsys.readouterr().out
    for label in fmt.LABELS:
        assert label in out
    records = records_of(labs_root)
    assert len(records) == 2 * len(fmt.LABELS) * 3
    assert {r["evidence"] for r in records} == {"simulated"}
    assert all(validate("result", r) == [] for r in records)
    sqnr_row = [r for r in records if r["metric"] == "sqnr_db" and r["artifact"]["precision"] == "mxfp4"][0]
    assert sqnr_row["slice"] == "weight:q_proj/block:32" and "E8M0" in sqnr_row["note"]
    assert {r["slice"] for r in records if r["artifact"]["precision"] == "nvfp4"} == {
        "weight:q_proj/block:16", "weight:down_proj/block:16"}


def test_formats_with_the_solution_rules_agree_block_for_block(two_tensors, labs_root, capsys):
    init_manifest()
    code = main(["ref", "formats", str(two_tensors), "--key", "q_proj", "--impl", str(M12 / "solution" / "formats.py"),
                 "--module", "m12"])
    assert code == 0
    out = capsys.readouterr().out
    assert "your mx_scale_exponent agrees on 128 of 128 blocks" in out
    assert "your nvfp4_scales agrees on 256 of 256 blocks" in out


def test_formats_with_a_rounding_up_rule_names_the_first_block_and_writes_nothing(two_tensors, labs_root, capsys):
    init_manifest()
    code = main(["ref", "formats", str(two_tensors), "--key", "q_proj", "--impl",
                 str(M12 / "fixtures" / "formats-mx-roundup.py"), "--module", "m12"])
    assert code == 1
    assert "block 0" in capsys.readouterr().out.replace("first differing block 0", "block 0")
    assert records_of(labs_root) == []


def test_formats_refuses_a_key_the_file_does_not_have(two_tensors, labs_root, capsys):
    init_manifest()
    assert main(["ref", "formats", str(two_tensors), "--key", "nope", "--module", "m12"]) == 2
    assert "nope" in capsys.readouterr().err


def checkpoint_file(path, rows=4, columns=64):
    """A tiny llm-compressor-shaped checkpoint tensor: planted codes and scales (not a real checkpoint)."""
    rng = np.random.default_rng(3)
    packed = rng.integers(0, 256, (rows, columns // 2), dtype=np.uint8)
    np.savez(path, nvfp4_weight_packed=packed,
             nvfp4_weight_scale=np.full((rows, columns // 16), 0x38, dtype=np.uint8),
             nvfp4_weight_global_scale=np.array([2.0], dtype=np.float32),
             mxfp4_weight_packed=packed, mxfp4_weight_scale=np.full((rows, columns // 32), 126, dtype=np.uint8))
    return path


def test_decode_reads_the_checkpoint_bytes_with_the_learners_tables_and_records_the_rows(labs_root, capsys):
    init_manifest()
    rng = np.random.default_rng(3)
    original = rng.normal(0, 0.02, (4, 64)).astype(np.float32)
    np.savez(labs_root / "m12" / "layer12.npz", q_proj=original)
    checkpoint = checkpoint_file(labs_root / "m12" / "ckpt.npz")
    code = main(["ref", "formats", str(labs_root / "m12" / "layer12.npz"), "--key", "q_proj", "--impl",
                 str(M12 / "solution" / "formats.py"), "--decode", str(checkpoint), "--module", "m12"])
    assert code == 0
    out = capsys.readouterr().out
    assert "your decode agrees" in out and "MSE observer" in out
    notes = {r["artifact"]["precision"]: r["note"] for r in records_of(labs_root) if r["metric"] == "sqnr_db"
             and r["note"] and "decoded from the llm-compressor checkpoint" in r["note"]}
    assert set(notes) == {"nvfp4", "mxfp4"}


def test_the_new_precision_labels_are_known():
    for label in ("fp4-e2m1", "mxfp4-roundup", "mxfp8", "int8", "fp8-e4m3-tensor", "fp8-e5m2-tensor", "int8-tensor",
                  "fp8-e4m3-noscale", "fp8-dynamic", "nf4", "int4", "fp8-e4m3", "fp8-e5m2", "mxfp4", "nvfp4"):
        assert label in PRECISIONS


# ---------------------------------------------------------------------------------------------------------------
# 4. quantkit.audit.stored: what the file says
# ---------------------------------------------------------------------------------------------------------------

import gguf  # noqa: E402
import onnx  # noqa: E402
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

HEADERS = M12 / "supplied" / "headers"


def make_typed_gguf(path, counts):
    """A GGUF file whose tensor table holds `counts` tensors of each type (planted bytes, rows of 256 values)."""
    writer = gguf.GGUFWriter(str(path), "qwen2")
    writer.add_block_count(1)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)
    n = 0
    for type_name, count in counts.items():
        kind = gguf.GGMLQuantizationType[type_name]
        block, size = gguf.GGML_QUANT_SIZES[kind]
        for _ in range(count):
            n += 1
            if type_name == "F32":
                writer.add_tensor(f"t{n}.weight", np.zeros(256, dtype=np.float32))
            else:
                writer.add_tensor(f"t{n}.weight", np.zeros((2, 256 // block * size), dtype=np.uint8),
                                  raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return Path(path)


Q4KM_COUNTS = {"F32": 121, "Q8_0": 13, "Q5_0": 132, "Q6_K": 12, "Q4_K": 12}


def item(rows, name, section=None):
    found = [r for r in rows if r["item"] == name and (section is None or r["section"] == section)]
    assert found, f"no row '{name}' in {[r['item'] for r in rows]}"
    return found[0]


def test_a_gguf_file_gives_its_tensor_counts_by_type_as_stored_rows(tmp_path):
    from quantkit.audit import stored
    path = make_typed_gguf(tmp_path / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    rows = stored.gguf_rows(path)
    assert {r["class"] for r in rows} == {"stored"}
    for type_name, count in Q4KM_COUNTS.items():
        assert item(rows, f"tensors stored as {type_name}")["value"] == str(count)
    assert item(rows, "tensors in the file")["value"] == "290"
    assert float(item(rows, "bits per weight, whole file")["value"]) > 0
    assert item(rows, "bits per weight of Q4_K tensors")["value"].startswith("4.5")


def test_a_gguf_file_gets_source_only_activation_rows(tmp_path):
    from quantkit.audit import sources, stored
    rows = stored.gguf_rows(make_typed_gguf(tmp_path / "f.gguf", Q4KM_COUNTS)) + sources.gguf_rows(Q4KM_COUNTS)
    activation = {r["item"]: r["value"] for r in rows if r["item"].startswith("activations meeting ")}
    assert activation["activations meeting Q4_K weights"] == "Q8_K"
    assert activation["activations meeting Q5_0 weights"] == "Q8_0"
    assert activation["activations meeting Q6_K weights"] == "Q8_K"
    assert all(r["class"] == "source-only" and "ggml-cpu.c" in r["source"] and "7b923e60a" in r["source"]
               for r in rows if r["item"].startswith("activations meeting "))
    for narrow in ("Q4_K", "Q5_0", "Q6_K"):               # weights narrower than 8 bits meet 8-bit activations
        assert activation[f"activations meeting {narrow} weights"] != narrow


def test_the_fp8_header_gives_168_float8_weights_and_bfloat16_scales():
    from quantkit.audit import stored
    rows = stored.header_rows(HEADERS / "fp8-dynamic.json")
    assert item(rows, "weight stored as F8_E4M3")["value"] == "168"
    assert item(rows, "weight_scale stored as BF16")["value"] == "168"
    assert item(rows, "weight stored as BF16")["value"] == "50"
    assert item(rows, "bias stored as BF16")["value"] == "72"
    assert item(rows, "quantization_config: quant_method")["value"] == "compressed-tensors"
    assert "dynamic" in item(rows, "quantization_config: input_activations")["value"]
    assert all(r["class"] == "stored" for r in rows)


def test_the_nvfp4_header_gives_packed_bytes_and_four_and_a_half_bits_per_value():
    from quantkit.audit import stored
    rows = stored.header_rows(HEADERS / "nvfp4a16.json")
    assert item(rows, "model.layers.12.self_attn.q_proj.weight_packed")["value"] == "U8 [896, 448]"
    assert item(rows, "elements per byte in weight_packed")["value"] == "2"
    assert item(rows, "bits per value in the quantized layers, scales included")["value"].startswith("4.5")
    assert item(rows, "quantization_config: weights group_size")["value"] == "16"
    mx = stored.header_rows(HEADERS / "mxfp4a16.json")
    assert item(mx, "bits per value in the quantized layers, scales included")["value"].startswith("4.25")


def test_a_safetensors_folder_is_read_from_its_header(tmp_path):
    from quantkit.audit import stored
    folder = tmp_path / "ckpt"
    folder.mkdir()
    write_safetensors(folder / "model.safetensors", {
        "a.weight": ("F8_E4M3", (4, 8), bytes(32)), "a.weight_scale": ("BF16", (4, 1), bytes(8))})
    (folder / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "compressed-tensors", "format": "float-quantized", "ignore": ["lm_head"],
        "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float", "strategy": "channel"},
                                      "input_activations": {"num_bits": 8, "type": "float", "dynamic": True,
                                                            "strategy": "token"}}}}}))
    rows = stored.folder_rows(folder)
    assert item(rows, "weight stored as F8_E4M3")["value"] == "1"
    assert item(rows, "quantization_config: weights strategy")["value"] == "channel"


def make_cnn_like(path):
    nodes = [helper.make_node("DequantizeLinear", ["q", "s"], ["w"], name="dq"),
             helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")]
    inits = [numpy_helper.from_array(np.zeros((4, 4), dtype=np.int8), "q"),
             numpy_helper.from_array(np.array(0.1, dtype=np.float32), "s")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return Path(path)


def test_an_onnx_file_gives_operator_counts_and_initializer_dtypes(tmp_path):
    from quantkit.audit import stored
    rows = stored.onnx_rows(make_cnn_like(tmp_path / "m.onnx"))
    assert item(rows, "operator DequantizeLinear")["value"] == "1"
    assert item(rows, "operators in the file")["value"] == "2"
    assert item(rows, "initializers stored as INT8")["value"] == "1 tensors, 16 bytes"
    assert item(rows, "opset")["value"] == "13"


def test_the_committed_cnn_has_the_operator_counts_of_the_int8_file():
    from quantkit.audit import stored
    path = M12.parent / "m7" / "supplied" / "cnn-int8-narrow.onnx"
    if not path.is_file():
        pytest.skip("module 7's setup has not been run")
    rows = stored.onnx_rows(path)
    counts = {r["item"][len("operator "):]: int(r["value"]) for r in rows if r["item"].startswith("operator ")}
    assert counts == {"DequantizeLinear": 16, "QuantizeLinear": 8, "Conv": 2, "MaxPool": 2, "Flatten": 1, "Gemm": 2}
    assert item(rows, "operators in the file")["value"] == "31"


# ---------------------------------------------------------------------------------------------------------------
# 5. quantkit.audit.executed: what the runtime did (patterns, never whole lines)
# ---------------------------------------------------------------------------------------------------------------

def fixture_text(name):
    return (FIXTURES / name).read_text()


def test_the_cpu_log_gives_buffers_repack_layouts_and_the_offload_text():
    from quantkit.audit import executed
    rows = executed.llama_log_rows(fixture_text("llama-cpu-lv5-excerpt.txt"))
    assert {r["class"] for r in rows} == {"log"}
    assert item(rows, "buffer CPU")["value"] == "303.34 MiB"
    assert item(rows, "buffer CPU_REPACK")["value"] == "208.30 MiB"
    layouts = {r["item"]: r["value"] for r in rows if r["item"].startswith("repack layout ")}
    assert layouts == {"repack layout q8_0_4x8": "13 tensors", "repack layout q6_K_8x8": "12 tensors",
                       "repack layout q4_K_8x8": "12 tensors"}
    assert all(r["signal"] == "low-precision" for r in rows if r["item"].startswith("repack layout "))
    assert item(rows, "tensors the loader says cannot use CPU_REPACK")["value"] == "254"
    assert "offloaded 25/25 layers" in item(rows, "the loader's offload line (text, not placement)")["value"]


def test_a_log_with_changed_spacing_still_parses_and_one_without_repack_gives_no_repack_row():
    from quantkit.audit import executed
    text = fixture_text("llama-cpu-lv5-excerpt.txt").replace("model buffer size =", "model buffer size  =  ")
    assert item(executed.llama_log_rows(text), "buffer CPU")["value"] == "303.34 MiB"
    bare = "\n".join(l for l in fixture_text("llama-cpu-lv5-excerpt.txt").splitlines() if "repack" not in l.lower())
    rows = executed.llama_log_rows(bare)
    assert not [r for r in rows if r["item"].startswith("repack layout")]
    assert item(rows, "buffer CPU")["value"] == "303.34 MiB"


def test_the_metal_log_names_kernels_carrying_the_stored_types_and_the_gpu_buffer():
    from quantkit.audit import executed
    rows = executed.llama_log_rows(fixture_text("llama-metal-lv5-excerpt.txt"))
    assert item(rows, "buffer MTL0")["value"] == "373.71 MiB"
    kernels = {r["item"]: r["value"] for r in rows if r["item"].startswith("Metal matmul kernels for ")}
    for type_name in ("q4_K", "q5_0", "q6_K", "q8_0"):
        assert type_name in item(rows, f"Metal matmul kernels for {type_name}")["value"]
    assert "kernel_mul_mv_q4_K_f32" in kernels["Metal matmul kernels for q4_K"]
    assert all(r.get("signal") == "low-precision" for r in rows if r["item"].startswith("Metal matmul kernels"))


def test_the_scheduler_dump_counts_mul_mat_nodes_by_backend_in_the_last_graph():
    from quantkit.audit import executed
    one = executed.sched_rows(fixture_text("llama-sched-1token-cpu-excerpt.txt"))
    assert item(one, "MUL_MAT nodes by backend, last graph")["value"] == "CPU 169"
    long = executed.sched_rows(fixture_text("llama-sched-200token-cpu-excerpt.txt"))
    assert item(long, "MUL_MAT nodes by backend, last graph")["value"] == "BLAS 130, CPU 39"
    assert executed.sched_rows("nothing here") == []


def planted_profile(ops):
    return [{"cat": "Node", "name": f"{op}_{i}_kernel_time", "dur": 5,
             "args": {"op_name": op, "provider": "CPUExecutionProvider"}} for i, op in enumerate(ops)] + [
        {"cat": "Session", "name": "model_run", "dur": 99, "args": {}}]


def test_the_profile_rows_count_operators_and_providers_and_flag_integer_kernels():
    from quantkit.audit import executed
    rows = executed.ort_profile_rows(planted_profile(["QLinearConv", "QLinearConv", "QGemm", "Flatten"]), "all",
                                     optimized_ops={"QLinearConv": 2, "QGemm": 1, "Flatten": 1})
    assert {r["class"] for r in rows} == {"profiler"}
    assert item(rows, "opt all: node events")["value"] == "4"
    assert item(rows, "opt all: executed QLinearConv")["value"] == "2"
    assert item(rows, "opt all: providers")["value"] == "CPUExecutionProvider"
    assert item(rows, "opt all: saved optimized graph matches the profile")["value"] == "yes"
    assert item(rows, "opt all: kernels for the quantized layers")["signal"] == "low-precision"


def test_unfused_qdq_nodes_in_the_profile_are_a_fallback_signal():
    from quantkit.audit import executed
    rows = executed.ort_profile_rows(planted_profile(["DequantizeLinear", "MatMul"]), "none", optimized_ops=None,
                                     signal_level=True)
    assert item(rows, "opt none: kernels for the quantized layers")["signal"] == "fallback"


CKPT_TRACE = {
    "schema": "ckpt-trace/1", "checkpoint": "qwen2.5-0.5b-fp8-dynamic", "prompt_tokens": 5, "top1": " Paris",
    "versions": {"torch": "2.15.0", "compressed_tensors": "0.21.0", "transformers": "5.1.0"}, "wall_s": 9.5,
    "after_load": {"dtypes": {"bfloat16": 290, "float8_e4m3fn": 168}, "bytes": 630847488,
                   "down_proj0": {"weight": "float8_e4m3fn", "weight_scale": "bfloat16"}},
    "after_forward": {"dtypes": {"bfloat16": 458}, "bytes": 988674048,
                      "down_proj0": {"weight": "bfloat16", "weight_scale": "bfloat16"}},
    "operators": {"aten::mm": 97, "aten::addmm": 72, "aten::copy_": 1955}}


def test_the_checkpoint_trace_gives_dtype_snapshots_and_a_fallback_signal():
    from quantkit.audit import executed
    assert validate("ckpt-trace", CKPT_TRACE) == []
    rows = executed.ckpt_trace_rows(CKPT_TRACE)
    assert item(rows, "parameters after load: float8_e4m3fn")["value"] == "168"
    assert "float8_e4m3fn" not in " ".join(r["item"] for r in rows if r["item"].startswith("parameters after one forward"))
    assert item(rows, "parameter bytes after one forward pass")["value"] == "988674048"
    assert item(rows, "operator aten::mm")["class"] == "profiler"
    assert item(rows, "parameters after load: float8_e4m3fn")["class"] == "log"
    assert item(rows, "weights after one forward pass")["signal"] == "fallback"


def test_the_vllm_backends_table_is_read_into_one_row_per_layer_kind():
    from quantkit.audit import executed
    rows = executed.vllm_rows(fixture_text("SYNTHETIC-TEST-FIXTURE-vllm-backends.txt"))
    backends = [r for r in rows if r["item"].startswith("backend for ")]
    assert len(backends) == 4
    moe = [r for r in backends if r["item"].startswith("backend for moe")][0]
    assert "w=float8_e4m3fn" in moe["value"] and "a=float8_e4m3fn" in moe["value"]
    assert {r["class"] for r in rows} == {"log"}
    fallback = [r for r in rows if r.get("signal") == "fallback"]
    assert len(fallback) == 1 and "VLLM_STRICT_QUANT_SCHEME=1" in fallback[0]["value"]


def test_a_vllm_startup_failure_is_a_refusal_signal():
    from quantkit.audit import executed
    rows = executed.vllm_rows(fixture_text("SYNTHETIC-TEST-FIXTURE-vllm-startup-failure.txt"), started=False)
    refused = [r for r in rows if r.get("signal") == "refused"]
    assert len(refused) == 1 and "No kernel can run" in refused[0]["value"]


# Kit task K5 (2026-12-26): the same parser against lines copied verbatim from the real run on one L4 (vLLM 0.35.0).
# Every table row there is a log line with its own prefix, which the documentation's example does not have.

def real_log(name):
    return fixture_text(f"REAL-L4-vllm-0.35.0-{name}.log")


def test_real_fp8_table_rows_name_the_linear_kernel_and_are_low_precision():
    from quantkit.audit import executed, suggest
    rows = executed.vllm_rows(real_log("fp8-course-table"))
    backends = {r["item"]: r["value"] for r in rows if r["item"].startswith("backend for ")}
    assert len(backends) == 3, backends
    kernel = [v for v in backends.values() if "CutlassFP8ScaledMMLinearKernel" in v]
    assert kernel == ["96 layers: CutlassFP8ScaledMMLinearKernel"]
    assert any(v.startswith("2 layers: unquantized [w=bfloat16]") for v in backends.values())
    assert [r["item"] for r in rows if r.get("signal") == "low-precision"] and not [r for r in rows if r.get("signal") == "fallback"]
    assert suggest(rows)[0] == "runs-low-precision"


def test_real_nvfp4_default_run_is_a_weight_only_fallback():
    from quantkit.audit import executed, suggest
    rows = executed.vllm_rows(real_log("nvfp4-default-table") + real_log("nvfp4-default-fallback"))
    assert any("MarlinNvFp4LinearKernel" in r["value"] for r in rows if r["item"].startswith("backend for linear"))
    fallbacks = [r["value"] for r in rows if r.get("signal") == "fallback"]
    assert any("activations as unquantized" in v and "to forbid this fallback" in v for v in fallbacks)
    assert any("Weight-only FP4 compression" in v for v in fallbacks)
    assert not any(v.startswith("(EngineCore") for v in fallbacks)
    assert suggest(rows)[0] == "runs-fallback"


def test_real_nvfp4_strict_run_lands_on_the_emulation_kernel_and_says_it_fell_back():
    from quantkit.audit import executed
    rows = executed.vllm_rows(real_log("nvfp4-strict-table") + real_log("nvfp4-strict-emulation-warning"))
    assert any("EmulationNvFp4LinearKernel" in r["value"] for r in rows if r["item"].startswith("backend for linear"))
    fallbacks = [r["value"] for r in rows if r.get("signal") == "fallback"]
    assert any("emulation backend" in v for v in fallbacks)
    # a kernel that strict mode ruled out is a reason in the log, not a kernel that ran
    assert not any(v.startswith("- ") for v in fallbacks)


def test_real_strict_run_with_an_explicit_backend_is_refused_with_the_reason():
    from quantkit.audit import executed
    rows = executed.vllm_rows(real_log("nvfp4-strict-marlin-failure"), started=False)
    refused = [r["value"] for r in rows if r.get("signal") == "refused"]
    assert len(refused) == 1 and "Failed to find a kernel that can implement the NVFP4 linear layer" in refused[0]
    assert "VLLM_STRICT_QUANT_SCHEME=1 forbids" in refused[0]
    assert not refused[0].startswith("(EngineCore")


# ---------------------------------------------------------------------------------------------------------------
# 6. the audit/1 schema and the verdict rule
# ---------------------------------------------------------------------------------------------------------------

def a_row(section="execution", item_="x", value="v", class_="log", signal=None):
    row = {"section": section, "item": item_, "value": value, "class": class_, "source": "test"}
    if signal:
        row["signal"] = signal
    return row


def an_audit(rows):
    from quantkit.audit import build_audit
    return build_audit({"name": "a.gguf", "kind": "gguf", "sha256": "0" * 64, "tensor_table_sha256": None},
                       {"id": "cpu"}, {"name": "llama.cpp", "version": "1.2.0", "build": None, "flags": []},
                       {"kind": "run", "trace": None}, rows)


def test_the_verdict_rule_gives_each_value_of_the_enum():
    low = an_audit([a_row(signal="low-precision")])
    assert low["suggested_verdict"] == "runs-low-precision" and "low-precision" in low["verdict_rule"]
    assert an_audit([a_row(signal="low-precision"), a_row(signal="fallback")])["suggested_verdict"] == "runs-fallback"
    assert an_audit([a_row(signal="fallback"), a_row(signal="refused")])["suggested_verdict"] == "does-not-run"
    assert an_audit([a_row(class_="stored", section="dtype"), a_row(class_="source-only")])["suggested_verdict"] == "unknown"


def test_the_audit_schema_refuses_a_row_without_a_class_and_accepts_a_built_audit():
    audit = an_audit([a_row(signal="low-precision")])
    assert validate("audit", audit) == []
    del audit["rows"][0]["class"]
    assert validate("audit", audit) != []
    audit = an_audit([a_row(class_="guess")])
    assert validate("audit", audit) != []


# ---------------------------------------------------------------------------------------------------------------
# 6. qk audit: run, trace, report, matrix
# ---------------------------------------------------------------------------------------------------------------

import stat  # noqa: E402

LLAMA_VERSION_TEXT = "version: 1.2.0 (build 13368, commit 7b923e60a)\nbuilt with AppleClang 21 for Darwin arm64\n"


def fake_program(folder, name, body):
    path = Path(folder) / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


FAKE_COMPLETION = '''
import json, os, sys
open({calls!r}, "a").write(json.dumps({{"argv": sys.argv[1:], "sched": os.environ.get("GGML_SCHED_DEBUG"),
                                        "keys": sorted(os.environ)}}) + "\\n")
sys.stderr.write(open({log!r}).read())
if os.environ.get("GGML_SCHED_DEBUG"):
    sys.stderr.write(open({sched!r}).read())
sys.stdout.write("The capital of France is Paris.")
'''


@pytest.fixture
def llama_bin(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    fake_program(folder, "llama-cli", f"import sys\nsys.stderr.write({LLAMA_VERSION_TEXT!r})\n")
    fake_program(folder, "llama-completion", FAKE_COMPLETION.format(
        calls=str(folder / "calls.jsonl"), log=str(FIXTURES / "llama-cpu-lv5-excerpt.txt"),
        sched=str(FIXTURES / "llama-sched-200token-cpu-excerpt.txt")))
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


def completion_calls(folder):
    path = Path(folder) / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


@pytest.fixture
def ready(labs_root, llama_bin):
    init_manifest()
    return labs_root


def audit_file(root, name):
    return json.loads((root / "m12" / "work" / "audit" / name).read_text())


def test_a_gguf_run_audit_writes_one_valid_file_and_suggests_runs_low_precision(ready, llama_bin, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--run", "--module", "m12"]) == 0
    audit = audit_file(ready, "llm-q4_k_m@cpu.json")
    assert validate("audit", audit) == []
    assert audit["suggested_verdict"] == "runs-low-precision" and audit["source"]["kind"] == "run"
    assert audit["runtime"]["version"] == "1.2.0"
    assert {r["class"] for r in audit["rows"]} == {"stored", "log", "source-only"}
    call = completion_calls(llama_bin)[0]
    for flag in ("-dev", "none", "-lv", "5", "-no-cnv", "--temp"):
        assert flag in call["argv"]
    assert call["sched"] is None                                    # the scheduler dump only with --prompt-tokens
    assert "suggested verdict: runs-low-precision" in capsys.readouterr().out


def test_prompt_tokens_adds_the_scheduler_dump_by_name_and_a_placement_row(ready, llama_bin):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--run", "--prompt-tokens", "200", "--module", "m12"]) == 0
    call = completion_calls(llama_bin)[-1]
    assert call["sched"] == "2" and "GGML_SCHED_DEBUG" in call["keys"]
    prompt = call["argv"][call["argv"].index("-p") + 1]
    assert prompt.count("The quick brown fox jumps over the lazy dog.") == 20
    audit = audit_file(ready, "llm-q4_k_m@cpu.json")
    assert item(audit["rows"], "MUL_MAT nodes by backend, last graph")["value"] == "BLAS 130, CPU 39"


def test_prompt_tokens_must_be_a_multiple_of_ten(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--run", "--prompt-tokens", "37", "--module", "m12"]) == 2
    assert "multiple of 10" in capsys.readouterr().err


def test_a_rerun_replaces_the_file_of_the_same_pair(ready):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    for _ in range(2):
        assert main(["audit", str(gguf_path), "--device", "cpu", "--run", "--module", "m12"]) == 0
    assert sorted(p.name for p in (ready / "m12" / "work" / "audit").iterdir()) == ["llm-q4_k_m@cpu.json"]


def test_audit_needs_one_of_run_and_trace_and_a_known_device(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--module", "m12"]) == 2
    assert "--run or --trace" in capsys.readouterr().err
    assert main(["audit", str(gguf_path), "--device", "tpu", "--run", "--module", "m12"]) == 2
    assert main(["audit", str(gguf_path), "--device", "apple-m4-gpu", "--run", "--module", "m12"]) == 2
    assert "--trace" in capsys.readouterr().err


def make_qdq_matmul(path):
    """x -> Q -> DQ -> MatMul(DQ weight) -> Q -> DQ: ONNX Runtime fuses this into QLinearMatMul when it may."""
    s = numpy_helper.from_array(np.array(0.05, dtype=np.float32), "s")
    z = numpy_helper.from_array(np.array(0, dtype=np.int8), "z")
    wq = numpy_helper.from_array(np.arange(-8, 8, dtype=np.int8).reshape(4, 4), "wq")
    nodes = [helper.make_node("QuantizeLinear", ["x", "s", "z"], ["xq"], name="qx"),
             helper.make_node("DequantizeLinear", ["xq", "s", "z"], ["xd"], name="dqx"),
             helper.make_node("DequantizeLinear", ["wq", "s", "z"], ["wd"], name="dqw"),
             helper.make_node("MatMul", ["xd", "wd"], ["mm"], name="mm"),
             helper.make_node("QuantizeLinear", ["mm", "s", "z"], ["yq"], name="qy"),
             helper.make_node("DequantizeLinear", ["yq", "s", "z"], ["y"], name="dqy")]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])], initializer=[s, z, wq])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, path)
    return Path(path)


def test_an_onnx_audit_stores_the_graph_and_profiles_the_cpu_provider_at_each_level(ready, capsys):
    path = make_qdq_matmul(ready / "m12" / "supplied-q.onnx")
    assert main(["audit", str(path), "--device", "cpu", "--run", "--opt-level", "none", "all", "--module", "m12"]) == 0
    audit = audit_file(ready, "supplied-q@cpu.json")
    assert validate("audit", audit) == []
    rows = audit["rows"]
    assert item(rows, "operator DequantizeLinear")["value"] == "3" and item(rows, "operator QuantizeLinear")["value"] == "2"
    assert item(rows, "opt none: executed DequantizeLinear")["value"] == "3"
    assert not [r for r in rows if r["item"] == "opt none: executed QLinearMatMul"]
    assert item(rows, "opt all: executed QLinearMatMul")["value"] == "1"
    assert item(rows, "opt none: providers")["value"] == item(rows, "opt all: providers")["value"] == "CPUExecutionProvider"
    assert audit["suggested_verdict"] == "runs-low-precision"            # the verdict rests on the most optimized level
    assert audit["runtime"]["name"] == "onnxruntime"


def test_the_float_cnn_runs_without_integer_kernels(ready):
    path = LABS / "shared" / "models" / "cnn-fp32.onnx"
    assert main(["audit", str(path), "--device", "cpu", "--run", "--module", "m12"]) == 0
    audit = audit_file(ready, "cnn-fp32@cpu.json")
    assert audit["suggested_verdict"] == "runs-fallback"
    assert item(audit["rows"], "opt all: providers")["value"] == "CPUExecutionProvider"


FP8_TOML = '''weights = "m12/layer12.npz"
key = "q_proj"
store = "float8e4m3fn"
scale = "per-tensor"
layout = "{layout}"
opset = 19
'''


def test_the_float8_layer_in_qdq_layout_runs_in_float32_and_is_a_fallback(ready, two_tensors, capsys):
    spec = ready / "m12" / "fp8-layer.toml"
    spec.write_text(FP8_TOML.format(layout="qdq"))
    assert main(["audit", str(spec), "--device", "cpu", "--run", "--module", "m12"]) == 0
    audit = audit_file(ready, "fp8-layer@cpu.json")
    assert audit["suggested_verdict"] == "runs-fallback"
    assert item(audit["rows"], "initializers stored as FLOAT8E4M3FN")["class"] == "stored"
    assert item(audit["rows"], "opt all: executed DequantizeLinear")["class"] == "profiler"
    assert item(audit["rows"], "opt all: executed MatMul")["class"] == "profiler"
    assert item(audit["rows"], "operators that read a float8 initializer directly")["value"] == "none"
    assert float(item(audit["rows"], "largest difference from numpy's float32 matmul of the decoded weight")["value"]) < 1e-4
    assert (ready / "m12" / "work" / "fp8-layer.onnx").is_file()


def test_the_float8_layer_read_directly_is_refused_with_exit_2_and_nothing_is_written(ready, two_tensors, capsys):
    good = ready / "m12" / "fp8-layer.toml"
    good.write_text(FP8_TOML.format(layout="qdq"))
    assert main(["audit", str(good), "--device", "cpu", "--run", "--module", "m12"]) == 0
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ready / "m12" / "work" / "audit").iterdir()}
    capsys.readouterr()
    bad = ready / "m12" / "fp8-layer-direct.toml"
    bad.write_text(FP8_TOML.format(layout="direct"))
    assert main(["audit", str(bad), "--device", "cpu", "--run", "--module", "m12"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("qk: onnxruntime refused:") and "MatMul" in err
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ready / "m12" / "work" / "audit").iterdir()}
    assert before == after


def test_a_spec_with_an_unknown_layout_is_a_setup_error(ready, two_tensors, capsys):
    spec = ready / "m12" / "fp8-layer.toml"
    spec.write_text(FP8_TOML.format(layout="fused"))
    assert main(["audit", str(spec), "--device", "cpu", "--run", "--module", "m12"]) == 2
    assert "layout" in capsys.readouterr().err


def make_ckpt_folder(root):
    folder = root / "m12" / "work" / "qwen2.5-0.5b-fp8-dynamic"
    folder.mkdir(parents=True)
    write_safetensors(folder / "model.safetensors", {"a.weight": ("F8_E4M3", (4, 8), bytes(32)),
                                                     "a.weight_scale": ("BF16", (4, 1), bytes(8))})
    (folder / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "compressed-tensors"}}))
    return folder


def make_llmc_stub(root, trace=CKPT_TRACE):
    """A stand-in for the llm-compressor environment's python: it copies a planted ckpt-trace/1 file to the output."""
    env = root / ".cache" / "llmc-0.16.0" / ".venv" / "bin"
    env.mkdir(parents=True)
    (root / ".cache" / "llmc-0.16.0" / ".ready").write_text("{}")
    planted = root / "planted-trace.json"
    planted.write_text(json.dumps(trace))
    stub = env / "python"
    stub.write_text(f"#!{sys.executable}\nimport shutil, sys\nshutil.copy({str(planted)!r}, sys.argv[-1])\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    return stub


def test_a_checkpoint_folder_is_run_by_widen_py_in_the_llm_compressor_environment(ready):
    folder = make_ckpt_folder(ready)
    make_llmc_stub(ready)
    assert main(["audit", str(folder), "--device", "cpu", "--run", "--module", "m12"]) == 0
    audit = audit_file(ready, "qwen2.5-0.5b-fp8-dynamic@cpu.json")
    assert validate("audit", audit) == []
    assert audit["suggested_verdict"] == "runs-fallback"
    assert item(audit["rows"], "parameters after load: float8_e4m3fn")["value"] == "168"
    assert item(audit["rows"], "weight stored as F8_E4M3")["class"] == "stored"


def test_a_checkpoint_folder_without_the_environment_exits_2_with_the_setup_command(ready, capsys):
    folder = make_ckpt_folder(ready)
    assert main(["audit", str(folder), "--device", "cpu", "--run", "--module", "m12"]) == 2
    assert "bash m12/setup.sh" in capsys.readouterr().err


def make_trace(root, name="q4km-metal", artifact=None, tamper=False, file_sha=None, table_sha=None):
    """A supplied trace folder for a Q4_K_M-shaped GGUF: a trimmed log, a manifest and SHA256SUMS."""
    from quantkit.audit import sha256_file
    from quantkit.audit.stored import gguf_table_sha256
    from quantkit.measure.gguf_info import read_gguf
    folder = root / "m12" / "supplied" / "traces" / name
    folder.mkdir(parents=True)
    (folder / "log.txt").write_text(fixture_text("llama-metal-lv5-excerpt.txt")
                                    + fixture_text("llama-sched-1token-cpu-excerpt.txt").replace("CPU", "MTL0").replace("BLAS", "MTL0"))
    manifest = {"captured": "2026-12-25", "device": {"id": "apple-m4-gpu", "name": "Apple M4"},
                "runtime": {"name": "llama.cpp", "version": "1.2.0", "build": "build 13368, commit 7b923e60a",
                            "flags": ["-lv", "5"]},
                "artifact": {"name": "llm-q4_k_m.gguf", "sha256": file_sha or sha256_file(artifact),
                             "tensor_table_sha256": table_sha or gguf_table_sha256(read_gguf(artifact))}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(folder.iterdir()) if p.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text(sums)
    if tamper:
        (folder / "log.txt").write_text((folder / "log.txt").read_text() + "tampered\n")
    return folder


def test_a_supplied_trace_is_checked_and_read_instead_of_a_run(ready, llama_bin, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    folder = make_trace(ready, artifact=gguf_path)
    assert main(["audit", str(gguf_path), "--device", "apple-m4-gpu", "--trace", str(folder), "--module", "m12"]) == 0
    audit = audit_file(ready, "llm-q4_k_m@apple-m4-gpu.json")
    assert audit["source"] == {"kind": "supplied-trace", "trace": "m12/supplied/traces/q4km-metal"}
    assert validate("audit", audit) == []
    assert any("q4_K" in r["value"] for r in audit["rows"] if r["item"].startswith("Metal matmul kernels"))
    assert item(audit["rows"], "MUL_MAT nodes by backend, last graph")["value"] == "MTL0 169"
    assert item(audit["rows"], "MUL_MAT nodes by backend, last graph")["source"].endswith("supplied trace q4km-metal")
    assert audit["suggested_verdict"] == "runs-low-precision"
    assert completion_calls(llama_bin) == []                        # nothing was run
    assert "SHA256SUMS: 2 files match" in capsys.readouterr().out


def test_a_trace_with_one_altered_file_exits_2_and_names_it(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    folder = make_trace(ready, artifact=gguf_path, tamper=True)
    assert main(["audit", str(gguf_path), "--device", "apple-m4-gpu", "--trace", str(folder), "--module", "m12"]) == 2
    assert "log.txt" in capsys.readouterr().err
    assert not (ready / "m12" / "work" / "audit").exists() or not list((ready / "m12" / "work" / "audit").iterdir())


def test_a_trace_of_another_file_with_the_same_tensor_table_is_accepted_and_says_so(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    folder = make_trace(ready, artifact=gguf_path, file_sha="1" * 64)
    assert main(["audit", str(gguf_path), "--device", "apple-m4-gpu", "--trace", str(folder), "--module", "m12"]) == 0
    assert "tensor table matches" in capsys.readouterr().out


def test_a_trace_recorded_on_a_different_model_is_refused(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    folder = make_trace(ready, artifact=gguf_path, file_sha="1" * 64, table_sha="2" * 64)
    assert main(["audit", str(gguf_path), "--device", "apple-m4-gpu", "--trace", str(folder), "--module", "m12"]) == 2
    assert "neither the file nor the tensor table matches" in capsys.readouterr().err


def test_a_trace_folder_alone_prints_its_manifest_and_checks_the_sums(ready, capsys):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    folder = make_trace(ready, artifact=gguf_path)
    assert main(["audit", "--trace", str(folder), "--module", "m12"]) == 0
    out = capsys.readouterr().out
    assert "SHA256SUMS: 2 files match" in out and "Apple M4" in out and "build 13368" in out


def test_a_capture_that_has_not_run_says_so(ready, capsys):
    folder = ready / "m12" / "supplied" / "traces" / "vllm-l4"
    folder.mkdir(parents=True)
    (folder / "NOT-CAPTURED.md").write_text("not captured\n")
    assert main(["audit", "--trace", str(folder), "--module", "m12"]) == 0
    assert "not captured yet" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------
# 8. qk audit --report
# ---------------------------------------------------------------------------------------------------------------

def plant_audit(root, name, device, rows, kind="gguf", source=None, trace=None):
    """Write one audit file straight into work/audit (test data, not a run)."""
    from quantkit.audit_cli import audit_filename, write_audit
    audit = build_audit_for(name, device, rows, kind, source or "run", trace)
    write_audit(root, "m12", audit_filename(name if kind == "safetensors-folder" else Path(name).stem, device), audit)
    return audit


def build_audit_for(name, device, rows, kind, source, trace):
    from quantkit.audit import build_audit
    return build_audit({"name": name, "kind": kind, "sha256": "0" * 64, "tensor_table_sha256": None}, {"id": device},
                       {"name": "test", "version": "1", "build": None, "flags": []},
                       {"kind": source, "trace": trace}, rows)


def five_audits(root):
    plant_audit(root, "llm-q4_k_m.gguf", "cpu", [a_row("dtype", "tensors stored as Q4_K", "12", "stored"),
                                                  a_row("execution", "repack layout q4_K_8x8", "12 tensors", "log", "low-precision")])
    plant_audit(root, "llm-q4_k_m.gguf", "apple-m4-gpu", [a_row("execution", "Metal matmul kernels for q4_K", "kernel_mul_mv_q4_K_f32", "log", "low-precision")],
                source="supplied-trace", trace="m12/supplied/traces/q4km-metal")
    plant_audit(root, "cnn-int8-narrow.onnx", "cpu", [a_row("operators", "operator Conv", "2", "stored"),
                                                       a_row("execution", "opt all: executed QLinearConv", "2", "profiler", "low-precision")], kind="onnx")
    plant_audit(root, "fp8-layer.toml", "cpu", [a_row("dtype", "initializers stored as FLOAT8E4M3FN", "1 tensors", "stored"),
                                                a_row("execution", "opt all: executed MatMul", "1", "profiler", "fallback")], kind="onnx-spec")
    plant_audit(root, "qwen2.5-0.5b-fp8-dynamic", "cpu", [a_row("packing", "bits", "8", "stored"),
                                                          a_row("execution", "weights after one forward pass", "bf16", "log", "fallback")], kind="safetensors-folder")


def test_report_has_five_headings_and_one_verdict_line_per_audit(ready):
    five_audits(ready)
    assert main(["audit", "--report", "--module", "m12"]) == 0
    text = (ready / "m12" / "work" / "report" / "audit.md").read_text()
    for heading in ("## Dtype", "## Packing", "## Operators", "## Execution evidence", "## Verdict"):
        assert heading in text
    verdict = text.split("## Verdict")[1]
    lines = [l for l in verdict.splitlines() if l.startswith("- ")]
    assert len(lines) == 5 and all(": TODO" in l for l in lines)
    assert "<!-- suggested: runs-fallback" in verdict and "llm-q4_k_m.gguf on apple-m4-gpu" in verdict


def test_every_table_row_ends_with_one_of_the_four_classes(ready):
    five_audits(ready)
    main(["audit", "--report", "--module", "m12"])
    text = (ready / "m12" / "work" / "report" / "audit.md").read_text().split("## Verdict")[0]
    rows = [l for l in text.splitlines() if l.startswith("| ") and not l.startswith("| artifact") and not l.startswith("|---")]
    assert rows and all(l.rstrip().rstrip("|").rstrip().endswith(("stored", "profiler", "log", "source-only")) for l in rows)


def test_a_rerun_keeps_an_edited_verdict_line_and_rewrites_the_tables(ready):
    five_audits(ready)
    main(["audit", "--report", "--module", "m12"])
    path = ready / "m12" / "work" / "report" / "audit.md"
    text = path.read_text().replace("- fp8-layer.toml on cpu: TODO", "- fp8-layer.toml on cpu: runs-fallback (float MatMul after DequantizeLinear, profiler)")
    path.write_text(text)
    plant_audit(ready, "extra.gguf", "cpu", [a_row("dtype", "tensors in the file", "1", "stored")])
    main(["audit", "--report", "--module", "m12"])
    again = path.read_text()
    assert "- fp8-layer.toml on cpu: runs-fallback (float MatMul after DequantizeLinear, profiler)" in again
    assert "- extra.gguf on cpu: TODO" in again and again.count("fp8-layer.toml on cpu: ") == 1


def test_report_without_any_audit_exits_2(ready, capsys):
    assert main(["audit", "--report", "--module", "m12"]) == 2
    assert "no audit files" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------------
# 9. matrix/1, supplied/support-matrix.json and qk audit --matrix
# ---------------------------------------------------------------------------------------------------------------

def a_cell(klass="source", **over):
    cell = {"runtime": "vLLM", "hardware": "NVIDIA", "format": "fp8", "status": "needs compute capability 8.9",
            "class": klass, "source": {"file": "45-vllm-modelopt.txt", "url": "https://docs.vllm.ai/x"},
            "fetched": "2026-12-24", "probe": None}
    if klass == "unknown":
        cell.update(source=None, fetched=None, probe=None, status="no saved source says")
    if klass == "live":
        cell.update(source=None, fetched=None, probe={"device": "Apple M4", "date": "2026-12-24"})
    cell.update(over)
    return cell


def a_matrix(*cells, snapshot="2026-12-24"):
    return {"schema": "matrix/1", "snapshot": snapshot, "cells": list(cells)}


def test_the_committed_support_matrix_validates_against_the_schema():
    matrix = json.loads((M12 / "supplied" / "support-matrix.json").read_text())
    assert validate("matrix", matrix) == []
    assert matrix["snapshot"] == "2026-12-24"
    assert {c["class"] for c in matrix["cells"]} == {"live", "source", "unknown"}


def test_every_source_cell_names_a_saved_file_that_exists_and_every_unknown_cell_has_none():
    saved = M12.parents[1] / "planning" / "modules" / "m12" / "probes" / "out"
    matrix = json.loads((M12 / "supplied" / "support-matrix.json").read_text())
    for cell in matrix["cells"]:
        if cell["class"] == "source":
            assert (saved / cell["source"]["file"]).is_file(), cell
            assert cell["fetched"] and cell["source"]["url"]
        if cell["class"] == "unknown":
            assert cell["source"] is None and cell["fetched"] is None
        if cell["class"] == "live":
            assert (saved / cell["probe"]["file"]).is_file(), cell


def test_a_source_cell_without_a_fetch_date_is_refused_and_an_unknown_cell_with_a_source_too():
    assert validate("matrix", a_matrix(a_cell())) == []
    assert validate("matrix", a_matrix(a_cell(fetched=None))) != []
    assert validate("matrix", a_matrix(a_cell(source=None))) != []
    assert validate("matrix", a_matrix(a_cell("unknown", source={"file": "x", "url": "y"}))) != []
    assert validate("matrix", a_matrix(a_cell("live", probe=None))) != []


@pytest.fixture
def planted_matrix(ready):
    folder = ready / "m12" / "supplied"
    folder.mkdir(parents=True, exist_ok=True)

    def plant(snapshot="2026-12-24"):
        (folder / "support-matrix.json").write_text(json.dumps(a_matrix(
            a_cell(), a_cell("unknown", format="nvfp4"), a_cell("live", runtime="llama.cpp", hardware="arm64 CPU", format="int4",
                                                               status="Q4_K_M runs"), snapshot=snapshot)))
    plant()
    return plant


def test_the_matrix_prints_the_snapshot_every_cells_class_and_date_and_unknown_where_no_source_says(planted_matrix, capsys):
    assert main(["audit", "--matrix", "--module", "m12"]) == 0
    out = capsys.readouterr().out
    assert "snapshot 2026-12-24" in out and " old" in out
    assert "source" in out and "2026-12-24" in out and "unknown" in out and "needs compute capability 8.9" in out
    assert "a feature list says what this CPU reports, not what a runtime uses" in out


def test_your_own_live_audit_adds_a_row_to_the_matrix_output(planted_matrix, ready, capsys):
    plant_audit(ready, "llm-q4_k_m.gguf", "cpu", [a_row("execution", "repack layout q4_K_8x8", "12 tensors", "log", "low-precision")])
    main(["audit", "--matrix", "--module", "m12"])
    out = capsys.readouterr().out
    assert "on your machine" in out and "llm-q4_k_m.gguf on cpu" in out and "runs-low-precision" in out and "live" in out


def test_an_old_snapshot_prints_the_stale_notice_and_a_current_one_does_not(planted_matrix, capsys):
    main(["audit", "--matrix", "--module", "m12"])
    assert "sources older than 180 days" not in capsys.readouterr().out
    planted_matrix(snapshot="2020-01-01")
    assert main(["audit", "--matrix", "--module", "m12"]) == 0
    assert "sources older than 180 days: check the listed URLs before you rely on a cell" in capsys.readouterr().out


def test_the_matrix_stale_constant_is_180_days():
    from quantkit import matrix_cli
    assert matrix_cli.MATRIX_STALE_DAYS == 180


# ---------------------------------------------------------------------------------------------------------------
# 10 and 11. predictions, qk check m12
# ---------------------------------------------------------------------------------------------------------------

def test_the_five_m12_predictions_exist_and_three_are_required():
    from quantkit.predictions import STEPS, steps_for
    for step in ("m12-grid", "m12-four-bits", "m12-widen", "m12-l4-nvfp4", "m12-qdq-off"):
        assert step in STEPS and STEPS[step]["module"] == "m12"
    assert steps_for("m12") == ["m12-grid", "m12-four-bits", "m12-widen"]
    assert "942" in STEPS["m12-widen"]["question"] and "MXFP4" in STEPS["m12-four-bits"]["question"]


def complete_m12(root):
    """Everything qk check m12 wants, planted: format records, audits, a report with verdicts, predictions."""
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    digest = manifest_sha256(root / "m12" / "work" / "manifest.json")
    for key in ("q_proj", "down_proj"):
        for label in fmt.LABELS:
            for metric, unit in (("sqnr_db", "dB"), ("weight_mse", "mse"), ("bits_per_weight", "bits")):
                append_record(root / "m12" / "work" / "results.jsonl",
                              make_record(digest, f"layer12.{key}", label, metric, 1.0, unit,
                                          slice=f"weight:{key}/block:64", evidence="simulated", note="planted"))
    five_audits(root)
    main(["audit", "--report", "--module", "m12"])
    path = root / "m12" / "work" / "report" / "audit.md"
    text = path.read_text()
    for label, verdict in (("llm-q4_k_m.gguf on cpu", "runs-low-precision"), ("llm-q4_k_m.gguf on apple-m4-gpu", "runs-low-precision"),
                           ("cnn-int8-narrow.onnx on cpu", "runs-low-precision"), ("fp8-layer.toml on cpu", "runs-fallback"),
                           ("qwen2.5-0.5b-fp8-dynamic on cpu", "runs-fallback")):
        text = text.replace(f"- {label}: TODO", f"- {label}: {verdict} because of the row above")
    path.write_text(text)
    for step in ("m12-grid", "m12-four-bits", "m12-widen"):
        assert main(["predict", step, "--answer", "a guess"]) == 0
        assert main(["predict", step, "--observed", "what I saw"]) == 0


def test_check_m12_passes_when_everything_is_in_place(ready, capsys):
    complete_m12(ready)
    capsys.readouterr()
    assert main(["check", "m12"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_check_m12_names_a_todo_left_in_the_verdict_and_a_missing_format_record(ready, capsys):
    complete_m12(ready)
    path = ready / "m12" / "work" / "report" / "audit.md"
    path.write_text(path.read_text().replace("- fp8-layer.toml on cpu: runs-fallback because of the row above", "- fp8-layer.toml on cpu: TODO"))
    capsys.readouterr()
    assert main(["check", "m12"]) == 1
    assert "TODO" in capsys.readouterr().out


def test_check_m12_refuses_a_verdict_that_is_not_in_the_enum(ready, capsys):
    complete_m12(ready)
    path = ready / "m12" / "work" / "report" / "audit.md"
    path.write_text(path.read_text().replace("fp8-layer.toml on cpu: runs-fallback", "fp8-layer.toml on cpu: works-fine"))
    capsys.readouterr()
    assert main(["check", "m12"]) == 1
    assert "works-fine" in capsys.readouterr().out


def test_check_m12_wants_the_audit_files_and_the_format_records(ready, capsys):
    complete_m12(ready)
    (ready / "m12" / "work" / "audit" / "cnn-int8-narrow@cpu.json").unlink()
    capsys.readouterr()
    assert main(["check", "m12"]) == 1
    assert "cnn-int8-narrow" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------
# 12. shared/models/build_fp8_dynamic.py (argument handling only: the build itself needs torch) and get-llmc.sh
# ---------------------------------------------------------------------------------------------------------------

def run_script(script, *args):
    import subprocess
    return subprocess.run([sys.executable, str(LABS / script), *args], capture_output=True, text=True, cwd=LABS)


def test_build_fp8_dynamic_without_arguments_prints_usage_and_exits_2():
    done = run_script("shared/models/build_fp8_dynamic.py")
    assert done.returncode == 2 and "usage:" in done.stderr


def test_build_fp8_dynamic_with_a_missing_checkpoint_exits_2_before_importing_torch(tmp_path):
    done = run_script("shared/models/build_fp8_dynamic.py", str(tmp_path / "nope"), str(tmp_path / "out"))
    assert done.returncode == 2 and "checkpoint folder not found" in done.stderr


def test_build_fp8_dynamic_keeps_an_output_that_has_the_pinned_hash(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.safetensors").write_bytes(b"pretend checkpoint")
    digest = hashlib.sha256(b"pretend checkpoint").hexdigest()
    done = run_script("shared/models/build_fp8_dynamic.py", str(source), str(out), "--expect-sha256", digest)
    assert done.returncode == 0 and "already in place" in done.stdout and digest[:12] in done.stdout


def test_get_llmc_wrappers_point_at_the_shared_script():
    assert (LABS / "shared" / "models" / "get-llmc.sh").is_file()
    wrapper = (LABS / "m9" / "get-llmc.sh").read_text()
    assert "shared/models/get-llmc.sh" in wrapper and len(wrapper.strip().splitlines()) <= 4


# ---------------------------------------------------------------------------------------------------------------
# 13. tools/trim_llama_trace.py keeps what `qk audit` reads and nothing else
# ---------------------------------------------------------------------------------------------------------------

def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, LABS / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_trimmer_keeps_what_the_audit_reads_and_the_rows_do_not_change():
    from quantkit.audit import executed
    raw = fixture_text("llama-cpu-lv5-excerpt.txt") + fixture_text("llama-sched-200token-cpu-excerpt.txt")
    trim = load_tool("trim_llama_trace")
    kept = trim.trim(raw)
    assert len(kept) < len(raw) and "## SPLIT #0" in kept
    for text_rows in (executed.llama_log_rows, executed.sched_rows):
        assert [(r["item"], r["value"]) for r in text_rows(kept)] == [(r["item"], r["value"]) for r in text_rows(raw)]


def test_the_trimmer_drops_a_graph_that_is_not_the_last_one():
    one = "## SPLIT #0: CPU # 0 inputs\n0.00.1 D node #  6 (   MUL_MAT):  Qcur-0 ( 700K) [ BLAS         ]\n"
    two = "## SPLIT #0: CPU # 0 inputs\n0.00.2 D node #  6 (   MUL_MAT):  Qcur-0 ( 700K) [  CPU         ]\n"
    trim = load_tool("trim_llama_trace")
    kept = trim.trim(one + two)
    assert kept.count("node #") == 1 and "[ CPU" in kept and "BLAS" not in kept


def test_a_supplied_cpu_trace_does_not_replace_the_audit_you_ran_yourself(ready, llama_bin):
    gguf_path = make_typed_gguf(ready / "m12" / "work" / "llm-q4_k_m.gguf", Q4KM_COUNTS)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--run", "--module", "m12"]) == 0
    folder = make_trace(ready, name="q4km-cpu-200tok", artifact=gguf_path)
    assert main(["audit", str(gguf_path), "--device", "cpu", "--trace", str(folder), "--module", "m12"]) == 0
    names = sorted(p.name for p in (ready / "m12" / "work" / "audit").iterdir())
    assert names == ["llm-q4_k_m@cpu.json", "llm-q4_k_m@cpu~q4km-cpu-200tok.json"]
    assert audit_file(ready, "llm-q4_k_m@cpu.json")["source"]["kind"] == "run"


def test_check_m12_reads_a_verdict_followed_by_a_comma_and_a_sentence(ready, capsys):
    complete_m12(ready)
    path = ready / "m12" / "work" / "report" / "audit.md"
    path.write_text(path.read_text().replace("runs-fallback because of the row above", "runs-fallback, because of the row above."))
    capsys.readouterr()
    assert main(["check", "m12"]) == 0


# ---------------------------------------------------------------------------------------------------------------
# 14. qk measure latency --opt-level
# ---------------------------------------------------------------------------------------------------------------

def test_latency_with_an_opt_level_labels_the_record_and_prints_the_level(ready, capsys):
    path = make_qdq_matmul(ready / "m12" / "supplied-q.onnx")
    assert main(["measure", "latency", str(path), "--module", "m12", "--precision", "int8-static", "--opt-level", "none"]) == 0
    assert "opt:none" in capsys.readouterr().out
    records = [json.loads(l) for l in (ready / "m12" / "work" / "results.jsonl").read_text().splitlines()]
    latency = [r for r in records if r["metric"] == "latency_ms"]
    assert len(latency) == 1 and latency[0]["slice"] == "opt:none" and latency[0]["stats"]["n"] >= 5


def test_latency_without_an_opt_level_keeps_its_old_record(ready):
    path = make_qdq_matmul(ready / "m12" / "supplied-q.onnx")
    assert main(["measure", "latency", str(path), "--module", "m12", "--precision", "int8-static"]) == 0
    records = [json.loads(l) for l in (ready / "m12" / "work" / "results.jsonl").read_text().splitlines()]
    assert [r["slice"] for r in records if r["metric"] == "latency_ms"] == [None]


def test_a_raw_safetensors_header_saved_by_the_capture_gives_the_same_rows_as_the_wrapped_form(tmp_path):
    """The capture's S7 saves `header.json` as the plain safetensors header (K5, 2026-12-26: the wrapped form
    `{"header": ..., "quantization_config": ...}` was only ever written by the laptop-side post script)."""
    from quantkit import audit_cli
    from quantkit.audit import stored
    raw = json.loads(fixture_text("REAL-L4-nvfp4-header-excerpt.json"))
    folder = tmp_path / "nvfp4-default"
    folder.mkdir()
    (folder / "header.json").write_text(json.dumps(raw))
    (folder / "hf_quant_config.json").write_text(fixture_text("REAL-L4-nvfp4-hf_quant_config.json"))
    rows = audit_cli._named_stored_rows(folder)
    items = {r["item"]: r["value"] for r in rows}
    assert items["weight stored as U8"] == "2" and items["weight_scale stored as F8_E4M3"] == "2"
    assert items["hf_quant_config.json: quant_algo"] == "NVFP4" and items["hf_quant_config.json: group_size"] == "16"
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"header": raw, "quantization_config": None}))
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps(raw))
    pair = lambda path: [(r["item"], r["value"]) for r in stored.header_rows(path)]
    assert pair(plain) == pair(wrapped) and pair(plain)
