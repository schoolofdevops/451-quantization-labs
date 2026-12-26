from quantkit.measure.size import estimate_weight_bytes, file_bytes, onnx_tensor_bytes


def test_estimate_is_parameters_times_bits_over_eight():
    assert estimate_weight_bytes(1000, 32) == 4000
    assert estimate_weight_bytes(1000, 8) == 1000


def test_estimate_rounds_a_partial_byte_up():
    assert estimate_weight_bytes(3, 4) == 2


def test_file_bytes_is_the_size_on_disk(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"x" * 1234)
    assert file_bytes(p) == 1234


def test_onnx_tensor_bytes_groups_by_dtype(tiny_onnx):
    by = onnx_tensor_bytes(tiny_onnx)
    assert by["FLOAT"] == {"tensors": 1, "elements": 12, "bytes": 48}
    assert by["INT8"] == {"tensors": 1, "elements": 5, "bytes": 5}
