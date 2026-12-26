"""Cut one real weight tensor out of a downloaded model, with the codes its INT8 file stores for it.

Usage (from the labs folder):  uv run python shared/models/extract_layer.py <model key> <output.npz> [--activations]

The layer is read from the files that shared/models/fetch.py downloaded into .cache/models/<key>/.
The output holds four arrays:

  weight             the FP32 weights, [out_features, in_features]
  stored_codes       the INT8 codes the quantized file stores for the same weights
  stored_scale       the scale stored beside those codes
  stored_zero_point  the zero point stored beside those codes

With --activations the INT8 file is also run once on one sentence, and six more arrays are saved:

  input              the FP32 values that enter the layer, [tokens, in_features]
  input_codes        the UINT8 codes the runtime made from them
  input_scale        the scale it chose for this input
  input_zero_point   the zero point it chose for this input
  runtime_sums       the INT32 output of the runtime's integer matrix multiply, [tokens, out_features]
  bias               the FP32 bias the file adds afterwards

Nothing is downloaded and nothing is rewritten when the output already exists.
Exit codes: 0 done, 2 could not do it.
"""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

LABS = Path(__file__).resolve().parents[2]

# Which tensor to cut, per model key. The classifier's is the query projection of its first layer.
LAYERS = {
    "classifier": {
        "fp32": "onnx/model.onnx",
        "int8": "onnx/model_int8.onnx",
        "tensor": "onnx::MatMul_737",
        "sentence": "The checkout was quick and the jacket fits perfectly.",
    },
}


def _initializers(path, names):
    found = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(path)).graph.initializer if t.name in names}
    for name in names:
        if name not in found:
            raise KeyError(f"{Path(path).name} has no tensor named {name}")
    return found


def extract(fp32_path, int8_path, tensor):
    """Return the four arrays. An ONNX MatMul weight is stored [in, out], so both are transposed."""
    weight = _initializers(fp32_path, [tensor])[tensor]
    stored = _initializers(int8_path, [f"{tensor}_quantized", f"{tensor}_scale", f"{tensor}_zero_point"])
    return {
        "weight": np.ascontiguousarray(weight.T, dtype=np.float32),
        "stored_codes": np.ascontiguousarray(stored[f"{tensor}_quantized"].T),
        "stored_scale": stored[f"{tensor}_scale"],
        "stored_zero_point": stored[f"{tensor}_zero_point"],
    }


def activations(int8_path, tensor, feeds):
    """Run the INT8 file once on `feeds` and return what its integer matrix multiply saw and produced.

    The file computes the layer as DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul -> Add. The
    tensors between those nodes are added to the graph's outputs so that the runtime hands them back.
    """
    import onnxruntime as ort

    model = onnx.load(str(int8_path))
    nodes = list(model.graph.node)
    initializers = {t.name: t for t in model.graph.initializer}
    matmul = next((n for n in nodes if n.op_type == "MatMulInteger" and f"{tensor}_quantized" in n.input), None)
    if matmul is None:
        raise KeyError(f"{Path(int8_path).name} has no MatMulInteger node that uses {tensor}_quantized")
    quantizer = next((n for n in nodes if n.op_type == "DynamicQuantizeLinear" and matmul.input[0] in n.output),
                     None)
    if quantizer is None:
        raise KeyError(f"the input of {matmul.name} is not produced by a DynamicQuantizeLinear node")
    bias, current = None, matmul.output[0]
    for _ in range(4):                                     # Cast, Mul, Add follow the integer multiply
        user = next((n for n in nodes if current in n.input), None)
        if user is None:
            break
        if user.op_type == "Add":
            bias = next((numpy_helper.to_array(initializers[i]) for i in user.input if i in initializers), None)
            break
        current = user.output[0]
    if bias is None:
        raise KeyError(f"no bias is added after {matmul.name}")
    wanted = [quantizer.input[0], *quantizer.output, matmul.output[0]]
    for name in wanted:
        model.graph.output.append(onnx.ValueInfoProto(name=name))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x, codes, scale, zero_point, sums = session.run(wanted, feeds)
    return {
        "input": np.ascontiguousarray(x.reshape(-1, x.shape[-1]), dtype=np.float32),
        "input_codes": np.ascontiguousarray(codes.reshape(-1, codes.shape[-1])),
        "input_scale": scale,
        "input_zero_point": zero_point,
        "runtime_sums": np.ascontiguousarray(sums.reshape(-1, sums.shape[-1])),
        "bias": np.asarray(bias, dtype=np.float32),
    }


def _sentence_feeds(cache, sentence):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(cache / "tokenizer.json")).compile()
    ids = np.array([list(tokenizer.encode(sentence).ids)], dtype=np.int64)
    return {"input_ids": ids, "attention_mask": np.ones_like(ids)}


def write(fp32_path, int8_path, tensor, output, feeds=None):
    """Write the layer to `output`, with one input and the runtime's sums when `feeds` is given.

    Return False when the file was already there with everything that was asked for.
    """
    output = Path(output)
    if output.is_file():
        with np.load(output) as saved:
            if feeds is None or "runtime_sums" in saved.files:
                return False
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = extract(fp32_path, int8_path, tensor)
    if feeds is not None:
        arrays.update(activations(int8_path, tensor, feeds))
    np.savez(output, **arrays)
    return True


def main(argv):
    with_activations = "--activations" in argv
    argv = [a for a in argv if a != "--activations"]
    if len(argv) != 2:
        print("usage: extract_layer.py <model key> <output.npz> [--activations]", file=sys.stderr)
        return 2
    key, output = argv[0], Path(argv[1])
    if key not in LAYERS:
        print(f"extract: no layer is defined for '{key}' (known: {', '.join(sorted(LAYERS))})", file=sys.stderr)
        return 2
    layer = LAYERS[key]
    cache = LABS / ".cache" / "models" / key
    try:
        feeds = _sentence_feeds(cache, layer["sentence"]) if with_activations else None
        made = write(cache / layer["fp32"], cache / layer["int8"], layer["tensor"], output, feeds=feeds)
    except Exception as e:  # a model file that is missing or incomplete, a tensor that is not there
        print(f"extract: could not read the layer: {e}", file=sys.stderr)
        return 2
    with np.load(output) as saved:
        rows, columns = saved["weight"].shape
        inputs = f", {saved['input'].shape[0]} x {saved['input'].shape[1]} inputs" if with_activations else ""
    print(f"{'wrote' if made else 'ready'}  {output}  {rows} x {columns} weights{inputs}, "
          f"{output.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
