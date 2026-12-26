#!/usr/bin/env bash
# Module 12 setup: check the llama.cpp tools, fetch the pinned checkpoint and converter (nothing is downloaded when an
# earlier module already did), build the Q4_K_M file, build the llm-compressor environment (module 9 may already have),
# rebuild module 7's INT8 CNN, build the FP8 checkpoint, cut two real tensors of layer 12 out of the model, and make the
# work folders. Safe to run again: files that are already right are kept.
# Needs about 2.1 GB of disk beyond the model (the llm-compressor environment is the largest part, about 1.1 GB).
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi
for tool in llama-cli llama-quantize llama-completion; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "setup: $tool is not on PATH; install llama.cpp as the Environment page shows, then run this again" >&2
    exit 2
  fi
done

size_of() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }

HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
model=.cache/models/qwen2.5-0.5b-instruct/model.safetensors
echo "model: qwen2.5-0.5b-instruct  $(size_of "$model") bytes"
uv run python shared/models/get_converter.py .cache/llama.cpp-v1.2.0 || exit 2
mkdir -p m12/work/audit m12/work/report m12/supplied || exit 2

Q4_BYTES=397813280
if [ "$(size_of m12/work/llm-q4_k_m.gguf)" != "$Q4_BYTES" ]; then
  if ! uv run python shared/models/build_gguf.py m12/work q4_k_m; then
    echo "setup: the file differs from the pinned checksum (another processor or llama.cpp build); the lab reads what the file holds, so it goes on" >&2
    uv run python shared/models/build_gguf.py m12/work q4_k_m --allow-mismatch || exit 2
  fi
else
  echo "llm-q4_k_m.gguf  $Q4_BYTES bytes  (already in place)"
fi

bash shared/models/get-llmc.sh || exit 2

uv run python shared/data/fashion_mnist.py fetch >/dev/null || exit 2
uv run python shared/data/fashion_mnist.py calibration m12/supplied >/dev/null || exit 2
built=$(uv run python shared/models/build_cnn_int8.py m12/supplied/calib-narrow.npy m12/supplied/cnn-int8-narrow.onnx) || exit 2
echo "model: cnn-int8-narrow.onnx  $(size_of m12/supplied/cnn-int8-narrow.onnx) bytes  sha256 ${built##* }"

want=$(uv run python -c "import json; print(json.load(open('pins.json'))['models']['qwen2.5-0.5b-instruct']['fp8_dynamic'])") || exit 2
log=m12/work/fp8-build.log
if ! .cache/llmc-0.16.0/.venv/bin/python shared/models/build_fp8_dynamic.py .cache/models/qwen2.5-0.5b-instruct \
    m12/work/qwen2.5-0.5b-fp8-dynamic --expect-sha256 "$want" > "$log" 2>&1; then
  tail -n 5 "$log" >&2
  echo "setup: the FP8 checkpoint could not be built (the full log is $log)" >&2
  exit 2
fi
grep -E "^qwen2.5-0.5b-fp8-dynamic " "$log"
got=$(shasum -a 256 m12/work/qwen2.5-0.5b-fp8-dynamic/model.safetensors | cut -d' ' -f1)
if [ "$got" != "$want" ]; then
  echo "setup: the FP8 checkpoint differs from the pinned sha256 (another processor or library build); the lab reads what the file holds, so it goes on" >&2
fi

uv run python shared/models/extract_layer12.py "$model" m12/supplied/layer12.npz || exit 2
echo "setup: module 12 is ready"
