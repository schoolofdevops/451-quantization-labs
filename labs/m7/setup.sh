#!/usr/bin/env bash
# Module 7 setup: fetch Fashion-MNIST at its pinned commit (nothing is downloaded when it is already in the
# cache), check the committed CNN against its pinned sha256, write the calibration sets and the tuning set,
# and rebuild the regressed INT8 file (calibrated on the dark images) with module 5's recipe.
# Safe to run again. Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

uv run python shared/data/fashion_mnist.py fetch || exit 2
expected=$(uv run python -c "import json; print(json.load(open('pins.json'))['models']['cnn']['revision'])") || exit 2
actual=$(uv run python -c "import hashlib; print(hashlib.sha256(open('shared/models/cnn-fp32.onnx','rb').read()).hexdigest())") || exit 2
if [ "$expected" != "$actual" ]; then
  echo "setup: shared/models/cnn-fp32.onnx does not match the sha256 in pins.json" >&2
  exit 2
fi
echo "model: cnn-fp32.onnx  sha256 ${actual:0:12}  matches pins.json"
mkdir -p m7/supplied m7/work || exit 2
uv run python shared/data/fashion_mnist.py calibration m7/supplied || exit 2
uv run python shared/data/fashion_mnist.py tuning m7/supplied || exit 2
built=$(uv run python shared/models/build_cnn_int8.py m7/supplied/calib-narrow.npy m7/supplied/cnn-int8-narrow.onnx) || exit 2
size=$(wc -c < m7/supplied/cnn-int8-narrow.onnx | tr -d ' ')
echo "model: cnn-int8-narrow.onnx  ${size} bytes  sha256 ${built##* }"
echo "setup: module 7 is ready"
