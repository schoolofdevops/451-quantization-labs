#!/usr/bin/env bash
# Module 5 setup: fetch Fashion-MNIST at its pinned commit (nothing is downloaded when it is already in
# the cache), check the committed CNN against its pinned sha256, and write the calibration sets.
# Add --footwear for the extra set used in the first optional section.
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
mkdir -p m5/starter m5/supplied m5/work || exit 2
uv run python shared/data/fashion_mnist.py calibration m5/supplied "$@" || exit 2
echo "setup: module 5 is ready"
