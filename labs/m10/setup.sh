#!/usr/bin/env bash
# Module 10 setup: build (or confirm) the torch environment in .cache/torchao-0.18.0, fetch Fashion-MNIST at its pinned
# commit (nothing is downloaded when it is already in the cache), check the committed CNN against its pinned sha256 and
# write its weights to m10/supplied/cnn-fp32.npz for the torch environment.
# `bash m10/setup.sh --env-only` builds the torch environment and stops: run it at the start of the module. The first
# build downloads about 600 MB (11 min 35 s on the course connection, almost all of it waiting for the network).
# Safe to run again. Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

uv run python shared/models/get_torch_env.py .cache/torchao-0.18.0 --constraints m10/torch-constraints.txt || exit 2
if [ "${1:-}" = "--env-only" ]; then
  echo "setup: the torch environment is ready"
  exit 0
fi

uv run python shared/data/fashion_mnist.py fetch || exit 2
expected=$(uv run python -c "import json; print(json.load(open('pins.json'))['models']['cnn']['revision'])") || exit 2
actual=$(uv run python -c "import hashlib; print(hashlib.sha256(open('shared/models/cnn-fp32.onnx','rb').read()).hexdigest())") || exit 2
if [ "$expected" != "$actual" ]; then
  echo "setup: shared/models/cnn-fp32.onnx does not match the sha256 in pins.json" >&2
  exit 2
fi
mkdir -p m10/supplied m10/work/runs m10/work/report || exit 2
uv run python shared/models/cnn_weights.py shared/models/cnn-fp32.onnx m10/supplied/cnn-fp32.npz || exit 2
echo "setup: module 10 is ready"
