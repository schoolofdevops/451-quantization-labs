#!/usr/bin/env bash
# Module 13 setup: check the llama.cpp tools, fetch the pinned checkpoint and converter (nothing is downloaded when
# module 8 already did), build the four GGUF files under review (F16, Q8_0, Q4_K_M, Q3_K_M, checked against pins.json),
# and make the work folders. Safe to run again: files that are already right are kept.
# With --brief visual-classifier it instead builds the two INT8 CNN files of module 5 into
# m13/work/briefs/visual-classifier/ and confirms the Fashion-MNIST test split.
# Needs about 2.3 GB of disk for the four GGUF files.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

brief=""
case "${1:-}" in
  "") ;;
  --brief)
    brief="${2:-}"
    if [ "$brief" != "visual-classifier" ]; then
      echo "setup: --brief takes visual-classifier (the other briefs need no setup)" >&2
      exit 2
    fi
    ;;
  *) echo "setup: usage: bash m13/setup.sh [--brief visual-classifier]" >&2; exit 2 ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

size_of() { if [ -f "$1" ]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }

if [ "$brief" = "visual-classifier" ]; then
  out=m13/work/briefs/visual-classifier
  mkdir -p "$out/report" || exit 2
  uv run python shared/data/fashion_mnist.py fetch >/dev/null || { echo "setup: could not get the Fashion-MNIST test split" >&2; exit 2; }
  uv run python shared/data/fashion_mnist.py calibration "$out" >/dev/null || exit 2
  for pair in balanced:static narrow:narrow; do
    built=$(uv run python shared/models/build_cnn_int8.py "$out/calib-${pair%%:*}.npy" "$out/cnn-int8-${pair##*:}.onnx") || {
      echo "setup: could not build cnn-int8-${pair##*:}.onnx" >&2; exit 2; }
    echo "model: cnn-int8-${pair##*:}.onnx  $(size_of "$out/cnn-int8-${pair##*:}.onnx") bytes  sha256 ${built##* }"
  done
  echo "setup: module 13 visual-classifier brief is ready"
  exit 0
fi

for tool in llama-completion llama-server llama-bench llama-cli llama-quantize; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "setup: $tool is not on PATH; install llama.cpp as the Environment page shows, then run this again" >&2
    exit 2
  fi
done

HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
model=.cache/models/qwen2.5-0.5b-instruct/model.safetensors
echo "model: qwen2.5-0.5b-instruct  $(size_of "$model") bytes"
uv run python shared/models/get_converter.py .cache/llama.cpp-v1.2.0 || exit 2
mkdir -p m13/work/replies m13/work/report || exit 2

if ! uv run python shared/models/build_gguf.py m13/work f16 q8_0 q4_k_m q3_k_m; then
  echo "setup: a file differs from the pinned checksum (another processor or llama.cpp build); the lab reads what the file holds, so it goes on" >&2
  uv run python shared/models/build_gguf.py m13/work f16 q8_0 q4_k_m q3_k_m --allow-mismatch || exit 2
fi

for pair in f16:994156608 q8_0:531073568 q4_k_m:397813280 q3_k_m:355471904; do
  f="m13/work/llm-${pair%%:*}.gguf"
  want="${pair##*:}"
  have=$(size_of "$f")
  if [ "$have" != "$want" ]; then
    echo "setup: $f has $have bytes, expected $want; delete it and run this again" >&2
    exit 2
  fi
done
echo "setup: module 13 is ready"
