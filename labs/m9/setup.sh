#!/usr/bin/env bash
# Module 9 setup: fetch (or confirm) the pinned checkpoint, the pinned converter environment and the WikiText-2 train
# text, then run the model once and save one layer's weight and its inputs on four text sets to
# m9/supplied/layer-acts.npz. With --down-proj it also saves layer 12's mlp.down_proj (optional section 1).
# Safe to run again: a second run downloads and writes nothing that is already correct.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2

down=0
[ "${1:-}" = "--down-proj" ] && down=1

if ! command -v uv >/dev/null 2>&1; then
  echo "setup: uv is not installed; see the Environment page" >&2
  exit 2
fi

HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
model=.cache/models/qwen2.5-0.5b-instruct/model.safetensors
bytes=$(wc -c < "$model" | tr -d ' ')
sha=$(uv run python -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$model") || exit 2
echo "model: qwen2.5-0.5b-instruct  ${bytes} bytes  sha256 ${sha:0:12}"

uv run python shared/models/get_converter.py .cache/llama.cpp-v1.2.0 || exit 2
uv run python shared/data/get_wikitext.py wiki.train.raw || exit 2

mkdir -p m9/supplied m9/work/report || exit 2
python=.cache/llama.cpp-v1.2.0/.venv/bin/python
echo "layer 12 self_attn.q_proj:"
HF_HUB_OFFLINE=1 "$python" -I shared/models/extract_activations.py qwen2.5-0.5b-instruct --layer 12 \
  --linear self_attn.q_proj --wiki .cache/text/wiki.train.raw --out m9/supplied/layer-acts.npz \
  --text-dir m9/supplied/text 2>/dev/null || { echo "setup: could not extract layer 12 q_proj" >&2; exit 2; }
if [ "$down" = 1 ]; then
  echo "layer 12 mlp.down_proj:"
  HF_HUB_OFFLINE=1 "$python" -I shared/models/extract_activations.py qwen2.5-0.5b-instruct --layer 12 \
    --linear mlp.down_proj --wiki .cache/text/wiki.train.raw --out m9/supplied/layer-acts-down.npz 2>/dev/null \
    || { echo "setup: could not extract layer 12 down_proj" >&2; exit 2; }
fi
echo "setup: module 9 is ready"
