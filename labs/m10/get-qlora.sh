#!/usr/bin/env bash
# Optional section 1: build the QLoRA environment in .cache/qlora-0.51.0/.venv (torch 2.15.0, bitsandbytes, PEFT and
# transformers; it cannot share the QAT environment, which needs torch 2.16.0), make sure the course LLM checkpoint is in
# .cache/models, and save layer 12 self_attn.q_proj (3.2 MB) to m10/supplied/q_proj-l12.npz.
# On Linux the PyTorch CPU wheel index is added, as for the other torch environments. Safe to run again.
# Exit codes: 0 ready, 2 could not set up.
set -u
cd "$(dirname "$0")/.." || exit 2
if ! command -v uv >/dev/null 2>&1; then
  echo "get-qlora: uv is not installed; see the Environment page" >&2
  exit 2
fi
uv run python shared/models/get_torch_env.py .cache/qlora-0.51.0 --constraints m10/qlora-constraints.txt || exit 2
HF_HUB_VERBOSITY=error uv run python shared/models/fetch.py qwen2.5-0.5b-instruct >/dev/null || exit 2
mkdir -p m10/supplied || exit 2
.cache/qlora-0.51.0/.venv/bin/python -I m10/extract_qproj.py .cache/models/qwen2.5-0.5b-instruct m10/supplied/q_proj-l12.npz || exit 2
echo "get-qlora: optional section 1 is ready"
