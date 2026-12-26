"""Turn a compressed 4-bit checkpoint into a dense one that holds only the 4-bit values, so module 8's converter reads it.

Usage (from the labs folder, with the llm-compressor environment's Python):
  .cache/llmc-0.16.0/.venv/bin/python -I m9/export_dense.py m9/work/gptq-inv32 m9/work/gptq-dense

Each weight is rebuilt as scale x code, in float32 (the packed codes are unpacked and multiplied by their group's scale),
the scale and shape tensors are dropped, and the pinned checkpoint's own config and tokenizer files are copied beside the
weights. The result scores the quality of the 4-bit values with module 8's scorer. It does not measure the packed file's
speed or memory: the runtime reads ordinary dense weights from it. Exit codes: 0 done, 2 could not do it.
"""

import shutil
import sys
import tempfile
from pathlib import Path

LABS = Path(__file__).resolve().parents[1]
DROP = ("weight_scale", "weight_zero_point", "weight_g_idx", "weight_shape")


def main(argv):
    if len(argv) != 2:
        print("usage: export_dense.py <compressed checkpoint folder> <dense output folder>", file=sys.stderr)
        return 2
    source, target = Path(argv[0]), Path(argv[1])
    original = LABS / ".cache" / "models" / "qwen2.5-0.5b-instruct"
    if not (source / "model.safetensors").is_file() or not original.is_dir():
        print("export_dense: the compressed checkpoint or the pinned checkpoint is missing", file=sys.stderr)
        return 2
    import torch
    from compressed_tensors.compressors import ModelCompressor
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
    ModelCompressor.from_pretrained_model(model).decompress_model(model)
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        model.save_pretrained(tmp, save_compressed=False)
        kept = {}
        with safe_open(Path(tmp) / "model.safetensors", "pt") as f:
            for key in f.keys():
                if not key.endswith(DROP):
                    kept[key] = f.get_tensor(key).contiguous()
    save_file(kept, target / "model.safetensors", metadata={"format": "pt"})
    for item in original.iterdir():
        if item.is_file() and item.name != "model.safetensors":
            shutil.copy(item, target)
    print(f"dense checkpoint: {len(kept)} tensors written to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
