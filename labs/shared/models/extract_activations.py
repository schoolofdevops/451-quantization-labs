"""Save one linear layer's weight and its inputs on four text sets, so a quantizer can be fitted without the model.

Usage (from the labs folder, with the converter environment's Python):
  .cache/llama.cpp-v1.2.0/.venv/bin/python -I shared/models/extract_activations.py qwen2.5-0.5b-instruct \\
      --layer 12 --linear self_attn.q_proj --wiki .cache/text/wiki.train.raw --out m9/supplied/layer-acts.npz

The model runs once on the CPU in float32 with 4 threads (seed 451). A forward hook on the layer keeps its input at
every token of every text, for four sets (shared/data/calibration.py): invoice calibration, wiki calibration, invoice
tuning and wiki tuning, at most 256 tokens per text. At most 4,096 rows per set are kept (a seeded draw). The file
holds W (the layer's weight), x_invoice, x_wiki, x_tuning_invoice, x_tuning_wiki and `meta`, a JSON string with the
checkpoint revision, the layer, the row counts, the sha256 of each text set and the library versions. When the file
already exists with the same meta, nothing is run or written. Exit codes: 0 done, 2 could not do it.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

LABS = Path(__file__).resolve().parents[2]
ROWS = 4096
MAX_TOKENS = 256
SEED = 451
ARRAYS = {"invoice": "x_invoice", "wiki": "x_wiki", "tuning_invoice": "x_tuning_invoice",
          "tuning_wiki": "x_tuning_wiki"}


def _calibration():
    spec = importlib.util.spec_from_file_location("calibration", LABS / "shared" / "data" / "calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def text_sets(wiki_text):
    """The four text sets: {name: [text, ...]}."""
    c = _calibration()
    return {"invoice": c.invoice_set(128, c.SEEDS["invoice"], with_answer=True),
            "wiki": c.wiki_set(wiki_text, 128, c.SEEDS["wiki"]),
            "tuning_invoice": c.invoice_set(24, c.SEEDS["tuning_invoice"], with_answer=False),
            "tuning_wiki": c.wiki_set(wiki_text, 128, c.SEEDS["tuning_wiki"])}


def set_hash(texts):
    return hashlib.sha256(json.dumps(list(texts), ensure_ascii=False).encode("utf-8")).hexdigest()


def make_meta(revision, layer, rows, text_hashes, versions):
    return json.dumps({"revision": revision, "layer": layer, "rows": rows, "text_sha256": text_hashes,
                       "versions": versions, "max_tokens": MAX_TOKENS, "seed": SEED}, sort_keys=True)


def subsample(a, rng, limit=ROWS):
    """All rows when there are `limit` or fewer, else a seeded draw of `limit` rows (order kept)."""
    if len(a) <= limit:
        return a
    return a[np.sort(rng.choice(len(a), limit, replace=False))]


def main(argv):
    parser = argparse.ArgumentParser(prog="extract_activations.py")
    parser.add_argument("model", help="a model key from pins.json")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--linear", required=True, help="the linear layer inside the block, for example self_attn.q_proj")
    parser.add_argument("--wiki", required=True, help="the WikiText-2 train text")
    parser.add_argument("--out", required=True)
    parser.add_argument("--text-dir", default=None, help="also write the four text sets here, one JSON text per line")
    args = parser.parse_args(argv)
    pins = json.loads((LABS / "pins.json").read_text())
    if args.model not in pins["models"]:
        print(f"extract_activations: no model '{args.model}' in pins.json", file=sys.stderr)
        return 2
    folder = LABS / ".cache" / "models" / args.model
    if not (folder / "model.safetensors").is_file() or not Path(args.wiki).is_file():
        print("extract_activations: the checkpoint or the wiki text is missing; run the module's setup first",
              file=sys.stderr)
        return 2
    sets = text_sets(Path(args.wiki).read_text(encoding="utf-8"))
    if args.text_dir:
        Path(args.text_dir).mkdir(parents=True, exist_ok=True)
        for name, texts in sets.items():
            Path(args.text_dir, f"{name}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in texts))
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    layer_name = f"model.layers.{args.layer}.{args.linear}"
    hashes = {name: set_hash(texts) for name, texts in sets.items()}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__}
    out = Path(args.out)
    if out.is_file():
        with np.load(out) as old:
            kept = json.loads(str(old["meta"])) if "meta" in old.files else {}
        wanted = json.loads(make_meta(pins["models"][args.model]["revision"], layer_name, kept.get("rows", {}),
                                      hashes, versions))
        if all(kept.get(k) == wanted[k] for k in ("revision", "layer", "text_sha256", "versions")):
            print(f"extract: {out} is already in place (same checkpoint, layer, text and versions)")
            _report(out)
            return 0
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
    block = model.model.layers[args.layer]
    linear = dict(block.named_modules())[args.linear]
    grabbed = []
    linear.register_forward_hook(
        lambda m, i, o: grabbed.append(i[0].detach().reshape(-1, i[0].shape[-1]).numpy().copy()))
    rng = np.random.default_rng(SEED)
    arrays = {"W": linear.weight.detach().numpy().astype(np.float32)}
    for name, texts in sets.items():
        grabbed.clear()
        with torch.no_grad():
            for text in texts:
                model(**tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS,
                                  add_special_tokens=False))
        arrays[ARRAYS[name]] = subsample(np.concatenate(grabbed), rng)
    rows = {key: int(a.shape[0]) for key, a in arrays.items() if key != "W"}
    meta = make_meta(pins["models"][args.model]["revision"], layer_name, rows, hashes, versions)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=np.array(meta), **arrays)
    _report(out)
    return 0


def _report(path):
    with np.load(path) as a:
        for key in ("W", "x_invoice", "x_wiki", "x_tuning_invoice", "x_tuning_wiki"):
            print(f"  {key:<17}{a[key].shape[0]:>6} x {a[key].shape[1]}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
