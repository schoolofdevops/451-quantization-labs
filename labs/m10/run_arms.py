"""Run the matched arms for one weight width inside the torch environment. Called by `qk arms run`; not run by hand.

  A  post-training quantization (PTQ) of the pretrained network, no training
  B  float fine-tune, then PTQ                       (written as float-ft before PTQ, ftptq after)
  C  fake-quantized fine-tune (QAT prepare), then convert
  float  the pretrained network, unquantized

B and C get the same start weights, the same batches in the same order, the same number of updates and the same
optimizer. Every quantized arm is converted before it predicts. Each run folder gets `run.json` (schema run/1) and
`pred.npy` (one predicted class per test image). The test labels are never read here.
Exit codes: 0 done, 2 could not do it (a recipe or conversion error prints `convert failed: ...`).
"""

import argparse
import copy
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import logging
import warnings

sys.dont_write_bytecode = True                    # importing the recipe must not leave a __pycache__ in a run folder

logging.disable(logging.WARNING)                  # torch and torchao print version warnings that teach nothing here
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torchao.quantization import quantize_
from torchao.quantization.qat import FakeQuantizedLinear, QATConfig

import torch_common as common


def is_linear(module, name):
    return isinstance(module, nn.Linear)


def is_fake(module, name):
    return isinstance(module, FakeQuantizedLinear)


def batch_order(seed, count):
    return torch.randperm(count, generator=torch.Generator().manual_seed(seed))


def finetune(model, order, images, labels, settings):
    """`updates` Adam steps of `batch` images, walking through `order` and wrapping at the end. Returns (seconds, examples)."""
    batch, count = settings["batch"], len(images)
    optimizer = torch.optim.Adam(model.parameters(), settings["lr"])
    model.train()
    seen = 0
    started = time.perf_counter()
    for step in range(settings["updates"]):
        start = (step * batch) % count
        index = order[start:start + batch]
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(images[index]), labels[index]).backward()
        optimizer.step()
        seen += len(index)
    return time.perf_counter() - started, seen


def run_record(arm, seed, bits, settings, **fields):
    record = {
        "schema": "run/1", "arm": arm, "seed": seed,
        "bits": bits if arm in ("ptq", "ftptq", "qat") else None,
        "granularity": "per-axis-0" if arm in ("ptq", "ftptq", "qat") else None,
        "act_bits": 8 if arm in ("ptq", "ftptq", "qat") else None,
        "updates": 0, "examples": 0, "batch": settings["batch"], "lr": settings["lr"],
        "optimizer": settings["optimizer"], "threads": settings["threads"], "data_order_sha256": None,
        "train_wall_s": None, "state": "float", "packing_format": None, "prepared_layers": [],
        "prediction_count": 10000, "runtime": common.versions(),
    }
    record.update(fields)
    return record


def write_run(parent, name, record, pred, model=None, recipe=None):
    folder = parent / name
    folder.mkdir(parents=True)
    np.save(folder / "pred.npy", pred)
    (folder / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    if model is not None:
        torch.save(model.state_dict(), folder / "model.pt")      # torch.save(model) fails on converted models
    if recipe is not None:
        shutil.copy(recipe, folder / "recipe.py")                 # `qk arms speed` rebuilds the converted model from it


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--bits", type=int, required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path(args.out).resolve()
    try:
        recipe = common.load_recipe(args.recipe)
        settings = dict(recipe.SETTINGS)
        torch.set_num_threads(settings["threads"])
        base = common.pretrained()
        images, labels = common.train_images()
        test, test_sha = common.test_images()
        start_sha = common.state_sha256(base)
        shared = dict(start_weights_sha256=start_sha, test_images_sha256=test_sha)
        bits = args.bits
        print(f"recipe: {args.recipe}")
        print(f"settings: {settings['updates']} updates of batch {settings['batch']}, {settings['optimizer']} "
              f"lr {settings['lr']:g}, {settings['threads']} threads")
        print(f"start weights sha256 {start_sha[:12]}  (the same for every arm)")
        print(f"{bits}-bit weights, one scale per output channel, on the linear layers; int8 activations, one scale per row")
        deploy = recipe.deploy_config(bits)
        packing = deploy.intx_packing_format.value
        temp = out.parent / f".tmp-{out.name}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir(parents=True)

        float_model = copy.deepcopy(base).eval()
        write_run(temp, "float", run_record("float", None, bits, settings, trained_weights_sha256=start_sha, **shared),
                  common.predict(float_model, test), float_model)
        ptq_model = copy.deepcopy(base)
        quantize_(ptq_model, deploy, filter_fn=is_linear)
        write_run(temp, "ptq", run_record("ptq", None, bits, settings, trained_weights_sha256=start_sha, state="converted",
                                          packing_format=packing, **shared), common.predict(ptq_model, test))
        print("A  post-training quantization of the pretrained network: done")

        for seed in seeds:
            order = batch_order(seed, len(images))
            order_sha = hashlib.sha256(order.numpy().tobytes()).hexdigest()
            # B: ordinary float fine-tune, then PTQ
            model_b = copy.deepcopy(base)
            wall_b, seen = finetune(model_b, order, images, labels, settings)
            trained_sha = common.state_sha256(model_b)
            order_fields = dict(updates=settings["updates"], examples=seen, data_order_sha256=order_sha,
                                train_wall_s=wall_b, trained_weights_sha256=trained_sha, **shared)
            write_run(temp, f"float-ft-seed{seed}", run_record("float-ft", seed, bits, settings, **order_fields),
                      common.predict(model_b, test))
            quantize_(model_b, deploy, filter_fn=is_linear)
            write_run(temp, f"ftptq-seed{seed}", run_record("ftptq", seed, bits, settings, state="converted",
                                                            packing_format=packing, **order_fields),
                      common.predict(model_b, test))
            # C: fake-quantized fine-tune, then convert
            model_c = copy.deepcopy(base)
            quantize_(model_c, QATConfig(activation_config=recipe.activation_config(),
                                         weight_config=recipe.weight_config(bits), step="prepare"), filter_fn=is_linear)
            prepared = [[i, type(layer).__name__] for i, layer in enumerate(model_c) if isinstance(layer, FakeQuantizedLinear)]
            wall_c, seen_c = finetune(model_c, order, images, labels, settings)
            trained_c = common.state_sha256(model_c)
            quantize_(model_c, QATConfig(deploy, step="convert"), filter_fn=is_fake)
            fields_c = dict(order_fields, train_wall_s=wall_c, trained_weights_sha256=trained_c, examples=seen_c)
            write_run(temp, f"qat-seed{seed}", run_record("qat", seed, bits, settings, state="converted",
                                                          packing_format=packing, prepared_layers=prepared, **fields_c),
                      common.predict(model_c, test), model_c if seed == seeds[0] else None,
                      args.recipe if seed == seeds[0] else None)
            if seed == seeds[0]:
                print("prepared layers: " + ", ".join(f"{i} {name}" for i, name in prepared)
                      + " (the convolutions at 0 and 3 stay float)")
            print(f"seed {seed}: batches sha256 {order_sha[:12]} shared by B and C; {settings['updates']} updates, "
                  f"{seen} examples")
            print(f"        float fine-tune {wall_b:.1f} s, fake-quantized fine-tune {wall_c:.1f} s "
                  f"({wall_c / wall_b:.2f} times); trained weights sha256 {trained_sha[:12]} (float), "
                  f"{trained_c[:12]} (fake-quantized)")
    except NotImplementedError as e:
        print(f"the recipe is not finished: {e}")
        shutil.rmtree(out.parent / f".tmp-{out.name}", ignore_errors=True)
        return 2
    except Exception as e:
        print(f"convert failed: {type(e).__name__}: {e}")
        shutil.rmtree(out.parent / f".tmp-{out.name}", ignore_errors=True)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    for folder in sorted(temp.iterdir()):
        shutil.rmtree(out / folder.name, ignore_errors=True)
        folder.rename(out / folder.name)
    shutil.rmtree(temp, ignore_errors=True)
    shown = out.relative_to(common.LABS) if common.LABS in out.parents else out
    print(f"predictions written for {len(test)} test images in each of {2 + 3 * len(seeds)} runs: {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
