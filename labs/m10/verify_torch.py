"""Torch-side assertions for module 10's checks. Run by verify.py with the torch environment's Python; not a lab step.

Usage:  python -I m10/verify_torch.py recipe
"""

import logging
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")

import torch.nn as nn
from torchao.quantization import quantize_
from torchao.quantization.qat import FakeQuantizedLinear, QATConfig

import torch_common as common


def recipe():
    """The solution recipe, prepared on the CNN: layers 7 and 9 become FakeQuantizedLinear, the convolutions do not change."""
    module = common.load_recipe(Path(__file__).resolve().parent / "solution" / "recipe.py")
    model = common.pretrained()
    quantize_(model, QATConfig(activation_config=module.activation_config(), weight_config=module.weight_config(2),
                               step="prepare"), filter_fn=lambda m, name: isinstance(m, nn.Linear))
    kinds = {i: type(layer).__name__ for i, layer in enumerate(model)}
    for index in (7, 9):
        if kinds[index] != "FakeQuantizedLinear":
            print(f"FAIL recipe: layer {index} is {kinds[index]}, expected FakeQuantizedLinear")
            return 1
    for index in (0, 3):
        if kinds[index] != "Conv2d":
            print(f"FAIL recipe: layer {index} is {kinds[index]}, expected Conv2d (torchao's QAT replaces only linear layers)")
            return 1
    print("ok recipe  layers 7 and 9 are FakeQuantizedLinear; the convolutions at 0 and 3 are unchanged")
    return 0


if __name__ == "__main__":
    sys.exit({"recipe": recipe}[sys.argv[1]]())
