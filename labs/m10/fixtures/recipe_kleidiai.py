"""The quantization-aware training recipe for module 10: what to fake-quantize, and what to deploy.

Three functions carry the whole method. `run_arms.py` calls them for arm A (post-training quantization), arm B (fine-tune,
then post-training quantization) and arm C (quantization-aware training).
"""

import torch
from torchao.quantization import Int8DynamicActivationIntxWeightConfig
from torchao.quantization.granularity import PerAxis
from torchao.quantization.qat import IntxFakeQuantizeConfig
from torchao.quantization.quantize_.workflows import IntxPackingFormat

# Fixed before the first run; never tuned on test results.
SETTINGS = {"updates": 469, "batch": 128, "lr": 1e-4, "optimizer": "adam", "threads": 4}


def weight_config(bits):
    """How training pretends to quantize a weight: `bits` bits, one scale per output channel."""
    return IntxFakeQuantizeConfig(getattr(torch, f"int{bits}"), PerAxis(0))


def activation_config():
    """How training pretends to quantize an activation: 8 bits, one scale per input row, worked out on the fly."""
    return IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)


def deploy_config(bits):
    """What a converted layer really stores: the same weight grid, and int8 activations quantized on the fly."""
    return Int8DynamicActivationIntxWeightConfig(
        weight_dtype=getattr(torch, f"int{bits}"),
        weight_granularity=PerAxis(0),
        intx_packing_format=IntxPackingFormat("opaque_aten_kleidiai"),
    )
