"""The quantization-aware training recipe for module 10: what to fake-quantize, and what to deploy.

Write the three function bodies below. `run_arms.py` calls them for arm A (post-training quantization), arm B (fine-tune,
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
    """How training pretends to quantize a weight: `bits` bits, one scale per output channel.

    Return an IntxFakeQuantizeConfig. The dtype is torch.int2, torch.int3 or torch.int4: getattr(torch, f"int{bits}").
    The granularity PerAxis(0) means one scale for each row (output channel) of the weight.
    """
    raise NotImplementedError("write weight_config")


def activation_config():
    """How training pretends to quantize an activation: 8 bits, one scale per input row, worked out on the fly.

    Return an IntxFakeQuantizeConfig with dtype torch.int8, granularity "per_token" and is_symmetric=False.
    """
    raise NotImplementedError("write activation_config")


def deploy_config(bits):
    """What a converted layer really stores: the same weight grid, and int8 activations quantized on the fly.

    Return an Int8DynamicActivationIntxWeightConfig with weight_dtype getattr(torch, f"int{bits}"), weight_granularity
    PerAxis(0) and intx_packing_format IntxPackingFormat("unpacked_to_int8").
    """
    raise NotImplementedError("write deploy_config")
