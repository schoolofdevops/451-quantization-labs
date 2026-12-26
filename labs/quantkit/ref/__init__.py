"""Reference implementations of the functions the learner writes in modules 2 to 4."""

from quantkit.ref.affine import choose_qparams, dequantize, error_report, quantize
from quantkit.ref.granularity import quantize_groups, quantize_tokens, sweep_granularity
from quantkit.ref import methods
from quantkit.ref.integer import accumulate, int_linear, pack_int4, unpack_int4

__all__ = ["accumulate", "choose_qparams", "dequantize", "error_report", "int_linear", "pack_int4", "quantize",
           "quantize_groups", "quantize_tokens", "sweep_granularity", "unpack_int4"]
