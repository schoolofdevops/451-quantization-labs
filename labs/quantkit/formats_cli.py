"""`qk ref grid` and `qk ref formats`: the value grids of the narrow formats, and one tensor quantized to every format."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from quantkit.pins import KitError, find_labs_root
from quantkit.ref import formats as fmt
from quantkit.ref import nf4 as nf4_ref
from quantkit.ref.verify import load_module
from quantkit.results import append_record, make_record

COMPARE_ORDER = ("e4m3", "e5m2", "e2m1")
NAMES = {"e2m1": "E2M1", "e4m3": "E4M3", "e5m2": "E5M2"}
SPECIAL_TEXT = {"e2m1": "none (no Inf, no NaN)", "e4m3": "NaN at 0x7F and 0xFF, no Inf",
                "e5m2": "Inf at 0x7C and 0xFC, NaN at 6 codes"}


def _num(x):
    return f"{x:.6g}"


def _call(source, function, *args):
    """Call a function of the learner's file; an exception there is a setup problem, not a crash."""
    try:
        return function(*args)
    except NotImplementedError:
        raise KitError(f"{source}: {function.__name__} is not written yet")
    except Exception as e:
        raise KitError(f"{source}: {function.__name__} raised {type(e).__name__}: {e}")


def _impl(path, names):
    module = load_module(path)
    missing = [n for n in names if not callable(getattr(module, n, None))]
    if missing:
        raise KitError(f"{path} has no function named {', '.join(missing)}")
    return module


def compare_decoder(path):
    """(codes agreed, total, first difference text or None) for the learner's `decode` on every code."""
    module = _impl(path, ["decode"])
    agreed = total = 0
    for name in COMPARE_ORDER:
        exp_bits, man_bits, bias = fmt.FORMATS[name]
        for code in range(1 << (1 + exp_bits + man_bits)):
            total += 1
            want = fmt.decode(code, exp_bits, man_bits, bias)
            got = _call(path, module.decode, code, exp_bits, man_bits, bias)
            if got == want or (isinstance(got, float) and math.isnan(got) and math.isnan(want)):
                agreed += 1
                continue
            kind = "subnormal" if (code >> man_bits) & ((1 << exp_bits) - 1) == 0 else "normal"
            return agreed, total, (f"{name} code 0x{code:02X} ({kind}): yours {_num(got)}, reference {_num(want)}")
    return agreed, total, None


def cmd_ref_grid(args):
    book = nf4_ref.codebook()
    rows = []
    for label, values, special, maximum in (
            ("INT4", fmt.int4_values(), "none", 7.0),
            ("NF4", book, "none", 1.0),
            ("FP4 E2M1", fmt.minifloat_values("e2m1"), SPECIAL_TEXT["e2m1"], 6.0),
            ("FP8 E4M3", fmt.minifloat_values("e4m3"), SPECIAL_TEXT["e4m3"], 448.0),
            ("FP8 E5M2", fmt.minifloat_values("e5m2"), SPECIAL_TEXT["e5m2"], 57344.0)):
        finite = np.unique(values[np.isfinite(values)])
        positive = finite[finite > 0]
        gaps = np.diff(finite)
        rows.append((label, len(values), len(finite), maximum, positive.min(), special, gaps.max()))
    print(f"{'format':<10}{'codes':>6}{'finite':>8}{'max':>9}{'smallest >0':>14}{'largest gap':>13}   special values")
    for label, codes, finite, maximum, smallest, special, gap in rows:
        print(f"{label:<10}{codes:>6}{finite:>8}{_num(maximum):>9}{_num(smallest):>14}{_num(gap):>13}   {special}")
    print()
    print("step at the top of the range, as a share of the value below it:  "
          + "  ".join(f"{NAMES[n]} {fmt.relative_step_at_top(n):.3f}" for n in ("e4m3", "e5m2", "e2m1")))
    e2 = fmt.minifloat_values("e2m1")
    print("E2M1 values:  " + ", ".join(_num(v) for v in sorted(set(np.abs(e2)))) + "  and their negatives")
    print()
    print("casting a number outside the range (non-saturating is what ml_dtypes does; saturating is what ONNX Runtime's Cast does):")
    for value, name in ((500.0, "e4m3"), (70000.0, "e5m2")):
        loose = fmt.round_to(name, value, saturate=False)
        tight = fmt.round_to(name, value, saturate=True)
        print(f"  {_num(value)} to {NAMES[name]}:  non-saturating {_num(float(loose))}   saturating {_num(float(tight))}")
    if args.impl:
        agreed, total, first = compare_decoder(args.impl)
        if first:
            print(f"your decoder differs from the reference: first at {first}")
            print("hint: exponent field 0 is subnormal: no leading 1, and the exponent is 1 - bias")
            return 1
        print(f"your decoder agrees on {agreed} of {total} codes")
    return 0


# ---- qk ref formats ------------------------------------------------------------------------------------------------

def _blocks_of(w, size):
    return np.asarray(w, dtype=np.float64).reshape(-1, size)


def _check_rules(path, module, w):
    """Compare the learner's two scale rules with the reference block by block. Returns (lines, ok)."""
    lines, ok = [], True
    flat = np.asarray(w, dtype=np.float32)
    amax32 = np.abs(_blocks_of(flat, 32)).max(axis=1)
    want = fmt.mx_scale_exponent(amax32)
    got = np.asarray(_call(path, module.mx_scale_exponent, amax32), dtype=np.float64)
    if got.shape != want.shape:
        raise KitError(f"{path}: mx_scale_exponent returned shape {got.shape}, expected {want.shape}")
    bad = np.flatnonzero(got != want)
    if bad.size:
        i = int(bad[0])
        lines.append(f"your mx_scale_exponent differs: first differing block {i} (largest value {amax32[i]:.6g}): "
                     f"yours {_num(got[i])}, reference {_num(want[i])}")
        ok = False
    else:
        lines.append(f"your mx_scale_exponent agrees on {len(want)} of {len(want)} blocks")
    amax16 = np.abs(_blocks_of(flat, 16)).max(axis=1)
    tensor_amax = float(np.abs(flat).max())
    s_enc, block = fmt.nvfp4_scales(amax16, tensor_amax)
    result = _call(path, module.nvfp4_scales, amax16, tensor_amax)
    try:
        your_enc, your_block = result
        your_block = np.asarray(your_block, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise KitError(f"{path}: nvfp4_scales must return (s_enc, block_scale)")
    if not np.isclose(float(your_enc), float(s_enc), rtol=1e-6) or your_block.shape != block.shape:
        lines.append(f"your nvfp4_scales differs: s_enc yours {_num(float(your_enc))}, reference {_num(float(s_enc))}")
        ok = False
    else:
        bad = np.flatnonzero(~np.isclose(your_block, block, rtol=1e-6, atol=0))
        if bad.size:
            i = int(bad[0])
            lines.append(f"your nvfp4_scales differs: first differing block {i}: yours {_num(your_block[i])}, "
                         f"reference {_num(float(block[i]))}")
            ok = False
        else:
            lines.append(f"your nvfp4_scales agrees on {len(block)} of {len(block)} blocks")
    return lines, ok


def _decode_checkpoint(path, impl_path, module, original, name):
    """Decode the two stored 4-bit tensors with the kit's and the learner's tables. Returns (lines, rows, ok)."""
    with np.load(path) as found:
        data = {k: found[k] for k in found.files}
    for key in ("nvfp4_weight_packed", "nvfp4_weight_scale", "nvfp4_weight_global_scale", "mxfp4_weight_packed",
                "mxfp4_weight_scale"):
        if key not in data:
            raise KitError(f"{Path(path).name} has no array '{key}' (it has: {', '.join(sorted(data))})")
    kit = {"nvfp4": fmt.decode_nvfp4(data["nvfp4_weight_packed"], data["nvfp4_weight_scale"],
                                     data["nvfp4_weight_global_scale"]),
           "mxfp4": fmt.decode_mxfp4(data["mxfp4_weight_packed"], data["mxfp4_weight_scale"])}
    mine = kit
    ok = True
    lines = []
    if module is not None:
        e2 = np.asarray(_call(impl_path, module.values, "e2m1"), dtype=np.float64)
        e4 = np.asarray(_call(impl_path, module.values, "e4m3"), dtype=np.float64)
        mine = {"nvfp4": fmt.decode_nvfp4(data["nvfp4_weight_packed"], data["nvfp4_weight_scale"],
                                          data["nvfp4_weight_global_scale"], e2m1=e2, e4m3=e4),
                "mxfp4": fmt.decode_mxfp4(data["mxfp4_weight_packed"], data["mxfp4_weight_scale"], e2m1=e2)}
        for label in ("nvfp4", "mxfp4"):
            difference = float(np.nanmax(np.abs(mine[label] - kit[label])))
            if not difference <= 1e-5:
                lines.append(f"your decode of {label} differs from the kit's by up to {difference:.3g}: check the "
                             "E2M1 and E4M3 tables your decode builds")
                ok = False
        if ok:
            lines.append("your decode agrees with the kit's on both checkpoint tensors (within 1e-5 per element)")
    rows = []
    for label in ("nvfp4", "mxfp4"):
        decoded = mine[label]
        if decoded.shape != original.shape:
            raise KitError(f"the {label} checkpoint tensor is {list(decoded.shape)} but {name} is {list(original.shape)}")
        mse = float(np.mean((decoded - original.astype(np.float64)) ** 2))
        sqnr = float(10 * np.log10(np.mean(original.astype(np.float64) ** 2) / mse))
        rows.append((label, mse, sqnr))
        lines.append(f"  {label:<7} decoded from the checkpoint: MSE {mse:.4e}  SQNR {sqnr:.2f} dB")
    lines.append("the checkpoint's scales were chosen by the tool's MSE observer, not by the absmax rule above, so "
                 "its error differs from the table's nvfp4 and mxfp4 rows")
    return lines, rows, ok


def cmd_ref_formats(args):
    from quantkit.cli import _manifest_digest, _work
    root = find_labs_root()
    digest = _manifest_digest(root, args.module)
    path = Path(args.tensor_file)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as found:
        for key in args.key:
            if key not in found.files:
                raise KitError(f"{path.name} has no array '{key}' (it has: {', '.join(sorted(found.files))})")
        tensors = {key: np.asarray(found[key], dtype=np.float32) for key in args.key}
    module = _impl(args.impl, ["mx_scale_exponent", "nvfp4_scales"]) if args.impl else None
    records, ok = [], True
    for key, w in tensors.items():
        if w.size % 64:
            raise KitError(f"{path.name}[{key}]: {w.size} values do not divide into blocks of 64")
        name = f"layer12.{key}"
        print(f"{path.name}[{key}]  {w.shape[0]} x {w.shape[1]}  ({w.size} values), std {w.std():.5f}, "
              f"largest {np.abs(w).max():.5f}")
        if module is not None:
            lines, agreed = _check_rules(args.impl, module, w)
            print("\n".join(lines))
            ok = ok and agreed
        print(f"  {'format':<18}{'block':>7}  {'scale':<34}{'bits/value':>11}{'MSE':>12}{'SQNR dB':>9}{'max abs err':>12}")
        wd = w.astype(np.float64)
        for label in fmt.LABELS:
            wq, bits = fmt.quantize(w, label,
                                    mx_scale_exponent=module.mx_scale_exponent if module else None,
                                    nvfp4_scales=module.nvfp4_scales if module else None)
            mse = float(np.mean((wq - wd) ** 2))
            sqnr = float(10 * np.log10(np.mean(wd ** 2) / mse))
            worst = float(np.abs(wq - wd).max())
            extra = ""
            if label == "mxfp4":
                amax = np.abs(_blocks_of(w, 32)).max(axis=1, keepdims=True)
                scale = 2.0 ** np.clip(np.asarray(fmt.mx_scale_exponent(amax), dtype=np.float64), -127, 127)
                extra = f"   {100 * float(np.mean(np.abs(_blocks_of(w, 32) / scale) > 6)):.2f} percent of values clamp at 6"
            print(f"  {label:<18}{fmt.block_of(label, w.size):>7}  {fmt.scale_type(label):<34}{bits:>11.4f}{mse:>12.4e}"
                  f"{sqnr:>9.2f}{worst:>12.5f}{extra}")
            note = f"{fmt.scale_type(label)}; block {fmt.block_of(label, w.size)}; fake quantization in NumPy"
            slice_ = f"weight:{key}/block:{fmt.block_of(label, w.size)}"
            for metric, value, unit in (("weight_mse", mse, "mse"), ("sqnr_db", sqnr, "dB"), ("bits_per_weight", bits, "bits")):
                records.append(make_record(digest, name, label, metric, value, unit, slice=slice_,
                                           evidence="simulated", note=note, artifact_sha256=sha))
    if args.decode:
        key = "q_proj" if "q_proj" in tensors else args.key[0]
        lines, rows, decoded_ok = _decode_checkpoint(args.decode, args.impl if module else None, module, tensors[key],
                                                    f"{path.name}[{key}]")
        print(f"decoding the stored bytes of the llm-compressor checkpoint for {key}:")
        print("\n".join(lines))
        ok = ok and decoded_ok
        for label, mse, sqnr in rows:
            block = "16" if label == "nvfp4" else "32"
            for metric, value, unit in (("weight_mse", mse, "mse"), ("sqnr_db", sqnr, "dB")):
                records.append(make_record(digest, f"layer12.{key}", label, metric, value, unit,
                                           slice=f"weight:{key}/block:{block}", evidence="simulated",
                                           note="decoded from the llm-compressor checkpoint", artifact_sha256=sha))
    if not ok:
        print("nothing was recorded: fix the difference above first")
        return 1
    for record in records:
        append_record(_work(root, args.module) / "results.jsonl", record)
    print(f"recorded {len(records)} results in {args.module}/work/results.jsonl (evidence: simulated)")
    return 0
