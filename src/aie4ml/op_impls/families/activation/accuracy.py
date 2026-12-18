"""Predicted error of an activation against the true function, and the most accurate setting aie4ml can build.

User decision 2026-12-16: a configuration whose error is far above one output LSB is WARNED about, never refused,
and the warning names the error and the best setting available instead. Auto mode is unchanged.

Horner: the fit error (precision_model.FIT_ERROR) plus one output LSB for the rounding of the chain and the output.
That is an estimate; aie4ml has no integer model of the chain. LUT: exact. lut_model replicates the kernel's integer
path, so the error is measured over every input code inside the fit range.

Float (float32 on AIE, bfloat16 on AIE-ML): report_float logs the error at info level only. A float output has no
LSB to measure against, so there is no warning. Horner: the fit error. LUT: exact over every bfloat16 value in the
fit range, or a 2^17-point float32 grid.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from . import lut_model
from .precision_model import FIT_ERROR, RANGE, float_max_degree, max_degree_for

#: Above this many output LSB the activation's low output bits carry the method's error, not the function: warn.
WARN_LSB = 8

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Estimate:
    setting: str
    error: float  # max |kernel - f(x)| over [-RANGE, RANGE], in value
    exact: bool  # measured on the integer model (LUT) rather than estimated (Horner)


def horner_error(fn: str, degree: int, out_frac: int) -> float:
    return FIT_ERROR[fn][degree] + 2.0**-out_frac


def lut_error(fn: str, dtype: str, frac: int, size: int) -> float:
    """Exact max error of the LUT kernel over every input code in [-RANGE, RANGE] (dtype is the tensor's)."""
    lim = min(RANGE[fn] << frac, (1 << (8 if dtype == 'int8' else lut_model.WIDTH[dtype]) - 1) - 1)
    codes = np.arange(-lim, lim + 1, dtype=np.int64)
    if dtype == 'int8':
        y, ef = lut_model.model_wide(fn, frac, size, codes), lut_model.wide_entry_frac(fn, frac)
    else:
        y, ef = lut_model.model(fn, dtype, frac, size, codes), lut_model.entry_frac(dtype, frac, fn)
    x = codes.astype(np.float64) * 2.0**-frac
    return float(np.abs(y * 2.0**-ef - lut_model.fn_value(fn, x)).max())


def _core(dtype: str, frac: int):
    """The storage the kernel computes in: an int8 tensor runs the int16 core at frac + WIDEN_BITS."""
    return ('int16', frac + lut_model.WIDEN_BITS) if dtype == 'int8' else (dtype, frac)


def alternatives(fn: str, dtype: str, frac: int, out_frac: int, device, *, standalone: bool) -> List[Estimate]:
    """The most accurate Horner degree and, when the activation can run on its own, the largest LUT."""
    core_dtype, core_frac = _core(dtype, frac)
    out = []
    cap = max_degree_for(fn, core_dtype, core_frac)
    degree = max((d for d in FIT_ERROR[fn] if d <= cap), default=None)
    if degree is not None:
        out.append(Estimate(f'horner degree {degree}', horner_error(fn, degree, out_frac), False))
    if fn in lut_model.TABLE_FNS:
        try:
            size = lut_model.max_size(fn, core_dtype, core_frac, int(device.bank_mem_bytes), device.lookup_bank_bits)
            if size >= lut_model.min_size(fn, core_dtype):
                where = 'lut' if standalone else 'unfused (fuse_activation off), lut'
                out.append(Estimate(f'{where} size {size}', lut_error(fn, dtype, frac, size), True))
        except ValueError:
            pass
    return sorted(out, key=lambda e: e.error)


def report(
    name: str,
    fn: str,
    dtype: str,
    frac: int,
    out_frac: int,
    device,
    *,
    degree: Optional[int] = None,
    size: Optional[int] = None,
    standalone: bool = True,
) -> Estimate:
    """Log the predicted error of this activation (warning above WARN_LSB output LSB) and return it."""
    if fn not in FIT_ERROR:
        return Estimate('', 0.0, True)
    if size is not None:
        try:
            this = Estimate(f'lut size {size}', lut_error(fn, dtype, frac, size), True)
        except ValueError as err:  # a report, never a refusal: the resolve's own checks decide legality
            log.info(f'{name}: no error estimate for {fn} lut size {size}: {err}')
            return Estimate(f'lut size {size}', float('nan'), True)
    else:
        this = Estimate(f'horner degree {degree}', horner_error(fn, degree, out_frac), False)
    lsb = this.error * 2.0**out_frac
    head = (
        f'{name}: {fn} {this.setting} ({dtype}, input frac {frac}, output frac {out_frac}): '
        f'{"max" if this.exact else "predicted max"} error {this.error:.3g} = {lsb:.1f} output LSB on '
        f'[-{RANGE[fn]}, {RANGE[fn]}]'
    )
    if lsb <= WARN_LSB:
        log.info(head)
        return this
    better = [e for e in alternatives(fn, dtype, frac, out_frac, device, standalone=standalone) if e.error < this.error]
    best = (
        '; most accurate alternative: '
        + ', '.join(f'{e.setting} -> {e.error:.3g} ({e.error * 2.0**out_frac:.1f} LSB)' for e in better)
        if better
        else '; this is already the most accurate setting aie4ml can build'
    )
    honest = math.floor(math.log2(WARN_LSB / min([this.error] + [e.error for e in better])))
    log.warning(
        f'{head}, above {WARN_LSB} LSB, so the low output bits are the method error, not {fn}{best}. '
        f'At output frac {honest} or lower {"the best of these" if better else "it"} is within {WARN_LSB} LSB.'
    )
    return this


def lut_error_float(fn: str, dtype: str, size: int) -> float:
    """Max error of a float LUT over [-RANGE, RANGE]: every bfloat16 value there, or a dense float32 grid."""
    r = float(RANGE[fn])
    if dtype == 'bfloat16':
        # every bfloat16 bit pattern, as the float32 it widens to (exact)
        x = (np.arange(1 << 16, dtype=np.uint32) << np.uint32(16)).view(np.float32)
        x = x[np.isfinite(x)]
        x = x[np.abs(x) <= r].astype(np.float64)
    else:
        x = np.linspace(-r, r, (1 << 17) + 1).astype(np.float32).astype(np.float64)
    y = np.asarray(lut_model.model(fn, dtype, 0, size, x), dtype=np.float64)
    return float(np.abs(y - lut_model.fn_value(fn, x)).max())


def report_float(
    name: str, fn: str, dtype: str, device, *, degree: Optional[int] = None, size: Optional[int] = None
) -> Estimate:
    """Log the error of a float activation (info only) next to the most accurate setting, and return it."""
    if fn not in FIT_ERROR:
        return Estimate('', 0.0, True)
    if size is not None:
        this = Estimate(f'lut size {size}', lut_error_float(fn, dtype, size), True)
        best_size = lut_model.max_size(fn, dtype, 0, int(device.bank_mem_bytes), device.lookup_bank_bits)
        best = Estimate(f'lut size {best_size}', lut_error_float(fn, dtype, best_size), True)
    else:
        this = Estimate(f'horner degree {degree}', FIT_ERROR[fn].get(degree, float('nan')), False)
        top = int(float_max_degree(fn, dtype))
        best = Estimate(f'horner degree {top}', FIT_ERROR[fn][top], False)
    tail = '' if best.error >= this.error else f'; {best.setting} -> {best.error:.3g}'
    log.info(
        f'{name}: {fn} {this.setting} ({dtype}): {"max" if this.exact else "fit"} error {this.error:.3g} '
        f'on [-{RANGE[fn]}, {RANGE[fn]}]{tail}'
    )
    return this
