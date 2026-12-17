"""Lookup-table model for the table-driven activation kernels (Act:: in activation_functions.hh).

numpy, ml_dtypes and the standard library. Covers tanh, sigmoid, gelu and elu: the table entries, their stored
bit patterns, the in-memory layout for a device with or without a vector lookup, the size caps imposed by the
device's bank, and the model of the index and the residual add -- integer (int16/int32 codes) and float
(float32 on AIE, bfloat16 on AIE-ML: the value carries its own scale, there is no frac).

The sibling precision_model module supplies the range, residual and width tables.
"""

from __future__ import annotations

import math

import ml_dtypes
import numpy as np

from .precision_model import RANGE, RESIDUAL, WIDTH

#: Activations that have a table.
TABLE_FNS = ('tanh', 'sigmoid', 'gelu', 'elu')
#: Functions whose table covers only the non-negative half (the index is abs(x)).
FOLDED = frozenset({'gelu'})

#: Float table formats: the entries are values, not codes, and the index is x * size / span (no frac).
FLOAT_TABLE = frozenset({'float32', 'bfloat16'})
#: Stored width in bytes of one table entry.
STORE_BYTES = {'int16': 2, 'int32': 4, 'bfloat16': 2, 'float32': 4}
#: Act::BANK_BYTES: the header asserts 2 * size * stored <= this on both generations (max_size_bankable), which is
#: the binding cap for a float table (a float has no addressability limit).
ACT_BANK_BYTES = 16384
#: Smallest table, in bytes, that one vector lookup fetch can read without running past the end.
MIN_TABLE_BYTES = 32
#: Default table sizes (the Act:: alias defaults).
DEFAULT_SIZE = {'tanh': 4096, 'sigmoid': 4096, 'gelu': 2048, 'elu': 4096}

_erf = np.vectorize(math.erf, otypes=[np.float64])


def fn_value(fn, x):
    """The activation evaluated in float64."""
    x = np.asarray(x, dtype=np.float64)
    if fn == 'tanh':
        return np.tanh(x)
    if fn == 'sigmoid':
        return 1.0 / (1.0 + np.exp(-x))
    if fn == 'gelu':
        return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))
    if fn == 'elu':
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
    raise ValueError(f'lut_model: unknown table function {fn!r}')


def residual_value(fn, x):
    """The part of the activation the table stores for residual functions: f(x) - max(x, 0)."""
    x = np.asarray(x, dtype=np.float64)
    return fn_value(fn, x) - np.maximum(x, 0.0)


def bucket_centres(fn, size):
    """Sample points of the table. The index floors, so each entry holds the bucket midpoint."""
    r = RANGE[fn]
    if fn in FOLDED:
        return (np.arange(size) + 0.5) * (r / size)
    return -r + (np.arange(size) + 0.5) * (2 * r / size)


def index_shift(dtype, frac, fn, size):
    """Integer input: right shift that maps a code onto a table index.

    Float input: the power of two the value is multiplied by (x * 2^s, s = log2(size / span)).
    """
    r = RANGE[fn]
    span = r if fn in FOLDED else 2 * r
    ratio = size // span
    if size % span or ratio < 1 or ratio & (ratio - 1):
        raise ValueError(
            f'{fn} table size {size} is not a power-of-two multiple of its input span {span}: no index shift exists'
        )
    s = ratio.bit_length() - 1
    if dtype in FLOAT_TABLE:
        return s
    return frac - s


def entry_frac(dtype, frac, fn):
    """Fractional bits of the stored table entries (0 for a float table: the entries are values)."""
    if dtype in FLOAT_TABLE:
        return 0
    if fn in RESIDUAL:
        return frac
    return WIDTH[dtype] - 2


def index_bias(fn, size):
    """Offset added to the shifted code to obtain the table index."""
    return 0 if fn in FOLDED else size // 2


def make_table(fn, dtype, frac, size):
    """Table entries: int64 integers at the entry fractional width, or float32 / bfloat16 values.

    Raises ValueError when an integer entry does not fit the storage width.
    """
    c = bucket_centres(fn, size)
    vals = residual_value(fn, c) if fn in RESIDUAL else fn_value(fn, c)
    if dtype == 'bfloat16':
        return np.asarray(vals, dtype=ml_dtypes.bfloat16)
    if dtype == 'float32':
        return np.asarray(vals, dtype=np.float32)
    ef = entry_frac(dtype, frac, fn)
    lim = 1 << (WIDTH[dtype] - 1)
    q = np.rint(vals * 2.0**ef)
    if q.min() < -lim or q.max() > lim - 1:
        raise ValueError(
            f'{fn}/{dtype}: entries overflow Q{WIDTH[dtype] - 1 - ef}.{ef} '
            f'(need [{q.min():.0f}, {q.max():.0f}], have +/-{lim})'
        )
    return q.astype(np.int64)


def stored(table, dtype):
    """Bit patterns of the entries as the unsigned storage type: two's complement for an integer
    table, the IEEE / bfloat16 bits for a float table (adf prints float parameters too coarsely,
    so a float table travels as its bits)."""
    if dtype == 'bfloat16':
        return np.asarray(table, dtype=ml_dtypes.bfloat16).view(np.uint16)
    if dtype == 'float32':
        return np.asarray(table, dtype=np.float32).view(np.uint32)
    width = WIDTH[dtype]
    mask = (1 << width) - 1
    unsigned = np.uint16 if width == 16 else np.uint32
    return (np.asarray(table, dtype=np.int64) & mask).astype(unsigned)


def layout(table, dtype, lookup_bank_bits):
    """Arrays laid out for the device.

    With no vector lookup (lookup_bank_bits is None) the table is one plain array of `size`
    entries. With a vector lookup the entries are duplicated block-wise into two arrays of
    2 * size entries each, so that each array sits in its own bank.
    """
    st = stored(table, dtype)
    if lookup_bank_bits is None:
        return (st,)
    k = lookup_bank_bits // 8 // STORE_BYTES[dtype]
    dup = np.repeat(st.reshape(-1, k), 2, axis=0).reshape(-1)
    return (dup, dup.copy())


def table_copies(lookup_bank_bits):
    """Number of table arrays that must be stored in separate banks."""
    return 1 if lookup_bank_bits is None else 2


def index_span(fn):
    """Span of the input values the table covers (the index range before the shift)."""
    return RANGE[fn] if fn in FOLDED else 2 * RANGE[fn]


def max_size(fn, dtype, frac, bank_bytes, lookup_bank_bits):
    """Largest table size that fits the device, indexes the input and is addressable.

    A float table has no addressability or shift limit; it is capped by the device bank and by the
    header's own bank assert (2 * size * stored <= ACT_BANK_BYTES, on both generations).
    """
    bankable = bank_bytes // (table_copies(lookup_bank_bits) * STORE_BYTES[dtype])
    bankable = 1 << (bankable.bit_length() - 1)
    if dtype in FLOAT_TABLE:
        return int(min(bankable, ACT_BANK_BYTES // (2 * STORE_BYTES[dtype])))
    addressable = 1 << WIDTH[dtype]
    by_shift = index_span(fn) * (2**frac)
    return int(min(bankable, addressable, by_shift))


def max_frac(fn, dtype):
    """Highest input frac a residual table (gelu, elu) can take, or None when there is no such limit.

    The residual output is max(x, 0) + table(x) at the input's own frac, so the type must hold max(x, 0) up to the
    function's range: RANGE << frac <= 2^(width - 1) (the static_assert in Act::Residual_Lut)."""
    if fn not in RESIDUAL or dtype in FLOAT_TABLE:
        return None
    return WIDTH[dtype] - 1 - int(math.log2(RANGE[fn]))


def min_size(fn, dtype):
    """Smallest table size that one vector lookup fetch can read and that still covers the index span."""
    return max(-(-MIN_TABLE_BYTES // STORE_BYTES[dtype]), index_span(fn))


def default_size(fn, dtype, frac, bank_bytes, lookup_bank_bits):
    """The default table size: the Act:: alias default, capped at what the device allows."""
    return min(DEFAULT_SIZE[fn], max_size(fn, dtype, frac, bank_bytes, lookup_bank_bits))


def model(fn, dtype, frac, size, codes):
    """Integer path of the kernel: index from the code, table lookup, residual add.

    The folded index is abs() of the code after widening to int64. The index is clipped to the
    table, which is the saturation of the vector lookup.
    """
    if dtype in FLOAT_TABLE:
        return model_float(fn, dtype, size, codes)
    codes = np.asarray(codes, dtype=np.int64)
    table = make_table(fn, dtype, frac, size)
    sh = index_shift(dtype, frac, fn, size)
    bias = index_bias(fn, size)
    c = np.abs(codes) if fn in FOLDED else codes
    idx = np.clip((c >> sh) + bias, 0, size - 1)
    out = table[idx]
    if fn in RESIDUAL:
        lim = 1 << (WIDTH[dtype] - 1)
        out = np.maximum(codes, 0) + out
        if out.min() < -lim or out.max() > lim - 1:
            raise ValueError(f'{fn}/{dtype}: residual sum leaves int{WIDTH[dtype]}')
    return out


def bf16_narrow(v):
    """float32 -> bfloat16 rounding half away from zero (symmetric_inf, the mode the LUT kernel sets).

    The add of a bfloat16 residual goes through the float accumulator and is narrowed back this way.
    """
    bits = np.asarray(v, dtype=np.float32).view(np.uint32)
    out = (bits + np.uint32(0x8000)) >> np.uint32(16)
    return out.astype(np.uint16).view(ml_dtypes.bfloat16)


def model_float(fn, dtype, size, x):
    """Float path of the kernel: index from the value, table lookup, residual add.

    bfloat16 (AIE-ML): the index is floor(x * 2^s) (bfloat16_to_int floors), the residual add is a
    float32 sum narrowed by bf16_narrow. float32 (AIE): the index rounds half to even
    (aie::to_fixed), the residual add is a plain float32 add. Returns values of the input dtype.
    Measured bit-exact against x86sim in the project's test/act_model.py, which this follows.
    """
    np_t = ml_dtypes.bfloat16 if dtype == 'bfloat16' else np.float32
    xv = np.asarray(x, dtype=np_t).astype(np.float64)
    table = make_table(fn, dtype, 0, size)
    sh = index_shift(dtype, 0, fn, size)
    bias = index_bias(fn, size)
    scaled = (np.abs(xv) if fn in FOLDED else xv) * 2.0**sh
    scaled = np.clip(scaled, -float(bias) - 1.0, float(size - bias) + 1.0)
    rounded = np.floor(scaled) if dtype == 'bfloat16' else np.round(scaled)
    idx = np.clip(rounded.astype(np.int64) + bias, 0, size - 1)
    t = table[idx]
    if fn not in RESIDUAL:
        return t
    lin = np.maximum(xv, 0.0).astype(np.float32)
    total = lin + t.astype(np.float32)
    return bf16_narrow(total) if dtype == 'bfloat16' else total


#: An int8 activation runs through the int16 table kernel: the code is widened by this many bits
#: (frac + WIDEN_BITS at int16) and the int16 result is narrowed back by the same amount.
WIDEN_BITS = 8


def wide_entry_frac(fn, frac):
    """Fractional bits of the int8 output of an int8 activation computed through the int16 table."""
    return entry_frac('int16', frac + WIDEN_BITS, fn) - WIDEN_BITS


def model_wide(fn, frac, size, codes):
    """Integer path of an int8 activation: widen to int16, int16 table lookup, one rounding saturating narrow.

    The narrow adds half an int8 LSB and floors, then saturates to int8.
    """
    codes = np.asarray(codes, dtype=np.int64)
    wide = model(fn, 'int16', frac + WIDEN_BITS, size, codes << WIDEN_BITS)
    narrow = (wide + (1 << (WIDEN_BITS - 1))) >> WIDEN_BITS
    return np.clip(narrow, -128, 127)
