"""Lookup-table model for the table-driven activation kernels (Act:: in activation_functions.hh).

numpy and the standard library only. Covers the integer path of tanh, sigmoid, gelu and elu:
the table entries, their stored bit patterns, the in-memory layout for a device with or
without a vector lookup, the size caps imposed by the device's bank, and the integer model
of the index and the residual add.

The sibling precision_model module supplies the range, residual and width tables.
"""

from __future__ import annotations

import math

import numpy as np

from .precision_model import RANGE, RESIDUAL, WIDTH

#: Activations that have a table.
TABLE_FNS = ('tanh', 'sigmoid', 'gelu', 'elu')
#: Functions whose table covers only the non-negative half (the index is abs(x)).
FOLDED = frozenset({'gelu'})

#: Stored width in bytes of one table entry.
STORE_BYTES = {'int16': 2, 'int32': 4}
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
    """Right shift that maps an integer code onto a table index (fixed-point input)."""
    r = RANGE[fn]
    span = r if fn in FOLDED else 2 * r
    s = int(np.log2(size // span))
    return frac - s


def entry_frac(dtype, frac, fn):
    """Fractional bits of the stored table entries."""
    if fn in RESIDUAL:
        return frac
    return WIDTH[dtype] - 2


def index_bias(fn, size):
    """Offset added to the shifted code to obtain the table index."""
    return 0 if fn in FOLDED else size // 2


def make_table(fn, dtype, frac, size):
    """Table entries as int64 integers at the entry fractional width.

    Raises ValueError when an entry does not fit the storage width.
    """
    c = bucket_centres(fn, size)
    vals = residual_value(fn, c) if fn in RESIDUAL else fn_value(fn, c)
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
    """Two's-complement bit patterns of the entries, as the unsigned storage type."""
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
    """Largest table size that fits the device, indexes the input and is addressable."""
    bankable = bank_bytes // (table_copies(lookup_bank_bits) * STORE_BYTES[dtype])
    bankable = 1 << (bankable.bit_length() - 1)
    addressable = 1 << WIDTH[dtype]
    by_shift = index_span(fn) * (2**frac)
    return int(min(bankable, addressable, by_shift))


def max_frac(fn, dtype):
    """Highest input frac a residual table (gelu, elu) can take, or None when there is no such limit.

    The residual output is max(x, 0) + table(x) at the input's own frac, so the type must hold max(x, 0) up to the
    function's range: RANGE << frac <= 2^(width - 1) (the static_assert in Act::Residual_Lut)."""
    if fn not in RESIDUAL:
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
