"""V1-scoped port of the reference model's degree-cap and out_q formulas.

Pure Python, no scipy/numpy dependency: AMAX below is a STATIC table of the final Horner
step's max|partial result| per (function, degree), extracted once from the generated
act_poly_coeffs.hh (the same constants Act::Poly_Eval<fn,degree> uses in the real kernel).
The formulas are checked against the reference model by the fixture tests. The table can
drift if act_poly_coeffs.hh is regenerated with new data; no sync mechanism yet.

V1 scope, deliberately narrow: only 'int16'/'uint16' (storage width 16) and 'int32'/'uint32'
(storage width 32) are supported dtypes -- the only widths this family's tests and the
validated horner matrix exercise. Any other dtype (int4/uint4,
int8/uint8 -- already refused earlier at matches(), bfloat16, float32) raises a clear
ValueError rather than silently guessing; widen WIDTH below once a real test exercises one.
"""

from __future__ import annotations

import math

#: Mirrors Act:: in activation_functions.hh.
RANGE = {'tanh': 4, 'sigmoid': 8, 'gelu': 4, 'elu': 8}
RESIDUAL = frozenset({'gelu', 'elu'})
#: Act::Simple (activation_functions.hh): no Poly_Eval, no amax, no out_q member,
#: no degree cap -- relu is a bare max(x,0) at the input's own frac, and reaches this family
#: as its non-fused fallback (resolver.py's own docstring).
NO_TABLE = frozenset({'relu', 'linear'})

#: V1-supported storage widths only (see module docstring).
WIDTH = {'int16': 16, 'uint16': 16, 'int32': 32, 'uint32': 32}

#: amax[fn][degree] = max|partial Horner result| after the LAST step, extracted from
#: act_poly_coeffs.hh.
AMAX = {
    'tanh': {
        1: 1.4230215103,
        2: 1.4230215103,
        3: 1.1218523978,
        4: 1.1218523978,
        5: 1.1218032123,
        6: 1.1218032123,
        7: 1.0272509832,
        8: 1.0272509832,
        9: 1.0321795542,
        10: 1.0321795542,
        11: 1.0061049148,
        12: 1.0061049148,
        13: 1.0075749515,
    },
    'sigmoid': {
        1: 1.2115107551,
        2: 1.2115107551,
        3: 1.0609261989,
        4: 1.0609261989,
        5: 1.0609016062,
        6: 1.0609016062,
        7: 1.0136254916,
        8: 1.0136254916,
        9: 1.0160897771,
    },
    'gelu': {
        1: 2.9376372248,
        2: 4.2996369561,
        3: 4.2996369561,
        4: 3.8639736854,
        5: 3.8639736854,
        6: 4.0582262299,
        7: 4.0582262299,
        8: 3.9780200397,
        9: 3.9780200397,
        10: 4.0069589315,
        11: 4.0069589315,
        12: 3.9978665745,
        13: 3.9978665745,
    },
    'elu': {
        1: 6.2892657984,
        2: 8.6469706609,
        3: 8.2792353818,
        4: 7.6886937949,
        5: 7.9228588028,
        6: 8.1767568069,
        7: 8.0199722692,
        8: 7.890709107,
        9: 7.9991525916,
    },
}


#: FIT_ERROR[fn][degree] = max|p(x) - f(x)| over [-RANGE, RANGE] of the fp64 polynomial whose coefficients
#: act_poly_coeffs.hh holds (the header's rounded values, 65536-point grid). The error a Horner activation cannot
#: beat at any storage width; accuracy.py turns it into output LSB. Generated with the project's
#: test/act_model.poly_fit (which returns exactly the header's printed coefficients); same drift caveat as AMAX.
FIT_ERROR = {
    'tanh': {
        1: 4.237e-01,
        2: 4.237e-01,
        3: 2.284e-01,
        4: 2.284e-01,
        5: 1.225e-01,
        6: 1.225e-01,
        7: 6.411e-02,
        8: 6.411e-02,
        9: 3.285e-02,
        10: 3.285e-02,
        11: 1.656e-02,
        12: 1.656e-02,
        13: 8.246e-03,
    },
    'sigmoid': {
        1: 2.118e-01,
        2: 2.118e-01,
        3: 1.142e-01,
        4: 1.142e-01,
        5: 6.124e-02,
        6: 6.124e-02,
        7: 3.205e-02,
        8: 3.205e-02,
        9: 1.643e-02,
    },
    'gelu': {
        1: 1.062e00,
        2: 2.998e-01,
        3: 2.998e-01,
        4: 1.359e-01,
        5: 1.359e-01,
        6: 5.835e-02,
        7: 5.835e-02,
        8: 2.185e-02,
        9: 2.185e-02,
        10: 7.086e-03,
        11: 7.086e-03,
        12: 2.007e-03,
        13: 2.007e-03,
    },
    'elu': {
        1: 2.164e00,
        2: 6.470e-01,
        3: 5.613e-01,
        4: 3.113e-01,
        5: 2.634e-01,
        6: 1.768e-01,
        7: 1.472e-01,
        8: 1.093e-01,
        9: 9.046e-02,
    },
}

#: FP32_HORNER_ROUNDING[fn][degree] = the rounding error of the float32 Horner chain itself (Act::apply_horner_fp32,
#: gen1 native float32), on top of FIT_ERROR: Higham's bound gamma_2n * sum_k |c_k| RANGE^k with gamma_2n = 2n * 2^-24.
#: The partial sums grow with the degree (tanh degree 13 reaches ~173 at x = +/-4), so at the cap this is ~20 output
#: ulp and a bound of FIT_ERROR + ulp alone is 0.1 % too tight (ERR-034). Measured chain rounding is 10-40x below
#: these values. bfloat16 Horner runs the int16 core and does not use this. Same source and drift caveat as FIT_ERROR.
FP32_HORNER_ROUNDING = {
    'tanh': {
        1: 1.7e-07,
        2: 3.39e-07,
        3: 1.44e-06,
        4: 1.92e-06,
        5: 6.28e-06,
        6: 7.53e-06,
        7: 2.32e-05,
        8: 2.65e-05,
        9: 7.95e-05,
        10: 8.83e-05,
        11: 2.61e-04,
        12: 2.85e-04,
        13: 8.33e-04,
    },
    'sigmoid': {
        1: 1.44e-07,
        2: 2.89e-07,
        3: 9.0e-07,
        4: 1.2e-06,
        5: 3.44e-06,
        6: 4.12e-06,
        7: 1.2e-05,
        8: 1.37e-05,
        9: 4.03e-05,
    },
    'gelu': {
        1: 3.5e-07,
        2: 1.03e-06,
        3: 1.54e-06,
        4: 3.66e-06,
        5: 4.58e-06,
        6: 1.11e-05,
        7: 1.3e-05,
        8: 3.08e-05,
        9: 3.46e-05,
        10: 7.63e-05,
        11: 8.39e-05,
        12: 1.68e-04,
        13: 1.82e-04,
    },
    'elu': {
        1: 7.5e-07,
        2: 2.06e-06,
        3: 3.62e-06,
        4: 7.01e-06,
        5: 1.13e-05,
        6: 2.1e-05,
        7: 3.65e-05,
        8: 6.75e-05,
        9: 1.31e-04,
    },
}


def magnitude_bits(dtype: str) -> int:
    """Bits of magnitude, i.e. excluding the sign. Twin of the reference model's magnitude_bits,
    V1-scoped (see module docstring)."""
    if dtype not in WIDTH:
        raise ValueError(f'precision_model: unsupported dtype {dtype!r} -- only {sorted(WIDTH)} (V1 limitation)')
    return WIDTH[dtype] - 1


def acc_bits_for(dtype: str) -> int:
    """Twin of the reference model's acc_bits_for (and Act::acc_bits_for)."""
    return 32 if WIDTH[dtype] <= 16 else 64


def max_degree_int16(fn: str, frac: int) -> int:
    """Twin of the reference model's max_degree_int16 (a MEASURED table, not a formula). `fn`
    must not be in NO_TABLE -- callers go through max_degree_for, which guards that."""
    if fn == 'tanh':
        return 9
    if fn == 'sigmoid':
        return 7
    if fn == 'gelu':
        if frac <= 5:
            return 13
        if frac <= 8:
            return 11
        return 9 if frac <= 12 else 7
    if fn == 'elu':
        if frac <= 4:
            return 9
        return 7 if frac <= 11 else 5
    raise ValueError(f'precision_model: max_degree_int16 has no table for fn={fn!r}')


def acc32_overflows(fn: str, dtype: str, frac: int, degree: int, generation: str) -> bool:
    """True where the first Horner product overflows the 32-bit accumulator and the kernel wraps. AIE-ML only: AIE
    (gen1) accumulates int16 products in 48 bits and holds the value.
    Measured (acc32 against acc64 over the whole int16 code range, every function, frac 0..15, degree 1..13):
    the only hit is elu degree 1 at frac 15, which the widened int8 frac 7 reaches. Twin of the reference
    model's acc32_overflows and of the static_assert in Act::Poly_Eval."""
    return generation != 'AIE' and dtype == 'int16' and fn == 'elu' and degree == 1 and frac >= 15


def poly_max_degree(fn: str, mag: int, frac: int) -> int:
    """Twin of the reference model's poly_max_degree / Act::poly_max_degree."""
    by_range = 13 if RANGE[fn] <= 4 else 9
    if mag > 16:
        return by_range
    return min(max_degree_int16(fn, frac), by_range)


def max_degree_for(fn: str, dtype: str, frac: int) -> float:
    """The highest Horner degree Act:: will accept for this (fn, dtype, frac) -- the
    degree cap check. Returns float('inf') for NO_TABLE functions (relu/linear): Act::Simple ignores its
    PARAM entirely, so no degree is ever refused for them."""
    if fn in NO_TABLE:
        return float('inf')
    return poly_max_degree(fn, magnitude_bits(dtype), frac)


def out_q_for(fn: str, dtype: str, frac: int, degree: int) -> int:
    """The output fractional-bit count Act::Poly_Eval actually derives for this horner config
    -- the out_q derivation the family needs. Twin of the reference model's horner_q(...)[degree] /
    Act::Poly_Eval::out_q, restructured as a single-degree lookup (this family resolves
    exactly one degree at a time, never the whole q[] schedule). Returns `frac` unchanged for
    NO_TABLE functions: Act::Simple is a pass-through at the input's own frac (relu's
    max(x,0) does not rescale)."""
    if fn in NO_TABLE:
        return frac
    amax_table = AMAX.get(fn)
    if amax_table is None or degree not in amax_table:
        available = sorted(amax_table) if amax_table else []
        raise ValueError(
            f"precision_model: no poly-fit data for ('{fn}', degree={degree}) -- available "
            f'degrees are {available}; the measured accuracy cap at this (dtype, frac) is '
            f'{poly_max_degree(fn, magnitude_bits(dtype), frac)}'
        )
    mag = magnitude_bits(dtype)
    acc_bits = acc_bits_for(dtype)
    cap = acc_bits - 2 - frac
    q = min(int(math.floor(math.log2((2.0**mag - 1) / amax_table[degree]))), cap)
    if fn in RESIDUAL:
        tail_live = (1 << mag) > (RANGE[fn] << frac)
        q = min(q, frac - 1 if tail_live else frac)
    return q


#: Functions whose Poly<>::sym is odd (tanh) or odd about 1/2 (sigmoid) -- the u = x*x
#: path of activation_functions.hh needs usq_shift >= 0 there (static_assert(!odd || usq_shift >= 0)).
#: gelu and elu are neither, so they carry no such constraint.
ODD_FORM = frozenset({'tanh', 'sigmoid'})


def frac_u_for(fn: str, dtype: str) -> int:
    """Fractional bits of u = x*x for this function and storage dtype."""
    return magnitude_bits(dtype) - 2 * int(math.floor(math.log2(RANGE[fn]))) - 1


def usq_shift_for(fn: str, dtype: str, frac: int) -> int:
    """Shift taking u = x*x from 2*frac fractional bits down to frac_u_for; negative is refused for ODD_FORM."""
    return 2 * frac - frac_u_for(fn, dtype)


def min_frac_for(fn: str, dtype: str) -> int:
    """Smallest input frac that keeps usq_shift >= 0 for an odd-form function; 1 otherwise."""
    if fn in ODD_FORM:
        return -(-frac_u_for(fn, dtype) // 2)
    return 1


# ---------------------------------------------------------------------------
# The frac rule (user decision 2026-12-16): the input format must hold the fit range.
# ---------------------------------------------------------------------------
def log2_range(fn: str) -> int:
    """log2 of the fit range: 2 for tanh/gelu (range 4), 3 for sigmoid/elu (range 8)."""
    return RANGE[fn].bit_length() - 1


def pinned_frac(fn: str, dtype: str) -> int:
    """The frac at which `dtype` spans exactly [-RANGE, RANGE): mag - log2(RANGE). int16: tanh/gelu 13,
    sigmoid/elu 12; int32: 29/28. Twin of the reference model's pinned_frac. The frac an automatic mode picks:
    the finest resolution that still holds the whole fit domain."""
    return magnitude_bits(dtype) - log2_range(fn)


def max_frac_for(fn: str, dtype: str) -> float:
    """The largest input frac the kernels accept for (fn, dtype): the format must hold [-RANGE, RANGE), so
    frac <= pinned_frac. Above it the clamp is dead and the function only sees the centre of its domain (elu at
    int8 frac 7 sees x in [-1, 1)); it also removes the accumulator overflows (elu int16 frac 15, elu int32
    frac 31). One rule for both methods and both generations; relu/linear have no range (inf). Twin of the
    static_assert in Act::Poly_Eval / Act::Bounded_Lut / Act::Residual_Lut and of act_model.max_frac_for."""
    if fn in NO_TABLE:
        return float('inf')
    return pinned_frac(fn, dtype)


# ---------------------------------------------------------------------------
# Float formats: float32 on AIE (native fp32 Horner and LUT), bfloat16 on AIE-ML (bare bfloat16 LUT; Horner is
# sugar for Act::Cast<Q<int16, bf16_cast_frac>, bfloat16>, i.e. the int16 kernel behind a convert).
# ---------------------------------------------------------------------------
#: Float activation formats. The value carries its own scale: there is no frac and no out_q.
FLOAT_FORMATS = frozenset({'float32', 'bfloat16'})


def bf16_cast_frac(fn: str) -> int:
    """The frac of the int16 core a bfloat16 Horner runs at: 15 - log2(RANGE) (tanh/gelu 13, sigmoid/elu 12).
    Twin of Act::bf16_cast_frac (horner_fmt)."""
    return 15 - log2_range(fn)


def float_max_degree(fn: str, dtype: str) -> float:
    """The highest Horner degree Act:: accepts for a float format. float32 is native (mag 31): the by-range cap,
    13 for tanh/gelu, 9 for sigmoid/elu. bfloat16 is the int16 kernel at bf16_cast_frac: tanh 9, sigmoid 7,
    gelu 7, elu 5. inf for relu/linear."""
    if fn in NO_TABLE:
        return float('inf')
    if dtype == 'float32':
        return poly_max_degree(fn, 31, 0)
    if dtype == 'bfloat16':
        return poly_max_degree(fn, 15, bf16_cast_frac(fn))
    raise ValueError(f'precision_model: {dtype!r} is not a float format ({sorted(FLOAT_FORMATS)})')


def frac_fits_range(fn: str, dtype: str, frac: int) -> bool:
    """True where `frac` obeys the frac rule for (fn, dtype) -- the storage dtype of the core (int16 for an int8
    tensor, at the tensor's frac + 8)."""
    return frac <= max_frac_for(fn, dtype)
