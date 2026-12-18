"""Guard controls for the activation family (user request 2026-12-16, handover section 7).

Every guard gets its negative control (the known bad case is refused), its positive controls (the neighbours still
resolve) and, where a generation is involved, the generation control. The "guard equals the measurement" test for
the acc32 guard needs the project's reference model (numpy Horner replica) and lives in the project repo
(activation_functions/test/test_guards.py); here the guards are checked as pure logic.
"""

import pytest

from aie4ml.errors import ConfigRefused
from aie4ml.op_impls.families.activation.activation import check_frac_range, check_horner_params
from aie4ml.op_impls.families.activation.precision_model import (
    RANGE,
    acc32_overflows,
    frac_fits_range,
    magnitude_bits,
    max_frac_for,
    pinned_frac,
)

FNS = ('tanh', 'sigmoid', 'gelu', 'elu')

# ---- the frac rule: the input format must hold [-RANGE, RANGE) ------------------------------------------------

PINNED = {
    ('tanh', 'int16'): 13,
    ('gelu', 'int16'): 13,
    ('sigmoid', 'int16'): 12,
    ('elu', 'int16'): 12,
    ('tanh', 'int32'): 29,
    ('gelu', 'int32'): 29,
    ('sigmoid', 'int32'): 28,
    ('elu', 'int32'): 28,
}


@pytest.mark.parametrize(('fn', 'dtype'), sorted(PINNED))
def test_pinned_frac_is_the_format_that_spans_exactly_the_range(fn, dtype):
    f = pinned_frac(fn, dtype)
    assert f == PINNED[(fn, dtype)]
    # at the pinned frac the format spans exactly [-RANGE, RANGE); one bit finer and it cannot hold RANGE
    assert (RANGE[fn] << f) == (1 << magnitude_bits(dtype))
    assert (RANGE[fn] << (f + 1)) > (1 << magnitude_bits(dtype))
    assert max_frac_for(fn, dtype) == f


@pytest.mark.parametrize(('fn', 'dtype'), sorted(PINNED))
def test_frac_rule_refuses_one_bit_above_pinned_and_accepts_pinned(fn, dtype):
    top = PINNED[(fn, dtype)]
    check_frac_range('act', fn, dtype, top)  # must not refuse: the pinned frac itself
    check_frac_range('act', fn, dtype, top - 1)  # coarser is always fine (the clamp is live)
    assert frac_fits_range(fn, dtype, top) and not frac_fits_range(fn, dtype, top + 1)
    with pytest.raises(ConfigRefused, match='fewer integer bits'):
        check_frac_range('act', fn, dtype, top + 1)


def test_frac_rule_names_the_int8_tensor_frac():
    # elu int8 frac 7 (the case the user caught): the core is int16 at frac 15, the tensor limit is 4
    with pytest.raises(ConfigRefused, match=r'at most frac 12 \(frac 4 on the int8 tensor\)'):
        check_frac_range('act', 'elu', 'int16', 15, wide=True)
    check_frac_range('act', 'elu', 'int16', 12, wide=True)  # int8 frac 4: exactly the range


def test_frac_rule_has_no_range_for_relu_and_linear():
    assert max_frac_for('relu', 'int16') == float('inf')
    check_frac_range('act', 'relu', 'int16', 15)


def test_frac_rule_runs_first_in_check_horner_params():
    # elu int16 frac 15 degree 1 used to reach the acc32 guard; the frac rule now speaks first, on both generations
    for generation in ('AIE', 'AIE-ML'):
        with pytest.raises(ConfigRefused, match='fewer integer bits'):
            check_horner_params('act', 'elu', 'int16', 15, 1, 0, generation)
    # the int32 twin the acc32 guard never covered (elu degree 1 frac 31 overflows acc64 on AIE-ML)
    with pytest.raises(ConfigRefused, match='fewer integer bits'):
        check_horner_params('act', 'elu', 'int32', 31, 1, 0, 'AIE-ML')
    # positive controls: the pinned frac resolves at degree 1 and at the default degree
    check_horner_params('act', 'elu', 'int16', 12, 1, 0, 'AIE-ML')
    check_horner_params('act', 'elu', 'int16', 12, 5, 0, 'AIE')
    check_horner_params('act', 'tanh', 'int16', 13, 7, 0, 'AIE-ML')
    check_horner_params('act', 'gelu', 'int32', 29, 7, 0, 'AIE-ML')


# ---- the acc32 guard (ERR-023), kept as defence in depth behind the frac rule ------------------------------------


def test_acc32_guard_negative_control_refuses_elu_degree1_frac15_on_aie_ml():
    assert acc32_overflows('elu', 'int16', 15, 1, 'AIE-ML')


@pytest.mark.parametrize(
    ('fn', 'dtype', 'frac', 'degree'),
    [
        ('elu', 'int16', 14, 1),  # one bit coarser
        ('elu', 'int16', 15, 2),  # one degree higher
        ('gelu', 'int16', 15, 1),  # the other tail function
        ('tanh', 'int16', 15, 1),
        ('sigmoid', 'int16', 15, 1),
        ('elu', 'int32', 28, 1),
    ],
)
def test_acc32_guard_positive_controls_do_not_fire(fn, dtype, frac, degree):
    assert not acc32_overflows(fn, dtype, frac, degree, 'AIE-ML')


def test_acc32_guard_generation_control():
    # gen1 (AIE) accumulates int16 products in 48 bits and holds the value: measured PASS on x86sim and aiesim
    # (X_g1_elu_int8_f7_d1_s0_st_id_{x86,aie}, 2026-12-16); gen2 (AIE-ML) wraps at 32 bits
    assert acc32_overflows('elu', 'int16', 15, 1, 'AIE-ML')
    assert not acc32_overflows('elu', 'int16', 15, 1, 'AIE')
    assert acc32_overflows('elu', 'int16', 15, 1, 'AIE-MLV2')  # anything that is not AIE is treated as acc32


def test_acc32_guard_is_a_single_point_inside_the_frac_rule():
    """The guard set is contained in what the frac rule refuses: every (fn, dtype, frac, degree) the guard flags has
    frac above pinned. If a new coefficient set ever creates an overflow INSIDE the frac rule, this test fails and
    the project-side measurement test (test_guards.py) says where."""
    for fn in FNS:
        for dtype in ('int16', 'int32'):
            for frac in range(0, magnitude_bits(dtype) + 1):
                for degree in range(1, 14):
                    if acc32_overflows(fn, dtype, frac, degree, 'AIE-ML'):
                        assert frac > pinned_frac(fn, dtype), (fn, dtype, frac, degree)
