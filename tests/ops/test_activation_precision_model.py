"""Pure-Python tests of precision_model.py: no aie4ml IR, no Vitis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from aie4ml.op_impls.families.activation import precision_model as pm

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'activation'


def test_out_q_tanh_degree7_frac10():
    """tanh horner degree 7 at frac 10 derives out_q=14."""
    assert pm.out_q_for('tanh', 'int16', 10, 7) == 14


def test_max_degree_elu_caps_at_high_frac():
    """elu's measured cap drops to 5 once frac > 11."""
    assert pm.max_degree_for('elu', 'int16', 13) == 5
    assert pm.max_degree_for('elu', 'int16', 11) == 7


def test_no_table_functions_have_no_cap_and_pass_through_frac():
    assert pm.max_degree_for('relu', 'int16', 10) == float('inf')
    assert pm.out_q_for('relu', 'int16', 10, 7) == 10
    assert pm.max_degree_for('linear', 'int32', 20) == float('inf')


def test_unsupported_dtype_raises_clear_error():
    with pytest.raises(ValueError, match='unsupported dtype'):
        pm.out_q_for('tanh', 'bfloat16', 10, 7)


def test_unknown_degree_raises_clear_error_not_keyerror():
    with pytest.raises(ValueError, match='no poly-fit data'):
        pm.out_q_for('tanh', 'int16', 10, 99)


@pytest.mark.parametrize('fn', ['tanh', 'sigmoid', 'gelu', 'elu'])
def test_cross_check_against_fixture(fn):
    """Every out_q and max_degree row of the committed fixture must match the vendored tables."""
    table = json.loads((FIXTURES / 'horner_precision.json').read_text())
    for row in table['out_q']:
        if row[0] != fn:
            continue
        _, dtype, frac, degree, out_q = row
        assert pm.out_q_for(fn, dtype, frac, degree) == out_q, row
    for row in table['max_degree']:
        if row[0] != fn:
            continue
        _, dtype, frac, cap = row
        assert pm.max_degree_for(fn, dtype, frac) == cap, row


def test_min_frac_for_odd_forms():
    """The minimum input frac for the odd-form u = x*x path; gelu/elu have no such minimum."""
    from aie4ml.op_impls.families.activation import precision_model as P

    got = [
        P.min_frac_for(f, d)
        for f, d in [
            ('tanh', 'int16'),
            ('sigmoid', 'int16'),
            ('tanh', 'int32'),
            ('sigmoid', 'int32'),
            ('gelu', 'int16'),
            ('elu', 'int32'),
        ]
    ]
    assert got == [5, 4, 13, 12, 1, 1]


@pytest.mark.parametrize(
    'fn, dtype, frac',
    [
        ('tanh', 'int16', 4),
        ('sigmoid', 'int16', 3),
        ('tanh', 'int32', 12),
        ('sigmoid', 'int32', 11),
        ('tanh', 'int32', 6),
        ('tanh', 'int32', 10),
    ],
)
def test_check_horner_params_refuses_low_odd_frac(fn, dtype, frac):
    """An odd-form input frac below its minimum is refused at convert time."""
    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import check_horner_params

    with pytest.raises(ConfigRefused, match='below the odd-form minimum frac'):
        check_horner_params('act', fn, dtype, frac, 3, 0)


@pytest.mark.parametrize(
    'fn, dtype, frac',
    [
        ('tanh', 'int16', 5),
        ('sigmoid', 'int16', 4),
        ('tanh', 'int32', 13),
        ('sigmoid', 'int32', 12),
        ('gelu', 'int16', 1),
    ],
)
def test_check_horner_params_admits_min_odd_frac(fn, dtype, frac):
    """Positive twin of the refusal: the minimum frac itself is admitted."""
    from aie4ml.op_impls.families.activation.activation import check_horner_params

    check_horner_params('act', fn, dtype, frac, 3, 0)


def test_horner_params_degree_above_table_is_config_refused():
    """A degree above the measured cap is a ConfigRefused, even when it is also above the coefficient table."""
    import types

    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import horner_params

    storage_in = types.SimpleNamespace(format='int16', frac=10, width=16)
    storage_out = types.SimpleNamespace(format='int16', frac=14, width=16)
    with pytest.raises(ConfigRefused, match='exceeds the measured cap 9'):
        horner_params('act', 'tanh', storage_in, storage_out, 14)


@pytest.mark.parametrize('dtype', ['int8', 'int32', 'uint8', 'uint16', 'uint32', 'bfloat16', 'float32', 'int4'])
@pytest.mark.parametrize('generation', ['AIE', 'AIE-ML'])
def test_check_act_format_refuses_unsupported(dtype, generation):
    """int8 and int16 are the activation input formats on either generation (int8 through the int16 kernels); int32
    is refused, as aie4ml writes no int32 tensor (user decision 2026-12-16). Each generation also takes its own float
    (float32 on AIE, bfloat16 on AIE-ML, F-001 P1) and refuses the other one by name."""
    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import check_act_format

    own_float = {'AIE': 'float32', 'AIE-ML': 'bfloat16'}[generation]
    if dtype in ('int8', own_float):
        for method in ('horner', 'lut'):
            check_act_format('act', dtype, generation, method)
        return
    match = 'is not supported on' if dtype in ('float32', 'bfloat16') else f'supported: {own_float}, int16, int8'
    for method in ('horner', 'lut'):
        with pytest.raises(ConfigRefused, match=match):
            check_act_format('act', dtype, generation, method)


@pytest.mark.parametrize('dtype', ['int16'])
@pytest.mark.parametrize('generation', ['AIE', 'AIE-ML'])
def test_check_act_format_admits_int16(dtype, generation):
    from aie4ml.op_impls.families.activation.activation import check_act_format

    check_act_format('act', dtype, generation)


def test_negative_shift_names_nearest_precision():
    """A negative output shift names the nearest working output precision and the degree cap."""
    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import check_horner_params

    with pytest.raises(ConfigRefused, match='would need a widen') as exc:
        check_horner_params('act', 'gelu', 'int16', 10, 7, -1)
    assert 'nearest working output: frac 9' in str(exc.value)


def test_horner_params_refuses_int8_rows():
    """A fused or other direct caller must not hand int8 rows to horner_params:
    the standalone int8 path converts first."""
    from types import SimpleNamespace

    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import horner_params

    with pytest.raises(ConfigRefused, match='int8 rows'):
        horner_params('act', 'tanh', SimpleNamespace(format='int8', frac=5), SimpleNamespace(frac=6), None)


def test_acc32_overflow_guard_refuses_elu_degree1_frac15():
    """The only (fn, int16 frac, degree) whose first Horner product leaves the 32-bit accumulator
    (measured over the whole int16 range, frac 0..15, degree 1..13): elu degree 1 at frac 15,
    which int8 frac 7 reaches when widened. Gen2 wraps."""
    from aie4ml.errors import ConfigRefused
    from aie4ml.op_impls.families.activation.activation import check_horner_params
    from aie4ml.op_impls.families.activation.precision_model import acc32_overflows

    assert acc32_overflows('elu', 'int16', 15, 1, 'AIE-ML')
    assert not acc32_overflows('elu', 'int16', 15, 1, 'AIE')  # gen1 holds 48 bits
    assert not acc32_overflows('elu', 'int16', 14, 1, 'AIE-ML')
    assert not acc32_overflows('elu', 'int16', 15, 2, 'AIE-ML')
    assert not acc32_overflows('gelu', 'int16', 15, 1, 'AIE-ML')
    assert not acc32_overflows('elu', 'int32', 28, 1, 'AIE-ML')
    # Since the frac rule (2026-12-16) int16 frac 15 is refused for elu before the acc32 guard can speak (pinned
    # frac 12), on both generations; the guard itself is exercised above and in test_activation_guards.py.
    with pytest.raises(ConfigRefused, match='fewer integer bits'):
        check_horner_params('act', 'elu', 'int16', 15, 1, 0, 'AIE-ML')
    with pytest.raises(ConfigRefused, match='fewer integer bits'):
        check_horner_params('act', 'elu', 'int16', 15, 1, 0, 'AIE')
    check_horner_params('act', 'elu', 'int16', 12, 1, 0, 'AIE-ML')
