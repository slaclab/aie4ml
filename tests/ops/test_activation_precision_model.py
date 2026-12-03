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
