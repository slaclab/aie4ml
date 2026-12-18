"""int8 activation through the int16 table: the model against a fixture generated from the project's act_model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aie4ml.op_impls.families.activation import lut_model as lm

_data = np.load(Path(__file__).resolve().parent / 'fixtures' / 'activation_lut_wide.npz')
CASES = [(fn, size) for fn in lm.TABLE_FNS for size in (1024, 4096)]


@pytest.mark.parametrize('fn,size', CASES)
def test_model_wide_matches_fixture(fn, size):
    key = f'{fn}_{size}'
    frac = int(_data[f'{key}_frac'])
    np.testing.assert_array_equal(lm.model_wide(fn, frac, size, _data['codes']), _data[f'{key}_out'])
    assert lm.wide_entry_frac(fn, frac) == int(_data[f'{key}_qout'])


@pytest.mark.parametrize('fn', lm.TABLE_FNS)
def test_model_wide_is_the_rounded_function_at_4096(fn):
    frac = int(_data[f'{fn}_4096_frac'])
    q = lm.wide_entry_frac(fn, frac)
    x = _data['codes'] * 2.0**-frac
    ideal = np.clip(np.rint(lm.fn_value(fn, x) * 2.0**q), -128, 127)
    out = lm.model_wide(fn, frac, 4096, _data['codes'])
    assert np.max(np.abs(out - ideal)) <= 1
    assert np.sum(out != ideal) <= 4


@pytest.mark.parametrize(
    'fn,dtype,top',
    [('gelu', 'int16', 13), ('elu', 'int16', 12), ('gelu', 'int32', 29), ('elu', 'int32', 28), ('tanh', 'int16', None)],
)
def test_max_frac_of_residual_tables(fn, dtype, top):
    assert lm.max_frac(fn, dtype) == top
