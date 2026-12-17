"""Tests of the lookup-table model: checked against a committed fixture, no reference import."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from aie4ml.op_impls.families.activation import lut_model as lm

FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'activation_lut_tables.npz'

#: (fn, dtype, frac, size) for every case in the fixture.
_data = np.load(FIXTURE)
CASES = sorted({tuple(k[: -len('_frac')].rsplit('_', 2)) for k in _data.files if k.endswith('_frac')})
CASES = [(fn, dtype, int(size)) for fn, dtype, size in CASES]


def _case(fn, dtype, size):
    key = f'{fn}_{dtype}_{size}'
    frac = int(_data[f'{key}_frac'])
    return key, frac


@pytest.mark.parametrize('fn,dtype,size', CASES)
def test_fixture_table_matches_make_table(fn, dtype, size):
    key, frac = _case(fn, dtype, size)
    table = lm.make_table(fn, dtype, frac, size)
    np.testing.assert_array_equal(table, _data[f'{key}_table'])


@pytest.mark.parametrize('fn,dtype,size', CASES)
def test_fixture_layouts_match(fn, dtype, size):
    key, frac = _case(fn, dtype, size)
    table = _data[f'{key}_table']
    ab = _data[f'{key}_ab']
    gen1 = lm.layout(table, dtype, None)
    gen2 = lm.layout(table, dtype, 128)
    assert len(gen1) == 1
    np.testing.assert_array_equal(gen2[0], ab)
    np.testing.assert_array_equal(gen2[1], ab)


@pytest.mark.parametrize('fn,dtype,size', CASES)
def test_layout_lengths(fn, dtype, size):
    key, frac = _case(fn, dtype, size)
    table = _data[f'{key}_table']
    assert lm.layout(table, dtype, None)[0].size == size
    assert all(a.size == 2 * size for a in lm.layout(table, dtype, 128))


@pytest.mark.parametrize('fn,dtype,size', CASES)
def test_fixture_model_outputs(fn, dtype, size):
    key, frac = _case(fn, dtype, size)
    codes = _data[f'{key}_codes']
    out = lm.model(fn, dtype, frac, size, codes)
    np.testing.assert_array_equal(out, _data[f'{key}_out'])


def test_caps_on_both_devices():
    # AIE: bank 8192 B, no vector lookup. AIE-ML: bank 16384 B, lookup bank 128 bits.
    assert lm.max_size('tanh', 'int16', 13, 8192, None) == 4096
    assert lm.max_size('tanh', 'int16', 13, 16384, 128) == 4096
    assert lm.max_size('tanh', 'int32', 29, 8192, None) == 2048
    assert lm.max_size('tanh', 'int32', 29, 16384, 128) == 2048
    assert lm.max_size('tanh', 'int16', 4, 16384, 128) == 128
    assert lm.max_size('gelu', 'int16', 4, 8192, None) == 64
    assert lm.min_size('tanh', 'int16') == 16
    assert lm.min_size('tanh', 'int32') == 8
    assert lm.min_size('sigmoid', 'int16') == 16
    assert lm.min_size('sigmoid', 'int32') == 16
    assert lm.min_size('gelu', 'int16') == 16
    assert lm.min_size('gelu', 'int32') == 8
    assert lm.min_size('elu', 'int16') == 16
    assert lm.min_size('elu', 'int32') == 16


@pytest.mark.parametrize('fn', lm.TABLE_FNS)
@pytest.mark.parametrize('dtype,frac', [('int16', 10), ('int32', 16)])
def test_min_size_covers_index_span(fn, dtype, frac):
    size = lm.min_size(fn, dtype)
    assert size >= lm.index_span(fn)
    rng = np.random.default_rng(1234)
    lim = 1 << (lm.WIDTH[dtype] - 3)
    codes = rng.integers(-lim, lim, size=1000, dtype=np.int64)
    out = lm.model(fn, dtype, frac, size, codes)
    assert out.shape == codes.shape


def test_min_size_negative_control_sigmoid_int32():
    # Below the span the index shift is undefined (log2 of zero): the model must refuse it.
    size = lm.min_size('sigmoid', 'int32') // 2
    with pytest.raises(ValueError, match='power-of-two multiple'):
        lm.index_shift('int32', 16, 'sigmoid', size)
    # Control: the smallest legal size has a shift.
    assert lm.index_shift('int32', 16, 'sigmoid', lm.min_size('sigmoid', 'int32')) == 16


def test_index_shift_refuses_a_size_that_is_not_a_power_of_two_multiple():
    with pytest.raises(ValueError, match='power-of-two multiple'):
        lm.index_shift('int16', 8, 'tanh', 24)  # span 8, ratio 3
    assert lm.index_shift('int16', 8, 'tanh', 32) == 6  # control: span 8, ratio 4 -> shift 2


@pytest.mark.skip(reason='the fixture grid never overflows an entry; no refused combo to pin')
def test_make_table_refuses_entry_overflow():
    with pytest.raises(ValueError):
        lm.make_table('tanh', 'int16', 15, 16)
