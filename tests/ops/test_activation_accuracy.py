"""accuracy.report: warn (never refuse) above WARN_LSB output LSB, and name the most accurate alternative."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from aie4ml.op_impls.families.activation import accuracy as A
from aie4ml.op_impls.families.activation import lut_model
from aie4ml.op_impls.families.activation.precision_model import AMAX, FIT_ERROR

DEV = SimpleNamespace(bank_mem_bytes=16384, lookup_bank_bits=None)


def test_fit_table_covers_every_header_degree():
    assert {fn: sorted(t) for fn, t in FIT_ERROR.items()} == {fn: sorted(t) for fn, t in AMAX.items()}
    for t in FIT_ERROR.values():  # the error never grows with the degree
        errs = [t[d] for d in sorted(t)]
        assert all(b <= a for a, b in zip(errs, errs[1:]))


@pytest.mark.parametrize('fn', ['tanh', 'sigmoid', 'gelu', 'elu'])
def test_lut_error_is_the_brute_force_max_int8(fn):
    frac, size = 4, 1024
    codes = np.arange(-128, 128)
    x = codes * 2.0**-frac
    keep = np.abs(x) <= A.RANGE[fn]
    y = lut_model.model_wide(fn, frac, size, codes) * 2.0 ** -lut_model.wide_entry_frac(fn, frac)
    want = np.abs(y - lut_model.fn_value(fn, x))[keep].max()
    assert A.lut_error(fn, 'int8', frac, size) == pytest.approx(want)


def test_below_threshold_is_info_only(caplog):
    with caplog.at_level(logging.INFO, logger=A.__name__):
        A.report('L', 'gelu', 'int8', 5, 6, DEV, size=2048)
    assert [r.levelno for r in caplog.records] == [logging.INFO]


def test_above_threshold_warns_with_the_best_alternative(caplog):
    with caplog.at_level(logging.INFO, logger=A.__name__):
        est = A.report('L', 'tanh', 'int16', 13, 14, DEV, degree=7)
    (rec,) = caplog.records
    assert rec.levelno == logging.WARNING
    assert est.error * 2**14 > A.WARN_LSB
    assert 'most accurate alternative: lut size' in rec.getMessage()  # best first


def test_fused_alternative_says_unfuse(caplog):
    with caplog.at_level(logging.WARNING, logger=A.__name__):
        A.report('L', 'tanh', 'int16', 13, 14, DEV, degree=7, standalone=False)
    assert 'unfused (fuse_activation off), lut' in caplog.records[0].getMessage()


def test_negative_control_threshold_matters(caplog, monkeypatch):
    monkeypatch.setattr(A, 'WARN_LSB', 1)
    with caplog.at_level(logging.INFO, logger=A.__name__):
        A.report('L', 'elu', 'int8', 4, 4, DEV, degree=5)
    assert caplog.records[0].levelno == logging.WARNING
