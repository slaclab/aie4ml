"""Float activations (F-001 P1): float32 on AIE (gen1), bfloat16 on AIE-ML (gen2), both methods, standalone only.

Write-only: the lowering and the models. The x86sim check against the project's measured reference model
(activation_functions/test/act_model.py) is a project-side run, logged in logs/F-001/p1_x86_matrix_*.txt.
"""

from __future__ import annotations

import os

import ml_dtypes
import numpy as np
import pytest
from aie4ml.errors import ConfigRefused
from aie4ml.op_impls.families.activation import lut_model
from aie4ml.op_impls.families.activation.activation import check_act_format
from aie4ml.op_impls.families.activation.precision_model import float_max_degree
from helpers import PART as _DEFAULT_PART
from helpers import TensorProto, helper, lower, make_model, numpy_helper

PART_GEN2 = os.environ.get('AIE4ML_TEST_PART', _DEFAULT_PART)
PART_GEN1 = 'xilinx_vck190_base'
FNS = ('tanh', 'sigmoid', 'gelu', 'elu')
OPS = {'tanh': 'Tanh', 'sigmoid': 'Sigmoid', 'gelu': 'Gelu', 'elu': 'Elu'}
#: generation -> (part, ONNX element type, aie4ml format)
GENS = {
    'AIE-ML': (PART_GEN2, TensorProto.BFLOAT16, 'bfloat16'),
    'AIE': (PART_GEN1, TensorProto.FLOAT, 'float32'),
}
ROWS, F = 8, 64


def _model(fn: str, elem_type: int):
    """x -> identity MatMul -> fn -> y, all in one float format (the activation needs a producer)."""
    w = np.eye(F, dtype=np.float32)
    if elem_type == TensorProto.BFLOAT16:
        bits = (w.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        wt = helper.make_tensor('w', TensorProto.BFLOAT16, [F, F], bits, raw=True)
    else:
        wt = numpy_helper.from_array(w, 'w')
    nodes = [
        helper.make_node('MatMul', ['x', 'w'], ['h'], name='fc'),
        helper.make_node(OPS[fn], ['h'], ['y'], name='act'),
    ]
    return make_model(
        f'float_{fn}',
        nodes=nodes,
        inputs=[('x', elem_type, [ROWS, F])],
        outputs=[('y', elem_type, [ROWS, F])],
        initializers=[wt],
        opset=20,
    )


def _act(tmp_path, generation, fn, directives):
    part, et, _ = GENS[generation]
    ctx = lower(_model(fn, et), tmp_path, {'act': directives} if directives else None, part=part)
    return ctx, ctx.ir.execution.get('act_aie')


# ---- the table model -----------------------------------------------------------------------------------------


@pytest.mark.parametrize('dtype', ['float32', 'bfloat16'])
@pytest.mark.parametrize('fn', FNS)
def test_a_float_table_holds_values_and_travels_as_its_bits(fn, dtype):
    table = lut_model.make_table(fn, dtype, 0, 256)
    np_t = ml_dtypes.bfloat16 if dtype == 'bfloat16' else np.float32
    assert table.dtype == np.dtype(np_t)
    bits = lut_model.stored(table, dtype)
    assert bits.dtype == (np.uint16 if dtype == 'bfloat16' else np.uint32)
    assert np.array_equal(bits.view(np_t), table)
    assert lut_model.entry_frac(dtype, 0, fn) == 0
    assert lut_model.max_frac(fn, dtype) is None


@pytest.mark.parametrize(('dtype', 'cap'), [('float32', 2048), ('bfloat16', 4096)])
def test_a_float_table_is_capped_by_the_header_bank_assert_only(dtype, cap):
    """No addressability or shift limit: 2 * size * stored <= Act::BANK_BYTES (16384), within the device bank."""
    for fn in FNS:
        assert lut_model.max_size(fn, dtype, 0, 65536, None) == cap
        assert lut_model.max_size(fn, dtype, 0, 65536, 128) == cap
        assert lut_model.min_size(fn, dtype) == max(32 // lut_model.STORE_BYTES[dtype], lut_model.index_span(fn))


def test_the_float_index_multiplies_by_a_power_of_two():
    # tanh: span 8, size 256 -> x * 32
    assert lut_model.index_shift('bfloat16', 0, 'tanh', 256) == 5
    assert lut_model.index_shift('float32', 0, 'gelu', 256) == 6  # folded: span 4


def test_the_bfloat16_index_floors_and_the_float32_index_rounds_half_to_even():
    """At the midpoint between two buckets the two generations pick different entries (measured on x86sim)."""
    x = np.array([1.0 / 64 + 1.0 / 32 * 3], dtype=np.float32)  # tanh size 256: x * 32 = 3.5
    bf = lut_model.model('tanh', 'bfloat16', 0, 256, x)
    fp = lut_model.model('tanh', 'float32', 0, 256, x)
    tb, tf = lut_model.make_table('tanh', 'bfloat16', 0, 256), lut_model.make_table('tanh', 'float32', 0, 256)
    assert bf[0] == tb[128 + 3]
    assert fp[0] == tf[128 + 4]


# ---- the degree cap -------------------------------------------------------------------------------------------

CAPS = {
    ('tanh', 'float32'): 13,
    ('gelu', 'float32'): 13,
    ('sigmoid', 'float32'): 9,
    ('elu', 'float32'): 9,
    ('tanh', 'bfloat16'): 9,
    ('sigmoid', 'bfloat16'): 7,
    ('gelu', 'bfloat16'): 7,
    ('elu', 'bfloat16'): 5,
}


@pytest.mark.parametrize(('fn', 'dtype'), sorted(CAPS))
def test_float_degree_cap(fn, dtype):
    """float32 is native fp32 (the by-range cap); bfloat16 is the int16 core at 15 - log2(RANGE)."""
    assert float_max_degree(fn, dtype) == CAPS[(fn, dtype)]


# ---- formats per generation -----------------------------------------------------------------------------------


@pytest.mark.parametrize('method', ['horner', 'lut'])
def test_each_generation_takes_its_own_float_and_refuses_the_other_by_name(method):
    check_act_format('a', 'bfloat16', 'AIE-ML', method)
    check_act_format('a', 'float32', 'AIE', method)
    with pytest.raises(ConfigRefused, match='use bfloat16 on AIE-ML'):
        check_act_format('a', 'float32', 'AIE-ML', method)
    with pytest.raises(ConfigRefused, match='no bfloat16 vector type'):
        check_act_format('a', 'bfloat16', 'AIE', method)


# ---- lowering -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize('generation', sorted(GENS))
@pytest.mark.parametrize('method', ['horner', 'lut'])
@pytest.mark.parametrize('fn', FNS)
def test_a_float_activation_resolves_in_its_own_format(tmp_path, generation, method, fn):
    _, inst = _act(tmp_path, generation, fn, {'method': method})
    cfg, fmt = inst.config, GENS[generation][2]
    assert cfg.precision['lhs'].format == fmt
    assert cfg.precision['output'].format == fmt
    assert (cfg.shift, cfg.out_q, cfg.vec_size, cfg.accumulator_tag) == (0, 0, 16, 'accfloat')
    if method == 'horner':
        assert cfg.flags.degree == min(7, CAPS[(fn, fmt)])
    else:
        assert cfg.flags.lut_size == min(lut_model.DEFAULT_SIZE[fn], 2048 if fmt == 'float32' else 4096)
        table = np.asarray(cfg.lut_tables[0], dtype=np.uint16 if fmt == 'bfloat16' else np.uint32)
        if generation == 'AIE':  # gen1: one plain table
            assert np.array_equal(table, lut_model.stored(lut_model.make_table(fn, fmt, 0, cfg.flags.lut_size), fmt))


@pytest.mark.parametrize('generation', sorted(GENS))
def test_a_float_degree_above_the_cap_is_refused(tmp_path, generation):
    fmt = GENS[generation][2]
    cap = CAPS[('elu', fmt)]
    _act(tmp_path / 'ok', generation, 'elu', {'method': 'horner', 'horner_degree': cap})
    with pytest.raises(Exception, match=f'exceeds the measured cap {cap}'):
        _act(tmp_path / 'bad', generation, 'elu', {'method': 'horner', 'horner_degree': cap + 1})


@pytest.mark.parametrize('generation', sorted(GENS))
def test_a_float_table_above_the_cap_is_refused(tmp_path, generation):
    cap = 2048 if GENS[generation][2] == 'float32' else 4096
    _act(tmp_path / 'ok', generation, 'tanh', {'method': 'lut', 'lut_size': cap})
    with pytest.raises(Exception, match=f'at most {cap}'):
        _act(tmp_path / 'bad', generation, 'tanh', {'method': 'lut', 'lut_size': 2 * cap})


@pytest.mark.parametrize('generation', sorted(GENS))
def test_a_float_horner_is_not_fused_into_its_producer(tmp_path, generation):
    ctx, inst = _act(tmp_path, generation, 'tanh', {})
    assert inst is not None
    assert 'fused_activation' not in ctx.ir.execution.get('fc_aie').node.attributes


@pytest.mark.parametrize('generation', sorted(GENS))
def test_auto_precision_keeps_the_float_format(tmp_path, generation):
    _, inst = _act(tmp_path, generation, 'gelu', {'method': 'horner', 'act_precision': 'auto'})
    fmt = GENS[generation][2]
    assert inst.config.precision['output'].format == fmt


def test_float32_stimulus_text_round_trips():
    """The simulator stimulus files carry float32 exactly. Seven significant digits (the old ':e') moved 1372 of 2048
    inputs of a gen1 identity MatMul by up to 6 ulp, which read as an activation error; the control shows it."""
    import io

    from aie4ml.simulation import _write_values

    x = np.linspace(-6, 6, 2048).astype(np.float32)
    buf = io.StringIO()
    _write_values(buf, x, 4)
    back = np.array(buf.getvalue().split(), dtype=np.float32)
    assert np.array_equal(back.view(np.uint32), x.view(np.uint32))
    seven = np.array([f'{float(v):e}' for v in x], dtype=np.float32)
    assert np.count_nonzero(seven.view(np.uint32) != x.view(np.uint32)) > 0


# ---- x86sim (requires Vitis)----------------------------------------------------------------------------------


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('generation', sorted(GENS))
@pytest.mark.parametrize('method', ['lut', 'horner'])
def test_x86_float_gelu(tmp_path, generation, method):
    """gelu (folded and residual, the hardest table shape) through x86sim on each generation: the LUT is bit-exact
    against lut_model; Horner is within the fit error of the true function (plus the float32 chain's rounding
    and one output ulp)."""
    from aie4ml.frontends.onnx import from_onnx
    from aie4ml.op_impls.families.activation.precision_model import FIT_ERROR, FP32_HORNER_ROUNDING, RANGE

    part, et, fmt = GENS[generation]
    np_t = ml_dtypes.bfloat16 if fmt == 'bfloat16' else np.float32
    config = {'Part': part, 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': {'act': {'method': method}}}
    model = from_onnx(_model('gelu', et), config, output_dir=tmp_path / 'proj', project_name='proj')
    model.compile()
    cfg = model.context.ir.execution.get('act_aie').config

    r = RANGE['gelu']
    x = np.linspace(-1.5 * r, 1.5 * r, ROWS * F).astype(np_t).astype(np.float32).reshape(ROWS, F)
    # the simulator's text output, parsed to float64, is the kernel's value only once narrowed back to its own format
    y = np.asarray(model.predict({'x': x}, simulator='x86'), dtype=np.float64).reshape(-1)[: ROWS * F]
    y = y.astype(np_t).astype(np.float64)
    xv = x.reshape(-1).astype(np.float64)
    if method == 'lut':
        ref = np.asarray(lut_model.model('gelu', fmt, 0, cfg.flags.lut_size, x.reshape(-1)), dtype=np.float64)
        assert np.array_equal(y, ref)
        # control: the half-size table differs
        alt = np.asarray(lut_model.model('gelu', fmt, 0, cfg.flags.lut_size // 2, x.reshape(-1)), dtype=np.float64)
        assert not np.array_equal(y, alt)
    else:
        inside = np.abs(xv) <= r
        ulp = 2.0 ** (np.floor(np.log2(r)) - (7 if fmt == 'bfloat16' else 22))
        err = np.abs(y - lut_model.fn_value('gelu', xv))[inside]
        # the float32 chain's own rounding (gen1) on top of the fit error, ERR-034; bfloat16 runs the int16 core
        chain = FP32_HORNER_ROUNDING['gelu'][cfg.flags.degree] if fmt == 'float32' else 0.0
        assert err.max() <= FIT_ERROR['gelu'][cfg.flags.degree] + chain + ulp
