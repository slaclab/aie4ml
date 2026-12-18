"""ONNX Tanh / Sigmoid / Gelu / Elu lower to the activation family (write-only: no simulator)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from helpers import PART as _DEFAULT_PART
from helpers import TensorProto, helper, lower, make_model, numpy_helper

# upstream pins the 2026.1 platform; AIE4ML_TEST_PART selects the installed one
# (Vitis 2025.1: xilinx_vek280_base_202510_1)
PART = os.environ.get('AIE4ML_TEST_PART', _DEFAULT_PART)

ROWS, FEATURES = 8, 64
FRAC_IN, FRAC_OUT = 10, 13


def _qparams(prefix: str, frac: int, elem_type: int = TensorProto.INT16) -> list:
    return [
        helper.make_tensor(f'{prefix}_scale', TensorProto.FLOAT, [], [2.0**-frac]),
        helper.make_tensor(f'{prefix}_zp', elem_type, [], [0]),
    ]


def _model(op_type: str, opset: int = 20, elem_type: int = TensorProto.INT16, frac_in: int = FRAC_IN, **attrs):
    """x (int16, frac 10) -> Dense -> Q (int16, frac 10) -> op -> Q (int16, frac 13): the activation has a producer,
    as the family needs one."""
    nodes = [
        helper.make_node('DequantizeLinear', ['x_q', 'x_scale', 'x_zp'], ['x'], name='x_dq'),
        helper.make_node('DequantizeLinear', ['w_q', 'w_scale', 'w_zp'], ['w'], name='w_dq'),
        helper.make_node('MatMul', ['x', 'w'], ['mm'], name='fc'),
        helper.make_node('QuantizeLinear', ['mm', 'h_scale', 'h_zp'], ['h_q'], name='h_q'),
        helper.make_node('DequantizeLinear', ['h_q', 'h_scale', 'h_zp'], ['h'], name='h_dq'),
        helper.make_node(op_type, ['h'], ['act'], name='act', **attrs),
        helper.make_node('QuantizeLinear', ['act', 'y_scale', 'y_zp'], ['y_q'], name='y_q'),
        helper.make_node('DequantizeLinear', ['y_q', 'y_scale', 'y_zp'], ['y'], name='y_dq'),
    ]
    return make_model(
        f'onnx_{op_type.lower()}',
        nodes=nodes,
        inputs=[('x_q', elem_type, [ROWS, FEATURES])],
        outputs=[('y', TensorProto.FLOAT, [ROWS, FEATURES])],
        initializers=[
            *_qparams('x', frac_in, elem_type),
            *_qparams('w', 5 if elem_type == TensorProto.INT8 else 8, elem_type),
            *_qparams('h', frac_in, elem_type),
            *_qparams('y', FRAC_OUT if elem_type == TensorProto.INT16 else 6, elem_type),
            numpy_helper.from_array(
                np.ones((FEATURES, FEATURES), dtype=np.int8 if elem_type == TensorProto.INT8 else np.int16), 'w_q'
            ),
        ],
        opset=opset,
    )


FUNCTIONS = [('Tanh', 'tanh'), ('Sigmoid', 'sigmoid'), ('Gelu', 'gelu'), ('Elu', 'elu')]


@pytest.mark.parametrize('op_type, function', FUNCTIONS)
def test_the_lut_runs_as_an_activation_node(tmp_path, op_type, function):
    ctx = lower(_model(op_type), tmp_path, {'act': {'method': 'lut', 'act_precision': 'auto'}}, part=PART)
    nodes = [node for node in ctx.ir.logical if node.op_type == 'activation' and not node.is_folded_view]
    assert [node.metadata['activation'] for node in nodes] == [function]
    assert nodes[0].directives['method'] == 'lut'


@pytest.mark.parametrize('op_type, function', FUNCTIONS)
def test_the_horner_function_fuses_into_its_dense(tmp_path, op_type, function):
    ctx = lower(_model(op_type), tmp_path, {'act': {'act_precision': 'auto'}}, part=PART)
    assert [node.op_type for node in ctx.ir.logical if not node.is_folded_view] == ['dense']
    assert ctx.ir.execution.get('fc_aie').config.act.activation == function


def test_elu_with_another_alpha_is_refused(tmp_path):
    with pytest.raises(ValueError, match='alpha 1 only'):
        lower(_model('Elu', alpha=0.5), tmp_path, part=PART)


def test_the_tanh_approximation_of_gelu_is_refused(tmp_path):
    with pytest.raises(ValueError, match="approximate='tanh'"):
        lower(_model('Gelu', approximate='tanh'), tmp_path, part=PART)


@pytest.mark.parametrize('method', ['horner', 'lut'])
def test_int8_activation_resolves_on_aie_ml(tmp_path, method):
    """An int8 tensor runs through the int16 kernels on AIE-ML as on AIE (widen, int16 core, one narrow)."""
    model = _model('Tanh', elem_type=TensorProto.INT8, frac_in=5)
    ctx = lower(model, tmp_path, {'act': {'method': method, 'fuse_activation': False}}, part=PART)
    nodes = [node for node in ctx.ir.logical if node.op_type == 'activation' and not node.is_folded_view]
    assert len(nodes) == 1
    assert ctx.ir.execution.get('act_aie').config.wide
