# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""Activation ops: Relu, Tanh, Sigmoid, Gelu, Elu."""

from __future__ import annotations

from ....aie_types import FloatIntent
from ..context import OnnxImportContext
from ..registry import onnx_handler
from ..utils import attr


@onnx_handler('Relu')
def _relu(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    if len(node.input) != 1:
        raise ValueError(f'{node_name}: Relu must have exactly 1 input.')
    src = ctx.source_for(node.input[0], node_name)
    out_name = node.output[0]
    ctx.propagate_order(node.input[0], out_name)  # elementwise: any axis order passes through
    ctx.emit(
        'activation',
        node_name,
        inputs=[src],
        outputs=[(out_name, src.shape, src.precision)],
        roles=['lhs'],
        metadata={'activation': 'relu', 'layer_class': 'Activation', 'source_layer': node_name},
        directives=directives,
    )


def _emit_function(ctx: OnnxImportContext, node, node_name: str, directives: dict, function: str) -> None:
    """An activation function the Act:: kernels compute (activation family). Its output precision is left unset: the
    QuantizeLinear behind it pins it (a pinned precision is checked by the family like any `act_precision`), or
    `act_precision: auto` derives it. A float source (no QuantizeLinear) gives a float activation, which writes its
    input's float format."""
    if len(node.input) != 1:
        raise ValueError(f'{node_name}: {node.op_type} must have exactly 1 input.')
    src = ctx.source_for(node.input[0], node_name)
    out_name = node.output[0]
    ctx.propagate_order(node.input[0], out_name)  # elementwise: any axis order passes through
    ctx.emit(
        'activation',
        node_name,
        inputs=[src],
        outputs=[(out_name, src.shape, src.precision if isinstance(src.precision, FloatIntent) else None)],
        roles=['lhs'],
        metadata={'activation': function, 'layer_class': 'Activation', 'source_layer': node_name},
        directives=directives,
    )


@onnx_handler('Tanh')
def _tanh(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    _emit_function(ctx, node, node_name, directives, 'tanh')


@onnx_handler('Sigmoid')
def _sigmoid(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    _emit_function(ctx, node, node_name, directives, 'sigmoid')


@onnx_handler('Gelu')
def _gelu(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    approximate = attr(node, 'approximate', 'none')
    if isinstance(approximate, bytes):
        approximate = approximate.decode()
    if approximate != 'none':
        raise ValueError(
            f'{node_name}: Gelu approximate={approximate!r} is not supported; the activation kernel computes the exact '
            "(erf) gelu, i.e. approximate='none'."
        )
    _emit_function(ctx, node, node_name, directives, 'gelu')


@onnx_handler('Elu')
def _elu(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    alpha = float(attr(node, 'alpha', 1.0))
    if alpha != 1.0:
        raise ValueError(
            f'{node_name}: Elu with alpha={alpha:g} is not supported; '
            'the activation kernel computes elu with alpha 1 only.'
        )
    _emit_function(ctx, node, node_name, directives, 'elu')
