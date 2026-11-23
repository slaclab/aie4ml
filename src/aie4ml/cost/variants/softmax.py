"""Softmax over the last axis of int8 scores: its workload features, the kernel parameters its code does not read,
and how calibration exercises it."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from ...errors import ConfigRefused
from ...op_impls.families.softmax.common import validate_hccs_params
from . import CalibrationSpace, CostDescriptor, Model
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

FRAC = 4  # the scores' fraction bits
# One HCCS parameter set, as the Softmax tests check it (tests/ops/test_softmax.py): its values change no code, only
# the probabilities; B bounds the columns (cols * B <= 32767).
HCCS = {'param_sets': 1, 'B': [256], 'S': [4], 'Dmax': [64], 'inv_shift': 15, 'use_clb': True}
OUT_FRAC = {8: 8, 16: 15}  # uint8 Q8 or int16 Q15 probabilities, as the kernels emit them


def _softmax_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """Its passes' loops: over bands of microtile rows and their microtile columns (tiled), or over rows and their
    vectors (linear)."""
    if params['layout'] == 'tiled':
        return params['rows'] // params['microtile.outer'], params['cols'] // params['microtile.inner']
    return params['rows'], params['cols'] // params['vec_size']


def _softmax_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """Softmax over `point`'s cols of each of its rows, by the variant's approximation and layout."""
    from onnx import helper

    if length != 1:
        raise ValueError(f'{variant.variant_id} runs on one tile: no chain of {length}.')
    rows, cols, out = point['rows'], point['cols'], point['out_bits']
    inputs = {'x_q': (8, False, (rows, cols))}
    inits = quant('x', 8, FRAC) + quant('p', out, OUT_FRAC[out], unsigned=out == 8)
    nodes = [dequantize('x', 'x'), helper.make_node('Softmax', ['x'], ['sm'], name='sm', axis=-1)]
    nodes += requantize('sm', 'p', 'y')
    directives = {'approximation': variant.approximation, 'layout': variant.layout_name}
    if variant.approximation == 'hccs':
        try:  # the one parameter set sums so many columns at most: no valid model beyond
            validate_hccs_params(HCCS, cols=cols, param_sets=HCCS['param_sets'])
        except ValueError as error:
            raise ConfigRefused(f'{name}: {error}') from error
        directives['hccs'] = HCCS
    graph = model(name, nodes, [graph_input(n, b, s, u) for n, (b, u, s) in inputs.items()], (rows, cols), inits)
    return graph, {'sm': directives}, zeros(inputs)


SOFTMAX = CostDescriptor(
    features=('rows', 'cols'),
    not_code=(
        # constants the kernel computes with, never branches on: HCCS's tables and shift, exp's scale; a fraction
        # only sets them
        'hccs',
        'packed_hccs',
        'inv_shift',
        'exp_k',
        'exp_kq',
        'precision.*.frac',
        # read by the graph only, never by a kernel's run code
        'parallelism',
        'alternating_horizontal',
        'io_views',
        'io_route',
    ),
    space=CalibrationSpace(
        choices={'out_bits': (8, 16)},
        # rows and columns in the steps the kernels take them (a microtile, a vector): each pass's loop class is
        # sampled at many trip counts; HCCS's one parameter set sums 64 columns at most
        shape={'rows': (1, 2, 4, *range(8, 129, 8)), 'cols': tuple(range(8, 257, 8))},
        lengths=(1,),
        build=_softmax_model,
    ),
    trips=_softmax_trips,
)
