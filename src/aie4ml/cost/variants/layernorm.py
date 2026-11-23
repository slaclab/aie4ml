"""LayerNorm over the last axis of int8 activations: its workload features, the kernel parameters its code does not
read, and how calibration exercises it."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from . import CalibrationSpace, CostDescriptor, Model
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

FRAC = 4  # the activations' fraction bits; epsilon 2^-8 is then one input code squared
EPS = 2.0**-8


def _layernorm_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """Its passes' loops: over bands of microtile rows and their microtile columns (tiled), or over rows and their
    vectors (linear)."""
    if params['layout'] == 'tiled':
        return params['rows'] // params['microtile.outer'], params['cols'] // params['microtile.inner']
    return params['rows'], params['cols'] // params['vec_size']


def _layernorm_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """LayerNorm over `point`'s cols of each of its rows, by the variant's layout (tiled: in the point's microtile)."""
    import numpy as np
    from onnx import helper, numpy_helper

    if length != 1:
        raise ValueError(f'{variant.variant_id} runs on one tile: no chain of {length}.')
    rows, cols = point['rows'], point['cols']
    rng = np.random.default_rng(cols)  # gamma and beta set only fraction bits, never the code
    inputs = {'x_q': (8, False, (rows, cols))}
    inits = (
        quant('x', 8, FRAC)
        + quant('y', 8, FRAC)
        + [
            numpy_helper.from_array(rng.uniform(0.5, 1.5, cols).astype(np.float32), 'gamma'),
            numpy_helper.from_array(rng.uniform(-0.5, 0.5, cols).astype(np.float32), 'beta'),
        ]
    )
    nodes = [
        dequantize('x', 'x'),
        helper.make_node('LayerNormalization', ['x', 'gamma', 'beta'], ['ln'], name='ln', epsilon=EPS),
    ]
    nodes += requantize('ln', 'y', 'y')
    directives = {'layout': variant.layout_name}
    if variant.layout_name == 'tiled':
        outer, inner = point['microtile']
        directives['microtiling'] = {'microtile_m': outer, 'microtile_n': inner}
    graph = model(name, nodes, [graph_input(n, b, s, u) for n, (b, u, s) in inputs.items()], (rows, cols), inits)
    return graph, {'ln': directives}, zeros(inputs)


LAYERNORM = CostDescriptor(
    features=('rows', 'cols'),
    not_code=(
        # constants the kernel shifts and offsets by, never branches on: the fixed point gamma and beta set
        'gamma_shift',
        'scale_frac',
        'out_shift',
        'eps_q0',
        'precision.*.frac',
        # read by the graph only, never by a kernel's run code
        'parallelism',
        'alternating_horizontal',
        'io_views',
        'io_route',
    ),
    space=CalibrationSpace(
        # the microtiles the producers write: AIE-ML's Dense 4x8, AIE-MLv2's 8x8 (the linear layout reads neither)
        choices={'microtile': ((4, 8), (8, 8))},
        # from the least each layout takes (one row, one microtile band) up, each pass's loop sampled at many trip
        # counts; cols a power of two from the kernel's least, 32, as it divides by them
        shape={'rows': (1, 2, 4, *range(8, 129, 8)), 'cols': (32, 64, 128, 256, 512)},
        lengths=(1,),
        build=_layernorm_model,
    ),
    trips=_layernorm_trips,
)
