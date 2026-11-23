"""Add of two activations: its workload feature, the kernel parameters its code does not read, and how calibration
exercises it."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from . import CalibrationSpace, CostDescriptor, Model
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

FRAC = 4


def _add_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """Its one loop: over the vectors of its tile."""
    return (params['tile_elements'] // params['vec_size'],)


def _add_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """`point`'s rows x cols of two int8 activations added, with the point's ReLU."""
    from onnx import helper

    if length != 1:
        raise ValueError(f'{variant.variant_id} runs on one tile: no chain of {length}.')
    shape = (point['rows'], point['cols'])
    inputs = {'a_q': (8, False, shape), 'b_q': (8, False, shape)}
    inits = quant('a', 8, FRAC) + quant('b', 8, FRAC) + quant('y', 8, FRAC)
    nodes = [dequantize('a', 'a'), dequantize('b', 'b'), helper.make_node('Add', ['a', 'b'], ['s'], name='add')]
    result = 's'
    if point['relu']:
        nodes.append(helper.make_node('Relu', ['s'], ['s_r']))
        result = 's_r'
    nodes += requantize(result, 'y', 'y')
    graph = model(name, nodes, [graph_input(n, b, s, u) for n, (b, u, s) in inputs.items()], shape, inits)
    return graph, {}, zeros(inputs)


ADD = CostDescriptor(
    features=('tile_elements',),
    not_code=(
        # a run-time operand of the rounding shift; a fraction only sets it
        'shift',
        'precision.*.frac',
        # where its output's DMA reads the result, never read by the kernel's run code
        'adopted_staging',
        # read by the graph only, never by a kernel's run code
        'parallelism',
        'alternating_horizontal',
        'io_views',
        'io_route',
    ),
    space=CalibrationSpace(
        choices={'relu': (False, True)},
        shape={'rows': (1, 2, 4, 8, 16, 32, 64, 128), 'cols': (8, 16, 32, 64, 128, 256)},
        lengths=(1,),
        build=_add_model,
    ),
    trips=_add_trips,
)
