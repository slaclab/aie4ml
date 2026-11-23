"""MatMul of two activations: its workload features, the kernel parameters its code does not read, and how
calibration exercises it."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

from . import CalibrationSpace, CostDescriptor, Model, sizes
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

FRAC = 4


def tiling_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """The block kernels' loops, Dense's and MatMul's alike: steps of `row_blocks` microtile rows, of two microtile
    columns, and of one microtile of the reduction."""
    return (
        params['full_outer'] // (params['microtiling.microtile_m'] * params['row_blocks']),
        params['tile_inner_rhs'] // (2 * params['microtiling.microtile_n']),
        params['tile_inner_lhs'] // params['microtiling.microtile_k'],
    )


def _matmul_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """A (rows x k) times B (k x n) over `length` tiles each reducing `point`'s k, B given as Bᵀ (n x k) where the
    point transposes it, as attention's Q·Kᵀ does."""
    from onnx import helper

    rows, k, n = point['rows'], point['k'] * length, point['n']
    unsigned = point['lhs_unsigned']  # probabilities times values, as attention's P·V
    inputs = {'a_q': (8, unsigned, (rows, k)), 'b_q': (8, False, (n, k) if point['transpose_rhs'] else (k, n))}
    inits = quant('a', 8, FRAC, unsigned) + quant('b', 8, FRAC) + quant('y', 8, FRAC)
    nodes = [dequantize('a', 'a'), dequantize('b', 'b')]
    rhs = 'b'
    if point['transpose_rhs']:
        nodes.append(helper.make_node('Transpose', ['b'], ['b_t'], name='bt', perm=[1, 0]))
        rhs = 'b_t'
    nodes.append(helper.make_node('MatMul', ['a', rhs], ['ab'], name='mm'))
    nodes += requantize('ab', 'y', 'y')
    directives = {
        'mm': {
            'ports': {'inputs': variant.input_port_kind, 'outputs': variant.output_port_kind},
            'parallelism': {'cas_num': 1, 'cas_length': length, 'contract': variant.contract},
        }
    }
    graph = model(name, nodes, [graph_input(n_, b, s, u) for n_, (b, u, s) in inputs.items()], (rows, n), inits)
    return graph, directives, zeros(inputs)


MATMUL = CostDescriptor(
    features=('full_outer', 'tile_inner_lhs', 'tile_inner_rhs'),
    not_code=(
        # a run-time operand, as Dense's; a fraction only sets it
        'shift',
        'precision.*.frac',
        # read by the graph only, never by a kernel's run code
        'parallelism.cas_num',
        'parallelism.cas_length',
        'full_inner_lhs',
        'full_inner_rhs',
        'tile_inner_lhs_raw',
        'tile_inner_rhs_raw',
        'alternating_horizontal',
        'io_views',
        'io_route',
        # the operands' signedness stays code: the kernel is instantiated on their C types
    ),
    space=CalibrationSpace(
        choices={'lhs_unsigned': (False, True), 'transpose_rhs': (False, True)},
        shape={'rows': (1, 2, 4, *sizes(8, 512)), 'k': sizes(8, 512), 'n': sizes(8, 512)},
        lengths=(1, 3),
        build=_matmul_model,
    ),
    trips=tiling_trips,
)
