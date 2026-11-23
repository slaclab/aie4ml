"""Attention: its workload features, the kernel parameters its code does not read, and how calibration exercises it --
one head, Q, K and V projected from x on the head's tiles (the head variants) or by Dense ops apart (the others), its
chains splitting the queries."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import numpy as np

from ...errors import ConfigRefused
from . import CalibrationSpace, CostDescriptor, Model
from .onnx_models import dequantize, graph_input, model, quant, requantize, zeros

QKV_FRAC, OUT_FRAC = 4, 5
BIAS_FRAC = {8: 2, 16: 6}  # the bias's fixed point, by its width
# Cycles a key block's bias adds to an attention's scores (its tile's transpose and shift into the accumulator), by
# bias width: AIE-ML profiles at 64 tokens.
BIAS_BLOCK_CYCLES = {8: 0.5, 16: 3}
# a chain's queries and every token in 8s, to the 128 tokens the kernels take; the head and model dimensions up to
# where a tile's banks refuse them
SHAPE = {
    'queries': (4, 8, 16, 24, 32, 48, 64),
    'tokens': (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128),
    'head_dim': (8, 16, 24, 32, 48, 64),
    'model_dim': (8, 16, 32, 48, 64, 80, 96),
}


def _attention_trips(params: Mapping[str, Any]) -> Tuple[int, ...]:
    """Its loops over query blocks and over key blocks (the head variants' projections of every key), and the extents
    their bodies unroll: the head's 8-column tiles and, projecting, x's 16-column panels."""
    trips = (params['query_blocks'], params['key_blocks'], params['columns'] // 8)
    return (*trips, params['model_dim'] // 16) if 'model_dim' in params else trips


def _attention_model(name: str, point: Dict[str, Any], length: int, variant) -> Model:
    """One head of `point`'s tokens, head dimension and model dimension (x's columns), in chains of `length` tiles of
    `point`'s queries each: x -> Q, K, V -> Q.K^T, plus a bias of `point`'s bits -> Softmax -> .V. Its logits are int8
    (8) or, as PyTorch exports a head, the exact products (32: (T, 1, D) tensors, Q scaled down by about the root of
    the head dimension -- a power of two, which a bias aligns to; the scale sets no code). A head variant projects on
    its own tiles; the others read Q, K and V from Dense ops directed apart, which store them in `point`'s row
    microtile and keep the search from folding them into a head."""
    from onnx import helper, numpy_helper

    tokens, queries, head_dim, features = point['tokens'], point['queries'], point['head_dim'], point['model_dim']
    bias, exported, rows = point['bias'], point['logits'] == 32, point['microtile_rows']
    projects = variant.variant_id.startswith('attention.head.')
    if tokens % queries:
        raise ConfigRefused(f'{name}: {tokens} tokens in chains of {queries} queries.')
    if bool(bias) != ('bias' in variant.supported_fusions):  # refused before lowering, which would build another op
        raise ConfigRefused(f'{name}: {variant.variant_id} takes no head with a {bias}-bit bias.')
    if projects and rows != 8:  # a head stores no projection apart: one of the choices
        raise ConfigRefused(f'{name}: {variant.variant_id} reads no projection stored apart.')
    if not projects and features != 16:  # x's width sets only the Dense ops: the least they read unpadded
        raise ConfigRefused(f'{name}: {variant.variant_id} reads no x.')
    rng = np.random.default_rng(0)
    inits = [*quant('x', 8, 4), *quant('p', 8, 8, unsigned=True), *quant('y', 8, OUT_FRAC)]
    nodes = [dequantize('x', 'x')]
    x = 'x'
    if exported:
        nodes.append(helper.make_node('Transpose', ['x'], ['x_seq'], perm=[1, 0, 2], name='to_seq'))
        x = 'x_seq'
    for role in 'qkv':
        weights = rng.integers(-3, 4, size=(features, head_dim), dtype=np.int8)
        inits += [numpy_helper.from_array(weights, f'w{role}_q'), *quant(f'w{role}', 8, 4), *quant(role, 8, QKV_FRAC)]
        projection = helper.make_node('MatMul', [x, f'w{role}'], [f'{role}_mm'], name=f'{role}_proj')
        nodes += [dequantize(f'w{role}', f'w{role}'), projection]
        nodes += requantize(f'{role}_mm', role, role)
    if exported:
        root = np.float32(2.0 ** round(np.log2(head_dim) / 2))
        inits += [*quant('qs', 8, 6), numpy_helper.from_array(root, 'root')]
        nodes.append(helper.make_node('Div', ['q', 'root'], ['q_div']))
        nodes += requantize('q_div', 'qs', 'q_s')
        nodes += [
            helper.make_node('Transpose', ['q_s'], ['q_b'], perm=[1, 0, 2]),
            helper.make_node('Transpose', ['k'], ['k_t'], perm=[1, 2, 0]),
            helper.make_node('Transpose', ['v'], ['v_b'], perm=[1, 0, 2]),
            helper.make_node('MatMul', ['q_b', 'k_t'], ['scores'], name='scores'),
        ]
        values = 'v_b'
    else:
        nodes += [
            helper.make_node('Transpose', ['k'], ['k_t'], perm=[1, 0]),
            helper.make_node('MatMul', ['q', 'k_t'], ['scores'], name='scores'),
        ]
        values = 'v'
    logits = 'scores'
    batch = (1,) if exported else ()
    inputs = {'x_q': (8, False, (*batch, tokens, features))}
    if bias:
        inputs['u_q'] = (bias, False, (*batch, tokens, tokens))
        inits += quant('u', bias, BIAS_FRAC[bias])
        nodes += [dequantize('u', 'u'), helper.make_node('Add', ['scores', 'u'], ['biased'], name='biased')]
        logits = 'biased'
    if not exported:
        inits += quant('s', 8, 3)
        nodes += requantize(logits, 's', 's')
        logits = 's'
    nodes.append(helper.make_node('Softmax', [logits], ['p_sm'], name='attn', axis=-1))
    nodes += requantize('p_sm', 'p', 'p')
    nodes.append(helper.make_node('MatMul', ['p', values], ['ctx'], name='ctx'))
    nodes += requantize('ctx', 'y', 'y')
    graph_inputs = [graph_input(n, b, s, u) for n, (b, u, s) in inputs.items()]
    graph = model(name, nodes, graph_inputs, (*batch, tokens, head_dim), inits)
    directives = {'attn': {'parallelism': {'cas_num': tokens // queries, 'cas_length': length, 'contract': 'outer'}}}
    if not projects:
        for role in 'qkv':
            directives[f'{role}_proj'] = {
                'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'outer'},
                'microtiling': {'microtile_m': rows, 'microtile_k': 8, 'microtile_n': 8},
            }
    return graph, directives, zeros(inputs)


def _attention(node, config) -> int:
    """A chain's slower tile's cycles per call: per query block, fitted to the kernels' AIE-ML profiles at 32 and 64
    tokens, head dimensions 16 to 64."""
    tokens, par = int(node.outputs[0].shape[0]), config.parallelism
    qb, kb, nj = tokens // par.cas_num // 8, tokens // 8, config.columns // 8
    bias = kb * BIAS_BLOCK_CYCLES[config.bias_bits] if config.bias_bits else 0
    if par.cas_length == 1:
        block = 38 * kb + 12.3 * kb * nj + 21 + bias
    else:  # the probabilities' tile or the values'
        block = max(48 * kb + 6 * kb * nj - 50 + bias, 14 * kb * nj + 4 * nj + 10)
    return round(25 + qb * block)


def _head(node, config) -> int:
    """The slower tile's cycles per call of an attention head with its projections: fitted to AIE-ML profiles at 32
    and 64 tokens, model dimensions 32 and 64."""
    tokens, par = int(node.outputs[0].shape[0]), config.parallelism
    qb, kb = tokens // par.cas_num // 8, tokens // 8
    panels = config.model_dim // 8 * config.columns // 8  # 8x8 tiles of one token block's projection
    bias = qb * kb * BIAS_BLOCK_CYCLES[config.bias_bits] if config.bias_bits else 0  # on the first tile
    if par.cas_length == 1:
        cycles = 3.62 * (2 * kb + qb) * panels + 50.8 * qb * kb + bias
    else:
        cycles = 3.62 * (kb + qb) * panels + 37.4 * qb * kb + bias
    return round(4.5 + cycles)


ATTENTION = CostDescriptor(
    # the head variants' own: x's stored columns, O's, and the key blocks a chain's first tile looks up (all of them
    # alone, half in a pair)
    features=('query_blocks', 'key_blocks', 'columns', 'model_dim', 'out_columns', 'looked_blocks'),
    not_code=(
        # constants the kernel computes with, never branches on: its tables, shifts, weights and biases; a fraction
        # only sets them
        'exp_table',
        'recip_table',
        'score_shift',
        'out_shift',
        'bias_shift',
        'projection_shifts',
        'wq',
        'wk',
        'wv',
        'bq',
        'bk',
        'bv',
        'precision.*.frac',
        # read by the graph only -- ports, placement, the stack it sizes -- never by a kernel's run code
        'parallelism',
        'alternating_horizontal',
        'stack_bytes',
        'io_views',
        'io_route',
    ),
    space=CalibrationSpace(
        # the rows of the microtile Dense ops store Q, K and V in: AIE-ML's two, AIE-MLv2's 8
        choices={'bias': (0, 8, 16), 'logits': (32, 8), 'microtile_rows': (4, 8)},
        shape=SHAPE,
        lengths=(1, 2),
        build=_attention_model,
    ),
    trips=_attention_trips,
    roles={'scores': 'first', 'values': 'last'},  # a pair's tiles: the probabilities', then the values'
    analytic={
        'attention.i8.v1': _attention,
        'attention.bias.i8.v1': _attention,
        'attention.head.i8.v1': _head,
        'attention.head.bias.i8.v1': _head,
    },
)
