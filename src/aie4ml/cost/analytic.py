"""The analytic estimate of a kernel's cycles (`costs`): a ranking, not a measure. A kernel call costs a fixed overhead
and the longer of its compute and its loads; a cascade adds a short hand-over per further stage. Its compute is its
multiply-accumulates at the core's peak (its variant's `work`), or for a kernel no such count times, a fit to its
profiles (`FITTED`).
"""

from __future__ import annotations

from math import prod

from ..op_impls.utils.precision import element_bytes, resolve_exact_storage_dtype

CALL_CYCLES = 30  # locks and loop set-up: a 16x16x16 int8 Dense takes 53 cc on AIE-ML for 16 cc of loads
LOAD_BYTES_PER_CYCLE = 32  # a batch-1 Dense reads its 32 KB of weights in about 1060 cc
CASCADE_HOP_CYCLES = 30  # a light conv took 29 cc longer per cascade stage added
# Cycles a key block's bias adds to an attention's scores (its tile's transpose and shift into the accumulator), by
# bias width: AIE-ML profiles at 64 tokens.
BIAS_BLOCK_CYCLES = {8: 0.5, 16: 3}


def kernel_cycles(inst, device) -> int:
    """One call of the instance's kernels, from its first stage starting to its last finishing. Its parameters
    are taken as spread evenly over its tiles; its multiply-accumulates per tile are its variant's `work`."""
    node, config = inst.node, inst.config
    work = inst.variant.work(node, config)
    parallelism = config.parallelism
    widths = [element_bytes(inst.variant.input_precision(config, item.role)) for item in inst.inputs]
    loads = sum(prod(inst.port_views[item.tensor].tile) * width for item, width in zip(inst.inputs, widths))
    parameter_bytes = sum(
        prod(t.shape) * element_bytes(resolve_exact_storage_dtype(t.precision, namespace=t.name, layer_name=node.name))
        for t in node.inputs
        if t.is_parameter
    )
    loads += parameter_bytes // parallelism.tiles
    cycles = loads / LOAD_BYTES_PER_CYCLE
    fitted = FITTED.get(inst.variant.variant_id)
    if fitted is not None:
        cycles = max(cycles, fitted(node, config))
    elif work is not None:
        cycles = max(cycles, work * widths[0] / device.int8_macs_per_cycle)  # the peak halves as operands widen
    return round(cycles) + CALL_CYCLES + (int(parallelism.cas_length) - 1) * CASCADE_HOP_CYCLES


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


FITTED = {  # by variant id: the kernels whose compute a fit to their profiles times
    'attention.i8.v1': _attention,
    'attention.bias.i8.v1': _attention,
    'attention.head.i8.v1': _head,
    'attention.head.bias.i8.v1': _head,
}
