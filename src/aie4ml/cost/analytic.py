"""The analytic estimate of a kernel's cycles (`costs`): a ranking, not a measure. A kernel call costs a fixed overhead
and the longer of its multiply-accumulates at the core's peak and its loads; a cascade adds a short hand-over per
further stage.
"""

from __future__ import annotations

from math import prod

from ..op_impls.utils.precision import element_bytes, resolve_exact_storage_dtype

CALL_CYCLES = 30  # locks and loop set-up: a 16x16x16 int8 Dense takes 53 cc on AIE-ML for 16 cc of loads
LOAD_BYTES_PER_CYCLE = 32  # a batch-1 Dense reads its 32 KB of weights in about 1060 cc
CASCADE_HOP_CYCLES = 30  # a light conv took 29 cc longer per cascade stage added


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
    if work is not None:
        cycles = max(cycles, work * widths[0] / device.int8_macs_per_cycle)  # the peak halves as operands widen
    return round(cycles) + CALL_CYCLES + (int(parallelism.cas_length) - 1) * CASCADE_HOP_CYCLES
