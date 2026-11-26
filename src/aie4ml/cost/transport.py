"""The target's transport benchmarks: multi-layer models whose layers hand over through shared memory and, split,
through memory tiles, which calibration fits the cascade link latency and the handoff setups on
(`calibrate._fit_transport`). Their layers are kernels of `VEHICLE`, calibrated before, so the cost model
estimates every one of them."""

from __future__ import annotations

from typing import Any, Dict

from .variants import Model
from .variants.dense import dense_layers
from .variants.onnx_models import digest

VEHICLE = 'dense.b.r.v1'  # the variant the benchmarks are built of, whose calibration fits the transport
ROWS = 64  # rows enough that the compiler inlines none of their kernels, which the listing reader could not count
# (widths, splits): the first layer split in (cas_num, cas_length), every later one in cas_num; every tile's k and n on
# the calibration lattice, where the cost model estimates them
BENCHMARKS = {
    'handoff_96_64_48_32': ((96, 64, 48, 32), [(1, 1), (1,), (1,)]),  # through shared memory
    'handoff_192_96_64_split2': ((192, 96, 64), [(2, 2), (2,)]),  # split layers, through memory tiles
    'handoff_192_96_64': ((192, 96, 64), [(2, 2), (1,)]),
    'handoff_256_128_64': ((256, 128, 64), [(2, 2), (1,)]),
}


def models(variant, choice: Dict[str, Any]) -> Dict[str, Model]:
    """The benchmarks as models of `variant` (of `VEHICLE`) making `choice`, by name."""
    out = {}
    for name, (widths, splits) in BENCHMARKS.items():
        layers = [
            {
                'ports': {'inputs': variant.input_port_kind, 'outputs': variant.output_port_kind},
                'parallelism': {
                    'cas_num': split[0],
                    'contract': variant.contract,  # the variant calibrated, not another the search may prefer
                    **({'cas_length': split[1]} if len(split) > 1 else {}),
                },
            }
            for split in splits
        ]
        out[f'{name}_{digest(choice)}'] = dense_layers(name, ROWS, widths, layers, dict(choice))
    return out
