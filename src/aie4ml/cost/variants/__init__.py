"""How calibration treats each op type, kept out of the variants: optional, one entry per op type.

A kernel's complete `kernel_params` are its truth. `features` names the workload fields its cost grows with, of
which a variant's parameters hold those its kernel has (tests check every name is some variant's); every other field
sets its code group, but those `not_code` names with evidence that the kernel's code does not read them.
A field wrongly named there shows only if calibration samples two of its values at one coordinate. `space` is how
calibration (aie4ml.cost.calibrate) exercises the op type: discrete choices, candidate shapes, a model builder
selecting a given variant; lowering decides what is legal. The target's transport benchmarks are aie4ml.cost.transport.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Tuple

Model = Tuple[Any, Dict[str, Any], Dict[str, Any]]  # an ONNX model, its layer directives and its simulation inputs


@dataclass(frozen=True)
class CalibrationSpace:
    choices: Dict[str, Tuple[Any, ...]]  # discrete choices a model of the op type makes
    shape: Dict[str, Tuple[int, ...]]  # candidate values of each shape axis, per tile
    lengths: Tuple[int, ...]  # chain lengths giving every cascade role
    build: Callable[[str, Dict[str, Any], int, Any], Model]  # (name, choices and shape, chain length, variant)


@dataclass(frozen=True)
class CostDescriptor:
    features: Tuple[str, ...]
    not_code: Tuple[str, ...]  # paths into the flattened kernel parameters, `*` standing for one name
    space: CalibrationSpace
    # the trip counts of the kernel's loops, from its flattened parameters: the compiler drops a loop of one trip and
    # schedules a loop of few trips apart, so they decide its loop structure (aie4ml.cost.proxy)
    trips: Callable[[Mapping[str, Any]], Tuple[int, ...]]
    # the cascade roles its kernel functions name their own way, by the word naming each (`probe.compiled_kernels`)
    roles: Mapping[str, str] = field(default_factory=dict)
    # by variant id, a fit to its kernels' profiles of the cycles of one call's compute, (node, config) -> cycles, for a
    # kernel no count of multiply-accumulates times (`analytic.kernel_cycles`)
    analytic: Mapping[str, Callable[[Any, Any], int]] = field(default_factory=dict)


# Of every op type: every kernel saturates (its template fixes the mode) and sets its rounding mode in a control
# register, so neither sets the code.
NOT_CODE = ('rounding_mode', 'precision.*.rounding', 'precision.*.saturation')


def sizes(least: int, most: int) -> Tuple[int, ...]:
    """Sizes from `least` to `most` a quarter octave apart (2^m times 1, 5/4, 3/2, 7/4), multiples of eight: the
    loops they set run trip counts that are powers of two and others of every residue, so each loop class is reached
    at points enough to fit and check it, up to where the tile's memory refuses them."""
    octaves = range(least.bit_length() - 1, most.bit_length())
    steps = {2**m * quarters // 4 for m in octaves for quarters in (4, 5, 6, 7)}
    return tuple(size for size in sorted(steps) if least <= size <= most and size % 8 == 0)


from .add import ADD  # noqa: E402
from .attention import ATTENTION  # noqa: E402
from .dense import DENSE  # noqa: E402
from .layernorm import LAYERNORM  # noqa: E402
from .matmul import MATMUL  # noqa: E402
from .softmax import SOFTMAX  # noqa: E402

DESCRIPTORS: Dict[str, CostDescriptor] = {
    'dense': DENSE,
    'matmul': MATMUL,
    'softmax': SOFTMAX,
    'add': ADD,
    'attention': ATTENTION,
    'layer_norm': LAYERNORM,
}
