"""The cycle costs every timing in aie4ml reads -- the design search's and placement's -- from one place: a kernel's
from the analytic estimate (`analytic`), a handoff's from the device's rates."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any, Tuple

from ..op_impls.utils.precision import element_bytes
from . import analytic


@dataclass(frozen=True)
class Transport:
    """A target's transfer terms, in AIE cycles: the bandwidth of a stream."""

    bytes_per_cycle: float


@dataclass(frozen=True)
class Costs:
    """A device's cycle costs."""

    device: Any
    transport: Transport

    def cycles(self, inst) -> int:
        """One call of the instance's kernels, from its first stage starting to its last finishing."""
        return analytic.kernel_cycles(inst, self.device)

    def leg(self, leg, realization: str, shared: bool, execution) -> Tuple[int, int]:
        """(latency, interval) a transport leg adds: one port's bytes at the stream rate -- twice in latency through a
        memory tile, which stores the buffer before it forwards it -- and nothing where the kernels share the
        buffer."""
        if shared:
            return 0, 0
        endpoint = leg.producer if leg.consumer is None else leg.consumer
        inst = execution.get(endpoint.node.name)
        if leg.consumer is None:
            dtype = inst.variant.output_precision(inst.config)
        else:
            dtype = inst.variant.input_precision(inst.config, inst.input(endpoint.tensor).role)
        nbytes = prod(inst.port_views[endpoint.tensor].tile) * element_bytes(dtype)
        transfer = int(nbytes // self.transport.bytes_per_cycle)
        return (2 if realization == 'memtile' else 1) * transfer, transfer


def costs(device) -> Costs:
    """The device's costs."""
    return Costs(device, Transport(device.stream_switch_width_bits / 8))
