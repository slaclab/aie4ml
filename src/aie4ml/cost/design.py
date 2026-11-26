"""A design's latency and interval along its dataflow: kernels named `<kernel graph>.kk[<index>]` as the compiler
names them, joined by the buffer handoffs of the physical plan (`graph_edges`) -- shared memory, a DMA copy or stream,
a packet merge, or staged through a memory tile -- each costed by its bytes over the path's bandwidth plus its
`Transport` setup, and holding inferences only as far as its buffers go (`timing`)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..aie_types import width_for_format
from ..ir.plan import DMA, PORT, SHARED_MEMORY, STREAM
from ..op_impls.utils.precision import element_bytes
from ..utils import sanitize_identifier
from .chain import Cascade, Link, Timeline, interval

STAGING = 'memtile:'  # a buffer staged in a memory tile, as `graph_edges` names it
BUFFERS = 2  # the buffers ADF gives a kernel's buffer port: ping and pong
PERIODS = 12  # inferences the interval averages, once filled: a whole number of any period of 1-4, 6 or 12
_KERNEL = re.compile(r'^(kk\[\d+\])\.')


@dataclass(frozen=True)
class Edge:
    """A buffer handed from `source` to `target`, each a kernel, or None at the design's boundary."""

    source: Optional[str]
    target: Optional[str]
    bytes: int
    shared: bool  # producer and consumer use the same buffer: only a lock changes hands
    copy: Optional[str] = None  # the DMA copy moving it, to all its edges' targets at once; None: a copy of its own
    buffers: int = BUFFERS  # the inferences its target holds: a kernel port's ping and pong, or a memory tile's


@dataclass(frozen=True)
class Chain:
    """One cascade chain (a single kernel is a chain of one): its kernels, timelines and wrapper cycles, in chain
    order."""

    blocks: Sequence[str]
    timelines: Sequence[Timeline]
    wrappers: Sequence[float]

    def interval(self, link: Link) -> float:
        """Its steady cycles per call (`chain.interval`): a lone kernel's call and wrapper."""
        if len(self.blocks) > 1:
            return interval(self.timelines, self.wrappers, link)
        return self.timelines[0][0][0] + self.wrappers[0]


@dataclass(frozen=True)
class Transport:
    """A target's transfer terms, in AIE cycles: the bandwidth of a stream and of a boundary port (its PLIO), and the
    setup of each kind of handoff -- `boundary` that of a path's input and output crossings together, which no
    measurement tells apart, as every path makes both."""

    bytes_per_cycle: float
    boundary_bytes_per_cycle: float
    boundary: float
    lock: float
    dma: float

    def rate(self, boundary: bool) -> float:
        """The bytes a cycle a copy moves: a boundary port's where it crosses the boundary, else a stream's."""
        return self.boundary_bytes_per_cycle if boundary else self.bytes_per_cycle

    def setup(self, inward: bool, outward: bool) -> float:
        """A copy's setup: a path's boundary crossings' where it comes in, none where it goes out, else a DMA's."""
        return self.boundary if inward else 0.0 if outward else self.dma


SETUPS = ('boundary', 'lock', 'dma')  # the handoff setups a target's `Transport` holds, which calibration fits


def graph_edges(execution, physical) -> List[Edge]:
    """The buffer handoffs of the physical plan, producer kernels to consumer kernels, sized by the consumer's port
    tile, and at the boundary by the tensor slice its port moves (the tile's padding never crosses it); a buffer
    staged in a memory tile becomes the node `STAGING` + its name, copied into and out of. A stream moves its bytes
    as a DMA copy does; a packet merge is one copy of each reader's whole buffer, its writers serialised on one
    stream."""
    graphs = {sanitize_identifier(inst.name): inst for inst in execution}
    boundary = {item['endpoint']: _boundary_bytes(item) for item in physical.plan['io_ports']}

    def port(endpoint: str, direction: str):
        """The kernels behind a kernel graph's port, and the bytes of its buffer; None at the boundary."""
        match = PORT.match(endpoint)
        if match is None or match['graph'] not in graphs:
            return None
        inst = graphs[match['graph']]
        bindings = getattr(inst.ports, direction)
        ((tensor, binding),) = [(t, b) for t, b in bindings.items() if b.group == match['group']]
        kernels = [f"{match['graph']}.{_KERNEL.match(e)[1]}" for e in binding.endpoints[int(match['port'])]]
        return kernels, port_bytes(inst, tensor)

    out = []
    for edge in physical.plan['direct_edges']:
        source, target = port(edge['source'], 'outputs'), port(edge['target'], 'inputs')
        if source is None and target is None:
            raise ValueError(f"{edge['source']} -> {edge['target']}: joins no kernel graph.")
        size = target[1] if source and target else boundary[edge['target'] if target else edge['source']]
        realization = edge.get('realization')
        if source and target and realization not in (SHARED_MEMORY, DMA, STREAM):
            raise ValueError(f"{edge['source']} -> {edge['target']}: the plan records no known realization.")
        shared = realization == SHARED_MEMORY
        copy = None if shared else edge['source']  # a port read by more than one buffer is broadcast: one copy
        out += [
            Edge(producer, consumer, size, shared, copy)
            for producer in (source[0] if source else [None])
            for consumer in (target[0] if target else [None])
        ]
    for merge in physical.plan.get('merges', ()):
        for reader in merge['readers']:
            target = port(reader, 'inputs')
            copy = f"{merge['name']} -> {reader}"
            out += [
                Edge(producer, consumer, target[1], False, copy)
                for writer in merge['writers']
                for producer in port(writer, 'outputs')[0]
                for consumer in target[0]
            ]
    for buffer in physical.plan['buffers']:
        staged, count = STAGING + buffer['name'], int(buffer['num_buffers'])
        for writer in buffer['writers']:
            copy = f"{writer['source']} -> {staged}"
            source = port(writer['source'], 'outputs')
            if source is None:
                out.append(Edge(None, staged, _boundary_bytes(writer), False, copy, count))
            else:
                out += [Edge(kernel, staged, source[1], False, copy, count) for kernel in source[0]]
        for reader in buffer['readers']:
            copy = f"{staged} -> {reader['target']}"
            target = port(reader['target'], 'inputs')
            if target is None:
                out.append(Edge(staged, None, _boundary_bytes(reader), False, copy))
            else:
                out += [Edge(staged, kernel, target[1], False, copy) for kernel in target[0]]
    return out


def port_bytes(inst, tensor: str, raw: bool = False) -> int:
    """The bytes of a kernel port's buffer of `tensor`, its tile; `raw` its unpadded share of the tensor, which alone
    crosses the boundary."""
    if tensor in inst.ports.outputs:
        dtype = inst.variant.output_precision(inst.config)
    else:
        dtype = inst.variant.input_precision(inst.config, inst.input(tensor).role)
    view = inst.port_views[tensor]
    return math.prod(view.tile_raw if raw else view.tile) * element_bytes(dtype)


def _boundary_bytes(leg: dict) -> int:
    """The bytes a boundary port moves (an `io_ports` record, or a staged buffer's leg): its slice of the tensor."""
    return math.prod(leg['descriptor']['io_tiling_dimension']) * ((width_for_format(leg['dtype']['format']) + 7) // 8)


def timing(chains: Sequence[Chain], handoffs: Sequence[Edge], link: Link, transport: Transport) -> Tuple[float, float]:
    """The first inference's latency, from its first input beat to its last output, and the steady interval of
    inferences fed back to back. A kernel starts a call once its inputs have arrived and each of its outputs has a
    free buffer: its consumer released, or its copy delivered, the inference `Edge.buffers` back. A copy lands, its
    setup after its producers are done, once every target has a free buffer and the copy of the previous inference
    has landed; a buffer staged in a memory tile is handed on once every writer's copy into it has arrived, and freed
    once every reader's has left. So a branch that holds a buffer longer than its inferences take -- a skip edge
    beside a longer path -- paces the design, as the kernels and copies do."""
    chain_of: Dict[str, Chain] = {block: chain for chain in chains for block in chain.blocks}
    cascades = {id(chain): Cascade(chain.timelines, chain.wrappers, link) for chain in chains}
    copies: Dict[str, List[Edge]] = {}
    for index, edge in enumerate(handoffs):
        if not edge.shared:
            copies.setdefault(edge.copy or f'#{index}', []).append(edge)
    key_of = {id(edge): key for key, edges in copies.items() for edge in edges}
    into = {node: [e for e in handoffs if e.target == node] for node in {e.target for e in handoffs}}
    out_of = {node: [e for e in handoffs if e.source == node] for node in {e.source for e in handoffs}}
    outputs = into.get(None, [])
    if not outputs:
        raise ValueError('the design has no boundary output.')
    ends: Dict[Tuple[str, int], float] = {}
    landed: Dict[Tuple[int, int], float] = {}

    def rate(edge: Edge) -> float:
        return transport.rate(edge.source is None or edge.target is None)

    def busy(key: str) -> float:
        """Cycles a copy holds its channel."""
        return max(edge.bytes / rate(edge) for edge in copies[key])

    def done(node: str, k: int) -> float:
        """When `node` has inference `k` to hand on."""
        return max(arrived(e, k) for e in into[node]) if node.startswith(STAGING) else end(node, k)

    def released(node: str, k: int) -> float:
        """When `node` frees its buffer of inference `k`."""
        return max(arrived(e, k) for e in out_of[node]) if node.startswith(STAGING) else end(node, k)

    def free(edge: Edge, k: int) -> float:
        """When the edge's target has a buffer for inference `k`."""
        return 0.0 if edge.target is None or k < edge.buffers else released(edge.target, k - edge.buffers)

    def land(edge: Edge, k: int) -> float:
        """When the copy's data of inference `k` starts landing in the edge's target: a broadcast lands in every
        target at once."""
        if (id(edge), k) not in landed:
            edges = copies[key_of[id(edge)]]
            setup = transport.setup(edge.source is None, edge.target is None)
            produced = max((done(e.source, k) for e in edges if e.source is not None), default=0.0)
            times = [produced + setup] + [free(e, k) for e in edges]
            if k:
                times.append(land(edge, k - 1) + busy(key_of[id(edge)]))
            landed[id(edge), k] = max(times)
        return landed[id(edge), k]

    def arrived(edge: Edge, k: int) -> float:
        if edge.shared:
            return end(edge.source, k) + transport.lock
        return land(edge, k) + edge.bytes / rate(edge)

    def start(block: str, k: int) -> float:
        times = [arrived(e, k) for e in into.get(block, [])]
        if k >= BUFFERS:  # its output buffers of `BUFFERS` inferences back: released, or delivered
            for e in out_of.get(block, []):
                times.append(free(e, k) + transport.lock if e.shared else arrived(e, k - BUFFERS))
        return max(times, default=0.0)

    def end(block: str, k: int) -> float:
        if (block, k) not in ends:
            chain = chain_of[block]
            starts = [start(b, k) for b in chain.blocks]
            ends.update(((b, k), t) for b, t in zip(chain.blocks, cascades[id(chain)].call(starts)))
        return ends[block, k]

    def inference(k: int) -> float:
        """When inference `k` has left the design, every kernel and copy run for it in turn."""
        for chain in chains:
            end(chain.blocks[0], k)
        for edges in copies.values():
            for edge in edges:
                arrived(edge, k)
        return max(arrived(e, k) for e in outputs)

    latency = inference(0)
    # filled once an inference no longer waits for those before it to leave: twice the latency's worth of them at
    # the slowest kernel or copy alone, then `PERIODS` more to average
    slowest = max([c.interval(link) for c in chains] + [busy(key) for key in copies])
    filled = 2 * math.ceil(latency / slowest)
    left = [inference(k) for k in range(1, filled + PERIODS + 1)]
    return latency, (left[-1] - left[-1 - PERIODS]) / PERIODS
