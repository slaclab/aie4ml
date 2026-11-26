"""Whether a design's streams fit the stream switches' ports (`DeviceSpec.stream_switch_ports`).

Each hand-over not in shared memory is a stream holding a port on every switch link it crosses; past that, the AIE
router fails. Under the array, row -1 is the memory tiles' and row -2 the shim's: a placed memory tile is the tile
(column, -1), its rows all one, as their streams share that column's links, and a placed PLIO the shim tile
(column, -2). Memory tiles have no east or west links: their streams enter their column from the array above, or from
the shim row below, which a stream reaches down another column. A device without memory tiles has no row -1: its links
there stand for the shim's north and south ones again, which bound the same streams alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ...op_impls.common_types import PORT_KIND_BUFFER
from ...utils import sanitize_identifier
from ..cpsat import cp_model
from ..shared_buffer import SHARED_MEMORY, pinned_locations, placed_locations
from .materialize import PLIO, PORT

MEMTILE_ROW, SHIM_ROW = -1, -2
BELOW = None  # in the design search, a PLIO or a memory tile not placed yet: any within a column of the tile

Tile = Tuple[int, int]
Link = Tuple[int, int, str]  # (column, row, side) of a switch, row -1 the memory tiles' and -2 the shim's


@dataclass(frozen=True)
class Unplaced:
    """A stream end under the array before `PlaceStreamEnds` chose its tile: a memory-tile buffer's port, `offset`
    tiles past the buffer's (`memtile_tile`), or a PLIO (`plio_tile`)."""

    end: str  # the buffer's name, or the PLIO's endpoint
    offset: int = 0


def port_tiles(inst, direction: str, group: str, port: int, col: int, row: int) -> Set[Tile]:
    """The tiles one graph port of `inst`, placed at (col, row), streams from or to: its buffers', or its kernels'."""
    binding = next(b for b in getattr(inst.ports, direction).values() if b.group == group)
    if binding.kind == PORT_KIND_BUFFER:
        tiles = {(c, r) for c, r, _ in pinned_locations(inst, group, port, col, row)}
    else:
        tiles = {
            (col + loc.rel_col, row + loc.rel_row)
            for loc in inst.variant.stream_locations(inst.node, inst.config, row)
            if loc.port_group == group and loc.port == int(port)
        }
    if not tiles:
        raise RuntimeError(f'{inst.name}.{group}[{port}]: its variant locates no tile for this {binding.kind} port.')
    return tiles


def _routes(source, target):
    """Candidate routes as (column, row, side) links (`Link`): from or to below in the tile's column or a neighbour's;
    between tiles, turning once, and between a memory tile and another column's tile also across the shim row."""
    if source is BELOW and target is BELOW:
        return [[]]
    if source is BELOW:
        col, row = target
        return [_vertical(c, MEMTILE_ROW, row) + _lateral(c, col, row) for c in (col, col - 1, col + 1)]
    if target is BELOW:
        col, row = source
        return [_lateral(col, c, row) + _vertical(c, row, MEMTILE_ROW) for c in (col, col - 1, col + 1)]
    (c1, r1), (c2, r2) = source, target
    routes = [_lateral(c1, c2, r1) + _vertical(c2, r1, r2), _vertical(c1, r1, r2) + _lateral(c1, c2, r2)]
    routes = routes[:1] if c1 == c2 or r1 == r2 else routes
    if c1 != c2 and MEMTILE_ROW in (r1, r2) and SHIM_ROW not in (r1, r2):
        routes.append(_vertical(c1, r1, SHIM_ROW) + _lateral(c1, c2, SHIM_ROW) + _vertical(c2, SHIM_ROW, r2))
    return routes


def _lateral(c1: int, c2: int, row: int):
    return [(c, row, 'East') for c in range(c1, c2)] + [(c, row, 'West') for c in range(c1, c2, -1)]


def _vertical(col: int, r1: int, r2: int):
    return [(col, r, 'North') for r in range(r1, r2)] + [(col, r, 'South') for r in range(r1, r2, -1)]


def _candidates(source, target, columns: Optional[int]) -> List[List[Link]]:
    """A branch's candidate routes (`_routes`) within `columns`, none along the memory tiles' row."""
    return [
        r
        for r in _routes(source, target)
        if all(
            (columns is None or 0 <= c < columns) and (row != MEMTILE_ROW or side in ('North', 'South'))
            for c, row, side in r
        )
    ]


def _route(demand: Dict[Link, frozenset], stream, source, target, ports, columns: Optional[int] = None) -> List[Link]:
    """Route one branch of `stream` into `demand` (each link's streams): of its candidate routes within `columns`, the
    one whose fullest link stays emptiest. A stream's branches share the links they cross."""
    chosen = min(
        _candidates(source, target, columns),
        key=lambda r: max((len(demand.get(link, frozenset()) | {stream}) / ports[link[2]] for link in r), default=0.0),
    )
    for link in chosen:
        demand[link] = demand.get(link, frozenset()) | {stream}
    return chosen


def routed(
    streams: Dict[object, Tuple[Optional[Tile], Iterable[Optional[Tile]]]], ports, columns: Optional[int] = None
) -> Dict[Link, frozenset]:
    """Each link's streams ({link: streams}) where each branch of `streams` ({stream: (source, targets)}) in turn takes
    the route whose fullest link stays emptiest (`_route`)."""
    demand: Dict[Link, frozenset] = {}
    for stream, (source, targets) in streams.items():
        for target in ordered(targets):
            _route(demand, stream, source, target, ports, columns)
    return demand


def ordered(targets) -> list:
    """A stream's targets in one order every run: a set of tiles and unplaced ends iterates by string hashes, which
    differ between processes, and the order the solvers meet them decides which of equal routes or placements wins."""
    return sorted(targets, key=str)


def route_overflow(
    streams: Dict[object, Tuple[Optional[Tile], Iterable[Optional[Tile]]]], ports, columns: Optional[int] = None
) -> Optional[str]:
    """Why `streams` ({stream: (source, targets)}) need more ports on some link than it has, or None: each branch takes
    one of its candidate routes within `columns`, a stream's branches sharing the links they cross. Each branch first
    takes the route whose fullest link stays emptiest (`routed`), which fits most designs; where a link still overflows,
    CP-SAT decides whether any choice of routes fits, as the order of that greedy choice must not. Whatever fits
    routes, given memory tiles beside their readers."""
    demand = routed(streams, ports, columns)
    over = sorted(((len(held), link) for link, held in demand.items() if len(held) > ports[link[2]]), reverse=True)
    if not over or _fits(streams, ports, columns):
        return None
    count, (col, row, side) = over[0]
    where = f'the switch under column {col}' if row < 0 else f'the switch of tile ({col}, {row})'
    return (
        f'{where} needs {count} streams {side.lower()}, beyond its {ports[side]} ports '
        f'({len(over)} switch links over their ports)'
    )


def _fits(streams, ports, columns: Optional[int]) -> bool:
    """Whether some choice of one candidate route per branch keeps every link within its ports, a stream's branches
    sharing the links they cross."""
    model = cp_model.CpModel()
    used: Dict[Tuple[object, Link], cp_model.IntVar] = {}  # (stream, link): the stream crosses the link
    load: Dict[Link, list] = {}
    for stream, (source, targets) in streams.items():
        for target in ordered(targets):
            picks = []
            for candidate in _candidates(source, target, columns):
                pick = model.NewBoolVar('')
                picks.append(pick)
                for link in candidate:
                    if (stream, link) not in used:
                        used[stream, link] = model.NewBoolVar('')
                        load.setdefault(link, []).append(used[stream, link])
                    model.AddImplication(pick, used[stream, link])
            model.AddExactlyOne(picks)
    for link, crossing in load.items():
        if len(crossing) > ports[link[2]]:
            model.Add(sum(crossing) <= ports[link[2]])
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1  # a small model, decided the same way every run
    return solver.Solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE)


def memtile_tile(buffer, port: int, channels: int):
    """The memory tile one port of a shared buffer streams from or to: its buffer's (`PlaceStreamEnds`), the ports
    past a tile's DMA channels on the next tile's, as `dma_resources.pool_use` counts them."""
    place = buffer.get('place')
    if place is None:
        return Unplaced(buffer['name'], port // channels)
    return (int(place['col']) + port // channels, MEMTILE_ROW)


def plio_tile(plan, endpoint: str):
    """The shim tile a PLIO (`ifm[k]` or `ofm[k]`) streams from or to: in its column (`PlaceStreamEnds`)."""
    columns = plan.get('plio_columns')
    if columns is None:
        return Unplaced(endpoint)
    match = PLIO.match(endpoint)
    return (int(columns[match['name']][int(match['port'])]), SHIM_ROW)


def plan_streams(ctx) -> Dict[str, Tuple[object, Set[object]]]:
    """The physical plan's streams by source port -- each hand-over not in shared memory: a DMA between tiles, each
    memory-tile writer and reader, each merge writer, each PLIO -- as (its tile, its targets' tiles), a memory-tile
    buffer's port and a PLIO `Unplaced` before `PlaceStreamEnds`."""
    physical = ctx.ir.physical
    graphs = {sanitize_identifier(inst.name): inst for inst in ctx.ir.execution}
    buffers = {buffer['name']: buffer for buffer in physical.plan.get('buffers', ())}
    channels = ctx.device.memtile_dma.channels if ctx.device.memtile_dma else 0

    def tiles(endpoint: str, direction: str):
        match = PORT.match(endpoint)
        if match is not None and match['graph'] in graphs:
            inst, group, port = graphs[match['graph']], match['group'], int(match['port'])
            binding = next(b for b in getattr(inst.ports, direction).values() if b.group == group)
            if binding.kind == PORT_KIND_BUFFER:
                return {(col, row) for col, row, _ in placed_locations(ctx, inst, group, port)}
            placement = physical.placements[inst.name]
            return port_tiles(inst, direction, group, port, int(placement['col']), int(placement['row']))
        if match is not None and match['graph'] in buffers:
            return {memtile_tile(buffers[match['graph']], int(match['port']), channels)}
        if PLIO.match(endpoint):
            return {plio_tile(physical.plan, endpoint)}
        raise RuntimeError(f'stream endpoint {endpoint!r} names no kernel graph, memory-tile buffer or PLIO port.')

    streams = {}

    def add(source: str, target: str) -> None:
        if source not in streams:
            origin = tiles(source, 'outputs')
            if len(origin) != 1:
                raise RuntimeError(f'{source}: one stream source on the tiles {sorted(origin, key=str)}.')
            streams[source] = (next(iter(origin)), set())
        streams[source][1].update(tiles(target, 'inputs'))

    for edge in physical.plan.get('direct_edges', ()):
        if edge.get('realization') != SHARED_MEMORY:
            add(edge['source'], edge['target'])
    for buffer in buffers.values():
        for port in (*buffer['writers'], *buffer['readers']):
            add(port['source'], port['target'])
    for merge in physical.plan.get('merges', ()):  # each writer's stream counted to every reader: an upper bound
        for writer in merge['writers']:
            for reader in merge['readers']:
                add(writer, reader)
    return streams
