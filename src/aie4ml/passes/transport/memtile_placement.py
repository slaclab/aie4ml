"""Each memory-tile buffer's memory tile, chosen here and pinned (graph_plan.h): left to the AIE compiler, it may stack
two buffers in one column, whose streams then need more of that column's north ports than it has.

A buffer takes a memory tile of its own, and the next tile in its row where its ports outnumber a tile's DMA channels
(`routing.memtile_tile`), so every tile's channels and BDs are its buffer's alone, as verification counts them. Of the
free tiles within a column of the tiles it streams from and to, it takes the one whose column carries the streams bound
to it, then the one leaving the fewest switch links over their ports (`routing.routed`), then the nearest. Its copies
sit back to back, as the AIE compiler lays them. Where some buffer finds no tile, or the placed streams do not route
(`routing.route_overflow`), every buffer is left to the AIE compiler, as before this pass.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from ...ir import get_backend_context
from ..base import AIEPass
from .routing import BELOW, plan_streams, route_overflow, routed

Tile = Tuple[int, int]


class PlaceMemtileBuffers(AIEPass):
    def __init__(self):
        self.name = 'place_memtile_buffers'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        buffers = ctx.ir.physical.plan.get('buffers', [])
        if not buffers:
            return False
        for buffer in buffers:
            buffer.pop('place', None)
        taken: Set[Tile] = set()
        ordered = sorted(buffers, key=lambda b: (-len(b['writers']) - len(b['readers']), b['name']))
        device = ctx.device
        if all(_place(ctx, buffer, taken) for buffer in ordered) and not route_overflow(
            plan_streams(ctx), device.stream_switch_ports, device.columns
        ):
            return True
        for buffer in buffers:
            buffer.pop('place', None)
        return False


def _place(ctx, buffer, taken: Set[Tile]) -> bool:
    """Pin `buffer` to the best free memory tile (the module's ranking), or leave it unplaced: False."""
    memtile, channels = ctx.device.memtile, ctx.device.memtile_dma.channels
    columns = range(ctx.device.column_start, ctx.device.columns)
    width = -(-max(len(buffer['writers']), len(buffer['readers'])) // channels)  # the tiles its ports take
    copies, nbytes = int(buffer['num_buffers']), int(buffer['bytes'])
    if copies * nbytes > memtile.bytes:  # its memory on its first tile; the next lends DMA channels only
        return False
    near = _endpoint_columns(ctx, buffer)
    best = None
    for col in columns:
        if not near or min(abs(col - c) for c in near) > 1 or col + width - 1 not in columns:
            continue
        for row in range(memtile.rows):
            if any((col + i, row) in taken for i in range(width)):
                continue
            buffer['place'] = {'col': col, 'row': row}
            rank = (*_overflow(ctx), sum(abs(col - c) for c in near), col, row)
            if best is None or rank < best[0]:
                best = (rank, col, row)
    if best is None:
        buffer.pop('place', None)
        return False
    _, col, row = best
    taken.update((col + i, row) for i in range(width))
    buffer['place'] = {'col': col, 'row': row, 'offsets': [copy * nbytes for copy in range(copies)]}
    return True


def _endpoint_columns(ctx, buffer) -> List[int]:
    """The columns of the tiles a buffer's writers stream from and its readers to."""
    streams = plan_streams(ctx)
    found = []
    for port in buffer['writers']:
        tile = streams[port['source']][0]
        if tile is not BELOW:
            found.append(tile[0])
    for port in buffer['readers']:
        found.extend(tile[0] for tile in streams[port['source']][1] if tile is not BELOW)
    return found


def _overflow(ctx) -> Tuple[int, int, float]:
    """For the plan's streams as now placed: the links between the memory tiles and the array that the streams bound to
    a placed memory tile alone overfill, as no route avoids them; the switch links their routes (`routing.routed`)
    overfill; and the fullest link's load."""
    ports, streams = ctx.device.stream_switch_ports, plan_streams(ctx)
    bound: Dict[tuple, int] = {}
    for source, targets in streams.values():
        crossed = {(source[0], -1, 'North')} if source is not BELOW and source[1] < 0 else set()
        crossed.update((t[0], 0, 'South') for t in targets if t is not BELOW and t[1] < 0 and t != source)
        for link in crossed:
            bound[link] = bound.get(link, 0) + 1
    demand = routed(streams, ports, ctx.device.columns)
    forced = sum(1 for link, count in bound.items() if count > ports[link[2]])
    loads = [len(held) / ports[link[2]] for link, held in demand.items()]
    over = sum(1 for link, held in demand.items() if len(held) > ports[link[2]])
    return forced, over, max(loads, default=0.0)
