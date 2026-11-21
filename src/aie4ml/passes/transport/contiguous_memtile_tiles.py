# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from math import gcd
from typing import Any, Dict, List, Optional, Sequence

from ...ir import get_backend_context
from ...op_impls.utils import TraversalStep
from ..base import AIEPass


class ContiguousMemtileTiles(AIEPass):
    """Hold a memory-tile buffer block by block where all its walks move whole blocks of one shape.

    A memory tile holds its tensor plainly, so a walk of tiles narrower than the buffer's rows reaches it a tile row
    at a time, each row a bank access of its own; its banks interleave every few bytes, and the ports' accesses
    collide. Holding each block contiguous instead -- the buffer's rank doubled: a block's own axes, then the blocks'
    -- leaves every walk moving the same elements in the same order, a block per run. The walks' tiles agree but
    along their slowest axis, a run of whole blocks there (a matmul's panel of microtiles). A block whose rows span
    the buffer's is contiguous already. A walk that fills zeros keeps its buffer plain: a padded walk of rank above
    two has no measured BD cost."""

    def __init__(self):
        self.name = 'contiguous_memtile_tiles'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        changed = False
        for buffer in ctx.ir.physical.plan.get('buffers', ()):
            dims = [int(extent) for extent in buffer['dimension']]
            walks = [port['descriptor'] for port in buffer['writers'] + buffer['readers']]
            block = moved_block(walks, dims)
            if block is None or 2 * len(dims) > ctx.device.memtile_dma.dimensions:
                continue
            buffer['dimension'] = [*block, *(extent // size for extent, size in zip(dims, block))]
            for walk in walks:
                block_contiguous_walk(walk, block)
            changed = True
        return changed


def moved_block(walks: Sequence[Dict[str, Any]], dims: Sequence[int]) -> Optional[List[int]]:
    """The block every walk of a buffer of `dims` moves whole: the walks' tile, along its slowest axis the most rows
    dividing each walk's -- every walk starting on the block grid, stepping whole blocks and filling no zeros --
    unless its rows span the buffer's; None where there is none."""
    tiles = {tuple(int(size) for size in walk['tiling_dimension']) for walk in walks}
    if len({tile[:-1] for tile in tiles}) != 1:
        return None
    block = [*next(iter(tiles))[:-1], gcd(*(tile[-1] for tile in tiles))]
    if len(block) != len(dims) or block[0] == dims[0] or all(size == 1 for size in block[1:]):
        return None
    if any(extent % size for extent, size in zip(dims, block)):
        return None
    for walk in walks:
        if any(int(offset) % size for offset, size in zip(walk['offset'], block)):
            return None
        if any(step.stride % block[step.dimension] for step in walk.get('tile_traversal') or ()):
            return None
        if walk.get('boundary_offset') or [int(x) for x in walk.get('boundary_dimension') or dims] != list(dims):
            return None
    return block


def block_contiguous_walk(walk: Dict[str, Any], block: Sequence[int]) -> None:
    """Rewrite a walk of a plain buffer to the same walk of it held block by block: its tile whole blocks."""
    rank = len(block)
    tile = [int(size) for size in walk['tiling_dimension']]
    walk['buffer_dimension'] = [*block, *(int(extent) // size for extent, size in zip(walk['buffer_dimension'], block))]
    walk['tiling_dimension'] = [*block, *(size // b for size, b in zip(tile, block))]
    walk['offset'] = [0] * rank + [int(offset) // size for offset, size in zip(walk['offset'], block)]
    walk['tile_traversal'] = [
        TraversalStep(step.dimension + rank, step.stride // block[step.dimension], step.wrap)
        for step in walk.get('tile_traversal') or ()
    ]
    if 'boundary_dimension' in walk:
        walk['boundary_dimension'] = list(walk['buffer_dimension'])
