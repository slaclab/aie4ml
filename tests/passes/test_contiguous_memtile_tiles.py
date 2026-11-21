"""A memory-tile buffer held block by block where all its walks move whole blocks of one shape."""

from itertools import product

from aie4ml.op_impls.utils import TraversalStep
from aie4ml.passes.transport.contiguous_memtile_tiles import block_contiguous_walk, moved_block


def _walk(tile, offset, steps, dims=(768, 64), boundary=None):
    walk = {
        'buffer_dimension': list(dims),
        'tiling_dimension': list(tile),
        'offset': list(offset),
        'tile_traversal': [TraversalStep(*step) for step in steps],
    }
    if boundary is not None:
        walk['boundary_dimension'] = list(boundary)
    return walk


def _ffn_walks():
    """An FFN's hidden tensor re-partitioned: 4 writers of 16 rows x 768, 8 readers of 32 rows x 192, all 8x8."""
    writers = [_walk((8, 8), (0, 16 * w), [(0, 8, 96), (1, 8, 2)]) for w in range(4)]
    readers = [
        _walk((8, 8), (192 * p, 32 * c), [(0, 8, 24), (1, 8, 4)], boundary=(768, 64))
        for c in range(2)
        for p in range(4)
    ]
    return writers + readers


def _head_input_walks():
    """x into an attention head: 4 writers of 16 rows x 64 in 8x8 microtiles, read in two halves of column panels
    (every row by 8 columns)."""
    writers = [_walk((8, 8), (0, 16 * w), [(0, 8, 8), (1, 8, 2)], dims=(64, 64)) for w in range(4)]
    readers = [_walk((8, 64), (32 * h, 0), [(0, 8, 4)], dims=(64, 64)) for h in range(2)]
    return writers + readers


def test_walks_moving_one_tile_hold_it_contiguous():
    walks = _ffn_walks()
    assert moved_block(walks, (768, 64)) == [8, 8]
    writer, reader = walks[1], walks[5]
    block_contiguous_walk(writer, [8, 8])
    block_contiguous_walk(reader, [8, 8])
    assert writer['buffer_dimension'] == [8, 8, 96, 8]
    assert writer['tiling_dimension'] == [8, 8, 1, 1]
    assert writer['offset'] == [0, 0, 0, 2]
    assert writer['tile_traversal'] == [TraversalStep(2, 1, 96), TraversalStep(3, 1, 2)]
    assert reader['offset'] == [0, 0, 24, 0]
    assert reader['tile_traversal'] == [TraversalStep(2, 1, 24), TraversalStep(3, 1, 4)]
    assert reader['boundary_dimension'] == [8, 8, 96, 8]


def test_a_panel_of_microtiles_reads_them_as_a_run_of_blocks():
    walks = _head_input_walks()
    assert moved_block(walks, (64, 64)) == [8, 8]
    panel = walks[5]
    block_contiguous_walk(panel, [8, 8])
    assert panel['buffer_dimension'] == [8, 8, 8, 8]
    assert panel['tiling_dimension'] == [8, 8, 1, 8]
    assert panel['offset'] == [0, 0, 4, 0]
    assert panel['tile_traversal'] == [TraversalStep(2, 1, 4)]


def _visits(walk):
    """The tensor coordinates a walk visits, in order, over a plain 2-D buffer or the same held in blocks."""
    dims, tile, steps = walk['buffer_dimension'], walk['tiling_dimension'], walk['tile_traversal']
    corners = [list(walk['offset'])]
    for step in steps:  # the first step fastest
        corners = [
            [c + (i * step.stride if axis == step.dimension else 0) for axis, c in enumerate(corner)]
            for i in range(step.wrap)
            for corner in corners
        ]
    inside = list(product(*(range(size) for size in reversed(tile))))  # axis 0 fastest
    coords = [[c + i for c, i in zip(corner, reversed(index))] for corner in corners for index in inside]
    if len(dims) == 2:
        return [tuple(coord) for coord in coords]
    block = dims[:2]
    return [(fo * block[0] + fi, to * block[1] + ti) for fi, ti, fo, to in coords]


def test_the_block_contiguous_walk_visits_the_same_elements_in_the_same_order():
    for walks, dims in ((_ffn_walks(), (768, 64)), (_head_input_walks(), (64, 64))):
        block = moved_block(walks, dims)
        for walk in walks:
            before = _visits(walk)
            block_contiguous_walk(walk, block)
            assert _visits(walk) == before


def test_a_buffer_stays_plain_unless_every_walk_moves_whole_blocks_of_one_shape():
    assert moved_block([_walk((768, 8), (0, 0), [(1, 8, 8)])], (768, 64)) is None  # whole rows: contiguous already
    assert moved_block([_walk((8, 1), (0, 0), [(0, 8, 96), (1, 1, 64)])], (768, 64)) is None  # a row piece
    walks = _ffn_walks()
    walks[0]['tiling_dimension'] = [4, 8]
    assert moved_block(walks, (768, 64)) is None  # rows of another width
    walks = _ffn_walks()
    walks[0]['offset'] = [4, 0]
    assert moved_block(walks, (768, 64)) is None  # off the block grid
    walks = _ffn_walks()
    walks[5]['boundary_dimension'] = [760, 64]
    assert moved_block(walks, (768, 64)) is None  # zero-filled: no measured BD cost at rank 4
