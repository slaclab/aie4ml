from __future__ import annotations

from types import SimpleNamespace

from aie4ml.cost.chain import Link
from aie4ml.cost.design import Chain, Edge, Transport, graph_edges, timing

LINK = Link(2, 4)
TRANSPORT = Transport(bytes_per_cycle=4.0, boundary_bytes_per_cycle=2.0, boundary=12.0, lock=3.0, dma=11.0)


def test_a_kernel_starts_when_its_input_arrives_and_its_output_then_leaves():
    kernel = Chain(['k'], [[(100.0, 'end')]], [10.0])
    edges = [Edge(None, 'k', 400, False), Edge('k', None, 100, False)]
    assert timing([kernel], edges, LINK, TRANSPORT)[0] == (12 + 400 / 2) + (10 + 100) + 100 / 2


def test_a_layer_waits_for_its_producer_and_the_handoff():
    first = Chain(['a'], [[(50.0, 'end')]], [0.0])
    second = Chain(['b'], [[(20.0, 'end')]], [0.0])
    arrive = 12 + 40 / 2
    shared = [Edge(None, 'a', 40, False), Edge('a', 'b', 80, True), Edge('b', None, 8, False)]
    assert timing([first, second], shared, LINK, TRANSPORT)[0] == arrive + 50 + 3 + 20 + 8 / 2
    copied = [Edge(None, 'a', 40, False), Edge('a', 'b', 80, False), Edge('b', None, 8, False)]
    assert timing([first, second], copied, LINK, TRANSPORT)[0] == arrive + 50 + (11 + 80 / 4) + 20 + 8 / 2


def _layer(name, lhs, out, in_ports, out_ports, tiles):
    int8 = SimpleNamespace(width=8)
    return SimpleNamespace(
        name=name,
        variant=SimpleNamespace(output_precision=lambda config: int8, input_precision=lambda config, role: int8),
        input=lambda tensor: SimpleNamespace(role='lhs'),
        ports=SimpleNamespace(
            inputs={lhs: SimpleNamespace(group='in1', endpoints=in_ports)},
            outputs={out: SimpleNamespace(group='out1', endpoints=out_ports)},
        ),
        port_views={lhs: SimpleNamespace(tile=tiles[0]), out: SimpleNamespace(tile=tiles[1])},
        config=SimpleNamespace(),
    )


def _io(endpoint, rows, columns):
    """A boundary port moving `rows` x `columns` int8."""
    return {'endpoint': endpoint, 'descriptor': {'io_tiling_dimension': [columns, rows]}, 'dtype': {'format': 'int8'}}


def test_the_physical_plan_gives_each_handoff_from_its_producer_kernels_to_its_consumer_kernels():
    # L1: two chains reading one broadcast input; L2: two chains, each reading one of L1's outputs; the boundary
    # moves the tensors' 5 rows, not the 8 their kernel tiles pad them to
    l1 = _layer(
        'L1', 'x', 'r', (('kk[0].in[0]', 'kk[1].in[0]'),), (('kk[0].out[0]',), ('kk[1].out[0]',)), ([8, 128], [8, 32])
    )
    l2 = _layer('L2', 'r', 'y', (('kk[0].in[0]',), ('kk[1].in[0]',)), (('kk[1].out[0]',),), ([8, 32], [8, 16]))
    plan = {
        'buffers': [],
        'direct_edges': [
            {'source': 'ifm[0]', 'target': 'L1.in1[0]', 'tensor': 'x'},
            {'source': 'L1.out1[0]', 'target': 'L2.in1[0]', 'tensor': 'r', 'realization': 'shared_memory'},
            {'source': 'L1.out1[1]', 'target': 'L2.in1[1]', 'tensor': 'r', 'realization': 'dma'},
            {'source': 'L2.out1[0]', 'target': 'ofm[0]', 'tensor': 'y'},
        ],
        'io_ports': [_io('L1.in1[0]', 5, 128), _io('L2.out1[0]', 5, 16)],
    }
    assert graph_edges([l1, l2], SimpleNamespace(plan=plan)) == [
        Edge(None, 'L1.kk[0]', 640, False, 'ifm[0]'),  # one copy broadcast to both
        Edge(None, 'L1.kk[1]', 640, False, 'ifm[0]'),
        Edge('L1.kk[0]', 'L2.kk[0]', 256, True),
        Edge('L1.kk[1]', 'L2.kk[1]', 256, False, 'L1.out1[1]'),
        Edge('L2.kk[1]', None, 80, False, 'L2.out1[0]'),
    ]


def test_a_packet_merge_is_one_copy_of_its_readers_buffer_from_every_writer():
    """An ordered merge gathers its writers on one stream into the reader's buffer: one copy, of that buffer's bytes,
    which lands once every writer is done."""
    outputs = (('kk[0].out[0]',), ('kk[1].out[0]',))
    k = _layer('K', 'x', 'k', (('kk[0].in[0]', 'kk[1].in[0]'),), outputs, ([8, 32], [8, 8]))
    s = _layer('S', 'k', 'y', (('kk[0].in[0]',),), (('kk[0].out[0]',),), ([16, 8], [16, 8]))
    merge = {'name': 'merge_k_0', 'tensor': 'k', 'writers': ['K.out1[0]', 'K.out1[1]'], 'readers': ['S.in1[0]']}
    plan = {'buffers': [], 'direct_edges': [], 'io_ports': [], 'merges': [merge]}
    copy = 'merge_k_0 -> S.in1[0]'
    assert graph_edges([k, s], SimpleNamespace(plan=plan)) == [
        Edge('K.kk[0]', 'S.kk[0]', 128, False, copy),
        Edge('K.kk[1]', 'S.kk[0]', 128, False, copy),
    ]


def test_a_buffer_staged_in_a_memory_tile_is_handed_on_once_every_writer_has_copied_into_it():
    # L1's two chains write their halves of r into a memory tile, which L2 reads whole
    l1 = _layer(
        'L1', 'x', 'r', (('kk[0].in[0]', 'kk[1].in[0]'),), (('kk[0].out[0]',), ('kk[1].out[0]',)), ([8, 64], [8, 16])
    )
    l2 = _layer('L2', 'r', 'y', (('kk[0].in[0]',),), (('kk[0].out[0]',),), ([8, 32], [8, 8]))
    plan = {
        'direct_edges': [
            {'source': 'ifm[0]', 'target': 'L1.in1[0]', 'tensor': 'x'},
            {'source': 'L2.out1[0]', 'target': 'ofm[0]', 'tensor': 'y'},
        ],
        'io_ports': [_io('L1.in1[0]', 8, 64), _io('L2.out1[0]', 8, 8)],
        'buffers': [
            {
                'name': 'buffer_r',
                'num_buffers': 3,
                'writers': [{'source': 'L1.out1[0]'}, {'source': 'L1.out1[1]'}],
                'readers': [{'target': 'L2.in1[0]'}],
            }
        ],
    }
    handoffs = graph_edges([l1, l2], SimpleNamespace(plan=plan))
    assert handoffs[-3:] == [
        Edge('L1.kk[0]', 'memtile:buffer_r', 128, False, 'L1.out1[0] -> memtile:buffer_r', 3),
        Edge('L1.kk[1]', 'memtile:buffer_r', 128, False, 'L1.out1[1] -> memtile:buffer_r', 3),
        Edge('memtile:buffer_r', 'L2.kk[0]', 256, False, 'memtile:buffer_r -> L2.in1[0]'),
    ]
    slow, fast, second = (
        Chain([name], [[(cycles, 'end')]], [0.0])
        for name, cycles in [('L1.kk[0]', 90.0), ('L1.kk[1]', 50.0), ('L2.kk[0]', 20.0)]
    )
    arrive = 12 + 512 / 2
    staged = arrive + 90 + (11 + 128 / 4)  # the slower writer's copy
    assert timing([slow, fast, second], handoffs, LINK, TRANSPORT)[0] == staged + (11 + 256 / 4) + 20 + 64 / 2


def test_the_interval_is_the_slowest_kernel_or_copy_where_buffers_keep_up():
    kernel = Chain(['k'], [[(100.0, 'end')]], [10.0])
    assert timing([kernel], [Edge(None, 'k', 40, False), Edge('k', None, 100, False)], LINK, TRANSPORT)[1] == 100 + 10
    assert timing([kernel], [Edge(None, 'k', 400, False), Edge('k', None, 100, False)], LINK, TRANSPORT)[1] == 400 / 2


def test_a_skip_edge_holding_its_buffers_beside_a_longer_branch_paces_the_design():
    # a's output is broadcast to a branch b1 -> b2 -> b3 and, as a skip, to c, which joins them: c holds inference k
    # from its copy until b3 is done, so the copy of k + 2 waits for it -- two inferences per 300 + 10 cycles
    instant = Transport(bytes_per_cycle=1.0, boundary_bytes_per_cycle=1.0, boundary=0.0, lock=0.0, dma=0.0)
    chains = [
        Chain([n], [[(cycles, 'end')]], [0.0])
        for n, cycles in [('a', 10.0), ('b1', 100.0), ('b2', 100.0), ('b3', 100.0), ('c', 10.0)]
    ]

    def edges(skip_buffers):
        return [
            Edge(None, 'a', 0, False),
            Edge('a', 'b1', 0, False, 'a.out'),
            Edge('a', 'c', 0, False, 'a.out', skip_buffers),
            Edge('b1', 'b2', 0, True),
            Edge('b2', 'b3', 0, True),
            Edge('b3', 'c', 0, True),
            Edge('c', None, 0, False),
        ]

    latency, interval = timing(chains, edges(2), LINK, instant)
    assert latency == 10 + 300 + 10 and interval == (300 + 10) / 2
    assert timing(chains, edges(4), LINK, instant)[1] == 100  # deep enough: the branch's slowest kernel again
