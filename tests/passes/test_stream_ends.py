"""Memory-tile buffers and PLIOs placed by aie4ml (`PlaceStreamEnds`) and their streams routed from there."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from aie4ml.errors import ConfigRefused
from aie4ml.passes.transport import PlaceStreamEnds
from aie4ml.passes.transport.routing import _candidates
from aie4ml.passes.verify_physical import verify_stream_routes
from aie4ml.writer import AIEProjectEmitter
from helpers import TensorProto, dq, helper, lower, make_model, numpy_helper, parallelism, qdq, qparams

AIE_MLV2_PART = 'xc2ve3858-ssva2112-2MP-e-S'


def _fanned_out(rows=64, features=48, out=64, branch=False):
    """x -> d1 -> d2: d1 in two row bands, d2 in four row bands of three K slices; each band of d1 goes to 6 tiles.
    With `branch`, d3 reads h too."""
    rng = np.random.default_rng(3)
    readers = {'d2': ('w2', 'y'), **({'d3': ('w3', 'z')} if branch else {})}
    nodes: list = []
    for name in ('x', 'w1', *(w for w, _ in readers.values())):
        dq(nodes, f'{name}_i8', name, name)
    nodes.append(helper.make_node('MatMul', ['x', 'w1'], ['h_raw'], name='d1'))
    qdq(nodes, 'h_raw', 'h', 'h')
    for name, (weights, result) in readers.items():
        nodes.append(helper.make_node('MatMul', ['h', weights], [f'{result}_raw'], name=name))
        qdq(nodes, f'{result}_raw', result, result)
    weights = {'w1_i8': rng.integers(-4, 4, size=(features, features), dtype=np.int8)}
    weights |= {f'{w}_i8': rng.integers(-4, 4, size=(features, out), dtype=np.int8) for w, _ in readers.values()}
    return make_model(
        'fanned_out',
        nodes=nodes,
        inputs=[('x_i8', TensorProto.INT8, [rows, features])],
        outputs=[(result, TensorProto.FLOAT, [rows, out]) for _, result in readers.values()],
        initializers=[
            *(p for name in ('x', 'w1', 'h', *(n for pair in readers.values() for n in pair)) for p in qparams(name)),
            *(numpy_helper.from_array(array, name) for name, array in weights.items()),
        ],
    )


DIRECTIVES = {'d1': parallelism(2, contract='outer'), 'd2': parallelism(4, cas_length=3, contract='outer')}


def _units(ctx):
    return [b for b in ctx.ir.physical.plan['buffers'] if b['tensor'] == 'h_raw']


def test_a_legs_units_take_memory_tiles_of_their_own_in_columns_their_streams_fit(tmp_path):
    """d2's 12 slices of h leave through two units of 6 readers: each on a memory tile of its own, in columns apart,
    as one column's north ports carry 6 streams; their copies back to back, and the graph pins them there."""
    ctx = lower(_fanned_out(), tmp_path, DIRECTIVES, part=AIE_MLV2_PART)
    units = _units(ctx)
    assert sorted(len(u['readers']) for u in units) == [6, 6]
    places = [u['place'] for u in units]
    assert len({p['col'] for p in places}) == 2
    tiles = [(b['place']['col'], b['place']['row']) for b in ctx.ir.physical.plan['buffers']]
    assert len(tiles) == len(set(tiles))
    assert all(u['place']['offsets'] == [0, u['bytes']] for u in units)
    AIEProjectEmitter().emit(ctx)
    graph_plan = (ctx.project_config.output_dir / 'src' / 'graph_plan.h').read_text()
    for unit in units:
        col, row = unit['place']['col'], unit['place']['row']
        assert f"location<adf::buffer>(self.{unit['name']}) = {{ adf::address({col}, {row}, 0)," in graph_plan


def test_two_units_stacked_in_one_column_are_refused(tmp_path):
    """Both units' 12 streams up one column, as the AIE compiler once stacked them in its two memory-tile rows: past
    its north ports, the AIE router fails, and so does the route check."""
    ctx = lower(_fanned_out(), tmp_path, DIRECTIVES, part=AIE_MLV2_PART)
    first, second = _units(ctx)
    second['place'] = {**first['place'], 'row': 1 - first['place']['row']}
    with pytest.raises(ConfigRefused, match='north'):
        verify_stream_routes(ctx)


def test_buffers_no_placement_routes_refuse_the_design(tmp_path, monkeypatch):
    """With 3 north ports a column and 1 south, no memory tile carries a unit's 6 readers, up its column or down to
    the shim row: the design is refused, as the AIE compiler's placement would not route either."""
    ctx = lower(_fanned_out(), tmp_path, DIRECTIVES, part=AIE_MLV2_PART)
    monkeypatch.setitem(ctx.device.stream_switch_ports, 'North', 3)
    monkeypatch.setitem(ctx.device.stream_switch_ports, 'South', 1)
    with pytest.raises(ConfigRefused, match='no placement'):
        PlaceStreamEnds().transform(ctx)


def test_plios_take_pl_columns_within_their_shim_channels(tmp_path, monkeypatch):
    """Each PLIO is pinned to a column with a PL interface, no more in a column than its shim carries (two 128-bit
    PLIOs in: past that, 'UDM Placer Did NOT Finish Successfully'); with one a column, they spread."""
    ctx = lower(_fanned_out(), tmp_path, DIRECTIVES, part=AIE_MLV2_PART)
    plan, device = ctx.ir.physical.plan, ctx.device
    inputs = plan['plio_columns']['ifm']
    assert len(inputs) == plan['graph_input_count'] > 1
    assert all(col in device.pl_columns for col in inputs + plan['plio_columns']['ofm'])
    assert max(inputs.count(col) for col in inputs) <= device.plios_per_shim['inputs']
    AIEProjectEmitter().emit(ctx)
    app = (ctx.project_config.output_dir / 'app.cpp').read_text()
    for port, col in enumerate(inputs):
        assert f'location<PLIO>(plio_data[{port}]) = shim({col});' in app
    monkeypatch.setitem(ctx.device.plios_per_shim, 'inputs', 1)
    PlaceStreamEnds().transform(ctx)
    inputs = plan['plio_columns']['ifm']
    assert len(set(inputs)) == len(inputs)


def test_no_route_runs_along_the_memory_tiles_row():
    """Memory tiles have no east or west links: a stream leaves its memory tile up its column, or down it and across
    the shim row."""
    routes = _candidates((3, -1), (6, 2), None) + _candidates((6, 2), (3, -1), None)
    for route in routes:
        assert all(row != -1 or side in ('North', 'South') for _, row, side in route)
    assert {row for route in routes for _, row, side in route if side in ('East', 'West')} == {-2, 2}


def test_placement_is_the_same_whatever_the_hash_seed(tmp_path):
    """h leaves d1 to d2's memory-tile buffers and to d3's: a stream's targets mix placed tiles with ends placement
    chooses, which a set orders by Python's per-process string hash. The same model must place the same way."""
    script = (
        'import importlib.util, json, sys\n'
        f'sys.path[:0] = {sys.path!r}\n'
        f'spec = importlib.util.spec_from_file_location("streams", {__file__!r})\n'
        'tests = importlib.util.module_from_spec(spec); spec.loader.exec_module(tests)\n'
        'directives = {**tests.DIRECTIVES, "d3": tests.parallelism(1, contract="outer")}\n'
        'ctx = tests.lower(tests._fanned_out(branch=True), __import__("pathlib").Path(sys.argv[1]), directives,\n'
        '                  part=tests.AIE_MLV2_PART)\n'
        'plan = ctx.ir.physical.plan\n'
        'print(json.dumps([[b["name"], b["place"]] for b in plan["buffers"]] + [plan["plio_columns"]]))\n'
    )
    placed = [
        subprocess.run(
            [sys.executable, '-c', script, str(tmp_path / seed)],
            env={**os.environ, 'PYTHONHASHSEED': seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()[-1]
        for seed in ('1', '3')
    ]
    assert placed[0] == placed[1]
