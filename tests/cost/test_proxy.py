from __future__ import annotations

from types import SimpleNamespace

import pytest
from aie4ml.cost import proxy as proxy_module
from aie4ml.cost.proxy import KernelProxy, cascade_timeline

REGIONS = {'dense.b.r.v1': {'J': 2}}
LINK, TRANSPORT = 2, {'boundary': 57.0, 'lock': 0.0, 'dma': 0.0}
GROUP = '{"flags": 1}'
FINGERPRINTS = {'k.cpp': 'f1', 'other.cpp': 'f9'}  # of each source of the kernel's folder (`source_fingerprints`)
TRIPS = (1, 1, 1)  # every kernel of the calibration grid has one loop structure: one loop class


def _plan(blocks):
    """A first kernel handing on 8 words after each of its blocks."""
    return {
        'hardware': False,
        'trips': 1,
        'items': [5, {'hardware': False, 'trips': blocks, 'items': [3] + ['write'] * 8}],
    }


def _record(Z, J, Kt, role='single', design='d'):
    return {
        'design': design,
        'part': 'xcvc1902-vsva2197-2MP-e-S',
        'generation': 'AIE',
        'compiler': 'C1',
        'variant': 'dense.b.r.v1',
        'kernel': 'k',
        'source': 'k.cpp',
        'fingerprint': 'f1',
        'space': {'choice': {}, 'point': {'Z': Z, 'J': J, 'Kt': Kt}, 'length': 1},
        'role': role,
        'group': GROUP,
        'coordinate': f'{{"Z": {Z}, "J": {J}, "Kt": {Kt}}}',
        'features': {'Z': Z, 'J': J, 'Kt': Kt},
        'trips': list(TRIPS),
        'plan': _plan(Z * J) if role == 'first' else None,
        'static': 10 + 5 * Z + 7 * Z * J + 3 * Z * J * Kt,
        'wrapper': 74,
        'cycles': None,
    }


def _simulated(Z, J, Kt, stall):
    record = _record(Z, J, Kt, design='simulated')
    return {**record, 'cycles': record['static'] * (1 + stall)}


def _calibration(roles=('single',)):
    grid = [_record(Z, J, Kt, role) for role in roles for Z in (1, 2) for J in range(1, 7) for Kt in range(4, 13, 2)]
    return grid + [_simulated(1, 2, 4, 0.0), _simulated(2, 4, 8, 0.1), _simulated(2, 6, 12, 0.2)]


def _proxy(records):
    return KernelProxy.calibrate(records, REGIONS, LINK, TRANSPORT)


def _spec(features, trips, group=GROUP, defaults=None):
    """A kernel of `dense.b.r.v1` as `KernelProxy.cost` reads it (`specialization.KernelSpecialization`)."""
    return SimpleNamespace(
        variant_id='dense.b.r.v1',
        kernel='k',
        template='t',
        group=group,
        features=features,
        trips=tuple(trips),
        defaults=defaults or {},
    )


@pytest.fixture(autouse=True)
def _sources(monkeypatch):
    monkeypatch.setattr(proxy_module, '_fingerprints', lambda kernel, template: FINGERPRINTS)


def test_the_proxy_recovers_an_unseen_kernel_with_its_groups_stall_and_range(tmp_path):
    _proxy(_calibration()).save(tmp_path / 'proxy.json')
    proxy = KernelProxy.load(tmp_path / 'proxy.json')
    cost = proxy.cost(_spec({'Z': 2, 'J': 5, 'Kt': 9}, TRIPS), 'single')
    issue = 10 + 5 * 2 + 7 * 10 + 3 * 10 * 9
    assert cost.refusal is None and cost.wrapper == 74 and cost.cascade is None
    assert cost.cycles == pytest.approx(issue * 1.1)
    assert cost.low == pytest.approx(issue) and cost.high == pytest.approx(issue * 1.2)


def test_the_cascade_words_a_chain_kernel_moves_are_learned_from_its_compiled_kernels():
    proxy = _proxy(_calibration(roles=('single', 'first')))
    cost = proxy.cost(_spec({'Z': 2, 'J': 5, 'Kt': 9}, TRIPS), 'first')
    assert proxy.blocks == {'dense.b.r.v1': 8} and cost.cascade == (10, 8)


def test_the_proxy_refuses_what_it_was_not_calibrated_for():
    proxy = _proxy(_calibration())
    for features, reason in [
        ({'Z': 2, 'J': 1, 'Kt': 8}, 'below the calibrated region (J=1 < 2)'),
        ({'Z': 2, 'J': 4, 'Kt': 14}, 'beyond the calibrated range (Kt=14 outside 4..12)'),
    ]:
        cost = proxy.cost(_spec(features, TRIPS), 'single')
        assert cost.cycles is None and reason in cost.refusal
    inside = {'Z': 2, 'J': 4, 'Kt': 8}
    assert 'no cost model for last' in proxy.cost(_spec(inside, TRIPS), 'last').refusal
    with pytest.raises(ValueError, match='simulated alone'):
        _proxy([r for r in _calibration() if r['cycles'] is None])


def test_a_feature_constant_over_a_group_needs_no_kernels_of_its_own():
    """Every term with Z repeats one without, so only J and Kt must be determined; the range keeps queries at Z=1."""
    proxy = _proxy([r for r in _calibration() if r['features']['Z'] == 1])
    cost = proxy.cost(_spec({'Z': 1, 'J': 5, 'Kt': 9}, TRIPS), 'single')
    assert cost.cycles == pytest.approx(10 + 5 + 7 * 5 + 3 * 5 * 9)
    assert 'Z=2 outside 1..1' in proxy.cost(_spec({'Z': 2, 'J': 4, 'Kt': 8}, TRIPS), 'single').refusal


def test_kernels_whose_features_cannot_determine_every_term_get_no_model():
    few = [r for r in _calibration() if r['features']['Z'] == 1 and r['features']['J'] < 4 and r['features']['Kt'] < 8]
    few = [r for r in few if (r['features']['J'], r['features']['Kt']) != (3, 6)]
    proxy = _proxy(few)  # 3 kernels in the region for the 4 terms of J and Kt
    cost = proxy.cost(_spec({'Z': 1, 'J': 2, 'Kt': 4}, TRIPS), 'single')
    assert 'has no cost model' in cost.refusal


def test_each_loop_structure_gets_its_own_fit_by_the_trips_that_decide_it():
    """The compiler drops a loop of one trip: kernels of one J step run another loop structure, whose cycles lie off
    the polynomial of the others. The proxy learns J's threshold from the loop plans, fits each class apart, and each
    estimates exactly."""

    def kernel(Z, J, Kt):
        record = {**_record(Z, J, Kt), 'trips': [1, min(J, 2), 1]}  # J's loop: one trip, or two and more
        if J == 1:
            return {**record, 'plan': {'hardware': False, 'trips': 1, 'items': [5]}, 'static': 40 + 2 * Z * Kt}
        return {
            **record,
            'plan': {'hardware': False, 'trips': 1, 'items': [5, {'hardware': True, 'trips': J, 'items': [3]}]},
        }

    records = [kernel(Z, J, Kt) for Z in (1, 2) for J in range(1, 7) for Kt in range(4, 13, 2)]
    records.append({**kernel(1, 2, 4), 'design': 'simulated', 'cycles': kernel(1, 2, 4)['static']})
    proxy = KernelProxy.calibrate(records, {'dense.b.r.v1': {}}, LINK, TRANSPORT)
    model = proxy.models[f'dense.b.r.v1 single {GROUP}']
    assert model['thresholds'] == [1, 2, 1] and len(model['classes']) == 2
    one_step = proxy.cost(_spec({'Z': 2, 'J': 1, 'Kt': 9}, (1, 1, 1)), 'single')
    assert one_step.cycles == pytest.approx(40 + 2 * 2 * 9)
    steps = proxy.cost(_spec({'Z': 2, 'J': 5, 'Kt': 9}, (1, 2, 1)), 'single')
    assert steps.cycles == pytest.approx(10 + 5 * 2 + 7 * 10 + 3 * 10 * 9)


def test_a_class_the_compiler_inlines_counts_its_wrapper_with_it():
    """From J = 4 the compiler inlines run into its wrapper, whose 74 bundles the count then holds, the loop nesting
    alike: the inlined plans set J's threshold, and each class adds its own wrapper -- none where inlined -- so a call
    costs the same either way."""

    def kernel(Z, J, Kt):
        record = {**_record(Z, J, Kt), 'trips': [1, J, 1], 'plan': {'hardware': False, 'trips': 1, 'items': [5]}}
        if J < 4:
            return record
        return {**record, 'plan': {**record['plan'], 'inlined': True}, 'static': record['static'] + 74, 'wrapper': 0}

    records = [kernel(Z, J, Kt) for Z in (1, 2) for J in range(1, 7) for Kt in range(4, 13, 2)]
    records.append({**kernel(1, 2, 4), 'design': 'simulated', 'cycles': kernel(1, 2, 4)['static']})
    proxy = KernelProxy.calibrate(records, {'dense.b.r.v1': {}}, LINK, TRANSPORT)
    assert proxy.models[f'dense.b.r.v1 single {GROUP}']['thresholds'] == [1, 4, 1]
    for J in (3, 5):
        cost = proxy.cost(_spec({'Z': 2, 'J': J, 'Kt': 9}, (1, J, 1)), 'single')
        assert cost.wrapper == (74 if J < 4 else 0)
        assert cost.cycles + cost.wrapper == pytest.approx(10 + 5 * 2 + 7 * 2 * J + 3 * 2 * J * 9 + 74)


def test_a_kernel_costs_the_same_in_any_chain_and_calibration_fails_if_it_did_not():
    records = _calibration(roles=('single', 'first'))
    first = next(r for r in records if r['role'] == 'first')
    again = {**first, 'design': 'wider layer'}  # the same kernel, compiled in a layer of more chains
    assert _proxy([*records, again]).models == _proxy(records).models
    with pytest.raises(ValueError, match='compiled to two kernels: d, wider layer'):
        _proxy([*records, {**again, 'static': again['static'] + 1}])
    with pytest.raises(ValueError, match='moves other cascade words in wider layer'):
        _proxy([*records, {**again, 'plan': _plan(first['features']['Z'] * first['features']['J'] + 1)}])


def test_a_middle_kernel_reads_each_block_before_its_work_and_writes_it_after():
    events = cascade_timeline(100.0, blocks=2, words=2, reads=True, writes=True)
    assert [kind for _, kind in events] == ['read', 'read', 'write', 'write'] * 2 + ['end']
    assert sum(active for active, _ in events) == 100.0
    assert events[0][0] == 1.0 and events[2][0] == (100 - 8) / 2 + 1


def test_a_kernel_is_refused_once_what_its_group_was_compiled_from_changes(monkeypatch):
    """Its source's fingerprint -- its headers, options and parameter template with it -- changing: no estimate.
    Another source of its folder changing: the same kernels, the same estimate."""
    proxy, inside = _proxy(_calibration()), {'Z': 2, 'J': 4, 'Kt': 8}
    monkeypatch.setattr(proxy_module, '_fingerprints', lambda kernel, template: {**FINGERPRINTS, 'other.cpp': 'f8'})
    assert proxy.cost(_spec(inside, TRIPS), 'single').refusal is None
    monkeypatch.setattr(proxy_module, '_fingerprints', lambda kernel, template: {**FINGERPRINTS, 'k.cpp': 'f2'})
    changed = proxy.cost(_spec(inside, TRIPS), 'single').refusal
    assert 'k/k.cpp, its headers, options or parameter template changed' in changed


def test_a_parameter_added_since_calibration_keeps_it_at_its_default():
    """Kernels calibrated before a parameter existed ran as its declared default: a kernel holding it shares their
    estimate, one holding another value was never calibrated."""
    proxy, inside = _proxy(_calibration()), {'Z': 2, 'J': 4, 'Kt': 8}
    at_default = _spec(inside, TRIPS, group='{"flags": 1, "pooled": false}', defaults={'pooled': False})
    assert proxy.cost(at_default, 'single').cycles == proxy.cost(_spec(inside, TRIPS), 'single').cycles
    other = _spec(inside, TRIPS, group='{"flags": 1, "pooled": true}', defaults={'pooled': False})
    assert 'calibrated before its parameters pooled=True' in proxy.cost(other, 'single').refusal
    undeclared = _spec(inside, TRIPS, group='{"flags": 1, "pooled": false}')
    assert 'calibrated before its parameters pooled=False' in proxy.cost(undeclared, 'single').refusal


def test_a_group_whose_kernels_were_compiled_from_two_sources_is_refused():
    records = _calibration()
    records[0] = {**records[0], 'source': 'other.cpp', 'fingerprint': 'f9'}
    with pytest.raises(ValueError, match='selects the source'):
        _proxy(records)
