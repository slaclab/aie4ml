"""A compile-free estimate of a kernel's cycles per call: per code group, cascade role and loop class, a linear fit
over every product of a subset of the kernel's shape features, on compiled kernels' static issue cycles, plus the
group's stall share from simulated single kernels and the class's wrapper cycles. Each estimate carries the empirical
range of held-out calibration kernels -- evidence, not a bound -- and anything outside the calibrated region, range,
groups, classes or target is refused with its reason. So is a kernel no longer compiled from what its group's kernels
were: the source file the compiler built them from, with its headers, options and parameter template
(aie4ml.cost.specialization). A kernel parameter added since keeps the calibration where it
holds its declared default, which the kernels calibrated before it ran as.

A loop class is the kernel's loop trip counts (`CostDescriptor.trips`), each below its loop's threshold as itself and
at or above it as the threshold and whether it is a power of two: the compiler drops a loop of one trip and schedules
one of few trips apart, so the loop structure changes there, and it addresses power-of-two strides by shifts, so the
loop bodies do; the issue cycles are a polynomial of the features only within one class. Each group and role learns
its thresholds from its compiled kernels' loop plans (`_thresholds`). Whether the compiler inlines run into its
wrapper follows from that code too, so from the class: an inlined class counts the wrapper's bundles with run's
(`listing.loop_plan`) and adds no wrapper cycles apart.

A kernel's cost reads only its own features, trips and role; its chains' length and number are the graph's. For
chains, `cascade_timeline` spreads the cycles over blocks of partial results, words read before each block and written
after. The artifact also holds the target's fitted cascade link latency and handoff setups (aie4ml.cost.design).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..device_catalog import lookup_device
from .chain import Timeline, timeline
from .listing import Loop, LoopPlan
from .specialization import source_fingerprints

SCHEMA_VERSION = 10
FOLDS = 5
QUANTILES = (0.05, 0.95)


@dataclass(frozen=True)
class KernelCost:
    """Cycles per call (own stalls included, wrapper apart) with their empirical range and, in a chain, (blocks,
    words per block); all None, with the `refusal`, when there is no estimate."""

    cycles: Optional[float]
    low: Optional[float]
    high: Optional[float]
    wrapper: Optional[int]
    cascade: Optional[Tuple[int, int]]
    evidence: str
    refusal: Optional[str] = None


@dataclass(frozen=True)
class KernelProxy:
    part: str
    generation: str
    compiler: str  # the AIE compiler release the calibration kernels were compiled with
    params: Dict[str, List[str]]  # variant id -> every kernel parameter its code groups were calibrated by
    regions: Dict[str, Dict[str, int]]  # variant id -> the least value of each feature it was calibrated from
    blocks: Dict[str, int]  # variant id -> cascade words of one block of partial results
    stalls: Dict[str, List[float]]  # 'variant group' -> lowest, median and highest stall share simulated
    # 'variant role group' -> what its kernels were compiled from (`_compiled`), its loops' thresholds, and per loop
    # class (`loop_class`) its coefficients, cascade words, wrapper, kernels and features' ranges
    models: Dict[str, Dict]
    residuals: Dict[str, List[float]]  # variant id -> relative error quantiles of left-out kernels
    link_latency: int  # cycles from a cascade word's write to its earliest unstalled read (aie4ml.cost.chain.Link)
    transport: Dict[str, float]  # the setup of each kind of handoff: boundary, lock, dma (`design.Transport`)

    def cost(self, spec, role: str) -> KernelCost:
        """The cost of the `role` kernel of `spec` (`specialization.KernelSpecialization`)."""
        variant, features, trips = spec.variant_id, spec.features, spec.trips
        refusal, model, fit = None, None, None
        if variant not in self.params:
            refusal = f'{variant} has no cost model for {self.generation} and compiler {self.compiler}.'
        else:
            group, refusal = self._group(spec)
            model = None if group is None else self.models.get(_model(variant, role, group))
            if refusal is None and model is None:
                refusal = f'no cost model for {role} kernels of {variant} {group}.'
        if refusal is None:
            refusal = _recompiled(spec, model)
        if refusal is None:
            fit = model['classes'].get(loop_class(trips, model['thresholds']))
            if fit is None:
                refusal = f'no cost model for loop trips {tuple(trips)} of {role} kernels of {variant}.'
        if refusal is None:
            below = [
                f'{n}={features[n]} < {least}' for n, least in self.regions[variant].items() if features[n] < least
            ]
            outside = [
                f'{n}={features[n]} outside {low}..{high}'
                for n, (low, high) in fit['ranges'].items()
                if not low <= features[n] <= high
            ]
            if below:
                refusal = f'below the calibrated region ({", ".join(below)}).'
            elif outside:
                refusal = f'beyond the calibrated range ({", ".join(outside)}).'
        if refusal is not None:
            return KernelCost(None, None, None, None, None, '', refusal)
        terms = _terms(features)
        issue = float(np.dot(fit['coefficients'], terms))
        least, stall, most = self.stalls[_group(variant, group)]
        low, high = self.residuals[variant]
        cascade = None
        if role != 'single':
            words = round(float(np.dot(fit['words'], terms)))
            cascade = (words // self.blocks[variant], self.blocks[variant])
        evidence = f'cost model of {fit["kernels"]} {role} kernels, {self.generation}, compiler {self.compiler}'
        return KernelCost(
            issue * (1 + stall),
            issue * (1 + low) * (1 + least),
            issue * (1 + high) * (1 + most),
            fit['wrapper'],
            cascade,
            evidence,
        )

    @classmethod
    def calibrate(
        cls,
        records: Sequence[Mapping],
        regions: Mapping[str, Mapping[str, int]],
        link_latency: int,
        transport: Mapping[str, float],
        exclude: Collection[str] = (),
    ) -> 'KernelProxy':
        """Fit from calibration records (one per compiled kernel), each variant's region and the target's fitted link
        latency and handoff setups; no model for the `exclude` keys (`class_key`)."""
        records = [r for r in records if r['group'] is not None and r['static'] is not None]
        targets = {(r['part'], r['generation'], r['compiler']) for r in records}
        if len(targets) != 1:
            raise ValueError(f'calibration records span {len(targets)} targets, not one: {sorted(targets)}')
        names: Dict[str, set] = defaultdict(set)
        compiled: Dict[tuple, Mapping] = {}
        words: Dict[tuple, int] = {}
        for r in records:
            names[r['variant']].update(json.loads(r['group']))
            key = (r['variant'], r['role'], r['coordinate'])
            if _kernel(compiled.setdefault(key, r)) != _kernel(r):
                raise ValueError(f'{" ".join(key)} compiled to two kernels: {compiled[key]["design"]}, {r["design"]}.')
            if words.setdefault(key, _cascade_words(r)) != _cascade_words(r):
                raise ValueError(f'{" ".join(key)} moves other cascade words in {r["design"]} than elsewhere.')
        params = {variant: sorted(found) for variant, found in names.items()}
        stalls = defaultdict(list)
        for r in records:
            if r['cycles'] is not None and r['role'] == 'single':
                stalls[_group(r['variant'], r['group'])].append(r['cycles'] / r['static'] - 1)
        blocks = {
            variant: math.gcd(*[n for (v, _, _), n in words.items() if v == variant and n]) or 1 for variant in params
        }
        regions = {variant: dict(regions[variant]) for variant in params}
        inside = [
            {**r, 'words': words[(r['variant'], r['role'], r['coordinate'])]}
            for r in compiled.values()
            if all(r['features'][name] >= least for name, least in regions[r['variant']].items())
        ]
        members = defaultdict(list)
        for r in compiled.values():
            members[_model(r['variant'], r['role'], r['group'])].append(r)
        models = {}
        for key, model in _fit(inside).items():
            classes = {c: fit for c, fit in model['classes'].items() if f'{key} {c}' not in exclude}
            if classes:
                models[key] = {**_compiled(members[key]), **model, 'classes': classes}
        for key in models:
            variant, _, group = key.split(' ', 2)
            if _group(variant, group) not in stalls:
                raise ValueError(f'{key}: no kernel of its group was simulated alone to measure its stalls.')
        residuals = {}
        for variant in params:
            errors = []
            for fold in range(FOLDS):
                train = _fit([r for r in inside if r['variant'] == variant and _fold(r) != fold])
                for r in inside:
                    held = fitted(train, r)
                    if r['variant'] == variant and _fold(r) == fold and held is not None and _within(held, r):
                        errors.append(float(np.dot(held['coefficients'], _terms(r['features']))) / r['static'] - 1)
            if errors:
                residuals[variant] = [float(np.quantile(errors, q)) for q in QUANTILES]
        # a variant no held-out kernel ranges the error of has no estimate: too few kernels in its region, or classes
        unvalidated = set(params) - set(residuals)
        models = {key: model for key, model in models.items() if key.split(' ', 1)[0] not in unvalidated}
        params = {variant: found for variant, found in params.items() if variant not in unvalidated}
        stalls = {key: [min(v), float(np.median(v)), max(v)] for key, v in stalls.items()}
        ((part, generation, compiler),) = targets
        part = lookup_device(part)['Part']  # the catalog's name for it, as a platform resolves to it
        return cls(
            part,
            generation,
            compiler,
            params,
            regions,
            blocks,
            stalls,
            models,
            residuals,
            int(link_latency),
            dict(transport),
        )

    def _group(self, spec) -> Tuple[Optional[str], Optional[str]]:
        """The kernel's code group as calibration knew its parameters, or why there is none: a parameter added since
        must hold its declared default (`KernelSpecialization.defaults`), which the kernels calibrated before it ran
        as."""
        group, known = json.loads(spec.group), set(self.params[spec.variant_id])
        added = [path for path in sorted(set(group) - known) if spec.defaults.get(path, _NONE) != group[path]]
        if added:
            values = ', '.join(f'{path}={group[path]!r}' for path in added)
            return None, f'{spec.variant_id} was calibrated before its parameters {values}: calibrate them.'
        return json.dumps({path: value for path, value in group.items() if path in known}, sort_keys=True), None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)  # the first generation calibrated starts the artifacts
        path.write_text(json.dumps({'schema': SCHEMA_VERSION, **asdict(self)}, sort_keys=True) + '\n')

    @classmethod
    def load(cls, path: Path) -> 'KernelProxy':
        data = json.loads(path.read_text())
        if data.pop('schema') != SCHEMA_VERSION:
            raise ValueError(f'{path} holds a cost model of another schema version.')
        return cls(**data)


_NONE = object()  # no declared default


def _recompiled(spec, model: Mapping) -> Optional[str]:
    """Why the kernel is not compiled from what its group's calibrated kernels were (`_compiled`), or None."""
    source = model['source']
    if _fingerprints(spec.kernel, spec.template).get(source) != model['fingerprint']:
        return (
            f'{spec.variant_id}: {spec.kernel}/{source}, its headers, options or parameter template changed since its '
            'cost model was calibrated.'
        )
    return None


def _compiled(members: Sequence[Mapping]) -> Dict:
    """What a code group's calibrated kernels of one role were compiled from: the source the compiler built them
    from and its fingerprint (`specialization.compiled_from`), one for all of them."""
    built = {(r['source'], r['fingerprint']) for r in members}
    if len(built) != 1:
        raise ValueError(
            f'{_model(members[0]["variant"], members[0]["role"], members[0]["group"])}: its kernels were compiled '
            f'from {sorted(built)}: a parameter its descriptor leaves out of the group selects the source.'
        )
    ((source, fingerprint),) = built
    return {'source': source, 'fingerprint': fingerprint}


@lru_cache(maxsize=None)
def _fingerprints(kernel: str, template: str) -> Dict[str, str]:
    return source_fingerprints(kernel, template)


def cascade_timeline(cycles: float, blocks: int, words: int, reads: bool, writes: bool) -> Timeline:
    """One call of a kernel of a cascade chain whose `cycles` go to `blocks` equal blocks of work: a reader takes
    each block's `words` before the block's work, a writer hands them on after it, each word taking a cycle."""
    work = (cycles - blocks * words * (reads + writes)) / blocks
    events: Timeline = []
    before = 0.0
    for _ in range(blocks):
        if reads:
            events += [(before + 1 if i == 0 else 1.0, 'read') for i in range(words)]
            before = 0.0
        before += work
        if writes:
            events += [(before + 1 if i == 0 else 1.0, 'write') for i in range(words)]
            before = 0.0
    return events + [(before, 'end')]


def loop_class(trips: Sequence[int], thresholds: Sequence[int]) -> str:
    """A kernel's loop class: each loop's trip count below its threshold; from there on the threshold, and whether
    the count is a power of two, as the compiler then addresses its strides by shifts (a column loop's tail took 14
    bundles a trip, else 20)."""
    return json.dumps(
        [
            int(trip) if trip < threshold else f'{threshold}+' + ('p2' if trip & (trip - 1) == 0 else '')
            for trip, threshold in zip(trips, thresholds)
        ]
    )


def class_key(model: str, loop: str) -> str:
    """A loop class's name in `KernelProxy.calibrate`'s `exclude`."""
    return f'{model} {loop}'


def fitted(models: Mapping[str, Mapping], record: Mapping) -> Optional[Mapping]:
    """The fit of `models` a kernel's group, role and loop class take; None where there is none."""
    model = models.get(_model(record['variant'], record['role'], record['group']))
    return None if model is None else model['classes'].get(loop_class(record['trips'], model['thresholds']))


def _fit(records: Sequence[Mapping]) -> Dict[str, Dict]:
    """Per variant, role and group, its loops' thresholds (`_thresholds`) and per loop class least-squares
    coefficients of the feature terms for issue cycles and cascade words; a class only where its kernels determine
    every term of the features varying in it, and its cascade words fit exactly. A group and role whose loop
    structure the trips do not tell has no model."""
    groups = defaultdict(list)
    for r in records:
        groups[_model(r['variant'], r['role'], r['group'])].append(r)
    models = {}
    for key, members in groups.items():
        thresholds = _thresholds(members)
        if thresholds is None:
            continue
        classes = defaultdict(list)
        for r in members:
            classes[loop_class(r['trips'], thresholds)].append(r)
        for c, ms in classes.items():
            wrappers = sorted({r['wrapper'] for r in ms})
            if len(wrappers) != 1:
                raise ValueError(f'{key} {c}: wrapper cycles vary within one loop class: {wrappers}.')
        fits = {c: fit for c, fit in ((c, _class_fit(ms)) for c, ms in classes.items()) if fit is not None}
        if fits:
            models[key] = {'thresholds': list(thresholds), 'classes': fits}
    return models


def _class_fit(members: Sequence[Mapping]) -> Optional[Dict]:
    """The least-squares fit of one loop class, or None unless its kernels determine every term of the features
    varying in it. A feature constant over the class adds no term the others do not span, and the range keeps every
    query at that constant, where the fit is unique. Within one loop structure the issue cycles are that polynomial,
    so as many kernels as terms suffice; held-out kernels check it."""
    matrix = np.array([_terms(r['features']) for r in members], dtype=float)
    varying = sum(len({r['features'][n] for r in members}) > 1 for n in members[0]['features'])
    if len(members) < 2**varying or np.linalg.matrix_rank(matrix) < 2**varying:
        return None
    coefficients = np.linalg.lstsq(matrix, np.array([r['static'] for r in members], float), rcond=None)[0]
    moved = np.array([r['words'] for r in members], float)
    words = np.linalg.lstsq(matrix, moved, rcond=None)[0]
    if np.abs(matrix @ words - moved).max() > 1e-6:  # the cascade words are no product of its features here
        return None
    return {
        'coefficients': coefficients.tolist(),
        'words': words.tolist(),
        'wrapper': members[0]['wrapper'],
        'kernels': len(members),
        'ranges': {
            n: [min(r['features'][n] for r in members), max(r['features'][n] for r in members)]
            for n in members[0]['features']
        },
    }


def _thresholds(members: Sequence[Mapping]) -> Optional[Tuple[int, ...]]:
    """Per loop, the least trip count from which the kernels share their loop structure (`_structure`), so each loop
    class holds one: from every loop at one (all one class), the threshold of a loop whose trips differ inside a
    class of two structures rises past the least of them, the loop splitting the most such classes first. None where
    kernels of equal trips have two structures: the trips do not tell it."""
    thresholds = [1] * len(members[0]['trips'])

    def mixed(at: Sequence[int]) -> List[str]:
        structures = defaultdict(set)
        for r in members:
            structures[loop_class(r['trips'], at)].add(_structure(r['plan']))
        return [c for c, found in structures.items() if len(found) > 1]

    while True:
        conflicts = mixed(thresholds)
        if not conflicts:
            return tuple(thresholds)
        best = None
        for loop in range(len(thresholds)):
            trips = {r['trips'][loop] for r in members if loop_class(r['trips'], thresholds) in conflicts}
            trips = {t for t in trips if t >= thresholds[loop]}
            if len(trips) < 2:
                continue
            raised = thresholds[:loop] + [min(trips) + 1] + thresholds[loop + 1 :]
            remaining = len(mixed(raised))
            if best is None or remaining < best[0]:
                best = (remaining, raised)
        if best is None:
            return None
        thresholds = best[1]


def _structure(plan: Optional[Mapping]) -> str:
    """A loop plan's structure: its loops' nesting and kinds, and whether it is the wrapper's loop around a run the
    compiler inlined (`listing.LoopPlan.record`), without trip counts or bundles."""
    if plan is None:
        return ''
    inner = ''.join(_structure(item) for item in plan['items'] if isinstance(item, dict))
    return f'{"I" if plan.get("inlined") else ""}{"H" if plan["hardware"] else "S"}({inner})'


def _within(fit: Mapping, record: Mapping) -> bool:
    """Whether a kernel lies in a class fit's calibrated range, where the fit is asked at all."""
    return all(low <= record['features'][n] <= high for n, (low, high) in fit['ranges'].items())


def _terms(features: Mapping[str, int]) -> List[float]:
    """Every product of a subset of the features, the empty one (1) first."""
    names = sorted(features)
    return [
        float(math.prod(features[n] for n in subset))
        for size in range(len(names) + 1)
        for subset in itertools.combinations(names, size)
    ]


def _cascade_words(record: Mapping) -> int:
    """The cascade words a compiled kernel moves per call, the same read as written for a middle one."""
    if record['plan'] is None or record['role'] == 'single':
        return 0
    events = [kind for _, kind in timeline(LoopPlan(Loop.from_record(record['plan']), conditional=False), 0.0)]
    counts = {kind: events.count(kind) for kind in ('read', 'write') if kind in events}
    if len(set(counts.values())) > 1:
        raise ValueError(
            f'{record["design"]} {record["role"]}: reads {counts["read"]} words, writes {counts["write"]}.'
        )
    return next(iter(counts.values()), 0)


def _kernel(record: Mapping) -> tuple:
    """What a calibration kernel contributes: its group, features, static work and wrapper."""
    return (record['group'], record['features'], record['static'], record['wrapper'])


def _fold(record: Mapping) -> int:
    return int(hashlib.sha256(record['coordinate'].encode()).hexdigest(), 16) % FOLDS


def _model(variant: str, role: str, group: str) -> str:
    return f'{variant} {role} {group}'


def _group(variant: str, group: str) -> str:
    return f'{variant} {group}'
