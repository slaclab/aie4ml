"""What a compiled, simulated project shows about each kernel, from the compiler's and simulator's own reports:
its tile, cascade role, source file and buffer placement, and the cycles and instructions each call of `run` took."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Collection, Dict, Iterator, List, Mapping, Optional, Tuple

from .listing import WrapperLoop

ROLES = ('single', 'first', 'middle', 'last')
_STACK = re.compile(r'Core (\d+_\d+)\s+.*?Stack Addr : \[ startAddress = (0x[0-9a-f]+)', re.S)


@dataclass(frozen=True)
class CompiledKernel:
    tile: str  # "col_row"
    graph: str  # the kernel graph's instance name
    role: Optional[str]  # its cascade role, as its function names it; None for a kernel no cascade specialises
    block: str  # its block instance in the compiler report
    source: str  # the kernel source file the compiler built it from


def compiled_kernels(report: dict, roles: Mapping[str, str] = MappingProxyType({})) -> Iterator[CompiledKernel]:
    """Every kernel of a project's `Work/reports/compiler_report.json`, as the compiler placed and specialised it: its
    cascade role the word its function's name ends in, a role (`ROLES`) or one `roles` names."""
    named = {**{role: role for role in ROLES}, **roles}
    pattern = re.compile(rf'_({"|".join(map(re.escape, named))})I\d')
    mapping = report['mapping']['blockInstanceMapping']
    for block_id, block in report['blockInstances'].items():
        core = mapping.get(block_id, {}).get('coreInfo')
        if core is None:
            continue
        kind = report['blockTypes'][block['blockType']]
        role = pattern.search(kind['mangledName'])
        tile = f"{core['column']}_{core['row']}"
        yield CompiledKernel(
            tile, block['qualifiedGraphName'].rsplit('.', 1)[1], role and named[role[1]], block_id, kind['srcFile']
        )


def placement(project: Path, report: dict, kernel: CompiledKernel, bank_bytes: int, tile_bytes: int) -> Dict:
    """Where the compiler put a kernel's buffers and stack, relative to its tile: per port, each buffer's
    [columns, rows, bank] away from the kernel; the stack's bank in the kernel's own memory."""
    column, row = (int(n) for n in kernel.tile.split('_'))
    ports = {}
    for port_id, port in report['portInstances'].items():
        if port.get('blockInstance') != kernel.block:
            continue
        buffers = report['mapping']['portInstanceMapping'][port_id].get('bufferInfo', [])
        ports[port['portName'].rsplit('.', 1)[-1]] = [
            [b['column'] - column, b['row'] - row, b['offset'] // bank_bytes] for b in buffers
        ]
    stacks = dict(_STACK.findall((project / 'Work' / 'reports' / 'report_stack.txt').read_text()))
    return {'ports': ports, 'stack_bank': int(stacks[kernel.tile], 16) % tile_bytes // bank_bytes}


def _instruction_profile(project: Path, tile: str) -> List[str]:
    """The simulator's instruction profile of the program the compiler built for `tile`, found by that program:
    the simulator names its profiles after tile coordinates of its own, which differ by generation."""
    program = Path('Work') / 'aie' / tile / 'Release' / tile
    found = []
    for path in sorted((project / 'aiesimulator_output').glob('profile_instr_*.txt')):
        lines = path.read_text(errors='replace').splitlines()
        simulated = next(
            (lines[i + 2].strip() for i, line in enumerate(lines) if line == 'Program being simulated:'), ''
        )
        if Path(simulated).parts[-len(program.parts) :] == program.parts:
            found.append(lines)
    if len(found) != 1:
        raise RuntimeError(f'{project}: {len(found)} instruction profiles simulate the program of {tile}, not one.')
    return found[0]


def run_profile(
    project: Path, tile: str, inlined: Optional[WrapperLoop] = None, callees: Collection[int] = ()
) -> Dict[str, int]:
    """Calls of the kernel's `run` on `tile` and the instructions and cycles they took in all, from the simulator's
    instruction profile, with those of the functions it calls (`LoopPlan.callees`, by their first PC), which the
    profile reports apart. Where the compiler inlined run into its wrapper, those of the wrapper's loop around it
    (`listing.wrapper_loop`), its own bundles a cycle each: a wait for a lock it takes stalls them, a few bundles on,
    where a run of its own would not see it, so their stalls are left out and the inlined loops' kept."""
    lines = _instruction_profile(project, tile)
    function = 'Function detail: run ' if inlined is None else 'Function detail: main '
    start = next((i for i, line in enumerate(lines) if line.startswith(function)), None)
    if start is None:
        raise RuntimeError(f'{project}: the instruction profile of {tile} holds no {function.split()[-1]}.')
    details = {_low_pc(lines, i): i for i, line in enumerate(lines) if line.startswith('Function detail:')}
    missing = sorted(set(callees) - set(details))
    if missing:
        raise RuntimeError(f'{project}: the instruction profile of {tile} holds no function at {missing}.')
    called = [_totals(lines, details[pc]) for pc in callees]
    called = {name: sum(totals[name] for totals in called) for name in ('Instruction-count', 'Cycle-count')}
    bundles = _bundles(lines, start)
    if inlined is None:
        totals = _totals(lines, start)
        return {
            'calls': bundles[0][2],  # of run's first bundle
            'instructions': totals['Instruction-count'] + called['Instruction-count'],
            'cycles': totals['Cycle-count'] + called['Cycle-count'],
        }
    looped = [bundle for bundle in bundles if inlined.first <= bundle[0] <= inlined.last]
    calls = {executions for pc, _, executions, _ in looped if pc in inlined.own}
    if len(calls) != 1:
        raise RuntimeError(f'{project}: the wrapper loop of {tile} does not run each of its own bundles once a call.')
    return {
        'calls': calls.pop(),
        'instructions': sum(executions for _, _, executions, _ in looped) + called['Instruction-count'],
        'cycles': sum(executions if pc in inlined.own else cycles for pc, _, executions, cycles in looped)
        + called['Cycle-count'],
    }


def _totals(lines: List[str], start: int) -> Dict[str, int]:
    """The cycle and instruction counts of the function detail at line `start`, over all its calls."""
    totals = {}
    for line in itertools.takewhile(lambda line: not line.strip().startswith('-----'), lines[start:]):
        if line.strip().startswith(('Cycle-count', 'Instruction-count')):
            name, value = line.split(':')
            totals[name.strip()] = int(value.split()[0])
    return totals


def _low_pc(lines: List[str], start: int) -> Optional[int]:
    """The first PC of the function detail at line `start`."""
    for line in lines[start + 1 : start + 6]:
        if line.strip().startswith('Low PC'):
            return int(line.split(':')[1])
    return None


def _bundles(lines: List[str], start: int) -> List[Tuple[int, str, int, int]]:
    """The bundle table of the function detail at line `start`: per bundle its PC, assembly, executions and cycles,
    each in the column its header rule spans."""
    rule = next(i for i in range(start, len(lines)) if lines[i].strip().startswith('-----'))
    columns = [match.span() for match in re.finditer(r'-+', lines[rule])][:5]
    rows = []
    for line in itertools.takewhile(str.strip, lines[rule + 1 :]):
        pc, _, code, executions, cycles = (line[slice(*span)].strip() for span in columns)
        rows.append((int(pc), code, int(executions), int(cycles)))
    if not rows:
        raise RuntimeError(f'{lines[start].strip()}: its instruction profile lists no bundles.')
    return rows
