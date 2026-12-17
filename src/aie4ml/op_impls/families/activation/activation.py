from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass
from typing import ClassVar

from ....errors import ConfigRefused
from ....ir.graph import OpNode, input_tensor_for_role
from ...base import PING_PONG_BANKS, STACK_BANK, STACK_BANK_RESERVED_BYTES, BufferLocation, OpImplVariant, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import (
    ParallelismConfig,
    align_up,
    build_io_views,
    ceildiv,
    describe_partition_staging,
    extract_inner_outer,
    find_tile_split,
)
from ...utils.io import view_perm, view_shape
from ...utils.precision import infer_accumulator_tag, resolve_exact_storage_dtype
from ...utils.tensor_view import microtile_from_staging
from ..elementwise.common import elementwise_vec_size
from . import accuracy, lut_model
from .config import ActivationConfig, ActivationFlags
from .precision_model import (
    FLOAT_FORMATS,
    ODD_FORM,
    RANGE,
    acc32_overflows,
    float_max_degree,
    frac_u_for,
    max_degree_for,
    max_frac_for,
    min_frac_for,
    out_q_for,
    usq_shift_for,
)
from .resolver import ACT_FN_IDS

log = logging.getLogger(__name__)

#: Stack, in bytes, the standalone Horner kernel is given (adf::stack_size). A FIXED safe value, not an estimate: the
#: kernel's frame was measured at 1056 (gelu int16 d7) to 1312 (elu int16 d7) bytes plus 96 for _main on AIE, over
#: ADF's default of 1 KB, since the two-vector loop (ERR-020). The activation tile keeps only its stack in
#: STACK_BANK (the buffers sit in PING_PONG_BANKS), so the larger stack costs no data memory. A proper fix measures the
#: frame per (function, dtype, degree) and sets stack_size from it; see logs/D-005/findings.md (F5).
HORNER_STACK_BYTES = 2048

#: activation_functions.hh: Act::horner (the only table-free, non-identity method).
METHOD_HORNER = 1
#: A guess, not a guarantee: resolve() clamps this down to precision_model.max_degree_for's
#: measured per-(function, dtype, frac) cap whenever this default would exceed it.
#: An explicit `horner_degree` directive is NOT clamped -- validate_config() refuses it
#: instead if it exceeds the cap, so the caller gets a clear error rather than a silently
#: lower degree than it asked for.
DEFAULT_DEGREE = 7

#: Input formats the activation family accepts, per generation (key = device.generation). Anything
#: else is refused with ConfigRefused in resolve() (check_act_format), naming the supported formats.
#: int8 and int16 only (user decision 2026-12-16): aie4ml's models use no int32 tensor on either generation. A layer
#: can still be configured to write one (a Dense with an ap_fixed<32,...> result); an activation reading it is refused
#: here, by name. The Act:: headers still build int32 and their compile-time guards cover it.
#: Float: float32 on AIE (native fp32 Horner, gathered fp32 table), bfloat16 on AIE-ML (Horner through the int16 core,
#: bfloat16 table). Standalone only -- a float activation is not fused into its producer.
ACT_FORMATS = {
    'AIE': {'int16': ('horner', 'lut'), 'int8': ('horner', 'lut'), 'float32': ('horner', 'lut')},
    'AIE-ML': {'int16': ('horner', 'lut'), 'int8': ('horner', 'lut'), 'bfloat16': ('horner', 'lut')},
}

#: Float formats refused by name, per generation, with the reason.
FLOAT_REFUSED = {
    'AIE-ML': {
        'float32': 'the Act:: kernels refuse native float32 on AIE-ML (its fp32 Horner and table paths are '
        'unverified there); use bfloat16 on AIE-ML'
    },
    'AIE': {'bfloat16': 'AIE (gen1) has no bfloat16 vector type; use float32 on AIE'},
}


def check_act_format(name: str, fmt: str, generation: str, method: str = 'horner') -> None:
    """Refuse an activation input format that `method` does not support on `generation`."""
    reason = FLOAT_REFUSED.get(generation, {}).get(fmt)
    if reason is not None:
        raise ConfigRefused(f'{name}: a {fmt} activation is not supported on {generation}: {reason}')
    supported = sorted(f for f, methods in ACT_FORMATS[generation].items() if method in methods)
    if fmt not in supported:
        raise ConfigRefused(
            f'{name}: activation input format {fmt!r} is not supported on {generation} with method {method!r}; '
            f'supported: {", ".join(supported)} ({method})'
        )


@dataclass(frozen=True)
class WideStorage:
    """The int16 view of an int8 tensor's storage that the Horner core works in (format and frac only)."""

    format: str
    frac: int


@dataclass(frozen=True)
class HornerParams:
    fn: int
    method: int
    degree: int
    frac_in: int
    out_q: int
    shift: int


def horner_params(name: str, activation: str, in_storage, out_storage, requested_degree) -> HornerParams:
    """Degree, out_q and output shift of a Horner `activation` reading `in_storage` and writing `out_storage`."""
    dtype_str, frac_in = in_storage.format, int(in_storage.frac)
    if dtype_str not in ('int16', 'int32'):
        raise ConfigRefused(
            f'{name}: a horner activation reading {dtype_str} rows is not supported here (a standalone int8 '
            'activation on AIE runs through the int16 kernel instead)'
        )
    cap = max_degree_for(activation, dtype_str, frac_in)
    if requested_degree is not None and int(requested_degree) > cap:
        raise ConfigRefused(
            f'{name}: horner degree {requested_degree} exceeds the measured cap '
            f'{cap} for {activation!r} at frac {frac_in} ({dtype_str}) -- use a lower '
            'degree or the lut method'
        )
    degree = int(requested_degree) if requested_degree is not None else min(DEFAULT_DEGREE, cap)
    out_q = out_q_for(activation, dtype_str, frac_in, degree)
    return HornerParams(ACT_FN_IDS[activation], METHOD_HORNER, degree, frac_in, out_q, out_q - int(out_storage.frac))


def check_float_output(name: str, in_storage, out_storage) -> None:
    """A float activation writes its input's float format (the kernel has no conversion on its output)."""
    if out_storage.format != in_storage.format:
        raise ConfigRefused(
            f'{name}: a {in_storage.format} activation writes {in_storage.format}, not {out_storage.format}; '
            "set that precision or leave it 'auto'"
        )


def float_degree(name: str, activation: str, fmt: str, requested_degree) -> int:
    """Horner degree of a float activation: the request, refused above the cap, or min(DEFAULT_DEGREE, cap)."""
    cap = float_max_degree(activation, fmt)
    if requested_degree is not None and int(requested_degree) > cap:
        raise ConfigRefused(
            f'{name}: horner degree {requested_degree} exceeds the measured cap {cap} for {activation!r} at {fmt} '
            '-- use a lower degree or the lut method'
        )
    return int(requested_degree) if requested_degree is not None else int(min(DEFAULT_DEGREE, cap))


def check_frac_range(name: str, activation: str, dtype_str: str, frac_in: int, wide: bool = False) -> None:
    """THE FRAC RULE (user decision 2026-12-16): the input format must hold the fit range [-RANGE, RANGE), i.e.
    frac <= mag - log2(RANGE) (precision_model.max_frac_for). `dtype_str`/`frac_in` are the core's (int16 at
    frac + 8 for an int8 tensor, `wide`). One rule for both methods and both generations; twin of the
    static_assert in Act::Poly_Eval / Act::Bounded_Lut / Act::Residual_Lut and of act_model.max_frac_for."""
    top = max_frac_for(activation, dtype_str)
    if frac_in <= top:
        return
    top_i = int(top)
    tensor = f' (frac {top_i - lut_model.WIDEN_BITS} on the int8 tensor)' if wide else ''
    raise ConfigRefused(
        f'{name}: {activation!r} at input frac {frac_in} ({dtype_str}) leaves fewer integer bits than its range '
        f'[-{RANGE[activation]}, {RANGE[activation]}) needs -- at most frac {top_i}{tensor}; the activation would '
        f"only see the centre of its domain. Lower the producer's output frac, or set act_precision 'auto' to "
        'have it chosen'
    )


def check_horner_params(
    name: str, activation: str, dtype_str: str, frac_in: int, degree: int, shift: int, generation: str = 'AIE-ML'
) -> None:
    """Refuse an input frac above the frac rule, a degree over the measured cap, an odd-form input frac below
    its minimum, an acc32 overflow, or a negative output shift (the standalone and the fused path alike)."""
    check_frac_range(name, activation, dtype_str, frac_in, wide=False)
    cap = max_degree_for(activation, dtype_str, frac_in)
    if degree > cap:
        raise ConfigRefused(
            f'{name}: horner degree {degree} exceeds the measured cap '
            f'{cap} for {activation!r} at frac {frac_in} ({dtype_str}) -- use a lower '
            'degree or the lut method'
        )
    if acc32_overflows(activation, dtype_str, frac_in, degree, generation):
        raise ConfigRefused(
            f'{name}: horner degree {degree} of {activation!r} at input frac {frac_in} ({dtype_str}) overflows the '
            '32-bit accumulator (the first product c0*x + c1 exceeds 2**31) -- use degree >= 2 or the lut method'
        )
    if activation in ODD_FORM and usq_shift_for(activation, dtype_str, frac_in) < 0:
        raise ConfigRefused(
            f'{name}: {activation!r} at input frac {frac_in} ({dtype_str}) is below the odd-form minimum frac '
            f'{min_frac_for(activation, dtype_str)} '
            f'(u = x*x needs 2*frac >= frac_u = {frac_u_for(activation, dtype_str)}) '
            f"-- raise the producer's output frac to at least {min_frac_for(activation, dtype_str)}"
        )
    if shift < 0:
        out_q = out_q_for(activation, dtype_str, frac_in, degree)
        width = 16 if dtype_str == 'int16' else 32
        raise ConfigRefused(
            f"{name}: declared output frac exceeds this horner config's out_q by "
            f'{-shift} bits -- would need a widen, not supported by this variant '
            'yet (V1 limitation)'
            f' -- nearest working output: frac {out_q} (ap_fixed<{width},{width - out_q}>), '
            f'max horner degree at input frac {frac_in}: {cap}'
        )


def _adopted_contract(node: OpNode, input_contracts, max_elements: int):
    """The producer contract this activation reads directly from, or None to lay out its own.

    Same reasoning as elementwise add's _adopted_contract: an elementwise op can take on any one
    layout for both its in and out port, so it adopts its producer's directly when the producer
    hands over a plain (non-permuted, non-sharded) tile.
    """
    in_tensor = input_tensor_for_role(node, 'lhs')
    out_tensor = node.outputs[0]
    if tuple(in_tensor.shape) != tuple(out_tensor.shape):
        return None
    if view_perm(node, in_tensor, 'inputs') or view_perm(node, out_tensor, 'outputs'):
        return None
    contract = input_contracts.get(in_tensor.name)
    if contract is None or contract.inner_shards is not None or contract.view.perm is not None:
        return None
    tile = math.prod(contract.view.tile)
    if tile > max_elements:
        return None
    if any(math.prod(staging.tile_shape) != tile for staging in contract.port_staging):
        return None
    return contract


def _tile_views(node, device, directives, input_contracts, in_tensor, out_tensor, elem_bytes, vec_size, bank_bytes):
    """The split and the views of one elementwise activation: (cas_num, staging_contract, io_views, adopted).

    `bank_bytes` is the budget one tile may use; the caller subtracts whatever else the tile keeps in its bank."""
    parallel_cfg = dict(directives.get('parallelism') or {})
    shape = tuple(int(x) for x in view_shape(node, in_tensor, 'inputs'))
    adopted = _adopted_contract(node, input_contracts, bank_bytes // elem_bytes)
    max_rows = max(1, int(device.rows) - int(device.row_start))
    microtile_override = None
    perm = view_perm(node, in_tensor, 'inputs')
    if perm is not None and int(perm[-1]) != len(perm) - 1 and in_tensor.name in input_contracts:
        microtile_override = microtile_from_staging(input_contracts[in_tensor.name].port_staging[0])

    if adopted is not None:
        cas_num, staging_contract = len(adopted.port_staging), adopted.contract
        io_views = {in_tensor.name: adopted.view, out_tensor.name: adopted.view}
    else:
        raw_inner, outer_prefix, last_outer = extract_inner_outer(shape)
        staging_contract = 'inner'
        full_inner = align_up(raw_inner, vec_size)
        cas_num, tile_inner = find_tile_split(
            partition_size=full_inner,
            max_rows=max_rows,
            bank_bytes=bank_bytes,
            tile_bytes_fn=lambda ti: outer_prefix * last_outer * ti * elem_bytes,
            parallel_cfg=parallel_cfg,
            input_contracts=input_contracts,
            primary_tensor_name=in_tensor.name,
            contract='inner',
            require_match=microtile_override is None,
        )
        io_views = build_io_views(
            node,
            [in_tensor],
            [out_tensor],
            full_inner=full_inner,
            full_outer=last_outer,
            tile_inner=tile_inner,
            tile_outer=last_outer,
            tile_inner_raw=ceildiv(raw_inner, cas_num),
            tile_outer_raw=last_outer,
            microtile=microtile_override,
        )
    return cas_num, staging_contract, io_views, adopted


@register_variant
class ActivationHornerOpImplVariant(OpImplVariant):
    """Act::<Fn><Q<T,FRAC>, Act::horner, DEGREE> (act_horner.hh): table-free, so it needs no
    LUT artifact files -- the LUT method (act_lut.hh, Act::lut) is a separate, later variant.
    """

    variant_id = 'activation.horner.v1'
    op_type = 'activation'
    kernel_transposes_microtile = True
    graph_header = 'activation_graph.h'
    graph_name = 'activation_graph'
    param_template = 'activation'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset(
        {'parallelism', 'horner_degree', 'fuse_activation', 'act_precision', 'method'}
    )

    def matches(self, node: OpNode, device, directives) -> bool:
        # the Act:: headers define AIE and AIE-ML only (__AIE_ARCH__ 10, 20)
        if device.generation not in ('AIE', 'AIE-ML'):
            return False
        requested_method = directives.get('method')
        if requested_method is not None and str(requested_method).lower() != 'horner':
            return False
        return True

    def resolve(self, node: OpNode, device, directives, input_contracts) -> ActivationConfig:
        in_tensor = input_tensor_for_role(node, 'lhs')
        out_tensor = node.outputs[0]

        precision = {
            'lhs': resolve_exact_storage_dtype(in_tensor.precision, namespace='lhs', layer_name=node.name),
            'output': resolve_exact_storage_dtype(out_tensor.precision, namespace='output', layer_name=node.name),
        }
        check_act_format(node.name, precision['lhs'].format, device.generation, 'horner')
        if precision['lhs'].format in FLOAT_FORMATS:
            return self._resolve_float(node, device, directives, input_contracts, precision)
        # An int8 tensor runs through the int16 Horner core (widen by WIDEN_BITS in, narrow by the output shift,
        # which already rounds in the kernel's mode): the polynomial belongs to int16 at frac + WIDEN_BITS.
        wide = precision['lhs'].format == 'int8'
        core_in = WideStorage('int16', int(precision['lhs'].frac) + lut_model.WIDEN_BITS) if wide else precision['lhs']
        elem_bytes = max(1, precision['lhs'].width // 8)
        # Device-native width (aie4ml's elementwise convention): int16 -> 32 lanes, int32 -> 16 on
        # AIE-ML; half that on AIE. The Horner chain (act_horner.hh) is written on V::size() and the
        # kernel loads ConfigT::VEC_SIZE lanes. Only the LUT gather in act_common.hh (widen /
        # make_index, aie::vector<int32,16>) is fixed at 16 lanes; that is the later LUT variant's.
        vec_size = int(device.vector_bytes) // 2 if wide else elementwise_vec_size(precision['lhs'], device)

        bank_bytes = int(device.bank_mem_bytes)
        cas_num, staging_contract, io_views, adopted = _tile_views(
            node, device, directives, input_contracts, in_tensor, out_tensor, elem_bytes, vec_size, bank_bytes
        )

        activation = str(node.metadata.get('activation', '')).lower()

        hp = horner_params(node.name, activation, core_in, precision['output'], directives.get('horner_degree'))
        accuracy.report(
            node.name,
            activation,
            precision['lhs'].format,
            int(precision['lhs'].frac),
            int(precision['output'].frac),
            device,
            degree=hp.degree,
        )
        shift, out_q = hp.shift, hp.out_q
        accumulator_tag = infer_accumulator_tag(device, precision['lhs'], precision['lhs'])

        flags = ActivationFlags(fn=hp.fn, method=hp.method, degree=hp.degree)

        return ActivationConfig(
            precision=precision,
            parallelism=ParallelismConfig(cas_num=int(cas_num), contract=staging_contract),
            vec_size=vec_size,
            io_views=io_views,
            alternating_horizontal=device.alternating_horizontal,
            flags=flags,
            shift=shift,
            out_q=out_q,
            accumulator_tag=accumulator_tag,
            adopted_staging=None if adopted is None else adopted.port_staging,
            microtile=io_views[in_tensor.name].microtile,
            wide=wide,
            stack_bytes=HORNER_STACK_BYTES,
        )

    def _resolve_float(self, node: OpNode, device, directives, input_contracts, precision) -> ActivationConfig:
        """A float32 (AIE) or bfloat16 (AIE-ML) Horner activation: the bare float type, no frac, no shift."""
        in_tensor = input_tensor_for_role(node, 'lhs')
        out_tensor = node.outputs[0]
        fmt = precision['lhs'].format
        check_float_output(node.name, precision['lhs'], precision['output'])
        activation = str(node.metadata.get('activation', '')).lower()
        degree = float_degree(node.name, activation, fmt, directives.get('horner_degree'))
        accuracy.report_float(node.name, activation, fmt, device, degree=degree)
        # 16 lanes, the width the float Act:: paths were measured at (hw/lut_kernel.cc)
        vec_size = 16
        cas_num, staging_contract, io_views, adopted = _tile_views(
            node,
            device,
            directives,
            input_contracts,
            in_tensor,
            out_tensor,
            precision['lhs'].width // 8,
            vec_size,
            int(device.bank_mem_bytes),
        )
        return ActivationConfig(
            precision=precision,
            parallelism=ParallelismConfig(cas_num=int(cas_num), contract=staging_contract),
            vec_size=vec_size,
            io_views=io_views,
            alternating_horizontal=device.alternating_horizontal,
            flags=ActivationFlags(fn=ACT_FN_IDS[activation], method=METHOD_HORNER, degree=degree),
            shift=0,
            out_q=0,
            accumulator_tag=infer_accumulator_tag(device, precision['lhs'], precision['lhs']),
            adopted_staging=None if adopted is None else adopted.port_staging,
            microtile=io_views[in_tensor.name].microtile,
            wide=False,
            stack_bytes=HORNER_STACK_BYTES,
        )

    def validate_config(self, node: OpNode, config: ActivationConfig, device) -> None:
        activation = str(node.metadata.get('activation', '')).lower()
        dtype_str = config.precision['lhs'].format
        frac_in = int(config.precision['lhs'].frac)
        if dtype_str in FLOAT_FORMATS:
            float_degree(node.name, activation, dtype_str, config.flags.degree)
            self._check_whole_vectors(node, config)
            return
        if config.wide:
            dtype_str, frac_in = 'int16', frac_in + lut_model.WIDEN_BITS
        check_frac_range(node.name, activation, dtype_str, frac_in, wide=config.wide)
        check_horner_params(
            node.name, activation, dtype_str, frac_in, config.flags.degree, config.shift, device.generation
        )
        self._check_whole_vectors(node, config)

    @staticmethod
    def _check_whole_vectors(node: OpNode, config: ActivationConfig) -> None:
        elements = int(math.prod(config.io_views[input_tensor_for_role(node, 'lhs').name].tile))
        if elements % int(config.vec_size):
            raise ConfigRefused(
                f'{node.name}: a tile of {elements} elements is not whole {config.vec_size}-element vectors, which '
                'the activation kernel steps through.'
            )

    def kernel_params(self, node: OpNode, config: ActivationConfig):
        lhs_view = config.io_views[input_tensor_for_role(node, 'lhs').name]
        params = {f: getattr(config, f) for f in config.__dataclass_fields__}
        params['tile_elements'] = int(math.prod(lhs_view.tile))
        return params

    def describe_input_staging(self, _node, config, tensor_name, port):
        if config.adopted_staging is not None:
            staging = config.adopted_staging[int(port)]
            return dataclasses.replace(staging, access='read', boundary_dimension=staging.io_boundary_dimension)
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', config.parallelism.contract)

    def describe_output_staging(self, node, config, tensor_name, port):
        if config.adopted_staging is not None:
            return config.adopted_staging[int(port)]
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', config.parallelism.contract)

    def output_staging_contract(self, node, config: ActivationConfig, tensor_name: str):
        return str(config.parallelism.contract)

    def buffer_locations(self, _node: OpNode, config: ActivationConfig, anchor_row: int):
        locations = []
        for row in range(int(config.parallelism.cas_num)):
            flow = row_flow(config.alternating_horizontal, int(anchor_row) + row, 1)
            locations.append(BufferLocation('in1', row, flow.input_col, row, PING_PONG_BANKS, reader=(0, row)))
            locations.append(BufferLocation('out1', row, flow.output_col, row, PING_PONG_BANKS))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: ActivationConfig):
        in_tensor = input_tensor_for_role(node, 'lhs')
        n = int(config.parallelism.cas_num)
        return PortMap(
            inputs={in_tensor.name: PortBinding('in1', n, endpoints=kernel_endpoints(n, 'in[0]'))},
            outputs={node.outputs[0].name: PortBinding('out1', n, endpoints=kernel_endpoints(n, 'out[0]'))},
        )


@register_variant
class ActivationLutOpImplVariant(ActivationHornerOpImplVariant):
    """Act::<Fn><Q<T,FRAC>, Act::lut, SIZE> on AIE-ML: a standalone table kernel (activation_lut.cpp). The two
    tables are class parameters, each in its own bank; the kernel's stack moves to bank 0, so the output tile
    gives up the stack reservation. The output precision is fixed by the table (shift 0)."""

    variant_id = 'activation.lut.v1'
    op_type = 'activation'
    kernel_transposes_microtile = True
    graph_header = 'activation_lut_graph.h'
    graph_name = 'activation_lut_graph'
    param_template = 'activation_lut'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset(
        {'parallelism', 'fuse_activation', 'act_precision', 'method', 'lut_size'}
    )

    def matches(self, node: OpNode, device, directives) -> bool:
        if device.generation != 'AIE-ML':
            return False
        return str(directives.get('method') or '').lower() == 'lut'

    def resolve(self, node: OpNode, device, directives, input_contracts) -> ActivationConfig:
        return self._resolve_lut(
            node,
            device,
            directives,
            input_contracts,
            tile_budget=int(device.bank_mem_bytes) - STACK_BANK_RESERVED_BYTES,
            stack_bank=PING_PONG_BANKS[0],
        )

    def _resolve_lut(
        self, node: OpNode, device, directives, input_contracts, *, tile_budget: int, stack_bank: int
    ) -> ActivationConfig:
        generation = device.generation

        activation = str(node.metadata.get('activation', '')).lower()
        if activation not in lut_model.TABLE_FNS:
            raise ConfigRefused(
                f"{node.name}: method 'lut' supports {', '.join(lut_model.TABLE_FNS)}, not {activation!r}"
            )

        in_tensor = input_tensor_for_role(node, 'lhs')
        out_tensor = node.outputs[0]
        precision = {
            'lhs': resolve_exact_storage_dtype(in_tensor.precision, namespace='lhs', layer_name=node.name),
            'output': resolve_exact_storage_dtype(out_tensor.precision, namespace='output', layer_name=node.name),
        }
        check_act_format(node.name, precision['lhs'].format, generation, 'lut')

        dtype, frac_in, width = precision['lhs'].format, int(precision['lhs'].frac), int(precision['lhs'].width)
        is_float = dtype in FLOAT_FORMATS
        # An int8 tensor runs through the int16 table (widen by WIDEN_BITS in, narrow out): the table, its size
        # and the index all belong to int16 at frac + WIDEN_BITS; only the tensors stay int8.
        wide = dtype == 'int8'
        table_dtype, table_frac = ('int16', frac_in + lut_model.WIDEN_BITS) if wide else (dtype, frac_in)
        ef = (
            lut_model.wide_entry_frac(activation, frac_in) if wide else lut_model.entry_frac(dtype, frac_in, activation)
        )
        out_width, out_frac = int(precision['output'].width), int(precision['output'].frac)
        if is_float:
            # a float table holds values: the output is the input's float format, no frac
            check_float_output(node.name, precision['lhs'], precision['output'])
        elif out_width != width or out_frac != ef:
            raise ConfigRefused(
                f'{node.name}: the LUT output is fixed at ap_fixed<{width},{width - ef}> (frac {ef}); '
                "set that precision or leave it 'auto'"
            )

        bank_bytes = int(device.bank_mem_bytes)
        lookup_bank_bits = device.lookup_bank_bits
        size = directives.get('lut_size')
        if size is None:
            size = lut_model.default_size(activation, table_dtype, table_frac, bank_bytes, lookup_bank_bits)
        size = int(size)
        cap = lut_model.max_size(activation, table_dtype, table_frac, bank_bytes, lookup_bank_bits)
        lo = lut_model.min_size(activation, table_dtype)
        if size > cap:
            at = '' if is_float else f' frac {table_frac}'
            raise ConfigRefused(
                f'{node.name}: lut_size {size} exceeds the cap: at most {cap} for {activation} {table_dtype}{at} '
                f'on {generation}'
            )
        if size < lo:
            raise ConfigRefused(
                f'{node.name}: lut_size {size} is below the minimum: at least {lo} for {activation} {table_dtype}'
            )

        # the frac rule: the format must hold [-RANGE, RANGE) (it also covers the residual tables' own bound,
        # lut_model.max_frac: max(x, 0) up to RANGE at the table's frac)
        if size & (size - 1):
            raise ConfigRefused(f'{node.name}: lut_size {size} is not a power of two')
        if is_float:
            accuracy.report_float(node.name, activation, dtype, device, size=size)
        else:
            check_frac_range(node.name, activation, table_dtype, table_frac, wide=wide)
            accuracy.report(node.name, activation, dtype, frac_in, out_frac, device, size=size)
        table = lut_model.make_table(activation, table_dtype, table_frac, size)

        elem_bytes = max(1, width // 8)
        vec_size = 16
        cas_num, staging_contract, io_views, adopted = _tile_views(
            node, device, directives, input_contracts, in_tensor, out_tensor, elem_bytes, vec_size, tile_budget
        )

        flags = ActivationFlags(fn=ACT_FN_IDS[activation], method=0, degree=0, lut_size=size)
        return ActivationConfig(
            precision=precision,
            parallelism=ParallelismConfig(cas_num=int(cas_num), contract=staging_contract),
            vec_size=vec_size,
            io_views=io_views,
            alternating_horizontal=device.alternating_horizontal,
            flags=flags,
            shift=lut_model.WIDEN_BITS if wide else 0,
            out_q=ef + lut_model.WIDEN_BITS if wide else ef,
            accumulator_tag=infer_accumulator_tag(device, precision['lhs'], precision['lhs']),
            adopted_staging=None if adopted is None else adopted.port_staging,
            microtile=io_views[in_tensor.name].microtile,
            lut_tables=tuple(
                tuple(int(v) for v in arr) for arr in lut_model.layout(table, table_dtype, lookup_bank_bits)
            ),
            lut_stack_bank=stack_bank,
            wide=wide,
        )

    def validate_config(self, node: OpNode, config: ActivationConfig, _device) -> None:
        self._check_whole_vectors(node, config)


@register_variant
class ActivationLutGatherOpImplVariant(ActivationLutOpImplVariant):
    """On AIE (gen1), a standalone table kernel (activation_lut_gather.cpp) that gathers each lane from one plain
    table. The table is a class parameter in bank 2; the stack stays in bank 1, so the tile keeps the whole I/O
    bank."""

    variant_id = 'activation.lut_gather.v1'
    graph_header = 'activation_lut_gather_graph.h'
    graph_name = 'activation_lut_gather_graph'

    def matches(self, node: OpNode, device, directives) -> bool:
        if device.generation != 'AIE':
            return False
        return str(directives.get('method') or '').lower() == 'lut'

    def resolve(self, node: OpNode, device, directives, input_contracts) -> ActivationConfig:
        return self._resolve_lut(
            node,
            device,
            directives,
            input_contracts,
            tile_budget=int(device.bank_mem_bytes),
            stack_bank=STACK_BANK,
        )
