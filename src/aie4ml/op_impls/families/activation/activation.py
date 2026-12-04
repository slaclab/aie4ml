from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import ClassVar

from ....errors import ConfigRefused
from ....ir.graph import OpNode, input_tensor_for_role
from ...base import PING_PONG_BANKS, BufferLocation, OpImplVariant, row_flow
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
from .config import ActivationConfig, ActivationFlags
from .precision_model import max_degree_for, out_q_for
from .resolver import ACT_FN_IDS

#: activation_functions.hh: Act::horner (the only table-free, non-identity method).
METHOD_HORNER = 1
#: A guess, not a guarantee: resolve() clamps this down to precision_model.max_degree_for's
#: measured per-(function, dtype, frac) cap whenever this default would exceed it.
#: An explicit `horner_degree` directive is NOT clamped -- validate_config() refuses it
#: instead if it exceeds the cap, so the caller gets a clear error rather than a silently
#: lower degree than it asked for.
DEFAULT_DEGREE = 7

#: activation_functions.hh: horner has no int8 path (static_assert-refused there; this
#: variant refuses the same combination at resolution instead of letting a kernel fail to compile).
HORNER_UNSUPPORTED_FORMATS = frozenset({'int8', 'uint8'})


@dataclass(frozen=True)
class HornerParams:
    fn: int
    method: int
    degree: int
    frac_in: int
    out_q: int
    shift: int


def horner_params(activation: str, in_storage, out_storage, requested_degree) -> HornerParams:
    """Degree, out_q and output shift of a Horner `activation` reading `in_storage` and writing `out_storage`."""
    dtype_str, frac_in = in_storage.format, int(in_storage.frac)
    cap = max_degree_for(activation, dtype_str, frac_in)
    degree = int(requested_degree) if requested_degree is not None else min(DEFAULT_DEGREE, cap)
    out_q = out_q_for(activation, dtype_str, frac_in, degree)
    return HornerParams(ACT_FN_IDS[activation], METHOD_HORNER, degree, frac_in, out_q, out_q - int(out_storage.frac))


def check_horner_params(name: str, activation: str, dtype_str: str, frac_in: int, degree: int, shift: int) -> None:
    """Refuse a degree over the measured cap or a negative output shift (the standalone and the fused path alike)."""
    cap = max_degree_for(activation, dtype_str, frac_in)
    if degree > cap:
        raise ConfigRefused(
            f'{name}: horner degree {degree} exceeds the measured cap '
            f'{cap} for {activation!r} at frac {frac_in} ({dtype_str}) -- use a lower '
            'degree or the lut method'
        )
    if shift < 0:
        raise ConfigRefused(
            f"{name}: declared output frac exceeds this horner config's out_q by "
            f'{-shift} bits -- would need a widen, not supported by this variant '
            'yet (V1 limitation)'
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
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism', 'horner_degree', 'fuse_activation'})

    def matches(self, node: OpNode, device, directives) -> bool:
        # the Act:: headers define AIE and AIE-ML only (__AIE_ARCH__ 10, 20)
        if device.generation not in ('AIE', 'AIE-ML'):
            return False
        requested_method = directives.get('method')
        if requested_method is not None and str(requested_method).lower() != 'horner':
            return False
        in_tensor = input_tensor_for_role(node, 'lhs')
        storage = resolve_exact_storage_dtype(in_tensor.precision, namespace='lhs', layer_name=node.name)
        return storage.format not in HORNER_UNSUPPORTED_FORMATS

    def resolve(self, node: OpNode, device, directives, input_contracts) -> ActivationConfig:
        parallel_cfg = dict(directives.get('parallelism') or {})

        in_tensor = input_tensor_for_role(node, 'lhs')
        out_tensor = node.outputs[0]

        precision = {
            'lhs': resolve_exact_storage_dtype(in_tensor.precision, namespace='lhs', layer_name=node.name),
            'output': resolve_exact_storage_dtype(out_tensor.precision, namespace='output', layer_name=node.name),
        }
        elem_bytes = max(1, precision['lhs'].width // 8)
        # Device-native width (aie4ml's elementwise convention): int16 -> 32 lanes, int32 -> 16 on
        # AIE-ML; half that on AIE. The Horner chain (act_horner.hh) is written on V::size() and the
        # kernel loads ConfigT::VEC_SIZE lanes. Only the LUT gather in act_common.hh (widen /
        # make_index, aie::vector<int32,16>) is fixed at 16 lanes; that is the later LUT variant's.
        vec_size = elementwise_vec_size(precision['lhs'], device)

        shape = tuple(int(x) for x in view_shape(node, in_tensor, 'inputs'))
        bank_bytes = int(device.bank_mem_bytes)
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

        activation = str(node.metadata.get('activation', '')).lower()

        hp = horner_params(activation, precision['lhs'], precision['output'], directives.get('horner_degree'))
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
        )

    def validate_config(self, node: OpNode, config: ActivationConfig, _device) -> None:
        activation = str(node.metadata.get('activation', '')).lower()
        dtype_str = config.precision['lhs'].format
        frac_in = int(config.precision['lhs'].frac)
        check_horner_params(node.name, activation, dtype_str, frac_in, config.flags.degree, config.shift)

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
