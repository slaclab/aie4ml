"""Op fusion on aie4ml logical IR."""

from __future__ import annotations

import numpy as np

from ..aie_types import QuantIntent
from ..ir import get_backend_context
from ..ir.attributes import HORNER_FUSABLE, FusedActivation, FusedPool, FusedResidual, OutputView
from ..ir.graph import VIEW_REGROUP_ROWS, OpNode, input_tensor_for_role
from ..op_impls.family_registry import fuses, get_family_resolver_registry
from ..op_impls.utils.precision import resolve_exact_storage_dtype
from .base import AIEPass


def _row_permutation(shape, axis_order):
    """Canonical row -> the row the view's own order put it at, or None when the two agree."""
    shape = [int(d) for d in shape]
    axis_order = [int(a) for a in axis_order]
    if axis_order == sorted(axis_order):
        return None
    view_shape = [shape[axis] for axis in axis_order]
    rows = np.arange(int(np.prod(view_shape[1:]))).reshape(view_shape[1:])
    canonical_axes = [axis_order.index(axis) - 1 for axis in range(1, len(shape))]
    return rows.transpose(canonical_axes).reshape(-1)


class FuseOps(AIEPass):
    """Fuse each op into the op producing its input, where that op's family fuses it: a ReLU (the fused_activation
    attribute), a pool (fused_pool) and a reshape the producer writes as a view (output_view); a linear activation, a
    cast, goes.

    One walk in graph order, so each producer is final by the time its consumer is reached and a chain folds whole in
    any order: a ReLU, a pool, a ReLU, a flatten; or a reshape regrouping rows, then the pool over them. A ReLU nothing
    fuses stays, and is refused before the design search; a pool or a reshape nothing fuses is refused here.
    """

    def __init__(self):
        self.name = 'fuse_ops'

    def transform(self, model_or_ctx):
        ctx = get_backend_context(model_or_ctx)
        graph = ctx.ir.logical
        changed = False
        for node in list(graph.nodes):
            if node.op_type == 'activation':
                changed = self._fuse_activation(graph, node) or changed
            elif node.op_type == 'pool':
                changed = self._fuse_pool(graph, node) or changed
            elif node.op_type == 'reshape':
                changed = self._fold_reshape(graph, node) or changed
        return changed

    def _fuse_activation(self, graph, node) -> bool:
        """The output tensor of the op fusing a ReLU carries the post-activation precision."""
        if len(node.inputs) != 1 or len(node.outputs) != 1:
            return False
        activation = (node.metadata.get('activation', '') or '').lower()
        if activation in ('linear', ''):  # a pure precision cast, whatever precedes it
            graph.remove_node(node, mode='contract')
            return True
        producer = node.inputs[0].producer
        if producer is None or len(producer.outputs) != 1 or 'fused_activation' in producer.attributes:
            return False
        if activation != 'relu':
            return self._fuse_horner(graph, node, producer, activation)
        if not fuses(producer, 'relu'):
            return False
        pool = producer.attributes.get('fused_pool')
        if pool is not None and pool.kind != 'max':  # its ReLU runs before the pool: commutes with a max only
            return False
        producer.attributes['fused_activation'] = FusedActivation('relu')
        graph.remove_node(node, mode='contract')
        return True

    def _fuse_horner(self, graph, node, producer, activation) -> bool:
        """A table-free Horner activation runs in the epilogue of the Dense producing its input, reading the rows in the
        precision the fusion removes; only where that precision is the Horner input storage on both sides."""
        if activation not in HORNER_FUSABLE:  # softmax and the rest stay standalone
            return False
        if str(node.directives.get('method') or '').lower() == 'lut':  # a table activation stays a kernel of its own
            return False
        if node.directives.get('fuse_activation') is False or not fuses(producer, 'activation'):
            return False
        if 'fused_pool' in producer.attributes or 'fused_residual' in producer.attributes:
            return False
        rows, out = node.inputs[0].precision, node.outputs[0].precision
        if not _same_horner_storage(node.name, rows, out):
            return False
        producer.attributes['fused_activation'] = FusedActivation(
            activation, input_precision=rows, horner_degree=node.directives.get('horner_degree')
        )
        graph.remove_node(node, mode='contract')
        return True

    def _fuse_pool(self, graph, pool) -> bool:
        """The fused_pool attribute holds the window and the precision the pool reads its input in: a max selects one of
        those values, so its output keeps that precision; an average or a sum rounds a new value into its own."""
        source, pooled = pool.inputs[0], pool.outputs[0]
        producer = source.producer
        kind = pool.metadata['kind']
        if not fuses(producer, f'{kind}_pool'):
            raise NotImplementedError(
                f'{pool.name}: its {kind} pool runs fused into the op producing its input, but '
                f'{producer.op_type if producer else "the graph input"} does not fuse it.'
            )
        if len(producer.outputs) != 1 or graph.sole_consumer(source) is None:
            raise NotImplementedError(
                f'{pool.name}: {producer.name} writes only the pooled tensor, but {source.name!r} is also '
                f'read elsewhere ({len(source.consumers)} consumers, or a graph output).'
            )
        if pool.directives:
            raise ValueError(
                f'{pool.name}: a fused pool runs inside {producer.name}; direct that layer instead, not the pool.'
            )
        if 'fused_pool' in producer.attributes:
            raise NotImplementedError(f'{pool.name}: {producer.name} fuses one pool, and already has one.')
        if kind == 'max':
            if not keeps_values(source.precision, pooled.precision):
                raise NotImplementedError(
                    f'{pool.name}: a fused max pool keeps its input quantization, but its output is quantized '
                    f'{pooled.precision}, not {source.precision}.'
                )
            pooled.precision = source.precision  # the producer rounds and saturates what the pool then selects
        window = {k: tuple(int(v) for v in pool.metadata[k]) for k in ('kernel_shape', 'strides', 'dilations', 'pads')}
        producer.attributes['fused_pool'] = FusedPool(kind=kind, **window, input_precision=source.precision)
        graph.remove_node(pool, mode='contract')
        return True

    def _fold_reshape(self, graph, node) -> bool:
        """Fold a view of an output into the producing op: it writes the view directly.

        The producing family states which views it can emit, so nothing here names an op type.
        A view may also change the order of the rows a consumer reduces over; the consuming
        family adopts that order into its constants.
        """
        source, out_tv = node.inputs[0], node.outputs[0]
        producer = source.producer
        kind = node.metadata['view']
        order = _row_permutation(source.shape, node.metadata['axis_order'])
        if producer is None and kind == VIEW_REGROUP_ROWS and order is None and len(source.consumers) == 1:
            # a graph input's rows regroup on the host, which writes them in order: the input takes the view's shape
            graph.host_shapes.setdefault(source.name, tuple(source.shape))
            source.shape = tuple(out_tv.shape)
            graph.remove_node(node, mode='bypass')
            return True
        if not fuses(producer, kind):
            raise NotImplementedError(
                f'{node.name}: {kind} must be written by its producer, but '
                f'{producer.op_type if producer else "the graph input"} does not emit that view.'
            )
        if len(source.consumers) != 1:
            raise NotImplementedError(
                f'{node.name}: {source.name!r} has {len(source.consumers)} consumers, so its producer '
                f'cannot write {kind} for all of them.'
            )

        if not keeps_values(source.precision, out_tv.precision):
            raise NotImplementedError(
                f'{node.name}: {kind} only rearranges values, but {out_tv.name!r} is quantized {out_tv.precision}, '
                f'not {source.precision}.'
            )
        out_tv.precision = source.precision  # the producer's rounding is what the view carries

        if order is not None:
            for consumer in list(out_tv.consumers):
                get_family_resolver_registry().get(consumer.op_type).reorder_reduction_rows(consumer, out_tv, order)

        producer.attributes['output_view'] = OutputView(kind)
        graph.remove_node(node, mode='contract')
        return True


def fuse_residuals(model_or_ctx) -> bool:
    """Fuse each residual Add into the op producing its other operand (`_fuse_residual`). A searched rewrite: it saves
    the Add's tile and hand-over, but the op's last kernels take its work, which can lengthen the interval."""
    graph = get_backend_context(model_or_ctx).ir.logical
    changed = False
    for add in [node for node in graph.nodes if node.op_type == 'add']:
        changed = _fuse_residual(graph, add) or changed
    return changed


def _fuse_residual(graph, add) -> bool:
    """Whether `add` fused into the op producing one operand, its rows: the op rounds them as the Add read them
    (`FusedResidual`) and adds the other operand, the residual."""
    if add.directives or add.attributes:
        return False
    out = add.outputs[0]
    for role, other in (('lhs', 'rhs'), ('rhs', 'lhs')):
        rows, residual = input_tensor_for_role(add, role), input_tensor_for_role(add, other)
        producer = rows.producer
        if not fuses(producer, 'residual', on_requested_ports=True) or graph.sole_consumer(rows) is not add:
            continue
        if {'fused_pool', 'fused_residual', 'output_view', 'io_view'} & set(producer.attributes):
            continue
        if residual in producer.inputs:
            continue
        if residual.producer is not None and residual.producer.is_folded_view:
            continue  # read through a view its readers fold
        tensors = (rows, residual, out)
        if len({tuple(t.shape) for t in tensors}) != 1 or not all(
            isinstance(t.precision, QuantIntent) for t in tensors
        ):
            continue
        if (rows.precision.rounding, rows.precision.saturation) != (out.precision.rounding, out.precision.saturation):
            continue
        fused = OpNode(
            name=producer.name,
            op_type=producer.op_type,
            inputs=[*producer.inputs, residual],
            outputs=[out],
            attributes={**producer.attributes, 'fused_residual': FusedResidual(rows.precision)},
            metadata=producer.metadata,
            directives=producer.directives,
            schedule=producer.schedule,
            roles={**producer.roles, residual.name: 'residual'},
        )
        graph.replace_ops([producer, add], fused)
        return True
    return False


def _same_horner_storage(name, rows, out) -> bool:
    """Whether the rows and the output resolve to one Horner-capable storage format (int16 or int32; int8 runs through
    the int16 core, a gen1 path the Dense refuses on other devices). A float activation is never fused: it runs as
    its own kernel."""
    try:
        rows_fmt = resolve_exact_storage_dtype(rows, namespace='lhs', layer_name=name).format
        out_fmt = resolve_exact_storage_dtype(out, namespace='lhs', layer_name=name).format
    except Exception:
        return False
    return rows_fmt == out_fmt and rows_fmt in {'int8', 'int16', 'int32'}


def keeps_values(source, result) -> bool:
    """Whether an op that only moves or selects values (a reshape, a max pool) can carry `source`'s quantization into
    `result`: they must share a representation; how `result` would round or saturate never applies."""
    if isinstance(source, QuantIntent) and isinstance(result, QuantIntent):
        return (source.width, source.frac, source.signed) == (result.width, result.frac, result.signed)
    return source == result
