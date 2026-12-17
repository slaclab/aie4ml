# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import logging

from ..ir import get_backend_context
from ..ir.graph import input_tensor_for_role
from ..op_impls.families.activation import lut_model
from ..op_impls.families.activation.activation import DEFAULT_DEGREE
from ..op_impls.families.activation.precision_model import (
    AMAX,
    FLOAT_FORMATS,
    ODD_FORM,
    max_degree_for,
    min_frac_for,
    out_q_for,
    pinned_frac,
    usq_shift_for,
)
from ..op_impls.utils.precision import resolve_exact_storage_dtype
from .base import AIEPass

log = logging.getLogger(__name__)


#: Producers whose output rounding is derived from their output tensor's precision (resolve_accumulator_output_shift),
#: so an automatic activation may choose the frac of the tensor they hand it.
_AUTO_INPUT_PRODUCERS = frozenset({'dense', 'conv2d'})


class ResolveActivationPrecision(AIEPass):
    """Give an activation whose precision is left 'auto' the precision its kernel wants, on BOTH sides:

    * input: the tensor it reads is set to the function's pinned frac (precision_model.pinned_frac: the finest
      resolution that still holds the fit range [-RANGE, RANGE), int8 tensors at pinned - 8), when that tensor
      comes from a Dense or Conv2D and feeds only this activation -- the producer then rounds straight into
      that format (its accumulator output shift follows the tensor's precision), so nothing is sandwiched
      between the two kernels. This is the automatic mode of the frac rule (user decision 2026-12-16): the user
      does not choose the frac, the compiler does. A tensor from any other producer, with other consumers, or
      that is a graph output keeps its frac and the frac rule refuses it if it is too fine.
    * output: the precision its Horner kernel produces (the input's width, frac = out_q at the degree in use,
      shift 0), or the table's entry frac for the LUT method. A float activation (float32 on AIE, bfloat16 on
      AIE-ML) writes its input's float format.

    A user-set precision is kept; `act_precision` overrides either. Runs before FuseOps, so a fused and a
    standalone activation both see the derived precision. A config the activation family would refuse is left
    alone, and Resolve refuses it with its own message."""

    def __init__(self):
        self.name = 'resolve_activation_precision'

    def transform(self, model_or_ctx):
        ctx = get_backend_context(model_or_ctx)
        changed = False

        for node in ctx.ir.logical.nodes:
            if node.op_type != 'activation' or node.directives.get('act_precision') != 'auto':
                continue

            fn = str(node.metadata.get('activation', '')).lower()
            if fn not in AMAX:
                continue

            in_tv = input_tensor_for_role(node, 'lhs')
            storage = resolve_exact_storage_dtype(in_tv.precision, namespace='lhs', layer_name=node.name)
            if storage.format in FLOAT_FORMATS:
                # a float activation (either method) writes its input's float format; there is no frac to choose
                out_tv = node.outputs[0]
                if out_tv.precision != in_tv.precision:
                    out_tv.precision = in_tv.precision
                    changed = True
                    log.info(f'activation {node.name}: output precision set to {storage.format} (its input)')
                continue
            if storage.format in ('int8', 'int16', 'int32') and self._owns_input(ctx, in_tv):
                want = self._auto_input_frac(fn, storage.format, in_tv.producer)
                if want is not None and int(storage.frac) != want:
                    in_tv.precision = dataclasses.replace(in_tv.precision, frac=want)
                    storage = resolve_exact_storage_dtype(in_tv.precision, namespace='lhs', layer_name=node.name)
                    changed = True
                    log.info(
                        f'activation {node.name}: input precision set to ap_fixed<{storage.width},'
                        f'{storage.width - want}> (pinned frac {want} of {fn!r}; the producer '
                        f'{in_tv.producer.name} rounds into it)'
                    )
            if str(node.directives.get('method') or '').lower() == 'lut':
                # The table fixes the output frac (lut_model.entry_frac); the Horner branch below never applies.
                if fn in lut_model.TABLE_FNS and storage.format in ('int8', 'int16', 'int32'):
                    if storage.format == 'int8':
                        ef = lut_model.wide_entry_frac(fn, int(storage.frac))
                    else:
                        ef = lut_model.entry_frac(storage.format, int(storage.frac), fn)
                    out_tv = node.outputs[0]
                    new = dataclasses.replace(out_tv.precision, width=storage.width, frac=ef)
                    if out_tv.precision != new:
                        out_tv.precision = new
                        log.info(
                            f'activation {node.name}: output precision set to ap_fixed<{storage.width},'
                            f'{storage.width - ef}> (LUT entry frac {ef})'
                        )
                continue
            if storage.format not in ('int8', 'int16', 'int32'):
                continue

            # an int8 tensor runs through the int16 core at frac + WIDEN_BITS; its output narrows by the same bits
            wide = storage.format == 'int8'
            core_format = 'int16' if wide else storage.format
            frac_in = int(storage.frac) + (lut_model.WIDEN_BITS if wide else 0)
            cap = max_degree_for(fn, core_format, frac_in)
            degree = node.directives.get('horner_degree') or min(DEFAULT_DEGREE, cap)
            if degree > cap:
                continue
            if fn in ODD_FORM and usq_shift_for(fn, core_format, frac_in) < 0:
                continue

            out_q = out_q_for(fn, core_format, frac_in, degree) - (lut_model.WIDEN_BITS if wide else 0)
            width = storage.width
            out_tv = node.outputs[0]
            new = dataclasses.replace(out_tv.precision, width=width, frac=out_q)
            if out_tv.precision != new:
                out_tv.precision = new
                changed = True
                log.info(
                    f'activation {node.name}: output precision set to ap_fixed<{width},{width - out_q}> '
                    f'(out_q {out_q}, degree {degree})'
                )

        return changed

    @staticmethod
    def _auto_input_frac(fn: str, fmt: str, producer):
        """The frac the automatic mode gives the activation's input tensor: the function's pinned frac on the core
        (int8 tensors at pinned - 8), no finer than the producer can round into (its accumulator sits at
        lhs frac + rhs frac, and the output shift must stay >= 0), and no coarser than the odd-form minimum of
        tanh/sigmoid. None where no frac satisfies all three (the frac rule then speaks at Resolve)."""
        wide = fmt == 'int8'
        core = 'int16' if wide else fmt
        widen = lut_model.WIDEN_BITS if wide else 0
        want = pinned_frac(fn, core) - widen
        try:
            lhs = resolve_exact_storage_dtype(
                input_tensor_for_role(producer, 'lhs').precision, namespace='lhs', layer_name=producer.name
            )
            rhs = resolve_exact_storage_dtype(
                input_tensor_for_role(producer, 'rhs').precision, namespace='rhs', layer_name=producer.name
            )
            reach = int(lhs.frac) + int(rhs.frac)
        except Exception:  # noqa: BLE001 (a producer without the two roles keeps the pinned frac)
            reach = want
        want = min(want, reach)
        if fn in ODD_FORM and want + widen < min_frac_for(fn, core):
            return None
        return want

    @staticmethod
    def _owns_input(ctx, in_tv) -> bool:
        """True where the activation may choose the frac of its input tensor: a Dense/Conv2D output that feeds only
        this activation and is not a graph output."""
        producer = in_tv.producer
        if producer is None or producer.op_type not in _AUTO_INPUT_PRODUCERS:
            return False
        if len(in_tv.consumers) != 1 or in_tv.name in ctx.ir.logical.output_tensor_names:
            return False
        return True
