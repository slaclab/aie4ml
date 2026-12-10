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
    ODD_FORM,
    max_degree_for,
    out_q_for,
    usq_shift_for,
)
from ..op_impls.utils.precision import resolve_exact_storage_dtype
from .base import AIEPass

log = logging.getLogger(__name__)


class ResolveActivationPrecision(AIEPass):
    """Give an activation whose output precision is left 'auto' the precision its Horner kernel produces: the input's
    width, frac = out_q at the degree in use, shift 0. A user-set precision is kept; `act_precision` overrides either.

    Runs before FuseOps, so a fused and a standalone activation both see the derived precision. A config the
    activation family would refuse is left alone, and Resolve refuses it with its own message."""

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
