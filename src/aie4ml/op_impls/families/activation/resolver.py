from __future__ import annotations

from ....ir import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver
from ...utils.io import view_shape

#: node.metadata['activation'] -> Act:: fn id (activation_functions.hh). 'linear' and '' never
#: reach this family: FuseActivationCasts contracts them out before Resolve runs.
ACT_FN_IDS = {
    'relu': 1,
    'tanh': 2,
    'sigmoid': 3,
    'gelu': 4,
    'elu': 5,
}


@family_resolver('activation')
class ActivationFamilyResolver(FamilyResolver):
    """Elementwise Act:: kernels (activation_functions.hh): one tensor in, the same tensor out.

    A relu runs only fused into its producer, as in the rest of aie4ml: this family declines it (runs_unfused)
    and serves the functions no producer fuses.
    """

    op_type = 'activation'

    def runs_unfused(self, node) -> bool:
        return str(node.metadata.get('activation', '')).lower() != 'relu'

    def validate_structure(self, node, _device) -> None:
        if len(node.inputs) != 1 or len(node.outputs) != 1:
            raise ValueError(
                f'{node.name}: activation is a one-input, one-output elementwise op, got '
                f'{len(node.inputs)} inputs and {len(node.outputs)} outputs.'
            )
        activation = str(node.metadata.get('activation', '')).lower()
        if activation not in ACT_FN_IDS:
            raise ValueError(
                f'{node.name}: activation {activation!r} is not one of {sorted(ACT_FN_IDS)} '
                "('linear'/'' are contracted out by FuseActivationCasts before Resolve runs)."
            )
        in_tensor = input_tensor_for_role(node, 'lhs')
        in_shape = tuple(int(x) for x in view_shape(node, in_tensor, 'inputs'))
        out_shape = tuple(int(x) for x in view_shape(node, node.outputs[0], 'outputs'))
        if in_shape != out_shape:
            raise ValueError(f'{node.name}: activation requires matching in/out shape, got {in_shape} vs {out_shape}.')
