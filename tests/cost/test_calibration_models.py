"""The models calibration builds compute what they mean, code for code: what is timed is valid. onnxruntime is the
reference, but for Softmax, whose kernels approximate it: their oracles (tests/ops/test_softmax.py) are."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('onnx')
pytest.importorskip('onnxruntime')

from aie4ml.cost.calibrate import _variant  # noqa: E402
from aie4ml.cost.variants import DESCRIPTORS  # noqa: E402
from aie4ml.cost.variants.softmax import HCCS  # noqa: E402
from aie4ml.frontends.onnx import from_onnx  # noqa: E402
from ops.test_softmax import _exp_oracle, _hccs_oracle  # noqa: E402

PART = 'vek385_base'
DENSE8 = {'act_bits': 8, 'weight_bits': 8, 'out_bits': 8, 'bias': True, 'relu': True, 'pool': 0}
HEAD = {'head_dim': 16, 'model_dim': 64, 'microtile_rows': 8}

# Per variant, choices and shape points the sampled lattice reaches: the transformer's shapes, one sample, a
# three-tile cascade (every role), and wider operands.
CASES = [
    ('dense.b.r.vector.v1', {**DENSE8, 'rows': 1, 'k': 48, 'n': 32}, 1),
    ('dense.b.r.v1', {**DENSE8, 'relu': False, 'rows': 64, 'k': 64, 'n': 16}, 1),
    ('dense.b.r.v1', {**DENSE8, 'rows': 32, 'k': 32, 'n': 64}, 3),
    ('dense.b.r.v1', {**DENSE8, 'act_bits': 16, 'weight_bits': 16, 'out_bits': 16, 'rows': 16, 'k': 32, 'n': 32}, 1),
    ('dense.b.r.row.v1', {**DENSE8, 'rows': 64, 'k': 16, 'n': 64}, 1),
    ('dense.b.r.pool.v1', {**DENSE8, 'pool': 16, 'rows': 64, 'k': 32, 'n': 32}, 1),
    ('matmul.v1', {'lhs_unsigned': False, 'transpose_rhs': True, 'rows': 64, 'k': 16, 'n': 64}, 1),
    ('matmul.row.v1', {'lhs_unsigned': True, 'transpose_rhs': False, 'rows': 64, 'k': 32, 'n': 16}, 3),
    ('softmax.hccs.i8.tiled.v1', {'out_bits': 8, 'rows': 64, 'cols': 64}, 1),
    ('softmax.hccs.i8.v1', {'out_bits': 16, 'rows': 16, 'cols': 32}, 1),
    ('softmax.exp.i8.tiled.v1', {'out_bits': 8, 'rows': 32, 'cols': 128}, 1),
    pytest.param(
        'softmax.exp.i8.v1',
        {'out_bits': 8, 'rows': 16, 'cols': 64},
        1,
        marks=pytest.mark.xfail(strict=True, reason='its integer exp sums each row 5-13% short of 256: a known bias'),
    ),
    ('add.v1', {'relu': True, 'rows': 64, 'cols': 64}, 1),
    ('layer_norm.i8.tiled.v1', {'microtile': (4, 8), 'rows': 32, 'cols': 64}, 1),
    ('layer_norm.i8.v1', {'microtile': (8, 8), 'rows': 16, 'cols': 128}, 1),
    ('attention.head.bias.i8.v1', {'bias': 8, 'logits': 32, **HEAD, 'queries': 16, 'tokens': 64}, 2),
    ('attention.head.i8.v1', {'bias': 0, 'logits': 8, **HEAD, 'queries': 32, 'tokens': 32, 'model_dim': 32}, 1),
    (
        'attention.i8.v1',
        {'bias': 0, 'logits': 8, **HEAD, 'model_dim': 16, 'microtile_rows': 4, 'queries': 16, 'tokens': 32},
        2,
    ),
    ('attention.bias.i8.v1', {'bias': 16, 'logits': 32, **HEAD, 'model_dim': 16, 'queries': 32, 'tokens': 64}, 1),
]


def _random(feeds, rng):
    """Inputs of the zero feeds' types and shapes, spread across what each type holds."""
    out = {}
    for name, zero in feeds.items():
        info = np.iinfo(zero.dtype)
        low, high = max(info.min, -100), min(info.max, 100)
        out[name] = rng.integers(low, high + 1, size=zero.shape).astype(zero.dtype)
    return out


def _output_frac(model) -> int:
    """The fraction bits of the model's output `y`, from the scale it is dequantized at."""
    from onnx import numpy_helper

    node = next(n for n in model.graph.node if n.op_type == 'DequantizeLinear' and n.output[0] == 'y')
    scale = next(numpy_helper.to_array(i) for i in model.graph.initializer if i.name == node.input[1])
    return int(round(-np.log2(float(scale))))


@pytest.mark.requires_vitis
@pytest.mark.parametrize('variant_id, point, length', CASES)
def test_a_calibration_model_computes_what_it_means(variant_id, point, length, tmp_path):
    variant = _variant(variant_id)
    model, directives, feeds = DESCRIPTORS[variant.op_type].space.build('calib', point, length, variant)
    feeds = _random(feeds, np.random.default_rng(7))
    aie = from_onnx(
        model,
        {'Part': PART, 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': directives},
        output_dir=tmp_path / 'proj',
        project_name='proj',
    )
    aie.compile()
    ops = aie.context.ir.execution
    assert {inst.variant.variant_id for inst in ops if inst.variant.op_type == variant.op_type} == {variant_id}

    got = aie.predict(feeds, simulator='x86', quantize_in=False, dequantize_out=False, aie_profile=False)
    got = np.asarray(next(iter(got.values())) if isinstance(got, dict) else got).astype(np.int64)
    want, tolerance = _reference(variant, point, model, feeds)
    assert int(np.abs(got.reshape(want.shape) - want).max()) <= tolerance


def _reference(variant, point, model, feeds):
    """The output codes the model means, and how far a kernel may round from them."""
    import onnxruntime as ort

    if variant.op_type == 'softmax':
        (scores,) = feeds.values()
        if variant.approximation == 'hccs':  # the exact integer arithmetic it implements
            return _hccs_oracle(scores, use_clb=HCCS['use_clb'], out16=point['out_bits'] == 16), 0
        return _exp_oracle(scores), 1  # float softmax, within a code
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    (want,) = ort.InferenceSession(model.SerializeToString(), options).run(None, feeds)
    # attention's exp and reciprocal tables: a code or two off; LayerNorm's fixed-point 1/sigma: a code
    tolerance = {'attention': 2, 'layer_norm': 1}.get(variant.op_type, 0)
    return np.rint(np.asarray(want, np.float64) * 2.0 ** _output_frac(model)).astype(np.int64), tolerance


def test_every_cost_feature_is_held_by_some_variant(tmp_path):
    """A descriptor's feature no variant's kernel parameters hold would set nothing: a misspelling."""
    from aie4ml.cost.calibrate import _lowered
    from aie4ml.cost.specialization import kernel_specialization

    held = {op: set() for op in DESCRIPTORS}
    for case in CASES:
        variant_id, point, length = getattr(case, 'values', case)
        variant = _variant(variant_id)
        model, directives, _ = DESCRIPTORS[variant.op_type].space.build('calib', point, length, variant)
        lowered = _lowered(model, directives, PART, variant_id.replace('.', '_'), tmp_path)
        for inst in lowered.context.ir.execution:
            if inst.variant.op_type == variant.op_type:  # not the Dense ops feeding a whole attention
                held[variant.op_type] |= set(kernel_specialization(inst).features)
    assert held == {op: set(spec.features) for op, spec in DESCRIPTORS.items()}
