from __future__ import annotations

import numpy as np
import pytest
from aie4ml.cost import specialization
from aie4ml.cost.specialization import compiled_from, kernel_specialization
from aie4ml.op_impls.registry import get_op_impl_registry
from helpers import TensorProto, dq, helper, lower, make_model, numpy_helper, qdq, qparams

PART = 'xcvp2802-vsva5601-2MHP-e-S'
COMPILER = 'X-2025.06-TGT-260312'


def _conv(tmp_path, name, size, follow=False):
    """x -> conv 3x3, 8 -> 8 [-> conv 1x1]: tensors and nodes named after `name`."""
    nodes, inits = [], [*qparams('x'), *qparams(f'{name}w'), *qparams(f'{name}o')]
    dq(nodes, 'x_q', 'x', 'x')
    nodes.append(helper.make_node('Transpose', ['x'], [f'{name}_in'], perm=[0, 3, 1, 2]))
    nodes.append(helper.make_node('DequantizeLinear', [f'{name}w_q', f'{name}w_scale', f'{name}w_zp'], [f'{name}_w']))
    inits.append(numpy_helper.from_array(np.ones((8, 8, 3, 3), np.int8), f'{name}w_q'))
    nodes.append(helper.make_node('Conv', [f'{name}_in', f'{name}_w'], [f'{name}_c'], name=name, pads=[1, 1, 1, 1]))
    qdq(nodes, f'{name}_c', f'{name}_a', f'{name}o')
    last = f'{name}_a'
    if follow:
        inits += [*qparams('fw'), *qparams('fo'), numpy_helper.from_array(np.ones((8, 8, 1, 1), np.int8), 'fw_q')]
        nodes.append(helper.make_node('DequantizeLinear', ['fw_q', 'fw_scale', 'fw_zp'], ['f_w']))
        nodes.append(helper.make_node('Conv', [last, 'f_w'], ['f_c'], name='follow'))
        qdq(nodes, 'f_c', 'f_a', 'fo')
        last = 'f_a'
    nodes.append(helper.make_node('Transpose', [last], ['y'], perm=[0, 2, 3, 1]))
    model = make_model(
        name,
        nodes=nodes,
        inputs=[('x_q', TensorProto.INT8, [1, size, size, 8])],
        outputs=[('y', TensorProto.FLOAT, [1, size, size, 8])],
        initializers=inits,
    )
    one = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': 'inner'}}  # whatever a design search would choose
    directives = {name: one, **({'follow': one} if follow else {})}
    ctx = lower(model, tmp_path, directives, part=PART, project=name)
    return kernel_specialization(ctx.ir.execution.get(f'{name}_aie'))


def _dense(tmp_path, name, n, follow=False):
    """One Dense of 8 rows, 64 -> `n` features [-> another Dense]: the first layer's kernel."""
    from aie4ml import from_onnx
    from aie4ml.cost.variants import DESCRIPTORS
    from aie4ml.cost.variants.dense import dense_layers

    variant = next(v for v in get_op_impl_registry().candidates('dense') if v.variant_id == 'dense.b.r.v1')
    point = {
        'act_bits': 8,
        'weight_bits': 8,
        'out_bits': 8,
        'bias': True,
        'relu': True,
        'pool': 0,
        'rows': 8,
        'k': 64,
        'n': n,
    }
    if follow:
        one = {'parallelism': {'cas_num': 1, 'cas_length': 1, 'contract': variant.contract}}
        model, directives, _ = dense_layers(name, 8, (64, n, 16), [one, one], point)
    else:
        model, directives, _ = DESCRIPTORS['dense'].space.build(name, point, 1, variant)
    config = {'Part': PART, 'AIEConfig': {'Iterations': 1}, 'LayerDirectives': directives}
    m = from_onnx(model, config, output_dir=tmp_path / name, project_name=name).run_pipeline()
    return kernel_specialization(m.context.ir.execution.get('L1_aie'))


def test_a_measurement_is_keyed_by_the_kernel_not_the_design_around_it(tmp_path):
    first = _dense(tmp_path, 'a', 32)
    # Other names, another model around it, another placement: the same compiled kernel.
    same = _dense(tmp_path, 'b', 32, follow=True)
    wider = _dense(tmp_path, 'c', 64)
    key = first.key('single', PART, COMPILER)
    assert same.key('single', PART, COMPILER) == key
    assert wider.key('single', PART, COMPILER) != key
    assert first.key('single', PART, 'V-2024.06-TGT-250729') != key
    with pytest.raises(ValueError, match="no 'first' kernel"):
        first.key('first', PART, COMPILER)
    with pytest.raises(ValueError, match='no cost descriptor'):
        _conv(tmp_path, 'conv', 8).key('single', PART, COMPILER)


def test_a_kernel_is_compiled_from_its_source_headers_options_and_parameter_template(tmp_path, monkeypatch):
    """What the compiler builds a kernel from: its source, the local headers that includes, aie.cfg and the template
    its configuration struct is rendered from, with the templates that one imports. The graph placing it, another
    source of its folder, the Makefile and another variant's template change none of it."""
    files = {
        'nnet_utils/k/k.cpp': '#include "k.h"\nint run() { return ConfigT::ROWS; }\n',
        'nnet_utils/k/k.h': '#include "parameters.h"\n#include "shared.h"\n',
        'nnet_utils/k/other.cpp': '#include "k.h"\n',
        'nnet_utils/k/k_graph.h': '#include "k.h"\n#include "placement.h"\n',
        'nnet_utils/shared.h': '',
        'nnet_utils/placement.h': '',
        'firmware/variants/k/parameters.h.jinja': "{% from 'variants/macros.jinja' import rows %}\n",
        'firmware/variants/macros.jinja': '',
        'firmware/variants/j/parameters.h.jinja': '',
        'firmware/aie.cfg.jinja': '',
        'firmware/Makefile.jinja': '',
    }
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    monkeypatch.setattr(specialization, '_TEMPLATES', tmp_path)
    fingerprint = compiled_from('k', 'k.cpp', 'k')
    for other in ('nnet_utils/k/k_graph.h', 'nnet_utils/placement.h', 'nnet_utils/k/other.cpp',
                  'firmware/Makefile.jinja', 'firmware/variants/j/parameters.h.jinja'):  # fmt: skip
        (tmp_path / other).write_text('// placed otherwise\n')
        assert compiled_from('k', 'k.cpp', 'k') == fingerprint
    (tmp_path / 'nnet_utils/k/new.cpp').write_text('// a kernel another flag selects\n')
    assert compiled_from('k', 'k.cpp', 'k') == fingerprint
    for compiled in ('nnet_utils/k/k.h', 'nnet_utils/shared.h', 'firmware/aie.cfg.jinja',
                     'firmware/variants/k/parameters.h.jinja', 'firmware/variants/macros.jinja'):  # fmt: skip
        (tmp_path / compiled).write_text((tmp_path / compiled).read_text() + '// changed\n')
        assert compiled_from('k', 'k.cpp', 'k') != fingerprint
        fingerprint = compiled_from('k', 'k.cpp', 'k')
    with pytest.raises(ValueError, match='variants/gone/parameters.h.jinja'):
        compiled_from('k', 'k.cpp', 'gone')
    (tmp_path / 'nnet_utils/k/k.cpp').write_text('#include "k.h"\n#include "gone.h"\n')
    with pytest.raises(ValueError, match='gone.h'):
        compiled_from('k', 'k.cpp', 'k')
