"""hls4ml/plain-Keras frontend: test activation layers through the AIE backend."""

import os
import random
import re
from pathlib import Path

import numpy as np
import pytest

from aie4ml.errors import ConfigRefused

keras = pytest.importorskip('keras')
FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures' / 'activation'
# platform override for local toolchains; unset -> the backend's default
_PART_KW = {'part': os.environ['AIE4ML_TEST_PART']} if os.environ.get('AIE4ML_TEST_PART') else {}


def _part_kw(part):
    return _PART_KW if part is None else {'part': part}


SEED = 123
random.seed(SEED)
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)


def _require_vitis():
    if 'XILINX_VITIS' not in os.environ:
        pytest.skip('AMD Vitis not found (XILINX_VITIS not set)')


def _imports():
    np = pytest.importorskip('numpy')
    hls4ml = pytest.importorskip('hls4ml')
    keras = pytest.importorskip('keras')
    return np, hls4ml, keras


def _within_one_code(y, ref):
    return int(np.max(np.abs(np.asarray(y, np.int64) - np.asarray(ref, np.int64)))) <= 1


def _exact(y, ref):
    return bool(np.array_equal(np.asarray(y, np.int64), np.asarray(ref, np.int64)))


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_compile_x86_sim_tanh(tmp_path: Path):
    """
    Plain Keras Dense -> Activation('tanh') -> Dense model, AIE backend + Vitis compile + x86 functional simulation.
    Tests that the activation.horner.v1 family resolves and builds correctly.
    """
    _require_vitis()

    np, hls4ml, keras = _imports()

    # Build the plain Keras model (not QKeras)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(16,)),
            keras.layers.Dense(16, name='dense0'),
            keras.layers.Activation('tanh', name='act_tanh'),
            keras.layers.Dense(16, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')

    # Configure with explicit ap_fixed<16,6> precision for all layers
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )

    # Force precision explicitly for all layers (avoid auto-width-inference ValueError)
    for name in ['dense0', 'act_tanh', 'dense1']:
        cfg['LayerName'][name]['Precision'] = {'result': 'ap_fixed<16,6>'}
    cfg['LayerName']['act_tanh']['fuse_activation'] = False

    # Convert to AIE
    outdir = tmp_path / 'proj_tanh_smoke'
    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name='proj_tanh_smoke',
        batch_size=1,
        **_PART_KW,
    )

    # Compile and run on x86sim
    aie_model.compile()

    # Generate input: one batch, values in [-1, 1]
    rng = np.random.default_rng(SEED)
    x = (rng.random((1, 16), dtype=np.float32) * 2.0) - 1.0

    # Run predictions. The AIE design always emits a fixed row count set by its own tiling
    # (observed 8 here for batch_size=1), independent of the input batch -- test_hls4ml_dense.py's
    # test_aie_compile_x86_sim does the same `[:batch]` slice for the same reason.
    y_aie = aie_model.predict(x, simulator='x86')
    y_aie = y_aie[: x.shape[0]]
    y_ref = model.predict(x, verbose=0)

    # Only check shape, no tolerance on the diff yet
    assert y_aie.shape == y_ref.shape


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_compile_x86_sim_linear(tmp_path: Path):
    """
    Negative control: same Dense -> Activation('linear') -> Dense model.
    Linear activation is contracted out, so this exercises a different path (no activation family node).
    Used to verify that the tanh test is not measuring Dense-only error.
    """
    _require_vitis()

    np, hls4ml, keras = _imports()

    # Build the plain Keras model with linear activation (negative control)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(16,)),
            keras.layers.Dense(16, name='dense0'),
            keras.layers.Activation('linear', name='act_linear'),
            keras.layers.Dense(16, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')

    # Configure with explicit ap_fixed<16,6> precision for all layers
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )

    # Force precision explicitly for all layers
    for name in ['dense0', 'act_linear', 'dense1']:
        cfg['LayerName'][name]['Precision'] = {'result': 'ap_fixed<16,6>'}

    # Convert to AIE
    outdir = tmp_path / 'proj_linear_smoke'
    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name='proj_linear_smoke',
        batch_size=1,
        **_PART_KW,
    )

    # Compile and run on x86sim
    aie_model.compile()

    # Generate input: one batch, values in [-1, 1]
    rng = np.random.default_rng(SEED)
    x = (rng.random((1, 16), dtype=np.float32) * 2.0) - 1.0

    # Run predictions (see tanh test above for the row-count note).
    y_aie = aie_model.predict(x, simulator='x86')
    y_aie = y_aie[: x.shape[0]]
    y_ref = model.predict(x, verbose=0)

    # Only check shape, no tolerance on the diff yet
    assert y_aie.shape == y_ref.shape


@pytest.mark.aie_ir
def test_resolve_rejects_negative_shift_gelu(tmp_path: Path):
    """gelu's residual out_q cap (frac-1 when the tail is live) can land
    BELOW the declared output frac -- at ap_fixed<16,6> (frac=10) this is out_q=9 < 10,
    shift=-1. The family must refuse this at resolve time, not silently produce a wrong out_q.
    """
    np, hls4ml, keras = _imports()

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(16,)),
            keras.layers.Dense(16, name='dense0'),
            keras.layers.Activation('gelu', name='act_gelu'),
            keras.layers.Dense(16, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    for name in ['dense0', 'act_gelu', 'dense1']:
        cfg['LayerName'][name]['Precision'] = {'result': 'ap_fixed<16,6>'}
    cfg['LayerName']['act_gelu']['fuse_activation'] = False

    with pytest.raises(ConfigRefused, match='would need a widen'):
        hls4ml.converters.convert_from_keras_model(
            model,
            hls_config=cfg,
            output_dir=str(tmp_path / 'proj_negshift'),
            backend='aie',
            project_name='proj_negshift',
            batch_size=1,
            **_PART_KW,
        )


@pytest.mark.aie_ir
def test_resolve_rejects_degree_over_cap(tmp_path: Path):
    """An explicit horner_degree beyond the measured accuracy cap is refused by the family's
    validate_config (resolve-level)."""
    from aie4ml.ir import get_backend_context
    from aie4ml.op_impls import get_family_resolver_registry

    np, hls4ml, keras = _imports()

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(16,)),
            keras.layers.Dense(16, name='dense0'),
            keras.layers.Activation('tanh', name='act_tanh'),
            keras.layers.Dense(16, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    for name in ['dense0', 'act_tanh', 'dense1']:
        cfg['LayerName'][name]['Precision'] = {'result': 'ap_fixed<16,6>'}
    cfg['LayerName']['act_tanh']['fuse_activation'] = False

    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(tmp_path / 'proj_capprobe'),
        backend='aie',
        project_name='proj_capprobe',
        batch_size=1,
        **_PART_KW,
    )
    ctx = get_backend_context(aie_model)
    node = next(n for n in ctx.ir.logical.nodes if n.op_type == 'activation')
    in_tensor_name = node.inputs[0].name
    input_contracts = {in_tensor_name: ctx.ir.execution.tensor_contracts[in_tensor_name]}

    resolver = get_family_resolver_registry().get('activation')
    with pytest.raises(ConfigRefused, match='exceeds the measured cap'):
        config, variant = resolver.resolve(node, ctx.device, {'horner_degree': 10}, input_contracts)
        variant.validate_config(node, config, ctx.device)


@pytest.mark.aie_ir
def test_unfused_relu_keeps_the_fused_only_refusal(tmp_path: Path):
    """A relu its producer cannot fuse (here another activation) is refused by name, as without this family."""
    np, hls4ml, keras = _imports()

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(16,)),
            keras.layers.Dense(16, name='dense0'),
            keras.layers.Activation('tanh', name='act_tanh'),
            keras.layers.Activation('relu', name='act_relu'),
            keras.layers.Dense(16, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    for name in ['dense0', 'act_tanh', 'act_relu', 'dense1']:
        cfg['LayerName'][name]['Precision'] = {'result': 'ap_fixed<16,6>'}
    cfg['LayerName']['act_tanh']['fuse_activation'] = False

    with pytest.raises(NotImplementedError, match=r'act_relu_aie: no kernel runs a relu on its own'):
        hls4ml.converters.convert_from_keras_model(
            model,
            hls_config=cfg,
            output_dir=str(tmp_path / 'proj_relu_unfused'),
            backend='aie',
            project_name='proj_relu_unfused',
            batch_size=1,
            **_PART_KW,
        )


def _identity_sandwich(np, keras, act, features=16, *, act_layer=None):
    layer = keras.layers.Activation(act, name='act') if act_layer is None else act_layer
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(features,)),
            keras.layers.Dense(features, name='dense0'),
            layer,
            keras.layers.Dense(features, name='dense1'),
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    for n in ('dense0', 'dense1'):
        model.get_layer(n).set_weights([np.eye(features, dtype=np.float32), np.zeros(features, dtype=np.float32)])
    return model


def _identity_sandwich_predict(
    hls4ml,
    np,
    model,
    outdir,
    project,
    features=16,
    *,
    part=None,
    weight=None,
    simulator='x86',
    act_result='ap_fixed<16,6>',
    act_cfg=None,
    fused=False,
):
    batch = 65536 // (256 * features)
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    results = {'dense0': 'ap_fixed<16,6>', 'act': act_result, 'dense1': act_result}
    if weight is None:
        for name in ['dense0', 'act', 'dense1']:
            cfg['LayerName'][name]['Precision'] = {'result': results[name]}
    else:
        for name in ['dense0', 'dense1']:
            cfg['LayerName'][name]['Precision'] = {
                'result': results[name],
                'weight': weight,
                'bias': 'ap_fixed<16,6>',
            }
        cfg['LayerName']['act']['Precision'] = {'result': results['act']}
    if act_cfg is not None:
        cfg['LayerName']['act'].update(act_cfg)
    if not fused:
        cfg['LayerName']['act']['fuse_activation'] = False
    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name=project,
        batch_size=batch,
        iterations=256,
        **_part_kw(part),
    )
    X = np.arange(-32768, 32768, dtype=np.int16).reshape(256, batch, features)
    if simulator == 'aie':
        aie_model.build(make_target='all')
        y = aie_model.predict(X, simulator='aie', quantize_in=False, dequantize_out=False, aie_profile=False)
    else:
        aie_model.compile()
        y = aie_model.predict(X, simulator='x86', quantize_in=False, dequantize_out=False)
    y = np.asarray(y).reshape(-1).astype(np.int64)
    assert y.size == 65536
    return y


def _identity_linear_check(
    np, hls4ml, keras, outdir, project, features, *, part=None, weight=None, label='', fused=False
):
    codes = np.arange(-32768, 32768, dtype=np.int64)
    model = _identity_sandwich(np, keras, 'linear', features)
    y = _identity_sandwich_predict(hls4ml, np, model, outdir, project, features, part=part, weight=weight, fused=fused)

    n = int(np.count_nonzero(y != codes))
    print(f'{label}F{features} linear: mismatches={n}/65536')
    assert n == 0


def _identity_tanh_check(
    np,
    hls4ml,
    keras,
    outdir,
    project,
    features,
    *,
    part=None,
    weight=None,
    label='',
    simulator='x86',
    fused=False,
):
    codes = np.arange(-32768, 32768, dtype=np.int64)
    fx = np.load(FIXTURES / 'tanh_int16_frac10_horner_d7.npz')
    golden = fx['golden'].astype(np.int64)
    raw = fx['raw'].astype(np.int64)

    model = _identity_sandwich(np, keras, 'tanh', features)
    y = _identity_sandwich_predict(
        hls4ml, np, model, outdir, project, features, part=part, weight=weight, simulator=simulator, fused=fused
    )

    d = y - golden
    n_mismatch = int(np.count_nonzero(d))
    max_delta = int(np.max(np.abs(d)))
    print(f'{label}F{features} tanh: n_mismatch={n_mismatch} max_delta={max_delta}')
    hist = {}
    for v in d[d != 0].tolist():
        hist[int(v)] = hist.get(int(v), 0) + 1
    print(f'{label}F{features} tanh hist: {dict(sorted(hist.items()))}')
    print(f'{label}F{features} negctl: max|y-raw|={int(np.max(np.abs(y - raw)))}')
    print(
        f'{label}F{features} fp64: '
        f'max|y/1024 - tanh(x/1024)|={float(np.max(np.abs(y / 1024.0 - np.tanh(codes / 1024.0))))}'
    )

    assert _exact(y, golden)
    assert not _within_one_code(y, raw)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_linear_control(tmp_path: Path):
    """Identity sandwich with a linear activation must return every int16 code unchanged."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_linear_check(np, hls4ml, keras, tmp_path / 'proj_id_linear_f16', 'proj_id_linear_f16', 16)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_tanh_vs_fixture(tmp_path: Path):
    """Identity sandwich with tanh, judged against the committed fixture (equal to the fixture exactly at frac 10)."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(np, hls4ml, keras, tmp_path / 'proj_id_tanh_f16', 'proj_id_tanh_f16', 16)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_linear_control_f32(tmp_path: Path):
    """32-feature identity sandwich (32-lane kernel on AIE-ML), linear activation.

    Every int16 code comes back unchanged.
    """
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_linear_check(np, hls4ml, keras, tmp_path / 'proj_id_linear_f32', 'proj_id_linear_f32', 32)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_tanh_vs_fixture_f32(tmp_path: Path):
    """32-feature identity sandwich (32-lane kernel on AIE-ML) with tanh, equal to the committed fixture exactly."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(np, hls4ml, keras, tmp_path / 'proj_id_tanh_f32', 'proj_id_tanh_f32', 32)


# sweep -> (Dense0 weight scale, activation input per int16 code c at frac 16)
_INT32_SWEEPS = {'coarse': (1.0, 64), 'fine': (1.0 / 64, 1)}


def _int32_widening_model(np, keras, act, features, scale, *, act_layer=None):
    layer = keras.layers.Activation(act, name='act') if act_layer is None else act_layer
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(features,)),
            keras.layers.Dense(features, name='dense0'),
            layer,
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    model.get_layer('dense0').set_weights(
        [np.eye(features, dtype=np.float32) * scale, np.zeros(features, dtype=np.float32)]
    )
    return model


def _int32_widening_predict(
    hls4ml,
    np,
    model,
    outdir,
    project,
    features,
    *,
    part=None,
    weight='ap_fixed<16,6>',
    simulator='x86',
    act_result='ap_fixed<32,16>',
    act_cfg=None,
    fused=False,
):
    batch = 65536 // (256 * features)
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    cfg['LayerName']['dense0']['Precision'] = {
        'result': 'ap_fixed<32,16>',
        'weight': weight,
        'bias': 'ap_fixed<16,6>',
    }
    cfg['LayerName']['act']['Precision'] = {'result': act_result}
    if act_cfg is not None:
        cfg['LayerName']['act'].update(act_cfg)
    if not fused:
        cfg['LayerName']['act']['fuse_activation'] = False
    aie_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name=project,
        batch_size=batch,
        iterations=256,
        **_part_kw(part),
    )
    X = np.arange(-32768, 32768, dtype=np.int16).reshape(256, batch, features)
    if simulator == 'aie':
        aie_model.build(make_target='all')
        y = aie_model.predict(X, simulator='aie', quantize_in=False, dequantize_out=False, aie_profile=False)
    else:
        aie_model.compile()
        y = aie_model.predict(X, simulator='x86', quantize_in=False, dequantize_out=False)
    y = np.asarray(y).reshape(-1).astype(np.int64)
    assert y.size == 65536
    return y


def _int32_linear_check(
    np, hls4ml, keras, outdir, project, features, sweep, *, part=None, weight='ap_fixed<16,6>', label='', fused=False
):
    scale, mult = _INT32_SWEEPS[sweep]
    codes = np.arange(-32768, 32768, dtype=np.int64)
    x = codes * mult
    model = _int32_widening_model(np, keras, 'linear', features, scale)
    y = _int32_widening_predict(hls4ml, np, model, outdir, project, features, part=part, weight=weight, fused=fused)

    n = int(np.count_nonzero(y != x))
    print(f'{label}I32 F{features} {sweep} linear: mismatches={n}/65536')
    other = codes * (1 if sweep == 'coarse' else 64)
    m = int(np.count_nonzero(y != other))
    print(f'{label}I32 F{features} {sweep} linear negctl: mismatches={m}/65536')
    assert n == 0
    assert m > 0


def _int32_tanh_check(
    np,
    hls4ml,
    keras,
    outdir,
    project,
    features,
    sweep,
    *,
    part=None,
    weight='ap_fixed<16,6>',
    label='',
    simulator='x86',
    fused=False,
):
    scale, mult = _INT32_SWEEPS[sweep]
    codes = np.arange(-32768, 32768, dtype=np.int64)
    x = codes * mult
    fx = np.load(FIXTURES / 'tanh_int32_frac16_horner_d7.npz')
    golden = fx[f'golden_{sweep}'].astype(np.int64)
    raw = fx[f'raw_{sweep}'].astype(np.int64)

    model = _int32_widening_model(np, keras, 'tanh', features, scale)
    y = _int32_widening_predict(
        hls4ml, np, model, outdir, project, features, part=part, weight=weight, simulator=simulator, fused=fused
    )

    d = y - golden
    n_mismatch = int(np.count_nonzero(d))
    max_delta = int(np.max(np.abs(d)))
    print(f'{label}I32 F{features} {sweep} tanh: n_mismatch={n_mismatch} max_delta={max_delta}')
    hist = {}
    for v in d[d != 0].tolist():
        hist[int(v)] = hist.get(int(v), 0) + 1
    print(f'{label}I32 F{features} {sweep} tanh hist: {dict(sorted(hist.items()))}')
    print(f'{label}I32 F{features} {sweep} tanh negctl: max|y-raw|={int(np.max(np.abs(y - raw)))}')
    print(
        f'{label}I32 F{features} {sweep} tanh fp64: '
        f'max|y/65536 - tanh(x/65536)|={float(np.max(np.abs(y / 65536.0 - np.tanh(x / 65536.0))))}'
    )

    assert _exact(y, golden)
    assert not _within_one_code(y, raw)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('sweep', ['coarse', 'fine'])
def test_aie_x86_int32_linear_control(tmp_path: Path, sweep):
    """Int32 widening chain with a linear activation returns the Dense0 output exactly (the sweep's input)."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_i32_linear_{sweep}'
    _int32_linear_check(np, hls4ml, keras, tmp_path / name, name, 16, sweep)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('sweep', ['coarse', 'fine'])
def test_aie_x86_int32_tanh_vs_fixture(tmp_path: Path, sweep):
    """Int32 tanh at 16 lanes, judged against the committed int32 fixture (equal to the fixture exactly at frac 16)."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_i32_tanh_{sweep}'
    _int32_tanh_check(np, hls4ml, keras, tmp_path / name, name, 16, sweep)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_int32_tanh_vs_fixture_f32(tmp_path: Path):
    """Int32 tanh with 32 features (two 16-lane vectors per row), coarse sweep, judged against the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(np, hls4ml, keras, tmp_path / 'proj_i32_tanh_f32', 'proj_i32_tanh_f32', 32, 'coarse')


# AIE (gen1): the platform is named without its release, so any installed Vitis resolves it;
# gen1 Dense pairs int16 data with int8 weights (no int16 x int16 variant).
_AIE1_PART = 'xilinx_vck190_base'
_AIE1_WEIGHT = 'ap_fixed<8,2>'
_AIE1_KW = {'part': _AIE1_PART, 'weight': _AIE1_WEIGHT, 'label': 'AIE1 '}


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_identity_linear_control(tmp_path: Path):
    """AIE (gen1) identity sandwich, 16 lanes at int16, linear activation: every int16 code comes back unchanged."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_linear_check(
        np, hls4ml, keras, tmp_path / 'proj_aie1_id_linear_f16', 'proj_aie1_id_linear_f16', 16, **_AIE1_KW
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_identity_tanh_vs_fixture(tmp_path: Path):
    """AIE (gen1) identity sandwich, 16 lanes at int16, tanh: equal to the committed fixture exactly at frac 10."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(np, hls4ml, keras, tmp_path / 'proj_aie1_id_tanh_f16', 'proj_aie1_id_tanh_f16', 16, **_AIE1_KW)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('sweep', ['coarse', 'fine'])
def test_aie1_x86_int32_linear_control(tmp_path: Path, sweep):
    """AIE (gen1) int32 widening chain, 16 features (two 8-lane vectors per row), linear: returns the Dense0 output."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_aie1_i32_linear_{sweep}'
    _int32_linear_check(np, hls4ml, keras, tmp_path / name, name, 16, sweep, **_AIE1_KW)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize('sweep', ['coarse', 'fine'])
def test_aie1_x86_int32_tanh_vs_fixture(tmp_path: Path, sweep):
    """AIE (gen1) int32 tanh, 16 features (two 8-lane vectors per row), equal to the int32 fixture exactly."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_aie1_i32_tanh_{sweep}'
    _int32_tanh_check(np, hls4ml, keras, tmp_path / name, name, 16, sweep, **_AIE1_KW)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_int32_tanh_vs_fixture_f8(tmp_path: Path):
    """AIE (gen1) int32 tanh with 8 features (8 lanes at int32), coarse sweep, judged against the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(
        np, hls4ml, keras, tmp_path / 'proj_aie1_i32_tanh_f8', 'proj_aie1_i32_tanh_f8', 8, 'coarse', **_AIE1_KW
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_aiesim_identity_tanh_vs_fixture_f32(tmp_path: Path):
    """gen2 (xcve2802) int16 tanh at 32 lanes, judged against the fixture on the AIE simulator."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_sim_id_tanh_f32',
        'proj_sim_id_tanh_f32',
        32,
        label='AIESIM ',
        simulator='aie',
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_aiesim_int32_tanh_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int32 tanh at 16 lanes, coarse sweep, judged against the fixture on the AIE simulator."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_sim_i32_tanh_coarse',
        'proj_sim_i32_tanh_coarse',
        16,
        'coarse',
        label='AIESIM ',
        simulator='aie',
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_aiesim_identity_tanh_vs_fixture(tmp_path: Path):
    """gen1 (xcvc1902) int16 tanh at 16 lanes, judged against the fixture on the AIE simulator."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_aie1_sim_id_tanh_f16',
        'proj_aie1_sim_id_tanh_f16',
        16,
        **{**_AIE1_KW, 'label': 'AIE1 AIESIM '},
        simulator='aie',
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_aiesim_int32_tanh_vs_fixture_f8(tmp_path: Path):
    """gen1 (xcvc1902) int32 tanh at 8 lanes, coarse sweep, judged against the fixture on the AIE simulator."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_aie1_sim_i32_tanh_f8',
        'proj_aie1_sim_i32_tanh_f8',
        8,
        'coarse',
        **{**_AIE1_KW, 'label': 'AIE1 AIESIM '},
        simulator='aie',
    )


# ELU (activation family): helpers and tests


def _params(outdir):
    """ACT_* and VEC_SIZE values from the one parameters.h under outdir that holds the activation family."""
    hits = [p for p in Path(outdir).rglob('parameters.h') if 'ACT_' in p.read_text()]
    assert len(hits) == 1, hits
    return dict(re.findall(r'(ACT_[A-Z_]+|VEC_SIZE)\s*=\s*([-\w]+)', hits[0].read_text()))


def _write_elu_sandwich(
    hls4ml,
    model,
    outdir,
    project,
    *,
    act_result='ap_fixed<16,7>',
    act_cfg=None,
    fused=False,
    part=None,
    dense0_result='ap_fixed<16,6>',
    weight=None,
):
    """Convert the identity sandwich at the default part (no compile). The caller calls write()."""
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,6>', backend='aie'
    )
    if act_result is None:  # the activation's output precision stays unset ('auto')
        results = {'dense0': dense0_result, 'dense1': 'ap_fixed<16,6>'}
    else:
        results = {'dense0': dense0_result, 'act': act_result, 'dense1': act_result}
    for name, result in results.items():
        cfg['LayerName'][name]['Precision'] = {'result': result}
        if weight is not None and name.startswith('dense'):
            cfg['LayerName'][name]['Precision'].update({'weight': weight, 'bias': 'ap_fixed<16,6>'})
    if act_cfg is not None:
        cfg['LayerName']['act'].update(act_cfg)
    if not fused:
        cfg['LayerName']['act']['fuse_activation'] = False
    return hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name=project,
        batch_size=16,
        iterations=256,
        **_part_kw(part),
    )


@pytest.mark.aie_ir
@pytest.mark.parametrize('form', ['ELU', 'Activation'])
def test_elu_lowers_to_the_activation_family(tmp_path: Path, form):
    """Keras ELU() and Activation('elu') both lower to the activation family at alpha 1: degree 7, out_q 9."""
    np, hls4ml, keras = _imports()
    act_layer = keras.layers.ELU(name='act') if form == 'ELU' else keras.layers.Activation('elu', name='act')
    model = _identity_sandwich(np, keras, 'elu', act_layer=act_layer)
    outdir = tmp_path / f'proj_elu_{form.lower()}'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, f'proj_elu_{form.lower()}')
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_FN'] == '5'
    assert p['ACT_DEGREE'] == '7'
    assert p['ACT_OUT_Q'] == '9'
    assert p['ACT_SHIFT'] == '0'


@pytest.mark.aie_ir
def test_elu_alpha_other_than_one_is_refused(tmp_path: Path):
    """ELU with alpha other than 1 is refused at conversion, by name."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'elu', act_layer=keras.layers.ELU(alpha=0.5, name='act'))
    with pytest.raises(NotImplementedError, match=r'act: elu with alpha=0\.5 is not supported'):
        _write_elu_sandwich(hls4ml, model, tmp_path / 'proj_elu_alpha', 'proj_elu_alpha')


@pytest.mark.aie_ir
def test_horner_degree_directive_sets_act_degree(tmp_path: Path):
    """A per-layer horner_degree directive reaches the family: ACT_DEGREE follows it, out_q stays 9."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'elu', act_layer=keras.layers.ELU(name='act'))
    outdir = tmp_path / 'proj_elu_d5'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_elu_d5', act_cfg={'horner_degree': 5})
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_DEGREE'] == '5'
    assert p['ACT_OUT_Q'] == '9'


@pytest.mark.aie_ir
def test_horner_degree_over_cap_from_config_is_refused(tmp_path: Path):
    """A horner_degree from the config beyond the measured cap is refused at conversion."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='horner degree 10 exceeds the measured cap 9'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_deg_cap',
            'proj_deg_cap',
            act_result='ap_fixed<16,6>',
            act_cfg={'horner_degree': 10},
        )


@pytest.mark.aie_ir
def test_horner_degree_must_be_positive(tmp_path: Path):
    """horner_degree 0 is refused by the directive check, before any lowering."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ValueError, match='horner_degree must be a positive integer'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_deg_zero',
            'proj_deg_zero',
            act_result='ap_fixed<16,6>',
            act_cfg={'horner_degree': 0},
        )


def _identity_elu_check(
    np,
    hls4ml,
    keras,
    outdir,
    project,
    features,
    golden_d,
    other_d,
    *,
    part=None,
    weight=None,
    label='',
    act_cfg=None,
    fused=False,
):
    fx = np.load(FIXTURES / 'elu_int16_frac10_horner.npz')
    golden = fx[f'golden_d{golden_d}'].astype(np.int64)
    other = fx[f'golden_d{other_d}'].astype(np.int64)
    model = _identity_sandwich(np, keras, 'elu', features, act_layer=keras.layers.ELU(name='act'))
    y = _identity_sandwich_predict(
        hls4ml,
        np,
        model,
        outdir,
        project,
        features,
        part=part,
        weight=weight,
        act_result='ap_fixed<16,7>',
        act_cfg=act_cfg,
        fused=fused,
    )
    d = y - golden
    print(
        f'{label}F{features} elu d{golden_d}: n_mismatch={int(np.count_nonzero(d))} max_delta={int(np.max(np.abs(d)))}'
    )
    print(f'{label}F{features} negctl d{other_d}: differ={int(np.count_nonzero(y != other))}')
    assert _exact(y, golden)
    assert not _exact(y, other)


def _int32_elu_check(
    np, hls4ml, keras, outdir, project, features, *, part=None, weight='ap_fixed<16,6>', label='', fused=False
):
    scale, _ = _INT32_SWEEPS['coarse']
    fx = np.load(FIXTURES / 'elu_int32_frac16_horner.npz')
    golden = fx['golden_d7'].astype(np.int64)
    other = fx['golden_d5'].astype(np.int64)
    model = _int32_widening_model(np, keras, 'elu', features, scale, act_layer=keras.layers.ELU(name='act'))
    y = _int32_widening_predict(
        hls4ml,
        np,
        model,
        outdir,
        project,
        features,
        part=part,
        weight=weight,
        act_result='ap_fixed<32,17>',
        fused=fused,
    )
    d = y - golden
    print(
        f'{label}I32 F{features} coarse elu d7: n_mismatch={int(np.count_nonzero(d))} '
        f'max_delta={int(np.max(np.abs(d)))}'
    )
    print(f'{label}I32 F{features} coarse negctl d5: differ={int(np.count_nonzero(y != other))}')
    assert _exact(y, golden)
    assert not _exact(y, other)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_elu_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int16 ELU at 32 features, Horner degree 7, exact against the elu fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_elu_check(np, hls4ml, keras, tmp_path / 'proj_id_elu_f32', 'proj_id_elu_f32', 32, 7, 5)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_elu_d5_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int16 ELU at 32 features, Horner degree 5 from the directive, exact vs golden_d5."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_elu_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_id_elu_d5_f32',
        'proj_id_elu_d5_f32',
        32,
        5,
        7,
        act_cfg={'horner_degree': 5},
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_identity_elu_vs_fixture(tmp_path: Path):
    """gen1 (xcvc1902) int16 ELU at 16 features, Horner degree 7, exact against the elu fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_elu_check(
        np, hls4ml, keras, tmp_path / 'proj_aie1_id_elu_f16', 'proj_aie1_id_elu_f16', 16, 7, 5, **_AIE1_KW
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_int32_elu_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int32 ELU at 16 features, frac 16 coarse sweep, Horner degree 7, exact vs the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_elu_check(np, hls4ml, keras, tmp_path / 'proj_i32_elu_f16', 'proj_i32_elu_f16', 16)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_int32_elu_vs_fixture_f8(tmp_path: Path):
    """gen1 (xcvc1902) int32 ELU at 8 features, frac 16 coarse sweep, Horner degree 7, exact vs the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_elu_check(np, hls4ml, keras, tmp_path / 'proj_aie1_i32_elu_f8', 'proj_aie1_i32_elu_f8', 8, **_AIE1_KW)


# A Horner activation fused into the Dense that produces its input (fuse_activation is True by default).
def _fused_dense_params(outdir):
    """The one parameters.h under outdir that enables the fused activation, as its ACT_* values."""
    hits = [p for p in Path(outdir).rglob('parameters.h') if 'USE_ACT = true' in p.read_text()]
    assert len(hits) == 1, hits
    text = hits[0].read_text()
    return text, dict(re.findall(r'(ACT_[A-Z_]+)\s*=\s*([-\w]+)', text))


@pytest.mark.aie_ir
@pytest.mark.parametrize('fused', [True, False])
def test_tanh_fuses_into_the_dense(tmp_path: Path, fused):
    """A tanh after a Dense is one Dense kernel with the Horner epilogue when fused, else a standalone activation."""
    from aie4ml.ir import get_backend_context

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / f'proj_fuse_tanh_{fused}'
    aie_model = _write_elu_sandwich(
        hls4ml, model, outdir, f'proj_fuse_tanh_{fused}', act_result='ap_fixed<16,6>', fused=fused
    )
    acts = [n for n in get_backend_context(aie_model).ir.logical.nodes if n.op_type == 'activation']
    aie_model.write()
    if fused:
        assert acts == []
        text, vals = _fused_dense_params(outdir)
        assert text.count('USE_ACT = true') == 1
        assert vals['ACT_FN'] == '2'
        assert vals['ACT_SHIFT'] == '4'
    else:
        assert len(acts) == 1
        assert not any('USE_ACT = true' in p.read_text() for p in Path(outdir).rglob('parameters.h'))


@pytest.mark.aie_ir
def test_fuse_activation_must_be_bool(tmp_path: Path):
    """A fuse_activation that is not True or False is refused at conversion, by name."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ValueError, match='fuse_activation must be True or False'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_fuse_bool',
            'proj_fuse_bool',
            act_result='ap_fixed<16,6>',
            act_cfg={'fuse_activation': 'yes'},
            fused=True,
        )


@pytest.mark.aie_ir
def test_fused_degree_over_cap_is_refused(tmp_path: Path):
    """A horner_degree beyond the measured cap is refused for a fused activation too, at the Dense."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='horner degree 10 exceeds the measured cap 9'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_fused_deg_cap',
            'proj_fused_deg_cap',
            act_result='ap_fixed<16,6>',
            act_cfg={'horner_degree': 10},
            fused=True,
        )


@pytest.mark.aie_ir
def test_fused_elu_carries_its_degree(tmp_path: Path):
    """A fused ELU: no activation node; the Dense carries the Horner epilogue at the directive's degree, out_q 9."""
    from aie4ml.ir import get_backend_context

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'elu', act_layer=keras.layers.ELU(name='act'))
    outdir = tmp_path / 'proj_fused_elu_d5'
    aie_model = _write_elu_sandwich(
        hls4ml, model, outdir, 'proj_fused_elu_d5', act_cfg={'horner_degree': 5}, fused=True
    )
    acts = [n for n in get_backend_context(aie_model).ir.logical.nodes if n.op_type == 'activation']
    aie_model.write()
    assert acts == []
    _, vals = _fused_dense_params(outdir)
    assert vals['ACT_FN'] == '5'
    assert vals['ACT_DEGREE'] == '5'
    assert vals['ACT_OUT_Q'] == '9'
    assert vals['ACT_SHIFT'] == '0'


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_tanh_fused_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int16 tanh fused into the Dense, 32 features, exact against the committed fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(
        np, hls4ml, keras, tmp_path / 'proj_fused_tanh_f32', 'proj_fused_tanh_f32', 32, label='FUSED ', fused=True
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_identity_tanh_fused_vs_fixture(tmp_path: Path):
    """gen1 (xcvc1902) int16 tanh fused into the Dense, 16 features, exact against the committed fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_aie1_fused_tanh_f16',
        'proj_aie1_fused_tanh_f16',
        16,
        fused=True,
        **{**_AIE1_KW, 'label': 'AIE1 FUSED '},
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_int32_tanh_fused_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int32 tanh fused into the Dense, 16 features, coarse sweep, exact against the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_fused_i32_tanh_f16',
        'proj_fused_i32_tanh_f16',
        16,
        'coarse',
        label='FUSED ',
        fused=True,
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_int32_tanh_fused_vs_fixture_f8(tmp_path: Path):
    """gen1 (xcvc1902) int32 tanh fused into the Dense, 8 features, coarse sweep, exact against the fixture."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _int32_tanh_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_aie1_fused_i32_tanh_f8',
        'proj_aie1_fused_i32_tanh_f8',
        8,
        'coarse',
        fused=True,
        **{**_AIE1_KW, 'label': 'AIE1 FUSED '},
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_identity_elu_d5_fused_vs_fixture(tmp_path: Path):
    """gen2 (xcve2802) int16 ELU fused at Horner degree 5 from the directive, 32 features, exact against golden_d5."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _identity_elu_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_fused_elu_d5_f32',
        'proj_fused_elu_d5_f32',
        32,
        5,
        7,
        act_cfg={'horner_degree': 5},
        label='FUSED ',
        fused=True,
    )


# AIE-MLv2 (xc2ve3858): the same part string tests/ops/test_dense_vector.py uses for its MLv2 cases.
_MLV2_PART = 'xc2ve3858-ssva2112-2mp-e-s'


@pytest.mark.aie_ir
def test_activation_on_aie_mlv2_is_refused_fused(tmp_path: Path):
    """A fused Horner activation is refused on AIE-MLv2 (the Act:: headers define AIE and AIE-ML only)."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='runs on AIE and AIE-ML only'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_mlv2_fused',
            'proj_mlv2_fused',
            act_result='ap_fixed<16,6>',
            fused=True,
            part=_MLV2_PART,
        ).write()


@pytest.mark.aie_ir
def test_activation_on_aie_mlv2_is_refused_unfused(tmp_path: Path):
    """A standalone Horner activation is refused on AIE-MLv2 too (the activation family matches AIE and AIE-ML only)."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(Exception, match=r'act_aie resolves in no design') as info:
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_mlv2_unfused',
            'proj_mlv2_unfused',
            act_result='ap_fixed<16,6>',
            fused=False,
            part=_MLV2_PART,
        ).write()
    print(f'MLV2 UNFUSED refusal: {type(info.value).__name__}: {str(info.value)[:200]}')


@pytest.mark.aie_ir
def test_odd_form_low_frac_is_refused(tmp_path: Path):
    """A tanh input at frac 4 (below the odd-form minimum 5) is refused at conversion."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='below the odd-form minimum frac 5'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_odd_low',
            'proj_odd_low',
            dense0_result='ap_fixed<16,12>',
            act_result='ap_fixed<16,2>',
        )


@pytest.mark.aie_ir
def test_odd_form_min_frac_resolves(tmp_path: Path):
    """Positive twin: a tanh input at the minimum frac 5 converts and writes."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_odd_min'
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        'proj_odd_min',
        dense0_result='ap_fixed<16,11>',
        act_result='ap_fixed<16,2>',
    )
    aie_model.write()


@pytest.mark.aie_ir
def test_degree_above_table_is_refused(tmp_path: Path):
    """A tanh horner_degree of 14, above the coefficient table and the cap, is a ConfigRefused."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='horner degree 14 exceeds the measured cap 9'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_deg_table',
            'proj_deg_table',
            act_result='ap_fixed<16,6>',
            act_cfg={'horner_degree': 14},
        )


@pytest.mark.aie_ir
@pytest.mark.skip(
    reason='NotImplementedError: dense1_aie: unsupported int8 x int16 precision mix; '
    'its accumulator output shift may be negative, which the current kernels do not support.'
)
def test_int8_input_is_refused_by_format(tmp_path: Path):
    """An int8 activation input is refused by format, naming the supported formats."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match="activation input format 'int8' is not supported"):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_int8',
            'proj_int8',
            dense0_result='ap_fixed<8,3>',
            act_result='ap_fixed<8,3>',
        )


@pytest.mark.aie_ir
def test_odd_form_low_frac_is_refused_fused(tmp_path: Path):
    """The odd-form refusal also holds when tanh is fused into the Dense."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='below the odd-form minimum frac 5'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_odd_low_fused',
            'proj_odd_low_fused',
            dense0_result='ap_fixed<16,12>',
            act_result='ap_fixed<16,2>',
            fused=True,
        )


@pytest.mark.aie_ir
def test_degree_above_table_is_refused_fused(tmp_path: Path):
    """A tanh horner_degree of 14 is refused when tanh is fused into the Dense."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='horner degree 14 exceeds the measured cap 9'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_deg_table_fused',
            'proj_deg_table_fused',
            act_result='ap_fixed<16,6>',
            act_cfg={'horner_degree': 14},
            fused=True,
        )


@pytest.mark.aie_ir
def test_auto_precision_tanh_default(tmp_path: Path, caplog):
    """An activation left at 'auto' output precision takes the precision its Horner kernel produces: tanh at int16
    frac 10, degree 7 gives out_q 14, ap_fixed<16,2>, shift 0, and the pass logs it once."""
    import logging

    from aie4ml.op_impls.families.activation.precision_model import out_q_for

    assert out_q_for('tanh', 'int16', 10, 7) == 14
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_auto_tanh'
    caplog.set_level(logging.INFO, logger='aie4ml.passes.activation_precision')
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_auto_tanh', act_result=None)
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_OUT_Q'] == '14'
    assert p['ACT_SHIFT'] == '0'
    hits = [
        r for r in caplog.records if 'output precision set to ap_fixed<16,2> (out_q 14, degree 7)' in r.getMessage()
    ]
    assert len(hits) == 1, [r.getMessage() for r in caplog.records]


@pytest.mark.aie_ir
def test_auto_precision_gelu_resolves(tmp_path: Path):
    """gelu at int16 frac 10 (refused today) resolves under 'auto': out_q 9, shift 0."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'gelu')
    outdir = tmp_path / 'proj_auto_gelu'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_auto_gelu', act_result=None)
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_OUT_Q'] == '9'
    assert p['ACT_SHIFT'] == '0'


@pytest.mark.aie_ir
def test_pinned_gelu_default_precision_is_refused(tmp_path: Path):
    """act_precision 'pinned' keeps the unset precision as written, so the widen refusal fires."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'gelu')
    with pytest.raises(ConfigRefused, match='would need a widen'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_pinned_gelu',
            'proj_pinned_gelu',
            act_result=None,
            act_cfg={'act_precision': 'pinned'},
        )


@pytest.mark.aie_ir
def test_user_precision_is_kept(tmp_path: Path):
    """A user-set activation precision is kept: ap_fixed<16,4> (frac 12) stays. The kernel's out_q is still 14 for
    tanh, so the shift that brings it to frac 12 is 2 and the IR output keeps frac 12."""
    from aie4ml.ir import get_backend_context

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_user_prec'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_user_prec', act_result='ap_fixed<16,4>')
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_OUT_Q'] == '14'
    assert p['ACT_SHIFT'] == '2'
    nodes = {n.name: n for n in get_backend_context(aie_model).ir.logical.nodes}
    assert nodes['act_aie'].outputs[0].precision.frac == 12


@pytest.mark.aie_ir
def test_auto_directive_overrides_user_precision(tmp_path: Path):
    """act_precision 'auto' replaces a user-set precision with the Horner-derived one (out_q 14, shift 0)."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_auto_over'
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        'proj_auto_over',
        act_result='ap_fixed<16,4>',
        act_cfg={'act_precision': 'auto'},
    )
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_OUT_Q'] == '14'
    assert p['ACT_SHIFT'] == '0'


@pytest.mark.aie_ir
def test_auto_precision_follows_horner_degree(tmp_path: Path):
    """The derived out_q follows the degree in use: elu at degree 5 gives the precision model's out_q for degree 5."""
    from aie4ml.op_impls.families.activation.precision_model import out_q_for

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'elu')
    outdir = tmp_path / 'proj_auto_deg'
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        'proj_auto_deg',
        act_result=None,
        act_cfg={'horner_degree': 5},
    )
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_DEGREE'] == '5'
    assert p['ACT_OUT_Q'] == str(out_q_for('elu', 'int16', 10, 5))


@pytest.mark.aie_ir
def test_auto_precision_fused(tmp_path: Path):
    """Fused into the Dense, the activation node is gone and the Dense's output carries the derived frac 14."""
    from aie4ml.ir import get_backend_context

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_auto_fused'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_auto_fused', act_result=None, fused=True)
    aie_model.write()
    nodes = {n.name: n for n in get_backend_context(aie_model).ir.logical.nodes}
    assert not [n for n in nodes.values() if n.op_type == 'activation']
    assert nodes['dense0_aie'].outputs[0].precision.frac == 14


@pytest.mark.aie_ir
def test_auto_precision_reaches_the_consumer(tmp_path: Path):
    """Standalone, the activation's output carries frac 14 and is the input the next Dense reads."""
    from aie4ml.ir import get_backend_context

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_auto_consumer'
    aie_model = _write_elu_sandwich(hls4ml, model, outdir, 'proj_auto_consumer', act_result=None)
    aie_model.write()
    nodes = {n.name: n for n in get_backend_context(aie_model).ir.logical.nodes}
    act_out = nodes['act_aie'].outputs[0]
    assert act_out.precision.frac == 14
    assert act_out.name in [t.name for t in nodes['dense1_aie'].inputs]


@pytest.mark.aie_ir
def test_act_precision_invalid_value(tmp_path: Path):
    """act_precision takes only 'auto' or 'pinned'; anything else is refused at conversion."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ValueError, match="act_precision must be 'auto' or 'pinned'"):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_act_invalid',
            'proj_act_invalid',
            act_result=None,
            act_cfg={'act_precision': 'fixed'},
        )


@pytest.mark.aie_ir
def test_auto_precision_skips_low_odd_frac(tmp_path: Path):
    """The pass skips a tanh input below the odd-form minimum frac 5; the odd-form guard then refuses it by name."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='below the odd-form minimum frac 5'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_auto_low',
            'proj_auto_low',
            act_result=None,
            dense0_result='ap_fixed<16,12>',
        )


# method 'lut' (activation.lut.v1, AIE-ML): a table kernel whose two tables are class parameters


def _lut_tables(outdir):
    """The two lut arrays (LUT_AB, LUT_CD) of the one parameters.h under outdir that holds the activation family."""
    hits = [p for p in Path(outdir).rglob('parameters.h') if 'ACT_' in p.read_text()]
    assert len(hits) == 1, hits
    text = hits[0].read_text()
    arrays = []
    for name in ('LUT_AB', 'LUT_CD'):
        body = re.search(rf'{name}\[[^]]*\] = \{{([^}}]*)\}}', text).group(1)
        arrays.append([int(v) for v in body.split(',') if v.strip()])
    return arrays


@pytest.mark.aie_ir
def test_lut_method_params_tanh(tmp_path: Path):
    """method 'lut' on tanh int16 frac 10: activation.lut.v1 with 4096 entries, out_q 14, shift 0, stack in bank 0,
    and both tables equal to the lut_model layout of that table."""
    from aie4ml.op_impls.families.activation import lut_model as lm

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_lut_tanh'
    aie_model = _write_elu_sandwich(
        hls4ml, model, outdir, 'proj_lut_tanh', act_result='ap_fixed<16,2>', act_cfg={'method': 'lut'}
    )
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_METHOD'] == '0'
    assert p['ACT_LUT_SIZE'] == '4096'
    assert p['VEC_SIZE'] == '16'
    assert p['ACT_OUT_Q'] == '14'
    assert p['ACT_SHIFT'] == '0'
    assert p['ACT_LUT_STACK_BANK'] == '0'
    expected = lm.layout(lm.make_table('tanh', 'int16', 10, 4096), 'int16', 128)[0]
    ab, cd = _lut_tables(outdir)
    assert len(ab) == len(cd) == 8192
    assert ab == [int(v) for v in expected]
    assert cd == [int(v) for v in expected]


@pytest.mark.aie_ir
def test_lut_size_directive(tmp_path: Path):
    """lut_size 1024 sets the table size the kernel reads."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_lut_1024'
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        'proj_lut_1024',
        act_result='ap_fixed<16,2>',
        act_cfg={'method': 'lut', 'lut_size': 1024},
    )
    aie_model.write()
    assert _params(outdir)['ACT_LUT_SIZE'] == '1024'


@pytest.mark.aie_ir
def test_lut_size_over_cap_is_refused(tmp_path: Path):
    """A lut_size beyond the bank cap (4096 entries for tanh int16 on AIE-ML) is refused at conversion."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='at most 4096'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_lut_over',
            'proj_lut_over',
            act_result='ap_fixed<16,2>',
            act_cfg={'method': 'lut', 'lut_size': 8192},
        ).write()


@pytest.mark.aie_ir
def test_lut_size_below_min_is_refused(tmp_path: Path):
    """A lut_size below one vector lookup fetch (16 entries for tanh int16) is refused at conversion."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match='at least 16'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_lut_below',
            'proj_lut_below',
            act_result='ap_fixed<16,2>',
            act_cfg={'method': 'lut', 'lut_size': 8},
        ).write()


@pytest.mark.aie_ir
def test_lut_size_not_power_of_two(tmp_path: Path):
    """lut_size must be a positive power of two."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ValueError, match='positive power of two'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_lut_npot',
            'proj_lut_npot',
            act_result='ap_fixed<16,2>',
            act_cfg={'method': 'lut', 'lut_size': 1000},
        ).write()


@pytest.mark.aie_ir
def test_lut_method_invalid(tmp_path: Path):
    """method takes 'horner' or 'lut' only."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ValueError, match="method must be 'horner' or 'lut'"):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_lut_spline',
            'proj_lut_spline',
            act_result='ap_fixed<16,2>',
            act_cfg={'method': 'spline'},
        ).write()


@pytest.mark.aie_ir
@pytest.mark.parametrize('size', [None, 1024])
def test_lut_method_params_tanh_aie1(tmp_path: Path, size):
    """method 'lut' on gen1 (AIE, xcvc1902): activation.lut_gather.v1 writes one LUT_TAB array (no LUT_AB/LUT_CD),
    with the stack in bank 1; the table equals the lut_model layout of the default (4096) or the pinned size."""
    from aie4ml.op_impls.families.activation import lut_model as lm

    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    project = f'proj_lut_tanh_aie1_{size or "def"}'
    outdir = tmp_path / project
    act_cfg = {'method': 'lut'}
    if size is not None:
        act_cfg['lut_size'] = size
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        project,
        act_result='ap_fixed<16,2>',
        act_cfg=act_cfg,
        part=_AIE1_PART,
        weight=_AIE1_WEIGHT,
    )
    aie_model.write()
    n = size or 4096
    p = _params(outdir)
    assert p['ACT_METHOD'] == '0'
    assert p['ACT_LUT_SIZE'] == str(n)
    assert p['VEC_SIZE'] == '16'
    assert p['ACT_OUT_Q'] == '14'
    assert p['ACT_SHIFT'] == '0'
    assert p['ACT_LUT_STACK_BANK'] == '1'
    hits = [q for q in Path(outdir).rglob('parameters.h') if 'ACT_' in q.read_text()]
    text = hits[0].read_text()
    assert 'LUT_AB' not in text
    body = re.search(r'LUT_TAB\[[^]]*\] = \{([^}]*)\}', text).group(1)
    got = [int(v) for v in body.split(',') if v.strip()]
    expected = lm.layout(lm.make_table('tanh', 'int16', 10, n), 'int16', None)[0]
    assert len(got) == n
    assert got == [int(v) for v in expected]


@pytest.mark.aie_ir
def test_lut_pinned_other_frac_is_refused(tmp_path: Path):
    """A pinned output other than the table frac (tanh int16 entries are frac 14) is refused, naming that frac."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    with pytest.raises(ConfigRefused, match=r'ap_fixed<16,2> \(frac 14\)'):
        _write_elu_sandwich(
            hls4ml,
            model,
            tmp_path / 'proj_lut_pinned',
            'proj_lut_pinned',
            act_result='ap_fixed<16,6>',
            act_cfg={'method': 'lut'},
        ).write()


@pytest.mark.aie_ir
@pytest.mark.parametrize('fn,q', [('tanh', 14), ('gelu', 10)])
def test_lut_auto_precision(tmp_path: Path, fn, q):
    """An 'auto' output takes the table's frac: tanh int16 at frac 14 (entries), gelu at its input frac 10."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, fn)
    outdir = tmp_path / f'proj_lut_auto_{fn}'
    aie_model = _write_elu_sandwich(
        hls4ml, model, outdir, f'proj_lut_auto_{fn}', act_result=None, act_cfg={'method': 'lut'}
    )
    aie_model.write()
    p = _params(outdir)
    assert p['ACT_OUT_Q'] == str(q)
    assert p['ACT_METHOD'] == '0'


@pytest.mark.aie_ir
def test_lut_is_not_fused(tmp_path: Path):
    """A lut activation after a Dense stays a standalone table kernel even when fusion is allowed."""
    np, hls4ml, keras = _imports()
    model = _identity_sandwich(np, keras, 'tanh')
    outdir = tmp_path / 'proj_lut_fused'
    aie_model = _write_elu_sandwich(
        hls4ml,
        model,
        outdir,
        'proj_lut_fused',
        act_result='ap_fixed<16,2>',
        act_cfg={'method': 'lut'},
        fused=True,
    )
    aie_model.write()
    assert _params(outdir)['ACT_LUT_SIZE'] == '4096'


def _lut_identity_check(
    np,
    hls4ml,
    keras,
    outdir,
    project,
    fn,
    act_result,
    *,
    label='',
    simulator='x86',
    part=None,
    weight=None,
    bank=(16384, 128),
):
    """Identity sandwich with a lut activation, against lut_model.model at the default size (exact), with a control
    at half that size that must differ."""
    from aie4ml.op_impls.families.activation import lut_model as lm

    codes = np.arange(-32768, 32768, dtype=np.int64)
    model = _identity_sandwich(np, keras, fn)
    y = _identity_sandwich_predict(
        hls4ml,
        np,
        model,
        outdir,
        project,
        16,
        part=part,
        weight=weight,
        simulator=simulator,
        act_result=act_result,
        act_cfg={'method': 'lut'},
    )
    size = lm.default_size(fn, 'int16', 10, *bank)
    golden = lm.model(fn, 'int16', 10, size, codes)
    neg = lm.model(fn, 'int16', 10, size // 2, codes)
    n_mismatch = int(np.count_nonzero(y != golden))
    max_delta = int(np.max(np.abs(y - golden)))
    negctl = int(np.count_nonzero(y != neg))
    print(f'{label}LUT {fn} int16 s{size}: n_mismatch={n_mismatch} max_delta={max_delta} negctl_mismatch={negctl}')
    assert _exact(y, golden)
    assert negctl > 0


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize(
    'fn,act_result',
    [('tanh', 'ap_fixed<16,2>'), ('sigmoid', 'ap_fixed<16,2>'), ('gelu', 'ap_fixed<16,6>'), ('elu', 'ap_fixed<16,6>')],
)
def test_aie_x86_lut_identity(tmp_path: Path, fn, act_result):
    """The lut kernel on x86sim is bit-exact to lut_model at int16 frac 10, every table function."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_lut_id_{fn}'
    _lut_identity_check(np, hls4ml, keras, tmp_path / name, name, fn, act_result)


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_x86_lut_int32_tanh(tmp_path: Path):
    """The int32 lut kernel (tanh at frac 16) on x86sim is bit-exact to lut_model."""
    from aie4ml.op_impls.families.activation import lut_model as lm

    _require_vitis()
    np, hls4ml, keras = _imports()
    x = np.arange(-32768, 32768, dtype=np.int64) * 64
    model = _int32_widening_model(np, keras, 'tanh', 16, 1.0)
    y = _int32_widening_predict(
        hls4ml,
        np,
        model,
        tmp_path / 'proj_lut_i32_tanh',
        'proj_lut_i32_tanh',
        16,
        act_result='ap_fixed<32,2>',
        act_cfg={'method': 'lut'},
    )
    golden = lm.model('tanh', 'int32', 16, 2048, x)
    neg = lm.model('tanh', 'int32', 16, 1024, x)
    n_mismatch = int(np.count_nonzero(y != golden))
    max_delta = int(np.max(np.abs(y - golden)))
    negctl = int(np.count_nonzero(y != neg))
    print(f'LUT tanh int32 s2048: n_mismatch={n_mismatch} max_delta={max_delta} negctl_mismatch={negctl}')
    assert _exact(y, golden)
    assert negctl > 0


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie_aiesim_lut_identity_tanh(tmp_path: Path):
    """The lut kernel on the AIE-ML simulator is bit-exact to lut_model at tanh int16 frac 10."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _lut_identity_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_lut_sim_tanh',
        'proj_lut_sim_tanh',
        'tanh',
        'ap_fixed<16,2>',
        label='AIESIM ',
        simulator='aie',
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
@pytest.mark.parametrize(
    'fn,act_result',
    [('tanh', 'ap_fixed<16,2>'), ('sigmoid', 'ap_fixed<16,2>'), ('gelu', 'ap_fixed<16,6>'), ('elu', 'ap_fixed<16,6>')],
)
def test_aie1_x86_lut_identity(tmp_path: Path, fn, act_result):
    """The gen1 gather kernel on x86sim is bit-exact to lut_model at int16 frac 10, every table function."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    name = f'proj_aie1_lut_id_{fn}'
    _lut_identity_check(
        np,
        hls4ml,
        keras,
        tmp_path / name,
        name,
        fn,
        act_result,
        part=_AIE1_PART,
        weight=_AIE1_WEIGHT,
        bank=(8192, None),
        label='AIE1 ',
    )


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_x86_lut_int32_tanh(tmp_path: Path):
    """The gen1 int32 gather kernel (tanh at frac 16) on x86sim is bit-exact to lut_model."""
    from aie4ml.op_impls.families.activation import lut_model as lm

    _require_vitis()
    np, hls4ml, keras = _imports()
    x = np.arange(-32768, 32768, dtype=np.int64) * 64
    model = _int32_widening_model(np, keras, 'tanh', 16, 1.0)
    y = _int32_widening_predict(
        hls4ml,
        np,
        model,
        tmp_path / 'proj_aie1_lut_i32_tanh',
        'proj_aie1_lut_i32_tanh',
        16,
        part=_AIE1_PART,
        weight=_AIE1_WEIGHT,
        act_result='ap_fixed<32,2>',
        act_cfg={'method': 'lut'},
    )
    size = lm.default_size('tanh', 'int32', 16, 8192, None)
    golden = lm.model('tanh', 'int32', 16, size, x)
    neg = lm.model('tanh', 'int32', 16, size // 2, x)
    n_mismatch = int(np.count_nonzero(y != golden))
    max_delta = int(np.max(np.abs(y - golden)))
    negctl = int(np.count_nonzero(y != neg))
    print(f'AIE1 LUT tanh int32 s{size}: n_mismatch={n_mismatch} max_delta={max_delta} negctl_mismatch={negctl}')
    assert _exact(y, golden)
    assert negctl > 0


@pytest.mark.aie_ir
@pytest.mark.requires_vitis
def test_aie1_aiesim_lut_identity_tanh(tmp_path: Path):
    """The gen1 gather kernel on the AIE simulator is bit-exact to lut_model at tanh int16 frac 10."""
    _require_vitis()
    np, hls4ml, keras = _imports()
    _lut_identity_check(
        np,
        hls4ml,
        keras,
        tmp_path / 'proj_aie1_lut_sim_tanh',
        'proj_aie1_lut_sim_tanh',
        'tanh',
        'ap_fixed<16,2>',
        label='AIE1 AIESIM ',
        simulator='aie',
        part=_AIE1_PART,
        weight=_AIE1_WEIGHT,
        bank=(8192, None),
    )
