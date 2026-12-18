# %% [markdown]
# # AIE4ML tutorial 4: activation functions (LUT and Horner) in an 8-layer Dense network
#
# A TensorFlow/Keras model of 8 Dense layers, each followed by a different (activation, method) pair, converted
# with aie4ml and run on the x86 or AI Engine simulator in four datatypes:
#
# | | int8 | int16 | float32 | bfloat16 |
# |---|---|---|---|---|
# | AIE, gen1 (xcvc1902, `xilinx_vck190_base`) | yes | yes | yes | no bfloat16 vector type |
# | AIE-ML, gen2 (xcve2802, `xilinx_vek280_base`) | yes | yes | no native float32 | yes |
#
# The four functions the activation family implements are tanh, sigmoid, gelu and elu; each has two methods:
# a lookup table (`method='lut'`, one table read per value, a residual add for the folded functions) or a Horner
# polynomial (`method='horner'`, `horner_degree` multiply-adds per value, no table memory). The 8 layers are the 8
# (function, method) pairs, ordered so that no two neighbours share a function or a method.
#
# Integer variants go through the hls4ml frontend (Keras model + hls4ml config); float variants go through the ONNX
# frontend (aie4ml's float path), with an ONNX graph written from the trained weights, so the same model runs in
# every datatype. The script is also a module: `test/aie4ml_matrix.py` (tier TUT) imports it and checks every variant
# bit-exact against a layer-by-layer oracle.
#
# Run: `python tutorial_4_activations.py --gen 2 --dtype int8 --sim x86` (see `--help`).

# %%
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# the tutorials/ directory: next to this file, or the notebook's working directory
HERE = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
WEIGHTS = HERE / 'tutorial_4_weights.npz'
PARTS = {1: 'xilinx_vck190_base', 2: 'xilinx_vek280_base'}
GEN_NAME = {1: 'gen1 AIE (xcvc1902)', 2: 'gen2 AIE-ML (xcve2802)'}
DTYPES = {1: ('int8', 'int16', 'float32'), 2: ('int8', 'int16', 'bfloat16')}
WIDTH = 32  # every layer is 32 -> 32
ROWS = 8  # samples per graph call (aie4ml batch_size)

# (activation, method) per layer: every pair once, neighbours never share a function or a method
LAYERS = [
    ('tanh', 'lut'),
    ('sigmoid', 'horner'),
    ('gelu', 'lut'),
    ('elu', 'horner'),
    ('tanh', 'horner'),
    ('sigmoid', 'lut'),
    ('gelu', 'horner'),
    ('elu', 'lut'),
]

# %% [markdown]
# ## 1. The model and its training data
#
# The network is trained in float Keras on a small synthetic regression: the targets come from a fixed random
# "teacher" network, so each activation sees the input range a trained network gives it instead of the saturated
# range random weights would. The trained weights are saved next to this file; every later run converts the same
# model.


def make_data(n, seed=0):
    """Inputs uniform in [-1, 1); targets from a fixed 2-layer teacher, scaled to roughly [-1, 1]."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, WIDTH)).astype(np.float32)
    t = np.random.default_rng(1234)
    w1 = t.normal(0, 1 / np.sqrt(WIDTH), (WIDTH, 64)).astype(np.float32)
    w2 = t.normal(0, 1 / np.sqrt(64), (64, WIDTH)).astype(np.float32)
    y = np.tanh(x @ w1 * 2.0) @ w2
    return x, (y / np.abs(y).max()).astype(np.float32)


def build_model():
    import keras

    layers = [keras.layers.Input(shape=(WIDTH,), name='x')]
    for i, (fn, _method) in enumerate(LAYERS):
        layers.append(keras.layers.Dense(WIDTH, name=f'dense{i}'))
        layers.append(keras.layers.Activation(fn, name=f'act{i}'))
    return keras.Sequential(layers, name='act_tutorial')


def train_or_load(model, epochs=40, verbose=0):
    """Load the saved weights, or train (about 20 s on a CPU) and save them."""
    if WEIGHTS.exists():
        z = np.load(WEIGHTS)
        for i in range(len(LAYERS)):
            model.get_layer(f'dense{i}').set_weights([z[f'w{i}'], z[f'b{i}']])
        return model
    import keras

    keras.utils.set_random_seed(7)
    x, y = make_data(8192)
    model.compile(optimizer=keras.optimizers.Adam(2e-3), loss='mse')
    model.fit(x, y, batch_size=64, epochs=epochs, verbose=verbose)
    np.savez(
        WEIGHTS,
        **{f'w{i}': model.get_layer(f'dense{i}').get_weights()[0] for i in range(len(LAYERS))},
        **{f'b{i}': model.get_layer(f'dense{i}').get_weights()[1] for i in range(len(LAYERS))},
    )
    return model


def pre_activation_ranges(model, x):
    """max |Dense output| per layer on calibration data: what the integer Dense result precision must hold."""
    import keras

    outs = [model.get_layer(f'dense{i}').output for i in range(len(LAYERS))]
    probe = keras.Model(model.inputs, outs)
    return [float(np.abs(h).max()) for h in probe.predict(x, verbose=0)]


# %% [markdown]
# ## 2. Integer variants: Keras + hls4ml config
#
# Each Dense gets a result precision wide enough for its pre-activation range (from calibration data) and the
# weight precision aie4ml's Dense variants have for that data width. Each activation gets `Precision: result:
# 'auto'`: aie4ml then places the Dense output (the activation's input) at the fractional width the activation's
# method works best at, and the activation output at the method's own output precision -- the "frac rule": an
# activation never reads a tensor finer than its range needs. `method`, `lut_size`, `horner_degree` and
# `fuse_activation` are per-layer directives; the defaults are used unless `overrides` says otherwise.

INT_WEIGHT = {
    ('int8', 1): 'ap_fixed<8,2>',
    ('int8', 2): 'ap_fixed<8,2>',
    ('int16', 1): 'ap_fixed<8,2>',
    ('int16', 2): 'ap_fixed<16,6>',
}
INT_BIAS = 'ap_fixed<16,6>'
INT_INPUT_FRAC = {'int8': 6, 'int16': 14}  # inputs are in [-1, 1): two integer bits


def hls4ml_config(model, dtype, gen, ranges, overrides=None):
    import hls4ml

    W = {'int8': 8, 'int16': 16}[dtype]
    f0 = INT_INPUT_FRAC[dtype]
    cfg = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision=f'ap_fixed<{W},{W - f0}>', backend='aie'
    )
    L = cfg['LayerName']
    for i, (fn, method) in enumerate(LAYERS):
        int_bits = max(2, int(np.ceil(np.log2(ranges[i] + 1e-9))) + 2)  # sign + magnitude + one bit of headroom
        L[f'dense{i}']['Precision'] = {
            'result': f'ap_fixed<{W},{int_bits}>',
            'weight': INT_WEIGHT[(dtype, gen)],
            'bias': INT_BIAS,
        }
        a = L[f'act{i}']
        a['Precision'] = {'result': 'auto'}
        a['method'] = method
        a['fuse_activation'] = False
        for k, v in (overrides or {}).get(i, {}).items():
            a[k] = v
    return cfg


def to_codes(x, dtype):
    """Float inputs -> the integer codes of ap_fixed<W, W - f0> (what the AIE graph reads)."""
    W = {'int8': 8, 'int16': 16}[dtype]
    f0 = INT_INPUT_FRAC[dtype]
    q = np.clip(np.round(x * 2.0**f0), -(2 ** (W - 1)), 2 ** (W - 1) - 1)
    return q.astype(np.int8 if dtype == 'int8' else np.int16)


def convert_int(model, cfg, gen, outdir, iters):
    import hls4ml

    return hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=cfg,
        output_dir=str(outdir),
        backend='aie',
        project_name='p',
        batch_size=ROWS,
        iterations=iters,
        part=PARTS[gen],
    )


# %% [markdown]
# ## 3. Float variants: the same weights as an ONNX graph
#
# aie4ml's float path is the ONNX frontend. The graph is MatMul + Add + activation per layer, every tensor in the
# variant's float format (float32 on gen1, bfloat16 on gen2: bfloat16 initializers are written as their 16-bit
# patterns). A float activation has no precision to choose, so `act_precision` is not needed; `method`,
# `lut_size` and `horner_degree` work as for integers. A float activation is never fused into its Dense.


def bf16_round(a):
    """float32 -> nearest-even bfloat16, returned as float32 (the value a bfloat16 tensor holds)."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def onnx_float(model, dtype, layers=None, with_act=True):
    """The network (or the layers `layers` of it, with or without their activations) as an ONNX graph in `dtype`."""
    from onnx import TensorProto, checker, helper, numpy_helper

    et = TensorProto.BFLOAT16 if dtype == 'bfloat16' else TensorProto.FLOAT
    rnd = bf16_round if dtype == 'bfloat16' else (lambda a: np.asarray(a, np.float32))

    def tensor(name, a):
        a = rnd(a)
        if et == TensorProto.BFLOAT16:
            bits = (a.view(np.uint32) >> 16).astype(np.uint16).tobytes()
            return helper.make_tensor(name, et, list(a.shape), bits, raw=True)
        return numpy_helper.from_array(a, name)

    op = {'tanh': 'Tanh', 'sigmoid': 'Sigmoid', 'gelu': 'Gelu', 'elu': 'Elu'}
    nodes, inits, prev = [], [], 'x'
    for i in layers if layers is not None else range(len(LAYERS)):
        fn = LAYERS[i][0]
        w, b = model.get_layer(f'dense{i}').get_weights()
        inits += [tensor(f'w{i}', w), tensor(f'b{i}', b)]
        nodes += [
            helper.make_node('MatMul', [prev, f'w{i}'], [f'm{i}'], name=f'dense{i}'),
            helper.make_node('Add', [f'm{i}', f'b{i}'], [f'h{i}'], name=f'bias{i}'),
        ]
        prev = f'h{i}'
        if with_act:
            nodes.append(helper.make_node(op[fn], [f'h{i}'], [f'a{i}'], name=f'act{i}'))
            prev = f'a{i}'
    nodes[-1].output[0] = 'y'
    g = helper.make_graph(
        nodes,
        'act_tutorial',
        [helper.make_tensor_value_info('x', et, [ROWS, WIDTH])],
        [helper.make_tensor_value_info('y', et, [ROWS, WIDTH])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_operatorsetid('', 20)], ir_version=9)
    checker.check_model(m)
    return m


def float_directives(overrides=None):
    d = {f'act{i}': {'method': method} for i, (_fn, method) in enumerate(LAYERS)}
    for i, o in (overrides or {}).items():
        d[f'act{i}'].update(o)
    return d


def convert_float(model, dtype, gen, outdir, iters, overrides=None, layers=None, with_act=True):
    from aie4ml.frontends.onnx import from_onnx

    directives = float_directives(overrides)
    if layers is not None:
        directives = {k: v for k, v in directives.items() if int(k[3:]) in layers}
    config = {'Part': PARTS[gen], 'AIEConfig': {'Iterations': iters}, 'LayerDirectives': directives if with_act else {}}
    return from_onnx(onnx_float(model, dtype, layers, with_act), config, output_dir=str(outdir), project_name='p')


def to_float_input(x, dtype):
    import ml_dtypes

    return bf16_round(x).astype(ml_dtypes.bfloat16) if dtype == 'bfloat16' else np.asarray(x, np.float32)


# %% [markdown]
# ## 4. What aie4ml chose: the resolved precision and method of every activation
#
# After conversion the IR holds, per activation, the input and output precision the automatic mode settled on and
# the method's parameters. Reading them back is how a user sees the frac rule at work -- and the accuracy report
# aie4ml logs for each activation (its error against the true function; a warning above 8 output LSB, which the
# int16 tanh/sigmoid layers trigger: their method, not the kernel, cannot do better at that output width).


def _fmt(p):
    f = getattr(p, 'format', None)
    if f is not None:
        return getattr(f, 'value', f)
    return f'int{p.width}' if hasattr(p, 'width') else str(p)


def resolved_activations(m):
    """[{layer, activation, method, param, in: (format, frac), out: (format, frac)}] in network order."""
    from aie4ml.ir import get_backend_context

    ir = get_backend_context(m).ir
    acts = [n for n in ir.logical.nodes if n.op_type == 'activation']
    if acts and not any(ir.execution.get(n.name) for n in acts):
        m.write()  # the ONNX frontend resolves the kernels when the project is written
        ir = get_backend_context(m).ir
    rows = []
    for node in ir.logical.nodes:
        if node.op_type != 'activation':
            continue
        inst = ir.execution.get(node.name) or ir.execution.get(node.name + '_aie')
        flags = getattr(getattr(inst, 'config', None), 'flags', None)
        pin, pout = node.inputs[0].precision, node.outputs[0].precision
        cp = getattr(getattr(inst, 'config', None), 'precision', None) or {}
        rows.append(
            dict(
                node=node.name,
                activation=str(node.metadata.get('activation', '')),
                method='lut' if getattr(flags, 'lut_size', None) else 'horner',
                param=getattr(flags, 'lut_size', None) or getattr(flags, 'degree', None),
                in_format=cp['lhs'].format if 'lhs' in cp else _fmt(pin),
                in_frac=getattr(pin, 'frac', None),
                out_format=cp['output'].format if 'output' in cp else _fmt(pout),
                out_frac=getattr(pout, 'frac', None),
            )
        )
    return rows


# %% [markdown]
# ## 5. Run a variant and compare with the float Keras model
#
# `simulator='x86'` runs the kernels functionally; `simulator='aie'` is the cycle-accurate AI Engine simulator
# (`aie_profile=True` also records each kernel's cycles for `aie4ml.report.report`). The comparison with the float
# Keras model is the task-level view: how much the datatype and the methods cost on this regression. It is not a
# correctness check -- the bit-exact check against a layer-by-layer oracle is in `test/aie4ml_matrix.py`, tier TUT.


def run_variant(gen, dtype, sim='x86', out=None, iters=32, overrides=None, profile=False, verbose=True):
    out = Path(out or HERE / f'proj_t4_g{gen}_{dtype}_{sim}')
    model = train_or_load(build_model())
    x_cal, _ = make_data(2048, seed=1)
    ranges = pre_activation_ranges(model, x_cal)
    x_test, y_ref = make_data(iters * ROWS, seed=2)
    y_keras = model.predict(x_test, verbose=0)
    t0 = time.time()
    if dtype in ('int8', 'int16'):
        cfg = hls4ml_config(model, dtype, gen, ranges, overrides)
        m = convert_int(model, cfg, gen, out, iters)
        xin = x_test.reshape(iters, ROWS, WIDTH)  # predict quantizes to the input port's ap_fixed and dequantizes y
    else:
        m = convert_float(model, dtype, gen, out, iters, overrides)
        xin = {'x': to_float_input(x_test, dtype).reshape(iters, ROWS, WIDTH)}
    resolved = resolved_activations(m)
    if sim == 'x86':
        m.compile()
    else:
        m.build()
    kw = {'aie_profile': profile} if sim == 'aie' else {}
    y = np.asarray(m.predict(xin, simulator=sim, **kw), np.float64).reshape(-1, WIDTH)[: iters * ROWS]
    err = np.abs(y - y_keras)
    rep = dict(
        gen=gen,
        part=PARTS[gen],
        dtype=dtype,
        simulator=sim,
        seconds=round(time.time() - t0),
        pre_activation_max=[round(r, 3) for r in ranges],
        resolved=resolved,
        max_abs_err_vs_keras=float(err.max()),
        mean_abs_err_vs_keras=float(err.mean()),
        mse_vs_target_aie=float(((y - y_ref) ** 2).mean()),
        mse_vs_target_keras=float(((y_keras - y_ref) ** 2).mean()),
    )
    (out / 'tutorial_4_report.json').write_text(json.dumps(rep, indent=1, default=str))
    if verbose:
        print(f'\n{GEN_NAME[gen]}, {dtype}, {sim}sim: {rep["seconds"]} s')
        for r in resolved:
            fin = r['in_format'] + ('' if r['in_frac'] is None else f' frac {r["in_frac"]}')
            fout = r['out_format'] + ('' if r['out_frac'] is None else f' frac {r["out_frac"]}')
            print(
                f'  {r["node"]:>10s} {r["activation"]:8s} {r["method"]:6s} {str(r["param"]):>5s}'
                f'  in {fin}  ->  out {fout}'
            )
        print(
            f'  vs float Keras: max |err| {rep["max_abs_err_vs_keras"]:.4g}, mean {rep["mean_abs_err_vs_keras"]:.4g};'
            f'  MSE to target: AIE {rep["mse_vs_target_aie"]:.4g}, Keras {rep["mse_vs_target_keras"]:.4g}'
        )
    return rep, m


# %%
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gen', type=int, choices=(1, 2), default=2)
    ap.add_argument(
        '--dtype', default=None, help='int8 | int16 | float32 (gen1) | bfloat16 (gen2); default: all of the generation'
    )
    ap.add_argument('--sim', choices=('x86', 'aie'), default='x86')
    ap.add_argument('--out', default=None, help='project directory (default: tutorials/proj_t4_g<gen>_<dtype>_<sim>)')
    ap.add_argument('--iters', type=int, default=32, help=f'graph calls of {ROWS} samples each')
    ap.add_argument('--profile', action='store_true', help='aiesim only: record kernel cycles for aie4ml.report')
    args = ap.parse_args(argv)
    import logging

    logging.basicConfig(level=logging.WARNING, format='%(levelname)s %(name)s: %(message)s')
    logging.getLogger('aie4ml').setLevel(logging.INFO)  # the per-activation accuracy report and its 8 LSB warning
    dtypes = (args.dtype,) if args.dtype else DTYPES[args.gen]
    for dt in dtypes:
        if dt not in DTYPES[args.gen]:
            sys.exit(f'{dt} is not a datatype of {GEN_NAME[args.gen]}: {DTYPES[args.gen]}')
        run_variant(args.gen, dt, args.sim, args.out, args.iters, profile=args.profile)


if __name__ == '__main__':
    main()
