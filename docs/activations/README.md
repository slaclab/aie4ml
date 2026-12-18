# Activation functions in aie4ml: tanh, sigmoid, gelu, elu (LUT and Horner)

This branch adds an `activation` op family to aie4ml. It lowers a standalone `tanh`, `sigmoid`, `gelu` or `elu`
layer to an AI Engine kernel of its own, computed by one of two methods:

* **Horner**: a fitted polynomial of degree 1 to 13 (default 7), evaluated in fixed point by Horner's rule
  (`p = (((c_n x + c_{n-1}) x + ...) x + c_0`). No table; the coefficients are compile-time constants.
* **LUT**: a lookup table of the function, sampled over its input range, with `lut_size` entries.

Both methods are bit-exact against a Python model of the kernel (`precision_model.py`, `lut_model.py`), so aie4ml
knows each configuration's error before anything is built. It warns when that error is above 8 output LSB.

Generations: **AIE** = gen1, `xcvc1902` (VCK190, platform `xilinx_vck190_base`); **AIE-ML** = gen2, `xcve2802`
(VEK280, `xilinx_vek280_base`). Every number below names the generation it was measured on.

Contents: [1. What works](#1-what-works-datatype--method--generation) ·
[2. What does not work](#2-what-does-not-work-or-is-refused) ·
[3. How it is integrated](#3-how-it-is-integrated-into-the-aie4ml-compiler) ·
[4. What was tested](#4-what-was-tested) · [5. What was not tested](#5-what-was-not-tested) ·
[6. Future work](#6-future-implementation-and-improvements)

## 1. What works: datatype × method × generation

| Input / output dtype | Method | AIE (gen1, xcvc1902) | AIE-ML (gen2, xcve2802) |
| --- | --- | --- | --- |
| int8 | Horner | yes (through the int16 core) | yes (through the int16 core) |
| int8 | LUT | yes (scalar gather from one table) | yes (`aie::parallel_lookup`) |
| int16 | Horner | yes | yes |
| int16 | LUT | yes (scalar gather) | yes (`aie::parallel_lookup`) |
| float32 | Horner | yes (native fp32) | **refused** |
| float32 | LUT | yes (scalar gather, fp32 table) | **refused** |
| bfloat16 | Horner | **refused** (no bfloat16 vector type) | yes |
| bfloat16 | LUT | **refused** | yes (bfloat16 table) |

The table is `ACT_FORMATS` / `FLOAT_REFUSED` in
[`src/aie4ml/op_impls/families/activation/activation.py`](../../src/aie4ml/op_impls/families/activation/activation.py).

The two generations take different LUT paths. `aie::lut` and `aie::parallel_lookup` exist on AIE-ML only (they carry
`requires (arch::is(arch::Gen2))`), so the AIE build uses a separate kernel, `activation_lut_gather.cpp`, which
reads one table entry per lane.

Per-layer directives (set in the hls4ml layer config or passed to the ONNX frontend):

| Directive | Values | Effect |
| --- | --- | --- |
| `method` | `'horner'` (default), `'lut'` | selects the variant |
| `horner_degree` | 1 to the measured cap | an explicit degree above the cap is refused; the default 7 is lowered to the cap |
| `lut_size` | span × 2^k entries | default 4096 (gelu 2048); limited by the tile's bank size |
| `fuse_activation` | `True` / `False` | **default `True`**: a Horner layer after a Dense or Conv2D is fused into its producer (see section 2) |
| `act_precision` | `'auto'` | the `ResolveActivationPrecision` pass picks the input and output fractional bits (the "frac rule" below) |

The frac rule: the input frac is the finest resolution that still holds the function's fitted range
`[-RANGE, RANGE)` (`precision_model.pinned_frac`). For int16 that is frac 13 for tanh and gelu and frac 12 for sigmoid and elu
(int8: frac − 8). `'auto'` moves the producing Dense or Conv2D output to that frac and sets the activation output
frac from the kernel model.

## 2. What does not work, or is refused

aie4ml refuses each of these with a `ConfigRefused` that names the reason. None of them builds a wrong kernel.

| Case | Behaviour | Reason |
| --- | --- | --- |
| float32 on AIE-ML (gen2) | refused | the `Act::` fp32 Horner and table paths are unverified on AIE-ML; use bfloat16 |
| bfloat16 on AIE (gen1) | refused | AIE has no bfloat16 vector type; use float32 |
| int32 activations | refused by name | decision 2026-12-16: aie4ml's models use no int32 tensor; the `Act::` headers still build int32 |
| AIE-MLv2 (`__AIE_ARCH__` 22) | refused | the `Act::` headers define arch 10 and 20 only |
| `horner_degree` above the cap for its (function, dtype, frac) | refused | the next Horner step would overflow; the cap is measured, per case |
| input frac above the frac rule's bound | refused | the fitted range would not fit in the tensor |
| a LUT size that is not span × 2^k | refused (`lut_model.index_shift`) | the table index would not be a shift |
| Keras/ONNX ELU with `alpha` ≠ 1 | refused | the kernel computes alpha 1 only |
| fp8 | no kernel path | |
| a LUT fused into its producer | not implemented: a LUT layer always runs as its own kernel | the table needs whole memory banks the Dense uses |
| a float activation fused into its producer | not implemented: always standalone | |

**Correct but coarse.** Some int16 cases build and run bit-exact against the model but stay above aie4ml's 8-LSB
warning at every setting the driver builds: tanh and sigmoid with either method, and elu with Horner. From `test/results/aie4ml/ACCURACY_INT.md` (offline model, both generations):

| int16, best setting | LUT | Horner (best degree) |
| --- | --- | --- |
| tanh | 16.4 LSB (abs 0.001) | 628 LSB (abs 0.038), degree 9 |
| sigmoid | 8.5 LSB (abs 0.0005) | 423 LSB (abs 0.026) |

gelu and elu at int16 are within 0.7–5 LSB with a LUT; gelu Horner degree 9 reaches 5.1 LSB, elu Horner 25 LSB.
At int8 every (function, method) pair has at least one setting within 8 LSB, though not every setting is
(e.g. Horner degree 1 is coarse for elu, gelu and sigmoid). The table lists all 312 configurations.

**Fusion is in the code but outside this PR's tested scope.** A Horner activation directly after a Dense
(aie4ml-lut 371875b) or a Conv2D (d14aac4) is fused into the producer's epilogue by default (`fuse_activation`
defaults to on). The 2026.1 tier X sweep ran 114 fused single-activation cases per simulator, all PASS (section 4).
But fusion was deferred on 2026-12-18 and is not re-checked on this branch's toolchain. The tier TUT networks and
tutorial 4 set `fuse_activation: False` on every layer.

## 3. How it is integrated into the aie4ml compiler

### 3.1 From the model to a kernel

```mermaid
flowchart TD
    K["Keras / QKeras model<br/>(fixed point)"] --> H["hls4ml frontend<br/>frontends/hls4ml/lower.py<br/>Activation / ELU layer -> op 'activation'"]
    O["ONNX model<br/>(fixed point or float)"] --> X["ONNX frontend<br/>frontends/onnx/handlers/activation.py<br/>Tanh / Sigmoid / Gelu / Elu"]
    H --> IR["aie4ml IR: OpNode op_type='activation'<br/>meta.activation = tanh|sigmoid|gelu|elu<br/>directives: method, horner_degree, lut_size,<br/>fuse_activation, act_precision<br/>(registered in frontends/common.py DIRECTIVES)"]
    X --> IR
    IR --> P1["ResolveActivationPrecision<br/>passes/activation_precision.py<br/>only when act_precision='auto':<br/>sets the input frac (frac rule) and output frac"]
    P1 --> P2["FuseOps<br/>passes/fuse_ops.py<br/>_fuse_horner: Horner + fuse_activation<br/>+ Dense/Conv2D producer -> FusedActivation"]
    P2 --> P3["ChooseParallelism, then Resolve<br/>family_registry: pick a variant per node"]
    P3 --> V{{"activation family<br/>op_impls/families/activation/"}}
    V --> T["Templates: firmware/variants/activation*/parameters.h.jinja<br/>+ nnet_utils/activation/*.h, *.cpp, Act:: headers"]
    T --> B["ADF graph + kernels -> v++ / aiecompiler<br/>x86simulator or aiesimulator"]
```

The order of the passes is the `DEFAULT_PIPELINE` in `src/aie4ml/pipeline.py`:
`FoldApplyAlpha, FoldBias, FoldScale, ResolveActivationPrecision, FuseOps, FoldViewOps, FuseAttention,
ChooseParallelism, Resolve, ...`. The precision pass runs before fusion, so a fused and a standalone activation
see the same fracs.

### 3.2 Which variant takes a node

Each variant's `matches()` decides from the device generation and the `method` directive. `resolve()` then
checks the format (`check_act_format`), the degree cap and the frac rule, and raises `ConfigRefused` if any of them fails.

```mermaid
flowchart TD
    N["activation node<br/>(not fused)"] --> G{"device.generation"}
    G -- "AIE-MLV2 or other" --> R["no variant matches -> refused"]
    G -- "AIE (gen1)" --> M1{"method"}
    G -- "AIE-ML (gen2)" --> M2{"method"}
    M1 -- "horner / unset" --> HV["ActivationHornerOpImplVariant<br/>activation.horner.v1<br/>activation_graph.h"]
    M1 -- "lut" --> LG["ActivationLutGatherOpImplVariant<br/>activation.lut_gather.v1<br/>activation_lut_gather_graph.h<br/>(scalar gather, table in bank 2)"]
    M2 -- "horner / unset" --> HV
    M2 -- "lut" --> LV["ActivationLutOpImplVariant<br/>activation.lut.v1<br/>activation_lut_graph.h<br/>(aie::parallel_lookup, 2 tables, 1 bank each)"]
    HV --> C["resolve(): check_act_format,<br/>degree cap, frac rule, accuracy warning"]
    LG --> C
    LV --> C
```

`family_registry.py` gains one hook, `runs_unfused(node)`. With it a family can decline to run a node as a kernel
of its own (commit 9f4e3f3). The family's `resolver.py` (`ActivationFamilyResolver`, registered with
`@family_resolver('activation')`) maps `meta.activation` to the `Act::` function id.

### 3.3 Inside the kernel

```mermaid
flowchart LR
    I8["int8 tensor"] -- "widen to int16,<br/>frac + 8" --> C16["int16 core"]
    I16["int16 tensor"] --> C16
    C16 --> HO["Act::horner<br/>act_horner.hh<br/>(degree d, 32-bit acc on AIE-ML,<br/>48-bit on AIE)"]
    C16 --> LU["Act::lut<br/>act_lut.hh / gather"]
    HO --> OUT["output, same width as the input<br/>(int8 narrowed back)"]
    LU --> OUT
    F32["float32 (AIE)"] --> FH["native fp32 Horner /<br/>gathered fp32 table"] --> OUT
    BF["bfloat16 (AIE-ML)"] --> BH["Horner through the int16 core /<br/>bfloat16 table"] --> OUT
```

* The kernels are `Act::<Fn><Q<T,FRAC>, Method, PARAM>` templates in `templates/nnet_utils/activation/`
  (`activation_functions.hh`, `act_horner.hh`, `act_lut.hh`, `act_poly_coeffs.hh`, `act_select.hh`,
  `act_common.hh`).
* int8 tensors run through the int16 kernels on both generations: the input is widened to int16 at frac + 8 and the result
  narrowed back (commits c9ba4c8 for AIE, 64d44db for AIE-ML).
* The output tensor has the input's width.
* The standalone Horner kernel gets a fixed 2048-byte stack (`HORNER_STACK_BYTES`), because its frame (1056–1312
  bytes on AIE) is over ADF's 1 KB default. It occupies its own bank, so no data memory is lost.
* The standalone loop processes two independent vectors per iteration (64d44db).

### 3.4 Accuracy reporting

`families/activation/accuracy.py` logs each activation's predicted error against the true function in output LSB.
For LUTs the number is exact, from `lut_model`; for Horner it is the fit error + 1 LSB. Above 8 LSB, aie4ml warns and names
the most accurate setting it can build instead. It never refuses on accuracy (commit 923c73a).

## 4. What was tested

Everything below ran on **x86simulator** or **aiesimulator**. **Nothing ran on a board.** The single-activation and
network tiers come from the driver `test/aie4ml_matrix.py` in the companion repository
`slaclab/aie-activation-functions`. Each record stores the aie4ml commit, the Vitis version and the platform. Most
results were measured with Vitis 2025.1, because the 2026.1/2026.2 installs on our host have been crashing clang since
2026-12-16 (a site problem, reported to the tools admins).

"Bit-exact" means 0 mismatches against the kernel's Python model over the whole input domain. A negative control
(the same compare against a deliberately broken golden) must fail. PASS additionally means within 8 output LSB of
the true function; COARSE means bit-exact but above 8 LSB (the int16 tanh/sigmoid cases of section 2).

### 4.1 Single activation and network tiers (driver records)

| Tier | What | Toolchain, aie4ml commit | Cases | Result |
| --- | --- | --- | --- | --- |
| R | write-only: aie4ml writes the project without compiling. The driver checks each accept/refuse decision and the kernel parameters against the model. Horner int16/int32, every frac, degrees around the cap, standalone and fused | 2025.1, b97591c | 1308 (654 per gen) | 784 PASS, 524 REFUSED-OK, 0 wrong |
| W | write-only grid: LUT sizes, int8 Horner, float formats incl. the refused cross cases | 2025.1, b97591c | 2566 (1283 per gen) | 320 PASS, 702 PASS-W, 1476 REFUSED-OK, 68 REFUSED-PRODUCER, 0 wrong |
| X | functional, one activation after an identity Dense, 4 functions, int8/int16/int32, Horner (standalone and fused) and LUT, both gens | **2026.1**, 64d44db + uncommitted changes | 556 configs, each on x86 **and** aiesim | per simulator: 555 PASS + 1 REFUSED-OK; of the 556 configs, 140 are int32 (now refused) and 114 fused |
| Y | random Dense networks up to depth 4, one dtype per network (int8 or int16), both gens | **2026.1**, 64d44db + uncommitted | 160 (80 x86 + 80 aiesim) | 159 PASS, 1 COARSE (gen2 int8 x86, re-run with 2025.1) |
| V | regression sample after the frac rule: integer (both methods, standalone and fused) and each generation's float | 2025.1, b97591c | 102: integer 48 (24 per gen), float32 gen1 28 (20 x86 + 8 aiesim), bfloat16 gen2 26 (18 + 8) | 82 PASS, 20 COARSE (all int16), 0 FAIL; float LUT bit-exact, float Horner within its rounding bound |
| B | `act_precision: 'auto'`: hls4ml is told a wrong Dense result frac and the pass must move it | 2025.1, b97591c (45 records) and 165e65e (17) | 48 integer x86 + 8 float x86 controls + 6 aiesim twins | integer 26 PASS + 22 COARSE (all int16), every case at the pinned frac; float 8 PASS; aiesim twins 4 PASS + 2 COARSE, same codes as x86 |
| TUT | tutorial 4's 8-layer network, per variant (see 4.3) | 2025.1, 165e65e | 12 = 2 gens × 3 dtypes × 2 simulators | 8 PASS, 4 COARSE (int16), **0 mismatches of 4096 in every case**, x86 = aiesim |
| offline | `ACCURACY_INT.md`: the model's error per (function, dtype, frac, method, parameter) | none (no simulator) | 312 configs | the source of section 2's coarse table |

The int32 and fused results in X, Y and R are from before int32 was refused (d14aac4) and before fusion was deferred.
They show that the code paths worked on that commit. This PR does not claim them as supported.

### 4.2 pytest (in this repository)

New test files, all under `tests/`:

| File | Test functions (before parametrization) | Needs Vitis |
| --- | --- | --- |
| `frontends/test_hls4ml_activation.py` | 63 | partly (`requires_vitis` marks the x86/aiesim builds) |
| `frontends/test_onnx_activation.py` | 5 | partly |
| `ops/test_activation_precision_model.py` | 15 | no |
| `ops/test_activation_float.py` | 13 | partly |
| `ops/test_activation_guards.py` | 9 | no |
| `ops/test_activation_lut_model.py` | 8 | no |
| `ops/test_activation_accuracy.py` | 6 | no |
| `ops/test_activation_lut_wide.py` | 3 | no |

Fixtures: `tests/fixtures/activation/` (Horner reference outputs, `horner_precision.json`), `tests/ops/fixtures/`
(LUT tables).

Runs on this branch (upstream `main` with this work merged in), 2026-12-18:

| Run | Toolchain | Result |
| --- | --- | --- |
| whole suite, `pytest tests -q -p no:randomly`, no Vitis on PATH (as CI runs it) | none | 761 passed, 220 skipped (the Vitis-only tests), 0 failed, 13 min |
| the activation files above, Vitis on PATH, `AIE4ML_TEST_PART=xilinx_vek280_base` | Vitis 2025.1 | 317 passed, 0 failed, 44 min (the one skip was a placeholder test, since removed) |
| `ruff check`, `ruff format --check` with the version CI pins (0.4.10) | — | clean |

Not run on this branch: the whole suite with Vitis (only the activation files), and Vitis 2026.1 (our install's
clang crashes, a site problem).

### 4.3 Tutorial 4

`tutorials/tutorial_4_activations.py`, and the notebook generated from it, build a Keras model of 8 Dense layers.
Each layer has a different (function, method) pair:

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Activation | tanh LUT | sigmoid Horner 7 | gelu LUT | elu Horner 5 | tanh Horner 7 | sigmoid LUT | gelu Horner 7 | elu LUT |

The model runs for int8 and int16 on both generations, float32 on gen1 and bfloat16 on gen2 (6 variants). Results
of the headless notebook run (Vitis 2025.1):

* **Against the reference model:** every variant bit-exact (tier TUT above).
* **Against Keras float:** mean abs error 0.062–0.089 (gen1 int8 0.0892, int16 0.0847, float32 0.0623; gen2 int8
  0.0892, int16 0.0808, bfloat16 0.0810); MSE 0.012–0.019 against Keras's 0.0057. Most of it comes from the Horner
  layers (elu degree 5 alone predicts 0.33 max error at int8).
* **gen2 int8 on aiesim with profiling:** latency 5,244 cycles, output interval 1,092 cycles, 16 tiles. Per
  iteration, the LUT kernels take 535–1,066 cycles (gelu with 2048 entries is the 1,066), the Horner kernels 291–374,
  and each Dense 64.
* aie4ml warns on the same 7 int16 layers that the offline table predicts (all except the gelu LUT).

## 5. What was not tested

* **Hardware.** No VCK190 or VEK280 board run.
* **Mixed datatypes across layers**, e.g. an int8 layer feeding an int16 layer. Every network uses one dtype.
  Different fracs within one dtype are tested (tutorial 4). Whether a Dense may read int8 and write int16 has not
  been checked.
* **Conv2D → activation as a tier.** Only two probe scripts ran, with tanh on each generation, both PASS
  (`conv2d_act_probe.py`, `conv2d_act_standalone_probe.py` in the companion repository's `logs/F-001/`). The trimmed tier C (int8/int16 × stride × pool × method) did not run.
  aie4ml's Conv2D has no int16-weight path.
* **Conv2D-front networks and random float networks** (tier Y').
* **Fusion on this branch's final code and toolchain.** The fused records are from 2026.1 at 64d44db (section 4.1).
* **Vitis 2026.x on the final code.** Tiers V, B and TUT and tutorial 4 ran on 2025.1 only.
* **Cycle counts as a table.** Apart from the tutorial profile above, no aie4ml activation kernel was profiled
  per configuration, and tier TUT's aiesim cases ran without profiling. The cycle effect of the two-vector loop is
  inferred from a static bundle count only (37 bundles for two vectors on gen2), never measured.
* **AIE-MLv2.** No path exists (section 2).
* **float32 on gen2 through AMD's fp32 emulation.** aie4ml's float32 Dense runs there, but the activation kernels
  refuse float32.

## 6. Future implementation and improvements

* **Fused activations.** Horner fusion exists (Dense and Conv2D) but is deferred. It needs an epilogue without
  the rounding-mode switch per microtile, measured with `aiesim --profile`. LUT fusion needs a table size
  ceiling and a Dense memory-bank plan with room for the table: on AIE-ML a 4096-entry int16 table pair fills two whole
  16 KB banks.
* **AIE-MLv2.** An arch-22 branch of `Act::`, a probe of which `aie::` calls exist there, and a third generation in
  the model and the tests.
* **float32 on AIE-ML** through AMD's emulation, with its own accuracy and cycle measurements.
* **Accuracy of int16 tanh and sigmoid.** Larger tables, or a range-reduced or piecewise polynomial.
* **Network accuracy against float.** Higher degrees, LUT for elu and gelu, or training with the approximations
  in the loop.
* **A measured stack size per (function, dtype, degree)** instead of the fixed 2048 bytes, checked against the
  compiler's `.calltree`.
* **A cycle table** for every aie4ml activation kernel, and the re-test on Vitis 2026.x once our site's install is fixed.
