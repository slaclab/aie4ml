from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ...utils import ParallelismConfig, TensorView


@dataclass(frozen=True)
class MatmulMicrotileConfig:
    """aie::mmul intrinsic microtile dimensions.

    This is the smallest granularity: data must be rearranged to match these
    shapes before the aie::mmul intrinsic is called.
    """

    microtile_m: int
    microtile_k: int
    microtile_n: int


@dataclass(frozen=True)
class DenseFlags:
    use_relu: bool
    transpose_lhs: bool
    use_bias: bool


@dataclass(frozen=True)
class MatmulFlags:
    transpose_lhs: bool
    transpose_rhs: bool


@dataclass(frozen=True)
class DensePoolConfig:
    """A pool fused into the Dense (dense_pool.cpp): its LHS rows come in `groups` runs of `rows`, and each run's
    codes, summed exactly, convert once, at `shift`, into an output row; `extent` output rows, in whole microtiles."""

    rows: int
    groups: int
    extent: int
    shift: int


@dataclass(frozen=True)
class DenseResidualConfig:
    """The Add of a residual fused into the Dense (dense_residual.cpp): its rows (precision 'rows') and the residual
    ('residual'), each shifted onto the finer of their fixed points (`rows_shift`, `residual_shift`), their sum
    converted at `shift`, as add.v1 adds them."""

    rows_shift: int
    residual_shift: int
    shift: int


@dataclass(frozen=True)
class DenseActConfig:
    """A Horner activation fused into the Dense epilogue (dense_activation.h): the rows, read at `frac_in` in
    `rows_format`, evaluate `activation` (`fn`, `method`, `degree`), leave at `out_q`, and narrow by `shift`."""

    activation: str
    fn: int
    method: int
    degree: int
    frac_in: int
    out_q: int
    shift: int
    rows_format: str
    accumulator_tag: Optional[str]
    #: True when int8 rows run through the int16 core (frac_in is then the int16 frac, rows_format stays 'int8').
    wide: bool = False


@dataclass(frozen=True)
class DenseConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    microtiling: MatmulMicrotileConfig
    io_views: Dict[str, TensorView]
    shift: int
    accumulator_tag: Optional[str]
    rounding_mode: Optional[str]
    bank_mem_bytes: int
    alternating_horizontal: bool
    flags: DenseFlags
    lhs_inner_shards: Optional[Tuple[int, int]] = None  # the producer's shard-by-shard K order, adopted
    # row microtiles its kernel computes a step: 2 (dense_bias_relu.cpp), 1 (dense_vector.cpp) or 4 (dense_block4x2.cpp)
    row_blocks: int = 2
    act: Optional[DenseActConfig] = None


@dataclass(frozen=True)
class MatmulConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    microtiling: MatmulMicrotileConfig
    io_views: Dict[str, TensorView]
    shift: int
    accumulator_tag: Optional[str]
    rounding_mode: Optional[str]
    alternating_horizontal: bool
    flags: MatmulFlags
    # row microtiles its kernel computes a step: 2 (matmul.cpp), 1 (matmul_vector.cpp) or 4 (matmul_block4x2.cpp)
    row_blocks: int = 2
