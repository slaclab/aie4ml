from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ...utils import MicrotileShape, ParallelismConfig, TensorView


@dataclass(frozen=True)
class ActivationFlags:
    #: Act:: function id (Act::relu, Act::tanh, ...), carried as an int to match the C++ template.
    fn: int
    #: Act:: method id (Act::horner for this variant).
    method: int
    #: Horner polynomial degree (table-free methods only).
    degree: int
    #: Table entries per array of the lut method (0 for the table-free methods).
    lut_size: int = 0


@dataclass(frozen=True)
class ActivationConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    vec_size: int
    io_views: Dict[str, TensorView]
    alternating_horizontal: bool
    flags: ActivationFlags
    shift: int
    out_q: int
    accumulator_tag: Optional[str]
    #: The producer staging this activation adopts for both ports, or None for its own layout.
    adopted_staging: Optional[Tuple[Dict[str, Any], ...]] = None
    microtile: Optional[MicrotileShape] = None
    #: The two lut arrays (each 2 * lut_size entries, stored bit patterns), or None for the Horner variant.
    lut_tables: Optional[Tuple[Tuple[int, ...], ...]] = None
    #: The bank of the kernel's stack when the lut tables take the other banks, or None for the default.
    lut_stack_bank: Optional[int] = None
    #: True when an int8 tensor runs through the int16 table kernel (widen in, narrow out; lut method on AIE only).
    wide: bool = False
    #: Stack size in bytes the graph sets on each kernel (adf::stack_size), or 0 to leave ADF's default of 1 KB.
    stack_bytes: int = 0
