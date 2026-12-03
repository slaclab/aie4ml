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
