"""A lowered design's interval (inferences fed back to back), first-inference latency and tile use, compile-free --
the one estimate users read: `print(estimate(aie4ml.from_hls4ml(hls_model)))`.

Kernel and handoff cycles come from the device's costs (`costs`), composed along the physical plan with the chain
solver and the handoffs, every rate and depth a device fact (aie_devices.json). Interval and latency are given at the
kernels' point estimates and at the ends of their empirical ranges; hard latency claims need a measurement. Tile use
is exact. Kernels no calibrated cost model covers are timed by the analytic estimate, each listed with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Union

from .costs import LEVELS, costs
from .proxy import KernelProxy


@dataclass(frozen=True)
class Estimate:
    tiles: int
    interval: Tuple[float, float, float]  # cycles: low, point, high
    latency: Tuple[float, float, float]
    evidence: str
    clock_mhz: float
    uncalibrated: Dict[str, Tuple[str, ...]]  # the kernels the analytic estimate times, by why the cost model does not

    def __str__(self) -> str:
        lines = [f'tiles     {self.tiles}']
        for name, (low, point, high) in (('interval', self.interval), ('latency', self.latency)):
            lines.append(
                f'{name:9s} {point:.0f} cycles ({low:.0f}..{high:.0f}), {point / self.clock_mhz:.3f} us '
                f'at {self.clock_mhz:.0f} MHz'
            )
        lines += [f'analytic  {", ".join(names)}: {reason}' for reason, names in self.uncalibrated.items()]
        return '\n'.join(lines + [f'evidence  {self.evidence}'])


def estimate(model, proxy: Union[KernelProxy, Path, str, None] = None) -> Estimate:
    """The estimate of a lowered design (aie4ml.from_onnx or aie4ml.from_hls4ml, its pipeline run) by the cost model
    `proxy`: an artifact, its path, or by default the one shipped for the design's generation."""
    from ..model import AIEModel  # the passes read this package's costs, and the model runs the passes

    if not isinstance(model, AIEModel):
        raise TypeError(
            f'estimate takes an AIEModel (aie4ml.from_onnx, aie4ml.from_hls4ml), not {type(model).__name__}.'
        )
    ctx = model.context
    ir, device = ctx.ir, ctx.device
    if not ir.physical.plan:
        raise ValueError('the design is not lowered yet: run its pipeline (or compile it) first.')
    if isinstance(proxy, (str, Path)):
        proxy = KernelProxy.load(Path(proxy))
    cost = costs(device, proxy)
    if cost.proxy is None:
        evidence = f'the analytic estimate: no cost model is calibrated for {device.generation}'
    else:
        proxy = cost.proxy
        evidence = f'cost model for {proxy.generation} (calibrated on {proxy.part}), compiler {proxy.compiler}'
    tiles = sum(inst.config.parallelism.tiles for inst in ir.execution)
    latencies, intervals = zip(*(cost.timing(ir, level) for level in LEVELS))
    return Estimate(tiles, intervals, latencies, evidence, device.aie_clock_mhz, cost.uncalibrated(ir.execution))
