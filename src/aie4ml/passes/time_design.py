"""A placed design's latency and interval as the cost model simulates them along its physical plan (`Costs.timing`):
what the design search ranks placed designs by and what lowering reports. Placement's own estimate, a relaxation its
solver can rank placements by, serves placement alone."""

from __future__ import annotations

from ..cost.costs import costs
from ..ir import get_backend_context
from .base import AIEPass


class TimeDesign(AIEPass):
    def __init__(self):
        self.name = 'time_design'

    def transform(self, model_or_ctx) -> bool:
        ctx = get_backend_context(model_or_ctx)
        cost = costs(ctx.device)
        latency, interval = cost.timing(ctx.ir)
        ctx.ir.physical.timing = {'latency': round(latency), 'interval': round(interval)}
        analytic = cost.uncalibrated(ctx.ir.execution)
        if analytic:  # ops no calibrated cost model covers, by why: the analytic estimate, a ranking, times them
            ctx.ir.physical.timing['analytic'] = {reason: list(names) for reason, names in analytic.items()}
        return True
