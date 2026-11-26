"""The physical plan's vocabulary, which the passes writing the plan and the cost model timing it share: how a direct
edge is realised, and how the plan names its endpoints."""

from __future__ import annotations

import re

SHARED_MEMORY = 'shared_memory'
"""A direct buffer edge realised as one buffer both kernels reach: both ports are pinned to one memory."""

DMA = 'dma'
"""A direct buffer edge not proven one buffer: its ports are pinned to different memories, which a DMA copy
joins, or other readers (fanout, multicast, a view) leave the compiler free to copy it."""

STREAM = 'stream'
"""A direct stream edge: the kernels exchange data on core streams, with no buffer to share or copy."""

#: The plan's endpoint names: a kernel graph's or memory-tile buffer's port, and a PLIO's.
PORT = re.compile(r'^(?P<graph>\w+)\.(?P<group>\w+)\[(?P<port>\d+)\]$')
PLIO = re.compile(r'^(?P<name>ifm|ofm)\[(?P<port>\d+)\]$')
