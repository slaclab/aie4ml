"""Core AIE compiler pipeline definition."""

from .passes import (
    ChooseParallelism,
    ClassifyTransportEntries,
    CollectMemoryEntries,
    CompactBufferRank,
    ContiguousMemtileTiles,
    FoldApplyAlpha,
    FoldBias,
    FoldScale,
    FoldViewOps,
    ForceFloatMode,
    FuseAttention,
    FuseOps,
    LegalizeFanoutEntries,
    LegalizeMemtilePortLimits,
    MaterializeMemoryPlan,
    PackKernelArtifacts,
    PlaceKernels,
    PlaceStreamEnds,
    Resolve,
    ResolveActivationPrecision,
    TimeDesign,
    VerifyPhysicalPlan,
    absorb_projections,
    fuse_residuals,
)

DEFAULT_PIPELINE = (
    ForceFloatMode,
    FoldApplyAlpha,
    FoldBias,
    FoldScale,
    ResolveActivationPrecision,
    FuseOps,
    FoldViewOps,
    FuseAttention,
    ChooseParallelism,  # AIEConfig Optimize
    Resolve,
    PackKernelArtifacts,
    CollectMemoryEntries,
    LegalizeFanoutEntries,
    ClassifyTransportEntries,
    PlaceKernels,
    LegalizeMemtilePortLimits,
    MaterializeMemoryPlan,
    CompactBufferRank,
    ContiguousMemtileTiles,
    PlaceStreamEnds,
    VerifyPhysicalPlan,
    TimeDesign,
)

# Rewrites the design search weighs (ChooseParallelism): the graph is searched with every combination of them, and the
# best ranking design kept.
SEARCHED_REWRITES = (absorb_projections, fuse_residuals)
