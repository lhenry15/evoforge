"""Removable tau2 benchmark adapter.

This package is the only EvoForge surface allowed to import native tau2 modules.
All imports are lazy so the EvoForge core remains usable on Python 3.10.
"""

from .adapter import (
    NativeTau2MessageBridge,
    RewardEvaluator,
    Tau2AgentAdapter,
    Tau2DependencyError,
    Tau2EnvironmentAdapter,
    Tau2EpisodeComponents,
    Tau2MessageBridge,
    Tau2OutcomeOracle,
    Tau2TaskAdapter,
    Tau2UserActor,
    build_tau2_episode,
    build_tau2_agent,
    evaluate_tau2_transcript,
    load_tau2_task_splits,
    load_tau2_tasks,
    require_tau2,
    tau2_available,
)
from .temporal import (
    FamilyResolver,
    Tau2TemporalAssignment,
    Tau2TemporalManifest,
    Tau2TemporalPartition,
    build_tau2_temporal_manifest,
    tau2_task_family,
)

__all__ = [
    "FamilyResolver",
    "NativeTau2MessageBridge",
    "RewardEvaluator",
    "Tau2AgentAdapter",
    "Tau2DependencyError",
    "Tau2EnvironmentAdapter",
    "Tau2EpisodeComponents",
    "Tau2MessageBridge",
    "Tau2OutcomeOracle",
    "Tau2TaskAdapter",
    "Tau2TemporalAssignment",
    "Tau2TemporalManifest",
    "Tau2TemporalPartition",
    "Tau2UserActor",
    "build_tau2_episode",
    "build_tau2_agent",
    "build_tau2_temporal_manifest",
    "evaluate_tau2_transcript",
    "load_tau2_task_splits",
    "load_tau2_tasks",
    "require_tau2",
    "tau2_available",
    "tau2_task_family",
]
