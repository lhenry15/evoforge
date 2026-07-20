"""Capability-frontier analysis over living-benchmark episodes."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

from evoforge.benchmark.schema import (
    BenchmarkEpisode,
    BenchmarkSplit,
    CurriculumDimension,
    LivingBenchmarkVersion,
)
from evoforge.core.types import EvalCaseResult, EvalRunResult
from evoforge.forecast.calibration import PlattScaler, calibration_report
from evoforge.forecast.schema import CalibrationReport


class FrontierNode(BaseModel):
    """One executable scenario in capability space."""

    scenario_id: str
    capability: str
    split: BenchmarkSplit
    complexity: float = Field(default=0.0, ge=0.0, le=1.0)
    source_cluster_id: str = ""
    source_key: str = ""
    probability_weight: float = Field(default=1.0, gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class FrontierMutation(BaseModel):
    """A controlled semantic mutation connecting two scenarios."""

    source_id: str
    target_id: str
    dimensions: list[CurriculumDimension] = Field(default_factory=list)
    magnitude: float = Field(default=0.0, ge=0.0, le=1.0)
    cost: float = Field(default=0.0, ge=0.0)
    parameters: dict[str, Any] = Field(default_factory=dict)


class FrontierRolloutObservation(BaseModel):
    """One independently executed outcome for a frontier scenario."""

    scenario_id: str
    rollout_id: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    semantic_outcome: Optional[str] = None
    tool_path: list[str] = Field(default_factory=list)
    failure_mode: Optional[str] = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    trajectory_observed: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class FrontierEdgeSensitivity(BaseModel):
    """Observed behavioral change across one controlled mutation."""

    source_id: str
    target_id: str
    success_rate_gap: float = Field(ge=0.0, le=1.0)
    mutation_magnitude: float = Field(ge=0.0, le=1.0)
    magnitude_normalized_gap: float = Field(ge=0.0, le=1.0)
    reliability: float = Field(ge=0.0, le=1.0)
    crosses_decision_threshold: bool = False
    sensitivity: float = Field(ge=0.0, le=1.0)


class FrontierNodeAssessment(BaseModel):
    """Repeated-rollout risk and uncertainty for one scenario."""

    scenario_id: str
    n_rollouts: int = Field(ge=0)
    empirical_success_rate: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    success_rate: float = Field(ge=0.0, le=1.0)
    failure_risk: float = Field(ge=0.0, le=1.0)
    mean_score: float = Field(ge=0.0, le=1.0)
    score_std: float = Field(ge=0.0)
    boundary_proximity: float = Field(ge=0.0, le=1.0)
    outcome_entropy: float = Field(ge=0.0, le=1.0)
    tool_path_entropy: float = Field(ge=0.0, le=1.0)
    failure_mode_entropy: float = Field(ge=0.0, le=1.0)
    behavioral_uncertainty: float = Field(ge=0.0, le=1.0)
    epistemic_uncertainty: float = Field(ge=0.0, le=1.0)
    local_instability: float = Field(default=0.0, ge=0.0, le=1.0)
    frontier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    neighbor_ids: list[str] = Field(default_factory=list)
    failure_mode_counts: dict[str, int] = Field(default_factory=dict)


class FrontierAnalysis(BaseModel):
    """Capability-frontier state for one agent and evaluation window."""

    assessments: list[FrontierNodeAssessment] = Field(default_factory=list)
    edge_sensitivities: list[FrontierEdgeSensitivity] = Field(default_factory=list)
    frontier_node_ids: list[str] = Field(default_factory=list)
    frontier_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def by_scenario(self) -> dict[str, FrontierNodeAssessment]:
        return {item.scenario_id: item for item in self.assessments}


class FrontierCalibration(BaseModel):
    """Serializable Platt calibration from a frontier signal to future failure."""

    signal: str = "frontier_score"
    a: float = 1.0
    b: float = 0.0
    report: CalibrationReport

    def predict_failure(self, score: float) -> float:
        eps = 1e-6
        clipped = min(max(score, eps), 1.0 - eps)
        logit = math.log(clipped / (1.0 - clipped))
        z = self.a * logit + self.b
        return float(1.0 / (1.0 + math.exp(-max(min(z, 30.0), -30.0))))


class FrontierAcquisitionConfig(BaseModel):
    """Weights for failure-conditioned frontier acquisition."""

    risk_weight: float = Field(default=0.3, ge=0.0)
    uncertainty_weight: float = Field(default=0.4, ge=0.0)
    severity_weight: float = Field(default=0.15, ge=0.0)
    coverage_gap_weight: float = Field(default=0.15, ge=0.0)
    cost_weight: float = Field(default=0.1, ge=0.0)

    @model_validator(mode="after")
    def require_positive_signal_weight(self) -> "FrontierAcquisitionConfig":
        total = (
            self.risk_weight
            + self.uncertainty_weight
            + self.severity_weight
            + self.coverage_gap_weight
        )
        if total <= 0.0:
            raise ValueError("At least one acquisition signal weight must be positive.")
        return self


class FrontierAcquisition(BaseModel):
    """One ranked scenario for the next evaluation or augmentation budget."""

    scenario_id: str
    rank: int = Field(ge=1)
    priority: float = Field(ge=0.0, le=1.0)
    failure_risk: float = Field(ge=0.0, le=1.0)
    frontier_uncertainty: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=1.0)
    coverage_gap: float = Field(ge=0.0, le=1.0)
    normalized_cost: float = Field(ge=0.0, le=1.0)


class FrontierExpansionReport(BaseModel):
    """Distribution-weighted capability movement after remediation."""

    n_compared: int = Field(ge=0)
    success_mass_before: float = Field(ge=0.0, le=1.0)
    success_mass_after: float = Field(ge=0.0, le=1.0)
    net_success_mass: float = Field(ge=-1.0, le=1.0)
    uncertainty_before: float = Field(ge=0.0, le=1.0)
    uncertainty_after: float = Field(ge=0.0, le=1.0)
    uncertainty_reduction: float = Field(ge=-1.0, le=1.0)
    fixed_scenario_ids: list[str] = Field(default_factory=list)
    regressed_scenario_ids: list[str] = Field(default_factory=list)


class CapabilityFrontier(BaseModel):
    """Benchmark-neutral graph of scenarios and controlled mutations."""

    nodes: list[FrontierNode] = Field(default_factory=list)
    edges: list[FrontierMutation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_graph(self) -> "CapabilityFrontier":
        node_ids = [node.scenario_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("Capability-frontier node IDs must be unique.")
        known = set(node_ids)
        for edge in self.edges:
            if edge.source_id not in known or edge.target_id not in known:
                raise ValueError(
                    "Capability-frontier edges must reference existing nodes."
                )
            if edge.source_id == edge.target_id:
                raise ValueError("Capability-frontier edges cannot be self-loops.")
        return self

    @classmethod
    def from_benchmark(
        cls,
        benchmark: LivingBenchmarkVersion,
        pool: BenchmarkSplit | str = BenchmarkSplit.EVAL,
    ) -> "CapabilityFrontier":
        """Infer nodes and mutation edges from benchmark lineage and curriculum."""

        split = BenchmarkSplit(pool)
        episodes = benchmark.episodes(split)
        scenario_by_id = {scenario.id: scenario for scenario in benchmark.scenarios}
        grouped_counts: Counter[str] = Counter()
        for episode in episodes:
            scenario = scenario_by_id.get(episode.scenario_id)
            key = scenario.source_key if scenario else episode.scenario_id
            grouped_counts[key] += 1

        nodes: list[FrontierNode] = []
        for episode in episodes:
            scenario = scenario_by_id.get(episode.scenario_id)
            source_key = scenario.source_key if scenario else episode.scenario_id
            raw_weight = episode.metadata.get("probability_weight")
            if raw_weight is None:
                prevalence = (
                    len(set(scenario.source_trace_ids))
                    if scenario is not None and scenario.source_trace_ids
                    else 1
                )
                weight = prevalence / grouped_counts[source_key]
            else:
                try:
                    weight = float(raw_weight)
                except (TypeError, ValueError):
                    weight = 1.0
            nodes.append(
                FrontierNode(
                    scenario_id=episode.scenario_id,
                    capability=episode.capability,
                    split=split,
                    complexity=scenario.stage.complexity if scenario else 0.0,
                    source_cluster_id=(
                        scenario.source_cluster_id if scenario else ""
                    ),
                    source_key=source_key,
                    probability_weight=max(weight, 1e-9),
                    metadata={
                        "source_episode_ids": episode.source_episode_ids,
                        "curriculum_level": (
                            scenario.stage.level if scenario else None
                        ),
                        "scenario_index": (
                            scenario.scenario_index if scenario else None
                        ),
                    },
                )
            )

        node_ids = {node.scenario_id for node in nodes}
        edge_keys: set[tuple[str, str]] = set()
        edges: list[FrontierMutation] = []

        def add_edge(
            source_id: str,
            target_id: str,
            dimensions: list[CurriculumDimension],
            magnitude: float,
            parameters: dict[str, Any],
        ) -> None:
            key = (source_id, target_id)
            if (
                source_id not in node_ids
                or target_id not in node_ids
                or source_id == target_id
                or key in edge_keys
            ):
                return
            edge_keys.add(key)
            edges.append(
                FrontierMutation(
                    source_id=source_id,
                    target_id=target_id,
                    dimensions=dimensions,
                    magnitude=min(max(magnitude, 0.0), 1.0),
                    parameters=parameters,
                )
            )

        for episode in episodes:
            target = scenario_by_id.get(episode.scenario_id)
            dimensions = list(target.stage.dimensions) if target else []
            target_complexity = target.stage.complexity if target else 0.0
            for parent_id in episode.source_episode_ids:
                parent = scenario_by_id.get(parent_id)
                if (
                    target is None
                    or parent is None
                    or target.source_key != parent.source_key
                ):
                    continue
                parent_complexity = parent.stage.complexity if parent else 0.0
                add_edge(
                    parent_id,
                    episode.scenario_id,
                    dimensions,
                    abs(target_complexity - parent_complexity),
                    {"relation": "episode_lineage"},
                )

        grouped: dict[tuple[str, int], list[BenchmarkEpisode]] = defaultdict(list)
        for episode in episodes:
            scenario = scenario_by_id.get(episode.scenario_id)
            if scenario is not None:
                grouped[
                    (scenario.source_key, scenario.scenario_index)
                ].append(episode)
        for siblings in grouped.values():
            ordered = sorted(
                siblings,
                key=lambda item: scenario_by_id[item.scenario_id].stage.level,
            )
            for source, target_episode in zip(ordered, ordered[1:]):
                source_scenario = scenario_by_id[source.scenario_id]
                target_scenario = scenario_by_id[target_episode.scenario_id]
                add_edge(
                    source.scenario_id,
                    target_episode.scenario_id,
                    list(target_scenario.stage.dimensions),
                    abs(
                        target_scenario.stage.complexity
                        - source_scenario.stage.complexity
                    ),
                    {
                        "relation": "curriculum_progression",
                        "source_level": source_scenario.stage.level,
                        "target_level": target_scenario.stage.level,
                    },
                )

        return cls(
            nodes=nodes,
            edges=edges,
            metadata={
                "benchmark_id": benchmark.benchmark_id,
                "benchmark_version": benchmark.version,
                "agent_name": benchmark.agent_name,
                "pool": split.value,
            },
        )

    def analyze(
        self,
        observations: Sequence[FrontierRolloutObservation],
        *,
        decision_threshold: float = 0.5,
        frontier_threshold: float = 0.4,
    ) -> FrontierAnalysis:
        """Estimate node risk, behavioral uncertainty, and local sensitivity."""

        if not 0.0 <= decision_threshold <= 1.0:
            raise ValueError("decision_threshold must be in [0, 1].")
        if not 0.0 <= frontier_threshold <= 1.0:
            raise ValueError("frontier_threshold must be in [0, 1].")

        known = {node.scenario_id for node in self.nodes}
        grouped: dict[str, list[FrontierRolloutObservation]] = defaultdict(list)
        for observation in observations:
            if observation.scenario_id not in known:
                raise ValueError(
                    "Rollout observation references an unknown frontier node: "
                    f"{observation.scenario_id}"
                )
            grouped[observation.scenario_id].append(observation)

        assessments: dict[str, FrontierNodeAssessment] = {}
        for node in self.nodes:
            scenario_id = node.scenario_id
            rollouts = grouped.get(scenario_id, [])
            passes = [1.0 if rollout.passed else 0.0 for rollout in rollouts]
            scores = [rollout.score for rollout in rollouts]
            n_rollouts = len(rollouts)
            successes = sum(passes)
            failures = n_rollouts - successes
            empirical_success_rate = (
                float(np.mean(passes)) if passes else None
            )
            success_rate = (successes + 1.0) / (n_rollouts + 2.0)
            failure_risk = 1.0 - success_rate
            boundary_proximity = 1.0 - abs(2.0 * failure_risk - 1.0)
            semantic = [
                rollout.semantic_outcome
                for rollout in rollouts
                if rollout.semantic_outcome
            ]
            paths = [
                ">".join(rollout.tool_path) if rollout.tool_path else "<no-tools>"
                for rollout in rollouts
                if rollout.trajectory_observed
            ]
            failure_modes = [
                rollout.failure_mode
                for rollout in rollouts
                if rollout.failure_mode
            ]
            success_entropy = (
                _binary_entropy(1.0 - empirical_success_rate)
                if empirical_success_rate is not None
                else 0.0
            )
            outcome_entropy = _normalized_entropy(semantic)
            path_entropy = _normalized_entropy(paths)
            mode_entropy = _normalized_entropy(failure_modes)
            signals: list[tuple[float, float]] = []
            if rollouts:
                signals.append((success_entropy, 0.55))
            if semantic:
                signals.append((outcome_entropy, 0.2))
            if paths:
                signals.append((path_entropy, 0.15))
            if failure_modes:
                signals.append((mode_entropy, 0.1))
            total_weight = sum(weight for _, weight in signals)
            behavioral = (
                sum(value * weight for value, weight in signals) / total_weight
                if total_weight > 0.0
                else 0.0
            )
            assessments[scenario_id] = FrontierNodeAssessment(
                scenario_id=scenario_id,
                n_rollouts=n_rollouts,
                empirical_success_rate=(
                    round(empirical_success_rate, 6)
                    if empirical_success_rate is not None
                    else None
                ),
                success_rate=round(success_rate, 6),
                failure_risk=round(failure_risk, 6),
                mean_score=round(float(np.mean(scores)), 6) if scores else 0.5,
                score_std=round(float(np.std(scores)), 6) if scores else 0.0,
                boundary_proximity=round(boundary_proximity, 6),
                outcome_entropy=round(outcome_entropy, 6),
                tool_path_entropy=round(path_entropy, 6),
                failure_mode_entropy=round(mode_entropy, 6),
                behavioral_uncertainty=round(behavioral, 6),
                epistemic_uncertainty=round(
                    _beta_epistemic_uncertainty(successes, failures),
                    6,
                ),
                failure_mode_counts=dict(Counter(failure_modes)),
            )

        neighbors: dict[str, set[str]] = defaultdict(set)
        local_values: dict[str, list[float]] = defaultdict(list)
        edge_sensitivities: list[FrontierEdgeSensitivity] = []
        for edge in self.edges:
            source = assessments.get(edge.source_id)
            target = assessments.get(edge.target_id)
            if source is None or target is None:
                continue
            gap = abs(source.success_rate - target.success_rate)
            crosses = (
                source.n_rollouts > 0
                and target.n_rollouts > 0
                and (
                    source.success_rate >= decision_threshold
                ) != (
                    target.success_rate >= decision_threshold
                )
            )
            normalized_gap = (
                min(gap / edge.magnitude, 1.0)
                if edge.magnitude > 0.0
                else gap
            )
            support = min(source.n_rollouts, target.n_rollouts)
            reliability = support / (support + 2.0)
            sensitivity = normalized_gap * reliability
            neighbors[edge.source_id].add(edge.target_id)
            neighbors[edge.target_id].add(edge.source_id)
            local_values[edge.source_id].append(sensitivity)
            local_values[edge.target_id].append(sensitivity)
            edge_sensitivities.append(
                FrontierEdgeSensitivity(
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    success_rate_gap=round(gap, 6),
                    mutation_magnitude=edge.magnitude,
                    magnitude_normalized_gap=round(normalized_gap, 6),
                    reliability=round(reliability, 6),
                    crosses_decision_threshold=crosses,
                    sensitivity=round(sensitivity, 6),
                )
            )

        final: list[FrontierNodeAssessment] = []
        for node in self.nodes:
            assessment = assessments.get(node.scenario_id)
            if assessment is None:
                continue
            local = max(local_values.get(node.scenario_id, [0.0]))
            frontier_score = (
                0.25 * assessment.behavioral_uncertainty
                + 0.2 * assessment.epistemic_uncertainty
                + 0.15 * assessment.boundary_proximity
                + 0.4 * local
            )
            final.append(
                assessment.model_copy(
                    update={
                        "local_instability": round(local, 6),
                        "frontier_score": round(frontier_score, 6),
                        "neighbor_ids": sorted(neighbors[node.scenario_id]),
                    }
                )
            )

        return FrontierAnalysis(
            assessments=final,
            edge_sensitivities=edge_sensitivities,
            frontier_node_ids=[
                item.scenario_id
                for item in final
                if item.frontier_score >= frontier_threshold
            ],
            frontier_threshold=frontier_threshold,
            metadata={
                **self.metadata,
                "decision_threshold": decision_threshold,
                "n_observations": len(observations),
                "n_assessed_nodes": len(final),
            },
        )

    def rank_acquisitions(
        self,
        analysis: FrontierAnalysis,
        *,
        calibration: FrontierCalibration | None = None,
        severity: Mapping[str, float] | None = None,
        coverage: Mapping[str, float] | None = None,
        costs: Mapping[str, float] | None = None,
        config: FrontierAcquisitionConfig | None = None,
    ) -> list[FrontierAcquisition]:
        """Rank scenarios by calibrated risk, frontier uncertainty, and impact."""

        cfg = config or FrontierAcquisitionConfig()
        severity = severity or {}
        coverage = coverage or {}
        costs = costs or {}
        positive_weight = (
            cfg.risk_weight
            + cfg.uncertainty_weight
            + cfg.severity_weight
            + cfg.coverage_gap_weight
        )
        max_cost = max(
            (max(float(value), 0.0) for value in costs.values()),
            default=0.0,
        )
        max_rollouts = max(
            (item.n_rollouts for item in analysis.assessments),
            default=0,
        )
        candidates: list[FrontierAcquisition] = []
        for assessment in analysis.assessments:
            raw_risk = assessment.failure_risk
            risk = (
                calibration.predict_failure(
                    _assessment_signal(assessment, calibration.signal)
                )
                if calibration is not None
                else raw_risk
            )
            sev = _unit_interval(severity.get(assessment.scenario_id, 0.5))
            observed_coverage = (
                assessment.n_rollouts / max_rollouts
                if max_rollouts > 0
                else 0.0
            )
            coverage_gap = 1.0 - _unit_interval(
                coverage.get(assessment.scenario_id, observed_coverage)
            )
            raw_cost = max(float(costs.get(assessment.scenario_id, 0.0)), 0.0)
            normalized_cost = raw_cost / max_cost if max_cost > 0.0 else 0.0
            utility = (
                cfg.risk_weight * risk
                + cfg.uncertainty_weight * assessment.frontier_score
                + cfg.severity_weight * sev
                + cfg.coverage_gap_weight * coverage_gap
            ) / positive_weight
            priority = _unit_interval(utility - cfg.cost_weight * normalized_cost)
            candidates.append(
                FrontierAcquisition(
                    scenario_id=assessment.scenario_id,
                    rank=1,
                    priority=round(priority, 6),
                    failure_risk=round(risk, 6),
                    frontier_uncertainty=assessment.frontier_score,
                    severity=sev,
                    coverage_gap=round(coverage_gap, 6),
                    normalized_cost=round(normalized_cost, 6),
                )
            )

        ordered = sorted(
            candidates,
            key=lambda item: (
                item.priority,
                item.frontier_uncertainty,
                item.failure_risk,
                item.scenario_id,
            ),
            reverse=True,
        )
        return [
            item.model_copy(update={"rank": index})
            for index, item in enumerate(ordered, start=1)
        ]

    def compare(
        self,
        before: FrontierAnalysis,
        after: FrontierAnalysis,
        *,
        decision_threshold: float = 0.5,
    ) -> FrontierExpansionReport:
        """Measure distribution-weighted frontier movement on shared scenarios."""

        before_by_id = before.by_scenario()
        after_by_id = after.by_scenario()
        missing_before = [
            node.scenario_id
            for node in self.nodes
            if node.scenario_id not in before_by_id
            or before_by_id[node.scenario_id].n_rollouts == 0
        ]
        missing_after = [
            node.scenario_id
            for node in self.nodes
            if node.scenario_id not in after_by_id
            or after_by_id[node.scenario_id].n_rollouts == 0
        ]
        if missing_before or missing_after:
            raise ValueError(
                "Frontier expansion requires a fixed target distribution with "
                "observations for every node. "
                f"Missing before={missing_before}, after={missing_after}."
            )
        unequal_rollouts = [
            node.scenario_id
            for node in self.nodes
            if (
                before_by_id[node.scenario_id].n_rollouts
                != after_by_id[node.scenario_id].n_rollouts
            )
        ]
        if unequal_rollouts:
            raise ValueError(
                "Frontier expansion requires equal rollout counts per node "
                "to separate remediation effects from sampling uncertainty. "
                f"Mismatched nodes={unequal_rollouts}."
            )
        if not self.nodes:
            return FrontierExpansionReport(
                n_compared=0,
                success_mass_before=0.0,
                success_mass_after=0.0,
                net_success_mass=0.0,
                uncertainty_before=0.0,
                uncertainty_after=0.0,
                uncertainty_reduction=0.0,
            )

        total_weight = sum(node.probability_weight for node in self.nodes)
        success_before = sum(
            node.probability_weight
            * float(before_by_id[node.scenario_id].empirical_success_rate)
            for node in self.nodes
        ) / total_weight
        success_after = sum(
            node.probability_weight
            * float(after_by_id[node.scenario_id].empirical_success_rate)
            for node in self.nodes
        ) / total_weight
        uncertainty_before = sum(
            node.probability_weight
            * before_by_id[node.scenario_id].frontier_score
            for node in self.nodes
        ) / total_weight
        uncertainty_after = sum(
            node.probability_weight
            * after_by_id[node.scenario_id].frontier_score
            for node in self.nodes
        ) / total_weight
        fixed = [
            node.scenario_id
            for node in self.nodes
            if (
                float(before_by_id[node.scenario_id].empirical_success_rate)
                < decision_threshold
            )
            and (
                float(after_by_id[node.scenario_id].empirical_success_rate)
                >= decision_threshold
            )
        ]
        regressed = [
            node.scenario_id
            for node in self.nodes
            if (
                float(before_by_id[node.scenario_id].empirical_success_rate)
                >= decision_threshold
            )
            and (
                float(after_by_id[node.scenario_id].empirical_success_rate)
                < decision_threshold
            )
        ]
        return FrontierExpansionReport(
            n_compared=len(self.nodes),
            success_mass_before=round(success_before, 6),
            success_mass_after=round(success_after, 6),
            net_success_mass=round(success_after - success_before, 6),
            uncertainty_before=round(uncertainty_before, 6),
            uncertainty_after=round(uncertainty_after, 6),
            uncertainty_reduction=round(
                uncertainty_before - uncertainty_after,
                6,
            ),
            fixed_scenario_ids=fixed,
            regressed_scenario_ids=regressed,
        )


def fit_frontier_calibration(
    analysis: FrontierAnalysis,
    future_failures: Mapping[str, bool],
    *,
    signal: str = "frontier_score",
    n_bins: int = 10,
) -> FrontierCalibration:
    """Calibrate a frontier signal against independently observed future failures."""

    scores: list[float] = []
    labels: list[float] = []
    for assessment in analysis.assessments:
        if assessment.scenario_id not in future_failures:
            continue
        scores.append(_assessment_signal(assessment, signal))
        labels.append(1.0 if future_failures[assessment.scenario_id] else 0.0)
    if len(scores) < 2 or len(set(labels)) < 2:
        raise ValueError(
            "Frontier calibration needs at least two labeled scenarios "
            "containing both future successes and failures."
        )

    raw_scores = np.asarray(scores, dtype=float)
    label_array = np.asarray(labels, dtype=float)
    scaler = PlattScaler().fit(raw_scores, label_array)
    calibrated = np.asarray(
        [scaler.transform_one(score) for score in scores],
        dtype=float,
    )
    return FrontierCalibration(
        signal=signal,
        a=scaler.a,
        b=scaler.b,
        report=calibration_report(calibrated, label_array, n_bins=n_bins),
    )


SemanticOutcomeResolver = Callable[[EvalCaseResult], Optional[str]]


def observations_from_eval_runs(
    runs: Sequence[EvalRunResult],
    *,
    semantic_outcome_resolver: SemanticOutcomeResolver | None = None,
) -> list[FrontierRolloutObservation]:
    """Convert repeated standard or interactive eval runs into observations."""

    observations: list[FrontierRolloutObservation] = []
    for run_index, run in enumerate(runs):
        for result in run.case_results:
            semantic = (
                semantic_outcome_resolver(result)
                if semantic_outcome_resolver is not None
                else _semantic_outcome(result)
            )
            observations.append(
                FrontierRolloutObservation(
                    scenario_id=result.case_id,
                    rollout_id=f"{run_index}:{result.case_id}",
                    passed=result.passed,
                    score=result.score,
                    semantic_outcome=semantic,
                    tool_path=_tool_path(result),
                    failure_mode=_failure_mode(result),
                    latency_ms=max(result.latency_ms, 0.0),
                    trajectory_observed=_trajectory_observed(result),
                    metadata={
                        "agent_name": run.agent_name,
                        "run_index": run_index,
                    },
                )
            )
    return observations


def _semantic_outcome(result: EvalCaseResult) -> Optional[str]:
    direct = result.metadata.get("semantic_outcome")
    if direct:
        return str(direct)
    outcome = result.metadata.get("outcome")
    if isinstance(outcome, dict):
        metadata = outcome.get("metadata")
        if isinstance(metadata, dict) and metadata.get("semantic_outcome"):
            return str(metadata["semantic_outcome"])
    try:
        parsed = json.loads(result.agent_response)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None
    for key in ("action", "decision", "status", "outcome"):
        if parsed.get(key) is not None:
            return f"{key}:{parsed[key]}"
    calls = parsed.get("tool_calls")
    if isinstance(calls, list):
        names = [
            name
            for call in calls
            if isinstance(call, dict)
            for name in [_tool_name(call)]
            if name
        ]
        if names:
            return "tools:" + ">".join(names)
    return None


def _tool_path(result: EvalCaseResult) -> list[str]:
    direct = result.metadata.get("tool_path")
    if isinstance(direct, list):
        return [str(item) for item in direct]
    transcript = result.metadata.get("executed_transcript")
    if isinstance(transcript, dict):
        turns = transcript.get("turns")
        if isinstance(turns, list):
            path: list[str] = []
            for turn in turns:
                if not isinstance(turn, dict):
                    continue
                metadata = turn.get("metadata")
                if not isinstance(metadata, dict):
                    continue
                calls = metadata.get("tool_calls")
                if not isinstance(calls, list):
                    continue
                path.extend(
                    name
                    for call in calls
                    if isinstance(call, dict)
                    for name in [_tool_name(call)]
                    if name
                )
            return path
    try:
        parsed = json.loads(result.agent_response)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, dict):
        return []
    calls = parsed.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [
        name
        for call in calls
        if isinstance(call, dict)
        for name in [_tool_name(call)]
        if name
    ]


def _trajectory_observed(result: EvalCaseResult) -> bool:
    if "tool_path" in result.metadata:
        return True
    if isinstance(result.metadata.get("executed_transcript"), dict):
        return True
    try:
        parsed = json.loads(result.agent_response)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(parsed, dict) and isinstance(parsed.get("tool_calls"), list)


def _tool_name(call: dict[str, Any]) -> str:
    function = call.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    for key in ("name", "tool_name", "tool"):
        if call.get(key):
            return str(call[key])
    return ""


def _failure_mode(result: EvalCaseResult) -> Optional[str]:
    direct = result.metadata.get("failure_mode")
    if direct:
        return str(direct)
    outcome = result.metadata.get("outcome")
    if isinstance(outcome, dict):
        metadata = outcome.get("metadata")
        if isinstance(metadata, dict) and metadata.get("failure_mode"):
            return str(metadata["failure_mode"])
    return None


def _binary_entropy(probability: float) -> float:
    p = _unit_interval(probability)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _beta_epistemic_uncertainty(successes: float, failures: float) -> float:
    alpha = successes + 1.0
    beta = failures + 1.0
    total = alpha + beta
    variance = alpha * beta / (total * total * (total + 1.0))
    prior_std = math.sqrt(1.0 / 12.0)
    return _unit_interval(math.sqrt(variance) / prior_std)


def _normalized_entropy(values: Sequence[str]) -> float:
    counts = Counter(values)
    if len(counts) <= 1:
        return 0.0
    total = sum(counts.values())
    entropy = -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
    )
    return entropy / math.log2(len(counts))


def _unit_interval(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _assessment_signal(
    assessment: FrontierNodeAssessment,
    signal: str,
) -> float:
    raw = getattr(assessment, signal, None)
    if not isinstance(raw, (int, float)):
        raise ValueError(f"Unknown numeric frontier signal: {signal}")
    return _unit_interval(float(raw))
