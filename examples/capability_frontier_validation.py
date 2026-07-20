"""Controlled validation of uncertainty-guided capability-frontier acquisition.

This is a mechanism study, not an external-benchmark result. It creates three
structured scenario graphs, estimates risk and uncertainty from repeated rollouts,
compares acquisition baselines under the same budget, and measures capability
expansion on the fixed graph after local remediation.

Run:
    python examples/capability_frontier_validation.py \
        --benchmark all \
        --output tmp/capability-frontier-validation.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from evoforge.benchmark import (
    BenchmarkSplit,
    CapabilityFrontier,
    CurriculumDimension,
    FrontierAcquisitionConfig,
    FrontierAnalysis,
    FrontierMutation,
    FrontierNode,
    FrontierRolloutObservation,
    fit_frontier_calibration,
)
from evoforge.forecast.calibration import calibration_report


BENCHMARKS = ("refund", "flight", "code_review")
STRATEGIES = (
    "replay",
    "random",
    "failure_conditioned",
    "risk_only",
    "uncertainty_only",
    "frontier_guided",
)
X_LEVELS = (0.0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0)
Y_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    benchmark: str
    x_index: int
    y_index: int
    x: float
    y: float
    failure_risk: float
    future_failure_risk: float
    severity: float
    weight: float
    family: str


def build_benchmark(
    benchmark: str,
) -> tuple[CapabilityFrontier, dict[str, ScenarioSpec], list[str]]:
    if benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    specs: dict[str, ScenarioSpec] = {}
    nodes: list[FrontierNode] = []
    for x_index, x in enumerate(X_LEVELS):
        for y_index, y in enumerate(Y_LEVELS):
            scenario_id = f"{benchmark}-x{x_index}-y{y_index}"
            risk = _failure_risk(benchmark, x, y)
            family = _family(benchmark, x, y)
            weight = math.exp(-2.5 * ((x - 0.55) ** 2 + (y - 0.45) ** 2))
            severity = min(1.0, 0.35 + 0.45 * y + 0.2 * risk)
            spec = ScenarioSpec(
                scenario_id=scenario_id,
                benchmark=benchmark,
                x_index=x_index,
                y_index=y_index,
                x=x,
                y=y,
                failure_risk=risk,
                future_failure_risk=risk,
                severity=severity,
                weight=weight,
                family=family,
            )
            specs[scenario_id] = spec
            nodes.append(
                FrontierNode(
                    scenario_id=scenario_id,
                    capability=benchmark,
                    split=BenchmarkSplit.EVAL,
                    complexity=(x + y) / 2.0,
                    source_cluster_id=family,
                    source_key=family,
                    probability_weight=weight,
                    metadata={
                        "x": x,
                        "y": y,
                        "family": family,
                    },
                )
            )

    specs = {
        scenario_id: replace(
            spec,
            future_failure_risk=_future_failure_risk(spec, specs),
        )
        for scenario_id, spec in specs.items()
    }

    edges: list[FrontierMutation] = []
    for spec in specs.values():
        right = _scenario_at(specs, benchmark, spec.x_index + 1, spec.y_index)
        if right is not None:
            edges.append(
                FrontierMutation(
                    source_id=spec.scenario_id,
                    target_id=right.scenario_id,
                    dimensions=[CurriculumDimension.BOUNDARY],
                    magnitude=right.x - spec.x,
                    parameters={"axis": "boundary"},
                )
            )
        up = _scenario_at(specs, benchmark, spec.x_index, spec.y_index + 1)
        if up is not None:
            edges.append(
                FrontierMutation(
                    source_id=spec.scenario_id,
                    target_id=up.scenario_id,
                    dimensions=[_secondary_dimension(benchmark)],
                    magnitude=up.y - spec.y,
                    parameters={"axis": "secondary"},
                )
            )

    historical_coordinates = {
        "refund": ((3, 0), (5, 1), (1, 4)),
        "flight": ((2, 1), (3, 3), (5, 4)),
        "code_review": ((3, 1), (4, 3), (5, 4)),
    }
    historical = [
        _required_scenario(specs, benchmark, x_index, y_index).scenario_id
        for x_index, y_index in historical_coordinates[benchmark]
    ]
    return (
        CapabilityFrontier(
            nodes=nodes,
            edges=edges,
            metadata={"benchmark": benchmark, "study": "controlled_frontier"},
        ),
        specs,
        historical,
    )


def run_benchmark(
    benchmark: str,
    *,
    repetitions: int,
    pilot_rollouts: int,
    evaluation_rollouts: int,
    budget: int,
    seed: int,
) -> dict[str, Any]:
    graph, specs, historical = build_benchmark(benchmark)
    calibration_ids = _calibration_ids(specs, historical)
    eligible_ids = [
        scenario_id
        for scenario_id in specs
        if scenario_id not in calibration_ids
    ]
    current_high_risk_ids = {
        scenario_id
        for scenario_id in eligible_ids
        if specs[scenario_id].failure_risk >= 0.35
    }
    future_high_risk_ids = {
        scenario_id
        for scenario_id in eligible_ids
        if specs[scenario_id].future_failure_risk >= 0.35
    }
    emergent_failure_ids = {
        scenario_id
        for scenario_id in future_high_risk_ids
        if specs[scenario_id].failure_risk < 0.35
    }
    strategy_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    prediction_rows: list[dict[str, float]] = []
    selected_examples: dict[str, list[str]] = {}

    for repetition in range(repetitions):
        pilot = simulate_rollouts(
            specs,
            n_rollouts=pilot_rollouts,
            seed=_stable_seed(seed, benchmark, repetition, "pilot"),
        )
        analysis = graph.analyze(pilot)
        current_risk_labels = {
            scenario_id: specs[scenario_id].failure_risk >= 0.35
            for scenario_id in calibration_ids
        }
        future_risk_labels = {
            scenario_id: specs[scenario_id].future_failure_risk >= 0.35
            for scenario_id in calibration_ids
        }
        frontier_calibration = fit_frontier_calibration(
            analysis,
            future_risk_labels,
            signal="frontier_score",
            n_bins=5,
        )
        risk_calibration = fit_frontier_calibration(
            analysis,
            current_risk_labels,
            signal="failure_risk",
            n_bins=5,
        )
        prediction_rows.append(
            _prediction_metrics(
                analysis,
                specs,
                eligible_ids,
                frontier_calibration,
            )
        )

        selections = select_strategies(
            graph=graph,
            analysis=analysis,
            specs=specs,
            eligible_ids=eligible_ids,
            historical=historical,
            budget=budget,
            seed=_stable_seed(seed, benchmark, repetition, "selection"),
            risk_calibration=risk_calibration,
        )
        before_observations = simulate_rollouts(
            specs,
            n_rollouts=evaluation_rollouts,
            seed=_stable_seed(seed, benchmark, repetition, "before"),
            risk_overrides={
                scenario_id: spec.future_failure_risk
                for scenario_id, spec in specs.items()
            },
        )
        before = graph.analyze(before_observations)
        for strategy, selected in selections.items():
            corrected_risks = apply_local_remediation(
                specs,
                selected,
                base_risks={
                    scenario_id: spec.future_failure_risk
                    for scenario_id, spec in specs.items()
                },
            )
            after_observations = simulate_rollouts(
                specs,
                n_rollouts=evaluation_rollouts,
                seed=_stable_seed(seed, benchmark, repetition, strategy, "after"),
                risk_overrides=corrected_risks,
            )
            after = graph.analyze(after_observations)
            expansion = graph.compare(before, after)
            row = _strategy_metrics(
                specs=specs,
                selected=selected,
                historical=historical,
                current_high_risk_ids=current_high_risk_ids,
                future_high_risk_ids=future_high_risk_ids,
                emergent_failure_ids=emergent_failure_ids,
                corrected_risks=corrected_risks,
                expansion=expansion,
                budget=budget,
            )
            strategy_rows[strategy].append(row)
            if repetition == 0:
                selected_examples[strategy] = selected

    return {
        "benchmark": benchmark,
        "n_scenarios": len(specs),
        "n_edges": len(graph.edges),
        "n_calibration": len(calibration_ids),
        "n_selection": len(eligible_ids),
        "n_current_high_risk": len(current_high_risk_ids),
        "n_future_high_risk": len(future_high_risk_ids),
        "n_emergent_failures": len(emergent_failure_ids),
        "historical_failure_ids": historical,
        "prediction": _aggregate_rows(prediction_rows),
        "strategies": {
            strategy: _aggregate_rows(rows)
            for strategy, rows in strategy_rows.items()
        },
        "selected_examples_first_repetition": selected_examples,
    }


def select_strategies(
    *,
    graph: CapabilityFrontier,
    analysis: FrontierAnalysis,
    specs: dict[str, ScenarioSpec],
    eligible_ids: list[str],
    historical: list[str],
    budget: int,
    seed: int,
    risk_calibration: Any,
) -> dict[str, list[str]]:
    rng = random.Random(seed)
    random_ids = list(eligible_ids)
    rng.shuffle(random_ids)

    distances = _graph_distances(graph, historical)
    failure_conditioned = sorted(
        eligible_ids,
        key=lambda scenario_id: (
            distances.get(scenario_id, 10**9),
            -specs[scenario_id].severity,
            scenario_id,
        ),
    )
    by_id = analysis.by_scenario()
    uncertainty_only = sorted(
        eligible_ids,
        key=lambda scenario_id: (
            by_id[scenario_id].frontier_score,
            by_id[scenario_id].epistemic_uncertainty,
            scenario_id,
        ),
        reverse=True,
    )
    risk_only = graph.rank_acquisitions(
        analysis,
        calibration=risk_calibration,
        severity={scenario_id: 0.0 for scenario_id in specs},
        coverage={scenario_id: 1.0 for scenario_id in specs},
        config=FrontierAcquisitionConfig(
            risk_weight=1.0,
            uncertainty_weight=0.0,
            severity_weight=0.0,
            coverage_gap_weight=0.0,
            cost_weight=0.0,
        ),
    )
    proposed = graph.rank_acquisitions(
        analysis,
        calibration=risk_calibration,
        severity={
            scenario_id: spec.severity
            for scenario_id, spec in specs.items()
        },
    )
    eligible = set(eligible_ids)
    replay = [
        historical[index % len(historical)]
        for index in range(budget)
    ]
    return {
        "replay": replay,
        "random": random_ids[:budget],
        "failure_conditioned": failure_conditioned[:budget],
        "risk_only": [
            item.scenario_id
            for item in risk_only
            if item.scenario_id in eligible
        ][:budget],
        "uncertainty_only": uncertainty_only[:budget],
        "frontier_guided": [
            item.scenario_id
            for item in proposed
            if item.scenario_id in eligible
        ][:budget],
    }


def apply_local_remediation(
    specs: dict[str, ScenarioSpec],
    selected: list[str],
    *,
    base_risks: dict[str, float],
) -> dict[str, float]:
    effective = {
        scenario_id
        for scenario_id in selected
        if base_risks[scenario_id] >= 0.25
    }
    corrected: dict[str, float] = {}
    for scenario_id, spec in specs.items():
        influence = 0.0
        for selected_id in effective:
            source = specs[selected_id]
            distance = math.sqrt(
                (spec.x - source.x) ** 2
                + (spec.y - source.y) ** 2
            )
            family_factor = 1.0 if spec.family == source.family else 0.65
            influence = max(
                influence,
                0.78 * family_factor * math.exp(-3.5 * distance),
            )
        corrected[scenario_id] = max(
            0.02,
            base_risks[scenario_id] * (1.0 - influence),
        )
    return corrected


def simulate_rollouts(
    specs: dict[str, ScenarioSpec],
    *,
    n_rollouts: int,
    seed: int,
    risk_overrides: dict[str, float] | None = None,
) -> list[FrontierRolloutObservation]:
    observations: list[FrontierRolloutObservation] = []
    risk_overrides = risk_overrides or {}
    for scenario_id, spec in specs.items():
        risk = risk_overrides.get(scenario_id, spec.failure_risk)
        for rollout_index in range(n_rollouts):
            rng = random.Random(
                _stable_seed(seed, scenario_id, rollout_index)
            )
            passed = rng.random() >= risk
            semantic_outcome = (
                f"correct:{spec.family}"
                if passed
                else f"failure:{_failure_mode(spec)}"
            )
            if spec.y >= 0.5:
                tool_path = (
                    ["inspect", "recover", "decide"]
                    if passed
                    else ["inspect", "abort"]
                )
            else:
                tool_path = ["inspect", "decide"] if passed else []
            observations.append(
                FrontierRolloutObservation(
                    scenario_id=scenario_id,
                    rollout_id=f"{seed}:{scenario_id}:{rollout_index}",
                    passed=passed,
                    score=1.0 if passed else 0.0,
                    semantic_outcome=semantic_outcome,
                    tool_path=tool_path,
                    failure_mode=None if passed else _failure_mode(spec),
                    trajectory_observed=True,
                )
            )
    return observations


def _prediction_metrics(
    analysis: FrontierAnalysis,
    specs: dict[str, ScenarioSpec],
    scenario_ids: list[str],
    calibration: Any,
) -> dict[str, float]:
    by_id = analysis.by_scenario()
    probabilities = np.asarray(
        [
            calibration.predict_failure(by_id[scenario_id].frontier_score)
            for scenario_id in scenario_ids
        ],
        dtype=float,
    )
    labels = np.asarray(
        [
            (
                1.0
                if specs[scenario_id].future_failure_risk >= 0.35
                else 0.0
            )
            for scenario_id in scenario_ids
        ],
        dtype=float,
    )
    report = calibration_report(probabilities, labels, n_bins=5)
    return {
        "auroc": _auc(probabilities, labels),
        "average_precision": _average_precision(probabilities, labels),
        "brier": report.brier,
        "ece": report.ece,
    }


def _strategy_metrics(
    *,
    specs: dict[str, ScenarioSpec],
    selected: list[str],
    historical: list[str],
    current_high_risk_ids: set[str],
    future_high_risk_ids: set[str],
    emergent_failure_ids: set[str],
    corrected_risks: dict[str, float],
    expansion: Any,
    budget: int,
) -> dict[str, float]:
    unique_selected = set(selected)
    selected_current_failures = unique_selected & current_high_risk_ids
    selected_future_failures = unique_selected & future_high_risk_ids
    selected_emergent_failures = unique_selected & emergent_failure_ids
    selected_novel = selected_future_failures - set(historical)
    selected_families = {
        specs[scenario_id].family
        for scenario_id in selected_future_failures
    }
    total_weight = sum(spec.weight for spec in specs.values())
    expected_before = sum(
        spec.weight * (1.0 - spec.future_failure_risk)
        for spec in specs.values()
    ) / total_weight
    expected_after = sum(
        specs[scenario_id].weight * (1.0 - corrected_risks[scenario_id])
        for scenario_id in specs
    ) / total_weight
    return {
        "unique_selected": float(len(unique_selected)),
        "current_failures_selected": float(len(selected_current_failures)),
        "future_failures_selected": float(len(selected_future_failures)),
        "emergent_failures_selected": float(len(selected_emergent_failures)),
        "novel_future_failures_selected": float(len(selected_novel)),
        "current_failure_recall_at_budget": (
            len(selected_current_failures) / len(current_high_risk_ids)
            if current_high_risk_ids
            else 0.0
        ),
        "future_failure_recall_at_budget": (
            len(selected_future_failures) / len(future_high_risk_ids)
            if future_high_risk_ids
            else 0.0
        ),
        "emergent_failure_recall_at_budget": (
            len(selected_emergent_failures) / len(emergent_failure_ids)
            if emergent_failure_ids
            else 0.0
        ),
        "future_failures_per_budget": len(selected_future_failures) / budget,
        "emergent_failures_per_budget": (
            len(selected_emergent_failures) / budget
        ),
        "mean_selected_true_risk": statistics.fmean(
            specs[scenario_id].failure_risk
            for scenario_id in selected
        ),
        "mean_selected_future_risk": statistics.fmean(
            specs[scenario_id].future_failure_risk
            for scenario_id in selected
        ),
        "failure_family_coverage": float(len(selected_families)),
        "expected_success_before": expected_before,
        "expected_success_after": expected_after,
        "expected_success_gain": expected_after - expected_before,
        "sampled_net_success_mass": expansion.net_success_mass,
        "sampled_uncertainty_reduction": expansion.uncertainty_reduction,
        "sampled_fixed_scenarios": float(len(expansion.fixed_scenario_ids)),
        "sampled_regressions": float(len(expansion.regressed_scenario_ids)),
    }


def _aggregate_rows(rows: list[dict[str, float]]) -> dict[str, Any]:
    if not rows:
        return {}
    result: dict[str, Any] = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        mean = statistics.fmean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        half_width = 1.96 * std / math.sqrt(len(values)) if values else 0.0
        result[key] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "ci95": [
                round(mean - half_width, 6),
                round(mean + half_width, 6),
            ],
        }
    return result


def _calibration_ids(
    specs: dict[str, ScenarioSpec],
    historical: list[str],
) -> list[str]:
    historical_set = set(historical)
    selected = [
        scenario_id
        for index, scenario_id in enumerate(sorted(specs))
        if index % 3 == 0 and scenario_id not in historical_set
    ]
    labels = {
        specs[scenario_id].failure_risk >= 0.35
        for scenario_id in selected
    }
    future_labels = {
        specs[scenario_id].future_failure_risk >= 0.35
        for scenario_id in selected
    }
    if labels != {False, True} or future_labels != {False, True}:
        raise RuntimeError(
            "Calibration split must contain both current and future risk classes."
        )
    return selected


def _graph_distances(
    graph: CapabilityFrontier,
    sources: list[str],
) -> dict[str, int]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    for edge in graph.edges:
        adjacency[edge.source_id].add(edge.target_id)
        adjacency[edge.target_id].add(edge.source_id)
    distances = {source: 0 for source in sources}
    queue = deque(sources)
    while queue:
        current = queue.popleft()
        for neighbor in adjacency[current]:
            if neighbor in distances:
                continue
            distances[neighbor] = distances[current] + 1
            queue.append(neighbor)
    return distances


def _failure_risk(benchmark: str, x: float, y: float) -> float:
    if benchmark == "refund":
        boundary = 0.52
        width = 0.17
        secondary = 0.28 * y
    elif benchmark == "flight":
        boundary = 0.38
        width = 0.2
        secondary = 0.32 * y
    else:
        boundary = 0.68
        width = 0.19
        secondary = 0.3 * y
    boundary_risk = 0.62 * math.exp(-((x - boundary) / width) ** 2)
    interaction = 0.14 * x * y
    return min(0.92, 0.05 + boundary_risk + secondary + interaction)


def _future_failure_risk(
    spec: ScenarioSpec,
    specs: dict[str, ScenarioSpec],
) -> float:
    harder_neighbors = [
        candidate
        for candidate in (
            _scenario_at(
                specs,
                spec.benchmark,
                spec.x_index + 1,
                spec.y_index,
            ),
            _scenario_at(
                specs,
                spec.benchmark,
                spec.x_index,
                spec.y_index + 1,
            ),
        )
        if candidate is not None
    ]
    if not harder_neighbors:
        return spec.failure_risk
    mutated_risk = max(
        neighbor.failure_risk
        for neighbor in harder_neighbors
    )
    return min(0.95, 0.25 * spec.failure_risk + 0.75 * mutated_risk)


def _family(benchmark: str, x: float, y: float) -> str:
    if y >= 0.75:
        suffix = "tool_or_evidence_failure"
    elif x < 0.4:
        suffix = "lower_side"
    elif x > 0.7:
        suffix = "upper_side"
    else:
        suffix = "decision_boundary"
    return f"{benchmark}:{suffix}"


def _failure_mode(spec: ScenarioSpec) -> str:
    if spec.y >= 0.75:
        return "environment_fragility"
    if 0.35 <= spec.x <= 0.75:
        return "policy_boundary"
    return "constraint_handling"


def _secondary_dimension(benchmark: str) -> CurriculumDimension:
    return (
        CurriculumDimension.TOOL_FAILURE
        if benchmark in {"refund", "flight"}
        else CurriculumDimension.CONSTRAINTS
    )


def _scenario_at(
    specs: dict[str, ScenarioSpec],
    benchmark: str,
    x_index: int,
    y_index: int,
) -> ScenarioSpec | None:
    return specs.get(f"{benchmark}-x{x_index}-y{y_index}")


def _required_scenario(
    specs: dict[str, ScenarioSpec],
    benchmark: str,
    x_index: int,
    y_index: int,
) -> ScenarioSpec:
    scenario = _scenario_at(specs, benchmark, x_index, y_index)
    if scenario is None:
        raise RuntimeError("Configured historical coordinate is missing.")
    return scenario


def _auc(probabilities: np.ndarray, labels: np.ndarray) -> float:
    positives = probabilities[labels == 1.0]
    negatives = probabilities[labels == 0.0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0.5
    wins = 0.0
    for positive in positives:
        wins += float(np.sum(positive > negatives))
        wins += 0.5 * float(np.sum(positive == negatives))
    return wins / (len(positives) * len(negatives))


def _average_precision(
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> float:
    positives = int(np.sum(labels))
    if positives == 0:
        return 0.0
    order = np.argsort(-probabilities)
    hits = 0
    precision_sum = 0.0
    for rank, index in enumerate(order, start=1):
        if labels[index] != 1.0:
            continue
        hits += 1
        precision_sum += hits / rank
    return precision_sum / positives


def _stable_seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(payload.encode()).hexdigest()[:16], 16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        choices=(*BENCHMARKS, "all"),
        default="all",
    )
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--pilot-rollouts", type=int, default=2)
    parser.add_argument("--evaluation-rollouts", type=int, default=30)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tmp/capability-frontier-validation.json"),
    )
    args = parser.parse_args()

    selected = BENCHMARKS if args.benchmark == "all" else (args.benchmark,)
    results = [
        run_benchmark(
            benchmark,
            repetitions=args.repetitions,
            pilot_rollouts=args.pilot_rollouts,
            evaluation_rollouts=args.evaluation_rollouts,
            budget=args.budget,
            seed=args.seed,
        )
        for benchmark in selected
    ]
    payload = {
        "study": "controlled_capability_frontier_validation",
        "claim_scope": (
            "Mechanism validation on synthetic structured risk landscapes; "
            "not evidence of external benchmark or production-agent performance."
        ),
        "config": {
            "benchmarks": list(selected),
            "repetitions": args.repetitions,
            "pilot_rollouts": args.pilot_rollouts,
            "evaluation_rollouts": args.evaluation_rollouts,
            "budget": args.budget,
            "seed": args.seed,
            "strategies": list(STRATEGIES),
        },
        "benchmarks": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
