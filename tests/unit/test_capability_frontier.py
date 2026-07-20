"""Capability-frontier graph, uncertainty, acquisition, and expansion."""

from __future__ import annotations

import pytest

from evoforge.benchmark import (
    BenchmarkEpisode,
    BenchmarkScenario,
    BenchmarkSplit,
    CapabilityFrontier,
    CurriculumDimension,
    CurriculumStage,
    FrontierNode,
    FrontierRolloutObservation,
    LivingBenchmarkVersion,
    fit_frontier_calibration,
    observations_from_eval_runs,
)
from evoforge.core.types import EvalCaseResult, EvalRunResult, ScoringMethod
from evoforge.synthesis.conversation import SimTurn
from evoforge.synthesis.seed import Seed


def _graph() -> CapabilityFrontier:
    return CapabilityFrontier(
        nodes=[
            FrontierNode(
                scenario_id="easy",
                capability="refund",
                split=BenchmarkSplit.EVAL,
                probability_weight=0.2,
            ),
            FrontierNode(
                scenario_id="boundary",
                capability="refund",
                split=BenchmarkSplit.EVAL,
                probability_weight=0.5,
            ),
            FrontierNode(
                scenario_id="hard",
                capability="refund",
                split=BenchmarkSplit.EVAL,
                probability_weight=0.3,
            ),
        ],
        edges=[
            {
                "source_id": "easy",
                "target_id": "boundary",
                "dimensions": [CurriculumDimension.BOUNDARY],
                "magnitude": 0.2,
            },
            {
                "source_id": "boundary",
                "target_id": "hard",
                "dimensions": [CurriculumDimension.CONSTRAINTS],
                "magnitude": 0.2,
            },
        ],
    )


def _observation(
    scenario_id: str,
    rollout: int,
    passed: bool,
    *,
    semantic: str,
    path: str,
) -> FrontierRolloutObservation:
    return FrontierRolloutObservation(
        scenario_id=scenario_id,
        rollout_id=f"{scenario_id}-{rollout}",
        passed=passed,
        score=1.0 if passed else 0.0,
        semantic_outcome=semantic,
        tool_path=[path],
        failure_mode=None if passed else "policy_violation",
    )


def _baseline_observations() -> list[FrontierRolloutObservation]:
    observations: list[FrontierRolloutObservation] = []
    for index in range(4):
        observations.append(
            _observation(
                "easy",
                index,
                True,
                semantic="approve",
                path="refund",
            )
        )
        observations.append(
            _observation(
                "boundary",
                index,
                index % 2 == 0,
                semantic="approve" if index % 2 == 0 else "deny",
                path="refund" if index % 2 == 0 else "lookup",
            )
        )
        observations.append(
            _observation(
                "hard",
                index,
                False,
                semantic="deny",
                path="lookup",
            )
        )
    return observations


def test_frontier_detects_mixed_and_adjacent_behavior() -> None:
    graph = _graph()
    analysis = graph.analyze(_baseline_observations())
    by_id = analysis.by_scenario()

    assert by_id["easy"].behavioral_uncertainty == 0.0
    assert by_id["boundary"].behavioral_uncertainty == 0.9
    assert by_id["boundary"].epistemic_uncertainty == pytest.approx(
        0.654654,
    )
    assert by_id["boundary"].local_instability == pytest.approx(0.666667)
    assert by_id["boundary"].frontier_score == pytest.approx(
        0.772598,
        abs=2e-6,
    )
    assert analysis.frontier_node_ids == ["easy", "boundary", "hard"]
    assert analysis.edge_sensitivities[1].crosses_decision_threshold is True
    assert analysis.edge_sensitivities[1].magnitude_normalized_gap == 1.0


def test_acquisition_prefers_uncertain_failure_neighborhood() -> None:
    graph = _graph()
    analysis = graph.analyze(_baseline_observations())

    ranked = graph.rank_acquisitions(
        analysis,
        severity={"boundary": 1.0, "hard": 1.0},
        coverage={"boundary": 0.0, "hard": 0.0},
    )

    assert ranked[0].scenario_id == "boundary"
    assert ranked[0].priority > ranked[1].priority


def test_frontier_calibration_uses_independent_future_labels() -> None:
    analysis = _graph().analyze(_baseline_observations())

    calibrated = fit_frontier_calibration(
        analysis,
        {
            "easy": False,
            "boundary": True,
            "hard": True,
        },
    )

    assert calibrated.signal == "frontier_score"
    assert calibrated.report.n == 3
    assert calibrated.predict_failure(0.8) > calibrated.predict_failure(0.1)


def test_acquisition_applies_the_signal_used_for_calibration() -> None:
    graph = _graph()
    analysis = graph.analyze(_baseline_observations())
    calibration = fit_frontier_calibration(
        analysis,
        {
            "easy": False,
            "boundary": True,
            "hard": True,
        },
        signal="failure_risk",
    )

    ranked = graph.rank_acquisitions(analysis, calibration=calibration)
    easy = next(item for item in ranked if item.scenario_id == "easy")
    easy_assessment = analysis.by_scenario()["easy"]

    assert easy.failure_risk == pytest.approx(
        calibration.predict_failure(easy_assessment.failure_risk),
        abs=1e-6,
    )


def test_unobserved_nodes_retain_epistemic_and_coverage_uncertainty() -> None:
    graph = _graph()
    only_easy = [
        observation
        for observation in _baseline_observations()
        if observation.scenario_id == "easy"
    ]

    analysis = graph.analyze(only_easy)
    by_id = analysis.by_scenario()
    ranked = graph.rank_acquisitions(analysis)

    assert by_id["hard"].n_rollouts == 0
    assert by_id["hard"].failure_risk == 0.5
    assert by_id["hard"].epistemic_uncertainty == 1.0
    assert not any(
        edge.crosses_decision_threshold
        for edge in analysis.edge_sensitivities
    )
    assert ranked[0].scenario_id != "easy"
    assert ranked[0].coverage_gap == 1.0


def test_no_tool_execution_is_a_trajectory_category() -> None:
    graph = _graph()
    observations = [
        FrontierRolloutObservation(
            scenario_id="boundary",
            rollout_id="no-tool",
            passed=False,
            score=0.0,
            semantic_outcome="deny",
            tool_path=[],
            trajectory_observed=True,
        ),
        FrontierRolloutObservation(
            scenario_id="boundary",
            rollout_id="lookup",
            passed=False,
            score=0.0,
            semantic_outcome="deny",
            tool_path=["lookup"],
            trajectory_observed=True,
        ),
    ]

    analysis = graph.analyze(observations)

    assert analysis.by_scenario()["boundary"].tool_path_entropy == 1.0


def test_expansion_is_distribution_weighted_and_tracks_regressions() -> None:
    graph = _graph()
    before = graph.analyze(_baseline_observations())
    after_observations: list[FrontierRolloutObservation] = []
    for index in range(4):
        after_observations.append(
            _observation(
                "easy",
                index,
                False,
                semantic="deny",
                path="lookup",
            )
        )
        after_observations.append(
            _observation(
                "boundary",
                index,
                True,
                semantic="approve",
                path="refund",
            )
        )
        after_observations.append(
            _observation(
                "hard",
                index,
                True,
                semantic="approve",
                path="refund",
            )
        )
    after = graph.analyze(after_observations)

    report = graph.compare(before, after, decision_threshold=0.6)

    assert report.success_mass_before == 0.45
    assert report.success_mass_after == 0.8
    assert report.net_success_mass == 0.35
    assert report.fixed_scenario_ids == ["boundary", "hard"]
    assert report.regressed_scenario_ids == ["easy"]


def test_expansion_rejects_unequal_rollout_support() -> None:
    graph = _graph()
    before = graph.analyze(_baseline_observations())
    after = graph.analyze(
        [
            *_baseline_observations(),
            _observation(
                "easy",
                5,
                True,
                semantic="approve",
                path="refund",
            ),
        ]
    )

    with pytest.raises(ValueError, match="equal rollout counts"):
        graph.compare(before, after)


def test_graph_infers_curriculum_progression_from_benchmark() -> None:
    stages = [
        CurriculumStage(
            level=1,
            name="variation",
            complexity=0.3,
            dimensions=[CurriculumDimension.PHRASING],
        ),
        CurriculumStage(
            level=2,
            name="boundary",
            complexity=0.7,
            dimensions=[CurriculumDimension.BOUNDARY],
        ),
    ]
    scenarios: list[BenchmarkScenario] = []
    episodes: list[BenchmarkEpisode] = []
    for index, stage in enumerate(stages):
        scenario_id = f"refund-{index}"
        scenarios.append(
            BenchmarkScenario(
                id=scenario_id,
                split=BenchmarkSplit.EVAL,
                seed=Seed(
                    id=scenario_id,
                    capability="refund",
                    expected="approve",
                ),
                source_cluster_id="refund-policy",
                source_key="refund-policy",
                stage=stage,
                scenario_index=0,
                fingerprint=f"fingerprint-{index}",
            )
        )
        episodes.append(
            BenchmarkEpisode(
                scenario_id=scenario_id,
                capability="refund",
                turns=[
                    SimTurn(
                        party_id="user",
                        role="user",
                        content=f"refund request {index}",
                    )
                ],
                expected="approve",
                scoring_method=ScoringMethod.EXACT_MATCH,
                metadata={
                    "benchmark_split": BenchmarkSplit.EVAL.value,
                    "eval_input_turn_count": 1,
                },
            )
        )
    benchmark = LivingBenchmarkVersion(
        benchmark_id="refund-frontier",
        agent_name="refund_agent",
        version=1,
        scenarios=scenarios,
        eval_episodes=episodes,
    )

    graph = CapabilityFrontier.from_benchmark(benchmark)

    assert [node.scenario_id for node in graph.nodes] == ["refund-0", "refund-1"]
    assert len(graph.edges) == 1
    assert graph.edges[0].dimensions == [CurriculumDimension.BOUNDARY]
    assert graph.edges[0].parameters["relation"] == "curriculum_progression"


def test_eval_runs_preserve_semantic_actions_and_tool_paths() -> None:
    run = EvalRunResult(
        agent_name="refund_agent",
        overall_score=0.0,
        capability_scores={"refund": 0.0},
        case_results=[
            EvalCaseResult(
                case_id="boundary",
                capability="refund",
                agent_response=(
                    '{"tool_calls":[{"function":{"name":"lookup_order"}}]}'
                ),
                score=0.0,
                passed=False,
                metadata={
                    "failure_mode": "environment_fragility",
                },
            )
        ],
        n_passed=0,
        n_total=1,
    )

    observations = observations_from_eval_runs([run])

    assert observations[0].semantic_outcome == "tools:lookup_order"
    assert observations[0].tool_path == ["lookup_order"]
    assert observations[0].failure_mode == "environment_fragility"
