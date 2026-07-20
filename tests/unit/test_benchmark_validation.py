"""Criterion-validity metrics for production-derived benchmarks."""

from evoforge.benchmark import (
    BenchmarkValidationCriteria,
    BenchmarkValidationObservation,
    LivingBenchmarkValidator,
)


def _observations() -> list[BenchmarkValidationObservation]:
    observations: list[BenchmarkValidationObservation] = []
    future_by_candidate = {
        "broken": [0.0, 0.0, 0.0],
        "partial-a": [1.0, 0.0, 0.0],
        "partial-b": [1.0, 1.0, 0.0],
        "fixed": [1.0, 1.0, 1.0],
    }
    for candidate_id, scores in future_by_candidate.items():
        for index, future_score in enumerate(scores):
            observations.append(
                BenchmarkValidationObservation(
                    candidate_id=candidate_id,
                    target_id=f"failure-{index}",
                    benchmark_score=future_score,
                    future_score=future_score,
                    replay_score=0.0,
                )
            )
    return observations


def test_validator_measures_lift_over_exact_replays() -> None:
    report = LivingBenchmarkValidator().validate(
        _observations(),
        BenchmarkValidationCriteria(bootstrap_samples=0),
    )

    assert report.n_observations == 12
    assert report.rank_correlation == 1.0
    assert report.rank_correlation_ci95 == (1.0, 1.0)
    assert report.benchmark_replay_subset_rank_correlation == 1.0
    assert (
        report.benchmark_replay_subset_rank_correlation_ci95
        == (1.0, 1.0)
    )
    assert report.replay_rank_correlation == 0.0
    assert report.replay_rank_correlation_ci95 == (0.0, 0.0)
    assert report.correlation_lift_over_replay == 1.0
    assert report.correlation_lift_ci95 == (1.0, 1.0)
    assert report.mean_absolute_error == 0.0
    assert report.failure_recall == 1.0
    assert report.passed is True


def test_validator_does_not_overclaim_with_too_few_observations() -> None:
    report = LivingBenchmarkValidator().validate(
        _observations()[:4],
        BenchmarkValidationCriteria(
            min_observations=12,
            bootstrap_samples=0,
        ),
    )

    assert report.passed is False
    assert "not temporal prediction" in report.limitations[0]


def test_validator_bootstraps_paired_replay_and_lift_intervals() -> None:
    report = LivingBenchmarkValidator().validate(
        _observations(),
        BenchmarkValidationCriteria(bootstrap_samples=50),
    )

    assert report.replay_rank_correlation_ci95 is not None
    assert report.correlation_lift_ci95 is not None


def test_lift_uses_only_observations_with_replay_scores() -> None:
    observations = [
        BenchmarkValidationObservation(
            candidate_id="a",
            target_id="one",
            benchmark_score=0.0,
            future_score=0.0,
            replay_score=0.0,
        ),
        BenchmarkValidationObservation(
            candidate_id="b",
            target_id="one",
            benchmark_score=1.0,
            future_score=1.0,
            replay_score=0.0,
        ),
        BenchmarkValidationObservation(
            candidate_id="c",
            target_id="one",
            benchmark_score=0.0,
            future_score=1.0,
            replay_score=None,
        ),
    ]
    report = LivingBenchmarkValidator().validate(
        observations,
        BenchmarkValidationCriteria(
            min_observations=2,
            bootstrap_samples=0,
        ),
    )

    assert report.benchmark_replay_subset_rank_correlation == 1.0
    assert report.replay_rank_correlation == 0.0
    assert report.correlation_lift_over_replay == 1.0
