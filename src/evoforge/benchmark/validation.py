"""Criterion-validity metrics for living benchmarks."""

from __future__ import annotations

import math
import random
from collections import defaultdict

from evoforge.benchmark.schema import (
    BenchmarkValidationCriteria,
    BenchmarkValidationObservation,
    BenchmarkValidationReport,
)


class LivingBenchmarkValidator:
    """Compare benchmark scores with an independently scored future holdout."""

    def validate(
        self,
        observations: list[BenchmarkValidationObservation],
        criteria: BenchmarkValidationCriteria | None = None,
    ) -> BenchmarkValidationReport:
        selected = criteria or BenchmarkValidationCriteria()
        if len(observations) < 2:
            raise ValueError("At least two validation observations are required.")

        benchmark = [item.benchmark_score for item in observations]
        future = [item.future_score for item in observations]
        replay_observations = [
            item for item in observations if item.replay_score is not None
        ]
        replay = [
            float(item.replay_score)
            for item in replay_observations
            if item.replay_score is not None
        ]
        replay_future = [item.future_score for item in replay_observations]

        rank_correlation = self._spearman(benchmark, future)
        benchmark_replay_rank = (
            self._spearman(
                [
                    item.benchmark_score
                    for item in replay_observations
                ],
                replay_future,
            )
            if len(replay_observations) >= 2
            else None
        )
        replay_rank = (
            self._spearman(replay, replay_future)
            if len(replay_observations) >= 2
            else None
        )
        correlation_lift = (
            benchmark_replay_rank - replay_rank
            if benchmark_replay_rank is not None
            and replay_rank is not None
            else None
        )
        (
            rank_ci,
            benchmark_replay_rank_ci,
            replay_rank_ci,
            lift_ci,
        ) = self._grouped_bootstrap_intervals(
            observations,
            samples=selected.bootstrap_samples,
            seed=selected.bootstrap_seed,
        )

        agreement, kappa = self._classification_metrics(
            benchmark,
            future,
            selected.pass_threshold,
        )
        replay_agreement: float | None = None
        replay_kappa: float | None = None
        if replay_observations:
            replay_agreement, replay_kappa = self._classification_metrics(
                replay,
                replay_future,
                selected.pass_threshold,
            )

        failure_recall = self._failure_recall(
            benchmark,
            future,
            selected.pass_threshold,
        )
        replay_failure_recall = (
            self._failure_recall(
                replay,
                replay_future,
                selected.pass_threshold,
            )
            if replay_observations
            else None
        )
        mae = self._mean_absolute_error(benchmark, future)
        replay_mae = (
            self._mean_absolute_error(replay, replay_future)
            if replay_observations
            else None
        )

        passed = (
            len(observations) >= selected.min_observations
            and rank_correlation >= selected.min_rank_correlation
            and failure_recall >= selected.min_failure_recall
            and (
                correlation_lift is None
                or correlation_lift
                >= selected.min_correlation_lift_over_replay
            )
        )
        return BenchmarkValidationReport(
            n_observations=len(observations),
            n_candidates=len({item.candidate_id for item in observations}),
            n_targets=len({item.target_id for item in observations}),
            rank_correlation=round(rank_correlation, 4),
            rank_correlation_ci95=(
                round(rank_ci[0], 4),
                round(rank_ci[1], 4),
            ),
            benchmark_replay_subset_rank_correlation=(
                round(benchmark_replay_rank, 4)
                if benchmark_replay_rank is not None
                else None
            ),
            benchmark_replay_subset_rank_correlation_ci95=(
                (
                    round(benchmark_replay_rank_ci[0], 4),
                    round(benchmark_replay_rank_ci[1], 4),
                )
                if benchmark_replay_rank_ci is not None
                else None
            ),
            replay_rank_correlation=(
                round(replay_rank, 4) if replay_rank is not None else None
            ),
            replay_rank_correlation_ci95=(
                (
                    round(replay_rank_ci[0], 4),
                    round(replay_rank_ci[1], 4),
                )
                if replay_rank_ci is not None
                else None
            ),
            correlation_lift_over_replay=(
                round(correlation_lift, 4)
                if correlation_lift is not None
                else None
            ),
            correlation_lift_ci95=(
                (
                    round(lift_ci[0], 4),
                    round(lift_ci[1], 4),
                )
                if lift_ci is not None
                else None
            ),
            mean_absolute_error=round(mae, 4),
            replay_mean_absolute_error=(
                round(replay_mae, 4) if replay_mae is not None else None
            ),
            binary_agreement=round(agreement, 4),
            replay_binary_agreement=(
                round(replay_agreement, 4)
                if replay_agreement is not None
                else None
            ),
            cohen_kappa=round(kappa, 4),
            replay_cohen_kappa=(
                round(replay_kappa, 4)
                if replay_kappa is not None
                else None
            ),
            failure_recall=round(failure_recall, 4),
            replay_failure_recall=(
                round(replay_failure_recall, 4)
                if replay_failure_recall is not None
                else None
            ),
            passed=passed,
            criteria=selected,
            limitations=[
                "This measures criterion validity against a held-out test set, not temporal prediction on future production traffic.",
                "Candidate variants derived from one base model are not statistically independent deployments.",
                "A domain-specific study does not establish validity for other agent tasks or failure modes.",
            ],
        )

    @classmethod
    def _grouped_bootstrap_intervals(
        cls,
        observations: list[BenchmarkValidationObservation],
        samples: int,
        seed: int,
    ) -> tuple[
        tuple[float, float],
        tuple[float, float] | None,
        tuple[float, float] | None,
        tuple[float, float] | None,
    ]:
        point_rank = cls._spearman(
            [item.benchmark_score for item in observations],
            [item.future_score for item in observations],
        )
        replay_observations = [
            item for item in observations if item.replay_score is not None
        ]
        point_replay = (
            cls._spearman(
                [
                    float(item.replay_score)
                    for item in replay_observations
                    if item.replay_score is not None
                ],
                [item.future_score for item in replay_observations],
            )
            if len(replay_observations) >= 2
            else None
        )
        point_benchmark_replay = (
            cls._spearman(
                [
                    item.benchmark_score
                    for item in replay_observations
                ],
                [item.future_score for item in replay_observations],
            )
            if len(replay_observations) >= 2
            else None
        )
        if samples <= 0:
            rank_ci = (point_rank, point_rank)
            benchmark_replay_ci = (
                (point_benchmark_replay, point_benchmark_replay)
                if point_benchmark_replay is not None
                else None
            )
            replay_ci = (
                (point_replay, point_replay)
                if point_replay is not None
                else None
            )
            lift_ci = (
                (
                    point_benchmark_replay - point_replay,
                    point_benchmark_replay - point_replay,
                )
                if point_benchmark_replay is not None
                and point_replay is not None
                else None
            )
            return rank_ci, benchmark_replay_ci, replay_ci, lift_ci

        by_candidate: dict[str, list[BenchmarkValidationObservation]] = (
            defaultdict(list)
        )
        for item in observations:
            by_candidate[item.candidate_id].append(item)
        candidate_ids = sorted(by_candidate)
        if len(candidate_ids) < 2:
            return (0.0, 0.0), None, None, None

        rng = random.Random(seed)
        rank_scores: list[float] = []
        benchmark_replay_scores: list[float] = []
        replay_scores: list[float] = []
        lift_scores: list[float] = []
        for _ in range(samples):
            sampled: list[BenchmarkValidationObservation] = []
            for _candidate in candidate_ids:
                selected_id = rng.choice(candidate_ids)
                sampled.extend(by_candidate[selected_id])
            rank_score = cls._spearman(
                [item.benchmark_score for item in sampled],
                [item.future_score for item in sampled],
            )
            rank_scores.append(rank_score)
            sampled_replay = [
                item for item in sampled if item.replay_score is not None
            ]
            if len(sampled_replay) < 2:
                continue
            benchmark_replay_score = cls._spearman(
                [item.benchmark_score for item in sampled_replay],
                [item.future_score for item in sampled_replay],
            )
            replay_score = cls._spearman(
                [
                    float(item.replay_score)
                    for item in sampled_replay
                    if item.replay_score is not None
                ],
                [item.future_score for item in sampled_replay],
            )
            benchmark_replay_scores.append(benchmark_replay_score)
            replay_scores.append(replay_score)
            lift_scores.append(benchmark_replay_score - replay_score)
        return (
            cls._percentile_interval(rank_scores),
            (
                cls._percentile_interval(benchmark_replay_scores)
                if benchmark_replay_scores
                else None
            ),
            (
                cls._percentile_interval(replay_scores)
                if replay_scores
                else None
            ),
            cls._percentile_interval(lift_scores) if lift_scores else None,
        )

    @staticmethod
    def _percentile_interval(values: list[float]) -> tuple[float, float]:
        values.sort()
        low = values[int(0.025 * (len(values) - 1))]
        high = values[int(0.975 * (len(values) - 1))]
        return low, high

    @staticmethod
    def _mean_absolute_error(left: list[float], right: list[float]) -> float:
        return sum(abs(a - b) for a, b in zip(left, right)) / len(left)

    @classmethod
    def _spearman(cls, left: list[float], right: list[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return 0.0
        left_ranks = cls._ranks(left)
        right_ranks = cls._ranks(right)
        return cls._pearson(left_ranks, right_ranks)

    @staticmethod
    def _ranks(values: list[float]) -> list[float]:
        indexed = sorted(enumerate(values), key=lambda item: item[1])
        ranks = [0.0] * len(values)
        start = 0
        while start < len(indexed):
            end = start + 1
            while end < len(indexed) and indexed[end][1] == indexed[start][1]:
                end += 1
            average = (start + 1 + end) / 2.0
            for index in range(start, end):
                ranks[indexed[index][0]] = average
            start = end
        return ranks

    @staticmethod
    def _pearson(left: list[float], right: list[float]) -> float:
        mean_left = sum(left) / len(left)
        mean_right = sum(right) / len(right)
        numerator = sum(
            (a - mean_left) * (b - mean_right)
            for a, b in zip(left, right)
        )
        left_scale = math.sqrt(
            sum((value - mean_left) ** 2 for value in left)
        )
        right_scale = math.sqrt(
            sum((value - mean_right) ** 2 for value in right)
        )
        if left_scale == 0.0 or right_scale == 0.0:
            return 0.0
        return numerator / (left_scale * right_scale)

    @classmethod
    def _classification_metrics(
        cls,
        predicted_scores: list[float],
        actual_scores: list[float],
        threshold: float,
    ) -> tuple[float, float]:
        predicted = [score >= threshold for score in predicted_scores]
        actual = [score >= threshold for score in actual_scores]
        agreement = sum(
            expected == observed
            for expected, observed in zip(predicted, actual)
        ) / len(actual)
        predicted_pass = sum(predicted) / len(predicted)
        actual_pass = sum(actual) / len(actual)
        expected_agreement = (
            predicted_pass * actual_pass
            + (1.0 - predicted_pass) * (1.0 - actual_pass)
        )
        if expected_agreement == 1.0:
            return agreement, 1.0 if agreement == 1.0 else 0.0
        kappa = (agreement - expected_agreement) / (
            1.0 - expected_agreement
        )
        return agreement, kappa

    @staticmethod
    def _failure_recall(
        predicted_scores: list[float],
        actual_scores: list[float],
        threshold: float,
    ) -> float:
        actual_failures = [
            index
            for index, score in enumerate(actual_scores)
            if score < threshold
        ]
        if not actual_failures:
            return 1.0
        detected = sum(
            predicted_scores[index] < threshold
            for index in actual_failures
        )
        return detected / len(actual_failures)
