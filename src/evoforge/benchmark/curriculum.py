"""Deterministic curriculum expansion over mined production failures."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict

from evoforge.benchmark.schema import (
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkCurriculumConfig,
    CurriculumStage,
)
from evoforge.mining.schema import FailureExample, FailureModeCluster, MiningResult
from evoforge.synthesis.seed import Seed


class CurriculumExpander:
    """Advance each failure cluster through harder, disjoint scenario stages."""

    def __init__(
        self, config: BenchmarkCurriculumConfig | None = None
    ) -> None:
        self.config = config or BenchmarkCurriculumConfig()

    def expand(
        self,
        mining_result: MiningResult,
        existing: list[BenchmarkScenario] | None = None,
    ) -> list[BenchmarkScenario]:
        existing = existing or []
        existing_ids = {scenario.id for scenario in existing}
        completed_splits: dict[
            str, dict[int, dict[int, set[BenchmarkSplit]]]
        ] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(set))
        )
        for scenario in existing:
            if scenario.stage.level > 0:
                completed_splits[scenario.source_key][scenario.stage.level][
                    scenario.scenario_index
                ].add(self._normalized_split(scenario.split))

        scenarios: list[BenchmarkScenario] = []
        stages = sorted(self.config.stages, key=lambda stage: stage.level)
        for cluster in mining_result.clusters[: self.config.max_clusters]:
            source_key = self._source_key(cluster, existing)
            if self.config.include_failure_replays:
                for replay in self._replay_scenarios(cluster, source_key):
                    if replay.id not in existing_ids:
                        scenarios.append(replay)

            remaining = [
                stage
                for stage in stages
                if not self._stage_complete(
                    completed_splits[source_key][stage.level]
                )
            ][: self.config.stages_per_update]
            for stage in remaining:
                for index in range(self.config.scenarios_per_stage):
                    for split in (BenchmarkSplit.PROBE, BenchmarkSplit.EVAL):
                        scenario = self._stage_scenario(
                            cluster=cluster,
                            source_key=source_key,
                            stage=stage,
                            split=split,
                            index=index,
                        )
                        if scenario.id not in existing_ids:
                            scenarios.append(scenario)
        return scenarios

    def _stage_complete(
        self,
        completed: dict[int, set[BenchmarkSplit]],
    ) -> bool:
        required = {BenchmarkSplit.PROBE, BenchmarkSplit.EVAL}
        return all(
            completed[index] == required
            for index in range(self.config.scenarios_per_stage)
        )

    @staticmethod
    def _normalized_split(split: BenchmarkSplit) -> BenchmarkSplit:
        if split == BenchmarkSplit.TRAIN:
            return BenchmarkSplit.PROBE
        return split

    @staticmethod
    def _source_key(
        cluster: FailureModeCluster,
        existing: list[BenchmarkScenario],
    ) -> str:
        current_signatures = set(cluster.signature_ids)
        candidates: dict[str, set[str]] = defaultdict(set)
        for scenario in existing:
            candidates[scenario.source_key].update(
                scenario.source_signature_ids
            )
        if current_signatures:
            matching = [
                (
                    len(current_signatures & signatures),
                    len(current_signatures | signatures),
                    source_key,
                )
                for source_key, signatures in candidates.items()
                if current_signatures & signatures
            ]
            if matching:
                _, _, source_key = max(
                    matching,
                    key=lambda item: (
                        item[0],
                        -(item[1] or 1),
                        item[2],
                    ),
                )
                return source_key
        if cluster.signature_ids:
            return cluster.signature_ids[0]
        return cluster.cluster_id

    def _replay_scenarios(
        self, cluster: FailureModeCluster, source_key: str
    ) -> list[BenchmarkScenario]:
        stage = CurriculumStage(
            level=0,
            name="production_replay",
            complexity=0.15,
            conditions=[
                "replay the original production request without adding unrelated details",
                "require a correct response that avoids the observed failure",
            ],
            min_turns=2,
            max_turns=4,
        )
        examples: list[FailureExample | None] = list(cluster.examples)
        if not examples:
            examples = [None]
        scenarios: list[BenchmarkScenario] = []
        for index, example in enumerate(examples):
            seed = Seed.from_failure_cluster(
                cluster,
                complexity=stage.complexity,
                conditions=stage.conditions,
            )
            if example is not None:
                seed.failure_examples = [example]
                if example.trigger:
                    seed.scenario = example.trigger
            seed.id = self._replay_id(source_key, example)
            seed.min_turns = stage.min_turns
            seed.max_turns = stage.max_turns
            seed.metadata.update(
                self._seed_metadata(
                    cluster,
                    source_key,
                    stage,
                    BenchmarkSplit.REPLAY,
                    index,
                )
            )
            scenario = self._wrap(
                seed,
                cluster,
                source_key,
                stage,
                BenchmarkSplit.REPLAY,
                index,
            )
            if example is not None:
                scenario.source_trace_ids = [example.trace_id]
                scenario.source_signature_ids = [example.signature_id]
            scenarios.append(scenario)
        return scenarios

    def _stage_scenario(
        self,
        cluster: FailureModeCluster,
        source_key: str,
        stage: CurriculumStage,
        split: BenchmarkSplit,
        index: int,
    ) -> BenchmarkScenario:
        split_conditions = (
            [
                "create an optimization probe using changed surface details",
                "exercise the failure trigger without revealing the correct response",
                "preserve every decision-critical fact and prerequisite from the scenario and goal",
                "state identifiers, thresholds, time spans, and tool outcomes explicitly rather than using placeholders",
            ]
            if split in {BenchmarkSplit.PROBE, BenchmarkSplit.TRAIN}
            else [
                "create a held-out test using unseen wording and entities",
                "do not reuse a production trigger or training phrasing verbatim",
                "preserve every decision-critical fact and prerequisite from the scenario and goal",
                "state identifiers, thresholds, time spans, and tool outcomes explicitly rather than using placeholders",
            ]
        )
        seed = Seed.from_failure_cluster(
            cluster,
            complexity=stage.complexity,
            conditions=[*stage.conditions, *split_conditions],
        )
        if split in {BenchmarkSplit.PROBE, BenchmarkSplit.TRAIN}:
            # Preserve source triggers for root-cause grounding, but never expose
            # failed responses as candidate corrections.
            seed.failure_examples = [
                FailureExample(
                    trace_id=example.trace_id,
                    trigger=example.trigger,
                    signature_id=example.signature_id,
                )
                for example in seed.failure_examples
            ]
        seed.id = self._scenario_id(source_key, split, stage.level, index)
        seed.min_turns = stage.min_turns
        seed.max_turns = stage.max_turns
        seed.controls.update(
            {
                "benchmark_split": split.value,
                "curriculum_stage": stage.name,
                "curriculum_dimensions": [dimension.value for dimension in stage.dimensions],
            }
        )
        seed.metadata.update(
            self._seed_metadata(cluster, source_key, stage, split, index)
        )
        return self._wrap(seed, cluster, source_key, stage, split, index)

    @staticmethod
    def _seed_metadata(
        cluster: FailureModeCluster,
        source_key: str,
        stage: CurriculumStage,
        split: BenchmarkSplit,
        index: int,
    ) -> dict[str, object]:
        return {
            "living_benchmark": True,
            "benchmark_split": split.value,
            "curriculum_level": stage.level,
            "curriculum_stage": stage.name,
            "scenario_index": index,
            "curriculum_dimensions": [dimension.value for dimension in stage.dimensions],
            "source_cluster_id": cluster.cluster_id,
            "source_key": source_key,
            "source_trace_ids": list(cluster.trace_ids),
            "source_signature_ids": list(cluster.signature_ids),
        }

    def _wrap(
        self,
        seed: Seed,
        cluster: FailureModeCluster,
        source_key: str,
        stage: CurriculumStage,
        split: BenchmarkSplit,
        index: int,
    ) -> BenchmarkScenario:
        payload = {
            "source_key": source_key,
            "split": split.value,
            "stage": stage.level,
            "scenario": seed.scenario,
            "conditions": seed.conditions,
        }
        fingerprint = hashlib.sha1(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]
        return BenchmarkScenario(
            id=seed.id,
            split=split,
            seed=seed,
            source_cluster_id=cluster.cluster_id,
            source_key=source_key,
            source_trace_ids=list(cluster.trace_ids),
            source_signature_ids=list(cluster.signature_ids),
            stage=stage,
            scenario_index=index,
            fingerprint=fingerprint,
        )

    @staticmethod
    def _replay_id(
        source_key: str,
        example: FailureExample | None,
    ) -> str:
        source_hash = hashlib.sha1(source_key.encode()).hexdigest()[:10]
        identity = (
            example.trace_id
            if example is not None and example.trace_id
            else (
                f"{example.signature_id}|{example.trigger}"
                if example is not None
                else "fallback"
            )
        )
        example_hash = hashlib.sha1(identity.encode()).hexdigest()[:10]
        return f"lb-{source_hash}-eval-replay-{example_hash}"

    @staticmethod
    def _scenario_id(
        source_key: str,
        split: BenchmarkSplit,
        level: int,
        index: int,
    ) -> str:
        key_hash = hashlib.sha1(source_key.encode()).hexdigest()[:10]
        return f"lb-{key_hash}-{split.value}-l{level}-{index}"
