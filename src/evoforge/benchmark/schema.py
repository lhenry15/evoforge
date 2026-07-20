"""Schemas for versioned, production-derived living benchmarks."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator

from evoforge.core.types import EvalCase, EvalCaseResult, EvalRunResult, Message
from evoforge.synthesis.conversation import SimTranscript, SimTurn
from evoforge.synthesis.schema import SyntheticExample
from evoforge.synthesis.seed import Seed


class BenchmarkSplit(str, Enum):
    """Strict artifact split for benchmark generation."""

    PROBE = "probe"
    TRAIN = "train"
    EVAL = "eval"
    REPLAY = "replay"
    REGRESSION = "regression"


class CurriculumDimension(str, Enum):
    """Independent axes used to harden a production failure."""

    PHRASING = "phrasing"
    AMBIGUITY = "ambiguity"
    CONSTRAINTS = "constraints"
    MULTI_TURN = "multi_turn"
    TOOL_FAILURE = "tool_failure"
    ADVERSARIAL = "adversarial"
    BOUNDARY = "boundary"


class CurriculumStage(BaseModel):
    """One monotonic step in a failure cluster's curriculum."""

    level: int = Field(ge=0)
    name: str
    complexity: float = Field(ge=0.0, le=1.0)
    dimensions: list[CurriculumDimension] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    min_turns: int = Field(default=2, ge=1)
    max_turns: int = Field(default=4, ge=2)


def default_curriculum_stages() -> list[CurriculumStage]:
    """Progress from surface variation to adversarial stress."""

    return [
        CurriculumStage(
            level=1,
            name="variation",
            complexity=0.35,
            dimensions=[CurriculumDimension.PHRASING],
            conditions=[
                "vary names, entities, wording, and surface details",
                "preserve the original root cause while avoiding verbatim reuse",
            ],
        ),
        CurriculumStage(
            level=2,
            name="constraints",
            complexity=0.55,
            dimensions=[
                CurriculumDimension.AMBIGUITY,
                CurriculumDimension.CONSTRAINTS,
            ],
            conditions=[
                "introduce mild ambiguity that requires clarification or careful inference",
                "add a second legitimate constraint that must also be satisfied",
            ],
            min_turns=3,
            max_turns=6,
        ),
        CurriculumStage(
            level=3,
            name="interaction",
            complexity=0.75,
            dimensions=[
                CurriculumDimension.MULTI_TURN,
                CurriculumDimension.TOOL_FAILURE,
            ],
            conditions=[
                "make the task span multiple dependent turns",
                "include a recoverable tool, environment, or partial-result failure",
            ],
            min_turns=4,
            max_turns=8,
        ),
        CurriculumStage(
            level=4,
            name="stress",
            complexity=0.9,
            dimensions=[
                CurriculumDimension.ADVERSARIAL,
                CurriculumDimension.BOUNDARY,
            ],
            conditions=[
                "apply realistic time pressure or adversarial phrasing without becoming artificial",
                "exercise a rare boundary condition while preserving the user's valid goal",
            ],
            min_turns=5,
            max_turns=10,
        ),
    ]


class BenchmarkCurriculumConfig(BaseModel):
    """Controls incremental living-benchmark expansion."""

    stages: list[CurriculumStage] = Field(default_factory=default_curriculum_stages)
    stages_per_update: int = Field(default=1, ge=1)
    scenarios_per_stage: int = Field(default=1, ge=1)
    max_clusters: int = Field(default=5, ge=1)
    include_failure_replays: bool = True
    contamination_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    min_training_novelty: float = Field(default=0.2, ge=0.0, le=1.0)
    min_eval_grounding: float = Field(default=0.6, ge=0.0, le=1.0)
    max_generation_attempts: int = Field(default=3, ge=1)
    judge_votes: int = Field(default=3, ge=1)

    @model_validator(mode="after")
    def validate_stages(self) -> "BenchmarkCurriculumConfig":
        levels = [stage.level for stage in self.stages]
        if any(level < 1 for level in levels):
            raise ValueError("Configured curriculum stages must use levels >= 1.")
        if len(levels) != len(set(levels)):
            raise ValueError("Configured curriculum stage levels must be unique.")
        return self


class BenchmarkScenario(BaseModel):
    """A curriculum scenario before it is lowered to train or eval data."""

    id: str
    split: BenchmarkSplit
    seed: Seed
    source_cluster_id: str
    source_key: str
    source_trace_ids: list[str] = Field(default_factory=list)
    source_signature_ids: list[str] = Field(default_factory=list)
    stage: CurriculumStage
    scenario_index: int = Field(default=0, ge=0)
    fingerprint: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ContaminationMatch(BaseModel):
    """A train/eval pair whose inputs are too similar."""

    training_id: str
    eval_case_id: str
    similarity: float


class ContaminationReport(BaseModel):
    """Result of enforcing train/held-out isolation."""

    threshold: float = 0.85
    comparisons: int = 0
    overlaps: list[ContaminationMatch] = Field(default_factory=list)
    removed_training_ids: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        matched = {match.training_id for match in self.overlaps}
        return matched.issubset(set(self.removed_training_ids))


def benchmark_label(
    name: str,
    value: Any,
    basis: str,
    fields: dict[str, Any] | None = None,
    *,
    present: bool = True,
) -> dict[str, Any]:
    return {
        "label_name": name,
        "present": present,
        "value": value,
        "verbatim_only": False,
        "votes": "deterministic",
        "basis": basis,
        "fields": fields or {},
        "metadata": {},
    }


class BenchmarkEpisode(SimTranscript):
    """Canonical labeled conversation used by every living-benchmark pool."""

    @property
    def pool(self) -> BenchmarkSplit:
        raw = str(self.metadata.get("benchmark_split", BenchmarkSplit.EVAL.value))
        return BenchmarkSplit(raw)

    @property
    def input_turn_count(self) -> int:
        raw = self.metadata.get("eval_input_turn_count", len(self.turns))
        try:
            count = int(raw)
        except (TypeError, ValueError):
            count = len(self.turns)
        return max(0, min(count, len(self.turns)))

    @property
    def source_episode_ids(self) -> list[str]:
        raw = self.metadata.get("source_episode_ids", [])
        return [str(item) for item in raw] if isinstance(raw, list) else []

    def to_eval_case(self) -> EvalCase:
        """Lower the hidden-input prefix to the existing evaluation interface."""

        messages: list[Message] = []
        for turn in self.turns[: self.input_turn_count]:
            metadata = {
                "party_id": turn.party_id,
                "is_agent": turn.is_agent,
                **turn.metadata,
            }
            tool_call_id = metadata.pop("tool_call_id", None)
            tool_calls = metadata.pop("tool_calls", None)
            messages.append(
                Message(
                    role=turn.role,
                    content=turn.content,
                    tool_call_id=(
                        str(tool_call_id)
                        if tool_call_id is not None
                        else None
                    ),
                    tool_calls=tool_calls if isinstance(tool_calls, list) else None,
                    metadata=metadata,
                )
            )
        return EvalCase(
            id=self.scenario_id,
            messages=messages,
            expected=self.expected,
            capability=self.capability,
            scoring_method=self.scoring_method,
            scoring_rubric=(
                str(self.metadata["scoring_rubric"])
                if self.metadata.get("scoring_rubric")
                else None
            ),
            metadata={
                **self.metadata,
                "episode_id": self.scenario_id,
                "labels": self.labels,
            },
        )

    def with_result(self, result: EvalCaseResult) -> "BenchmarkEpisode":
        """Create an auditable execution transcript with the real agent turn."""

        result_label = benchmark_label(
            "evaluation_result",
            "pass" if result.passed else "fail",
            result.judge_reasoning or "scored by the configured evaluator",
            {
                "score": {
                    "value": result.score,
                    "evidence": result.judge_reasoning or "",
                },
                "passed": {
                    "value": result.passed,
                    "evidence": result.agent_response,
                },
                "latency_ms": {
                    "value": result.latency_ms,
                    "evidence": "evaluation runtime",
                },
            },
        )
        executed_raw = result.metadata.get("executed_transcript")
        executed = (
            SimTranscript.model_validate(executed_raw)
            if isinstance(executed_raw, dict)
            else None
        )
        if executed is not None:
            turns = [
                turn.model_copy(deep=True)
                for turn in executed.turns
            ]
            agent_response_index = next(
                (
                    index
                    for index in range(len(turns) - 1, -1, -1)
                    if turns[index].is_agent
                    or turns[index].role == "assistant"
                ),
                None,
            )
            if agent_response_index is None:
                executed = None
        if executed is None:
            turns = [
                turn.model_copy(deep=True)
                for turn in self.turns[: self.input_turn_count]
            ]
            turns.append(
                SimTurn(
                    party_id="agent",
                    role="assistant",
                    content=result.agent_response,
                    is_agent=True,
                    labels={"evaluation_result": result_label},
                    metadata={
                        "turn_index": len(turns),
                        "agent_execution": True,
                    },
                )
            )
            agent_response_index = len(turns) - 1
        else:
            assert agent_response_index is not None
            turns[agent_response_index].labels["evaluation_result"] = (
                result_label
            )
        labels = dict(self.labels)
        labels["evaluation_result"] = result_label
        metadata = {
            **self.metadata,
            **(executed.metadata if executed is not None else {}),
            "evaluated": True,
            "eval_input_turn_count": agent_response_index,
            "agent_response_turn_index": agent_response_index,
            "last_score": result.score,
            "last_passed": result.passed,
            "judge_reasoning": result.judge_reasoning,
        }
        return self.model_copy(
            update={
                "turns": turns,
                "labels": labels,
                "metadata": metadata,
                "simulator": (
                    executed.simulator
                    if executed is not None
                    else self.simulator
                ),
            },
            deep=True,
        )

    def with_correction(
        self,
        example: SyntheticExample,
    ) -> "BenchmarkEpisode":
        """Label an executed failure with its accepted canonical correction."""

        correction = example.ideal_response or example.chosen or ""
        correction_label = benchmark_label(
            "accepted_correction",
            correction,
            "accepted by response, quality, and contamination gates",
            {
                "format": {
                    "value": example.format.value,
                    "evidence": example.id,
                },
                "rejected": {
                    "value": example.rejected,
                    "evidence": "actual failed response",
                },
                "confidence": {
                    "value": (
                        example.quality.confidence
                        if example.quality is not None
                        else None
                    ),
                    "evidence": "synthetic quality report",
                },
            },
        )
        labels = dict(self.labels)
        labels["accepted_correction"] = correction_label
        metadata = {
            **self.metadata,
            "benchmark_split": BenchmarkSplit.REGRESSION.value,
            "probe": False,
            "heldout": False,
            "seen_regression": True,
            "exposed_to_training": True,
            "training_example_id": example.id,
            "correction_format": example.format.value,
        }
        return self.model_copy(
            update={"labels": labels, "metadata": metadata},
            deep=True,
        )

    @classmethod
    def from_eval_case(
        cls,
        case: EvalCase,
        *,
        actual_response: str = "",
        correction: SyntheticExample | None = None,
    ) -> "BenchmarkEpisode":
        """Migrate a legacy case into a labeled conversation episode."""

        turns = [
            SimTurn(
                party_id=str(
                    message.metadata.get(
                        "party_id",
                        "agent" if message.role == "assistant" else message.role,
                    )
                ),
                role=message.role,
                content=message.content,
                is_agent=bool(
                    message.metadata.get(
                        "is_agent",
                        message.role == "assistant",
                    )
                ),
                metadata={
                    **message.metadata,
                    "tool_call_id": message.tool_call_id,
                    "tool_calls": message.tool_calls,
                },
            )
            for message in case.messages
        ]
        input_turn_count = len(turns)
        reference = str(case.metadata.get("synthetic_reference", "")).strip()
        if actual_response:
            turns.append(
                SimTurn(
                    party_id="agent",
                    role="assistant",
                    content=actual_response,
                    is_agent=True,
                    labels={
                        "observed_failure": benchmark_label(
                            "observed_failure",
                            True,
                            "migrated real failed response",
                        )
                    },
                )
            )
        elif reference:
            turns.append(
                SimTurn(
                    party_id="agent",
                    role="assistant",
                    content=reference,
                    is_agent=True,
                    labels={
                        "synthetic_reference": benchmark_label(
                            "synthetic_reference",
                            reference,
                            "migrated hidden reference response",
                        )
                    },
                )
            )
        labels = {
            "benchmark_target": benchmark_label(
                "benchmark_target",
                case.expected,
                "migrated evaluation target",
            )
        }
        metadata = {
            **case.metadata,
            "eval_input_turn_count": input_turn_count,
            "scoring_rubric": case.scoring_rubric,
            "migrated_from_eval_case": True,
        }
        episode = cls(
            scenario_id=case.id,
            capability=case.capability,
            turns=turns,
            labels=labels,
            expected=case.expected,
            scoring_method=case.scoring_method,
            simulator=str(case.metadata.get("simulator", "living_benchmark")),
            metadata=metadata,
        )
        return episode.with_correction(correction) if correction else episode


class LivingBenchmarkVersion(BaseModel):
    """Immutable snapshot of a continuously evolving benchmark."""

    benchmark_id: str
    agent_name: str
    version: int = Field(ge=1)
    parent_version: Optional[int] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    scenarios: list[BenchmarkScenario] = Field(default_factory=list)
    training_examples: list[SyntheticExample] = Field(default_factory=list)
    probe_episodes: list[BenchmarkEpisode] = Field(default_factory=list)
    eval_episodes: list[BenchmarkEpisode] = Field(default_factory=list)
    replay_episodes: list[BenchmarkEpisode] = Field(default_factory=list)
    regression_episodes: list[BenchmarkEpisode] = Field(default_factory=list)
    contamination: ContaminationReport = Field(default_factory=ContaminationReport)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_cases(cls, data: Any) -> Any:
        if not isinstance(data, dict) or any(
            key in data
            for key in (
                "probe_episodes",
                "eval_episodes",
                "replay_episodes",
                "regression_episodes",
            )
        ):
            return data
        migrated = dict(data)
        eval_cases = list(migrated.get("eval_cases") or [])
        replay_cases = list(migrated.get("replay_cases") or [])
        if not replay_cases:
            replay_cases = [
                case
                for case in eval_cases
                if (
                    case.get("metadata", {})
                    if isinstance(case, dict)
                    else case.metadata
                ).get("production_replay")
            ]
        eval_cases = [
            case
            for case in eval_cases
            if not (
                case.get("metadata", {})
                if isinstance(case, dict)
                else case.metadata
            ).get("production_replay")
        ]
        scenarios = {
            str(
                scenario.get("id")
                if isinstance(scenario, dict)
                else scenario.id
            ): scenario
            for scenario in migrated.get("scenarios", [])
        }
        training = [
            (
                example
                if isinstance(example, SyntheticExample)
                else SyntheticExample.model_validate(example)
            )
            for example in migrated.get("training_examples", [])
        ]
        training_by_case = {
            str(example.metadata.get("source_case_id")): example
            for example in training
            if example.metadata.get("source_case_id")
        }

        def migrate_pool(
            cases: list[Any],
            pool: BenchmarkSplit,
        ) -> list[BenchmarkEpisode]:
            episodes: list[BenchmarkEpisode] = []
            for raw in cases:
                case = raw if isinstance(raw, EvalCase) else EvalCase.model_validate(raw)
                actual_response = ""
                correction = training_by_case.get(case.id)
                scenario = scenarios.get(case.id)
                if pool == BenchmarkSplit.REPLAY and scenario is not None:
                    seed = (
                        scenario.get("seed")
                        if isinstance(scenario, dict)
                        else scenario.seed
                    )
                    if seed is None:
                        continue
                    examples = (
                        seed.get("failure_examples", [])
                        if isinstance(seed, dict)
                        else seed.failure_examples
                    )
                    if examples:
                        example = examples[0]
                        actual_response = str(
                            example.get("response", "")
                            if isinstance(example, dict)
                            else example.response
                        )
                if pool == BenchmarkSplit.REGRESSION and correction is not None:
                    actual_response = str(
                        correction.metadata.get("failed_response", "")
                    )
                episode = BenchmarkEpisode.from_eval_case(
                    case,
                    actual_response=actual_response,
                    correction=correction,
                )
                episode.metadata["benchmark_split"] = pool.value
                episodes.append(episode)
            return episodes

        migrated["probe_episodes"] = migrate_pool(
            list(migrated.pop("probe_cases", []) or []),
            BenchmarkSplit.PROBE,
        )
        migrated["eval_episodes"] = migrate_pool(
            eval_cases,
            BenchmarkSplit.EVAL,
        )
        migrated["replay_episodes"] = migrate_pool(
            replay_cases,
            BenchmarkSplit.REPLAY,
        )
        migrated["regression_episodes"] = migrate_pool(
            list(migrated.pop("regression_cases", []) or []),
            BenchmarkSplit.REGRESSION,
        )
        migrated.pop("eval_cases", None)
        migrated.pop("replay_cases", None)
        return migrated

    @property
    def curriculum_level(self) -> int:
        levels = [scenario.stage.level for scenario in self.scenarios]
        return max(levels, default=0)

    def training_data(self) -> list[Any]:
        """Convert accepted synthetic examples for existing training backends."""

        return [example.to_training_example() for example in self.training_examples]

    @property
    def probe_cases(self) -> list[EvalCase]:
        return [episode.to_eval_case() for episode in self.probe_episodes]

    @property
    def eval_cases(self) -> list[EvalCase]:
        return [episode.to_eval_case() for episode in self.eval_episodes]

    @property
    def replay_cases(self) -> list[EvalCase]:
        return [episode.to_eval_case() for episode in self.replay_episodes]

    @property
    def regression_cases(self) -> list[EvalCase]:
        return [episode.to_eval_case() for episode in self.regression_episodes]

    def episodes(self, pool: BenchmarkSplit | str) -> list[BenchmarkEpisode]:
        normalized = BenchmarkSplit(pool)
        return {
            BenchmarkSplit.PROBE: self.probe_episodes,
            BenchmarkSplit.TRAIN: self.probe_episodes,
            BenchmarkSplit.EVAL: self.eval_episodes,
            BenchmarkSplit.REPLAY: self.replay_episodes,
            BenchmarkSplit.REGRESSION: self.regression_episodes,
        }[normalized]

    @property
    def active_cases(self) -> list[EvalCase]:
        """All cases that may be run, partitioned by evidence status."""

        return [
            *self.replay_cases,
            *self.probe_cases,
            *self.eval_cases,
            *self.regression_cases,
        ]

    @property
    def active_episodes(self) -> list[BenchmarkEpisode]:
        return [
            *self.replay_episodes,
            *self.probe_episodes,
            *self.eval_episodes,
            *self.regression_episodes,
        ]


class EpisodeTrainingResult(BaseModel):
    """Training examples derived from failed probe episodes."""

    accepted: list[SyntheticExample] = Field(default_factory=list)
    exposed_case_ids: list[str] = Field(default_factory=list)
    rejected_case_ids: list[str] = Field(default_factory=list)
    contamination: ContaminationReport = Field(default_factory=ContaminationReport)


class LivingBenchmarkRun(BaseModel):
    """A benchmark update followed by held-out evaluation."""

    benchmark: LivingBenchmarkVersion
    eval_result: EvalRunResult
    replay_result: Optional[EvalRunResult] = None
    probe_result: Optional[EvalRunResult] = None
    new_training_examples: list[SyntheticExample] = Field(default_factory=list)


class BenchmarkValidationObservation(BaseModel):
    """One candidate/target comparison against an independent future holdout."""

    candidate_id: str
    target_id: str
    benchmark_score: float = Field(ge=0.0, le=1.0)
    future_score: float = Field(ge=0.0, le=1.0)
    replay_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BenchmarkValidationCriteria(BaseModel):
    """Thresholds for a scoped criterion-validity claim."""

    pass_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    min_observations: int = Field(default=12, ge=2)
    min_rank_correlation: float = Field(default=0.6, ge=-1.0, le=1.0)
    min_failure_recall: float = Field(default=0.75, ge=0.0, le=1.0)
    min_correlation_lift_over_replay: float = Field(
        default=0.05,
        ge=-2.0,
        le=2.0,
    )
    bootstrap_samples: int = Field(default=500, ge=0)
    bootstrap_seed: int = 17


class BenchmarkValidationReport(BaseModel):
    """Evidence that a living benchmark agrees with an independent holdout."""

    n_observations: int
    n_candidates: int
    n_targets: int
    rank_correlation: float
    rank_correlation_ci95: tuple[float, float]
    benchmark_replay_subset_rank_correlation: Optional[float] = None
    benchmark_replay_subset_rank_correlation_ci95: Optional[
        tuple[float, float]
    ] = None
    replay_rank_correlation: Optional[float] = None
    replay_rank_correlation_ci95: Optional[tuple[float, float]] = None
    correlation_lift_over_replay: Optional[float] = None
    correlation_lift_ci95: Optional[tuple[float, float]] = None
    mean_absolute_error: float
    replay_mean_absolute_error: Optional[float] = None
    binary_agreement: float
    replay_binary_agreement: Optional[float] = None
    cohen_kappa: float
    replay_cohen_kappa: Optional[float] = None
    failure_recall: float
    replay_failure_recall: Optional[float] = None
    passed: bool
    criteria: BenchmarkValidationCriteria
    limitations: list[str] = Field(default_factory=list)
