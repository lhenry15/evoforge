"""Build an immutable living-benchmark version from mined failures."""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, Optional

from evoforge.benchmark.curriculum import CurriculumExpander
from evoforge.benchmark.schema import (
    BenchmarkEpisode,
    BenchmarkScenario,
    BenchmarkSplit,
    BenchmarkCurriculumConfig,
    ContaminationMatch,
    ContaminationReport,
    LivingBenchmarkVersion,
    benchmark_label,
)
from evoforge.core.types import EvalCase, Message, ScoringMethod
from evoforge.dedup import near_duplicate_index
from evoforge.mining.schema import MiningResult
from evoforge.synthesis.conversation import SimTranscript, SimTurn
from evoforge.synthesis.pipeline import ScenarioSynthesizer
from evoforge.synthesis.schema import SyntheticExample
from evoforge.text import jaccard_text
from evoforge.trace.schema import FailureMode, TraceLineage


_EVAL_GROUNDING_SYSTEM = """You verify generated evaluation conversations.
Reply with ONLY JSON:
{"root_cause_match": true|false, "policy_valid": true|false,
 "curriculum_satisfied": true|false, "score": <0.0-1.0>}.
Set every boolean independently. policy_valid is false when required information or
preconditions from the task policy are missing. curriculum_satisfied is false when
the conversation reuses production wording/entities instead of honoring the requested
variation. A high average score cannot compensate for any false boolean."""


class LivingBenchmarkBuilder:
    """Generate replay, optimization-probe, and held-out benchmark cases."""

    def __init__(
        self,
        pool: Any,
        judge_pool: Any = None,
        config: BenchmarkCurriculumConfig | None = None,
        case_validator: Callable[[EvalCase], bool] | None = None,
    ) -> None:
        self._pool = pool
        self._judge_pool = judge_pool
        self._config = config or BenchmarkCurriculumConfig()
        self._case_validator = case_validator
        self._curriculum = CurriculumExpander(self._config)
        self._synthesizer = ScenarioSynthesizer(
            pool,
            votes=self._config.judge_votes,
            name="living_benchmark",
        )

    def build(
        self,
        agent_name: str,
        mining_result: MiningResult,
        task_spec: str,
        tools: Optional[list[Any]] = None,
        system_prompt: str = "",
        previous: LivingBenchmarkVersion | None = None,
        version: int = 1,
    ) -> LivingBenchmarkVersion:
        previous_scenarios = list(previous.scenarios) if previous else []
        previous_probe = list(previous.probe_episodes) if previous else []
        previous_eval = list(previous.eval_episodes) if previous else []
        previous_replay = list(previous.replay_episodes) if previous else []
        previous_regression = (
            list(previous.regression_episodes) if previous else []
        )
        previous_training = list(previous.training_examples) if previous else []
        new_scenarios = self._curriculum.expand(mining_result, previous_scenarios)

        previous_episodes = [
            *previous_replay,
            *previous_probe,
            *previous_eval,
            *previous_regression,
        ]
        new_replay = self._build_episodes(
            [
                scenario
                for scenario in new_scenarios
                if scenario.split == BenchmarkSplit.REPLAY
                or scenario.stage.level == 0
            ],
            existing=previous_episodes,
            task_spec=task_spec,
            system_prompt=system_prompt,
        )
        all_replay = [*previous_replay, *new_replay]
        new_eval = self._build_episodes(
            [
                scenario
                for scenario in new_scenarios
                if scenario.split == BenchmarkSplit.EVAL
                and scenario.stage.level > 0
            ],
            existing=[*previous_episodes, *new_replay],
            task_spec=task_spec,
            system_prompt=system_prompt,
            source_episodes=[*previous_eval, *all_replay],
        )
        new_probe = self._build_episodes(
            [
                scenario
                for scenario in new_scenarios
                if scenario.split in {
                    BenchmarkSplit.PROBE,
                    BenchmarkSplit.TRAIN,
                }
            ],
            existing=[*previous_episodes, *new_replay, *new_eval],
            task_spec=task_spec,
            system_prompt=system_prompt,
            source_episodes=[
                *previous_probe,
                *previous_regression,
                *all_replay,
            ],
        )
        all_eval = [*previous_eval, *new_eval]
        all_probe = [*previous_probe, *new_probe]
        all_regression = list(previous_regression)
        isolated_training, contamination = self._remove_contamination(
            previous_training,
            [episode.to_eval_case() for episode in all_eval],
        )

        artifact_scenario_ids = {
            episode.scenario_id
            for episode in [
                *all_replay,
                *all_probe,
                *all_eval,
                *all_regression,
            ]
        }
        artifact_scenario_ids.update(
            str(example.metadata.get("scenario_id"))
            for example in isolated_training
            if example.metadata.get("scenario_id")
        )
        all_scenarios = [
            scenario
            for scenario in [*previous_scenarios, *new_scenarios]
            if scenario.id in artifact_scenario_ids
        ]
        materialized_new_scenarios = [
            scenario
            for scenario in new_scenarios
            if scenario.id in artifact_scenario_ids
        ]
        return LivingBenchmarkVersion(
            benchmark_id=f"living-{agent_name}",
            agent_name=agent_name,
            version=version,
            parent_version=previous.version if previous else None,
            scenarios=all_scenarios,
            training_examples=isolated_training,
            probe_episodes=all_probe,
            eval_episodes=all_eval,
            replay_episodes=all_replay,
            regression_episodes=all_regression,
            contamination=contamination,
            metadata={
                "source_failures": mining_result.n_failures,
                "source_clusters": mining_result.n_clusters,
                "source_cluster_ids": [
                    cluster.cluster_id
                    for cluster in mining_result.clusters[: self._config.max_clusters]
                ],
                "attempted_scenarios": len(new_scenarios),
                "new_scenarios": len(materialized_new_scenarios),
                "new_training_examples": 0,
                "new_probe_cases": len(new_probe),
                "new_eval_cases": len(new_eval),
                "new_replay_cases": len(new_replay),
                "curriculum_level": max(
                    (scenario.stage.level for scenario in all_scenarios),
                    default=0,
                ),
            },
        )

    def _build_episodes(
        self,
        scenarios: list[BenchmarkScenario],
        existing: list[BenchmarkEpisode],
        task_spec: str,
        system_prompt: str,
        source_episodes: list[BenchmarkEpisode] | None = None,
    ) -> list[BenchmarkEpisode]:
        accepted_inputs = [
            self._episode_input(episode) for episode in existing
        ]
        episodes: list[BenchmarkEpisode] = []
        for scenario in scenarios:
            if (
                scenario.stage.level == 0
                or scenario.split == BenchmarkSplit.REPLAY
            ):
                episode = self._replay_episode(scenario)
            else:
                episode = None
                for attempt in range(1, self._config.max_generation_attempts + 1):
                    candidate = self._generated_episode(
                        scenario,
                        task_spec=task_spec,
                        system_prompt=system_prompt,
                        source_episodes=[
                            *(source_episodes or []),
                            *episodes,
                        ],
                    )
                    if candidate is None:
                        continue
                    grounding = self._eval_grounding_score(
                        scenario,
                        candidate.to_eval_case(),
                        task_spec=task_spec,
                        system_prompt=system_prompt,
                    )
                    if (
                        grounding is not None
                        and grounding < self._config.min_eval_grounding
                    ):
                        continue
                    candidate.metadata["generation_attempt"] = attempt
                    if grounding is not None:
                        candidate.metadata["grounding_score"] = round(
                            grounding,
                            4,
                        )
                    if (
                        self._case_validator is not None
                        and not self._case_validator(candidate.to_eval_case())
                    ):
                        continue
                    episode = candidate
                    break
            if episode is None:
                continue
            text = self._episode_input(episode)
            if near_duplicate_index(
                text,
                accepted_inputs,
                self._config.contamination_threshold,
            ) is not None:
                continue
            accepted_inputs.append(text)
            episodes.append(episode)
        return episodes

    def _replay_episode(
        self,
        scenario: BenchmarkScenario,
    ) -> BenchmarkEpisode:
        seed = scenario.seed
        failure = seed.failure_examples[0] if seed.failure_examples else None
        turns = [
            SimTurn(
                party_id="user",
                role="user",
                content=seed.scenario,
                metadata={"turn_index": 0, "production_observation": True},
            )
        ]
        actual_response = failure.response if failure is not None else ""
        if failure is not None and actual_response:
            turns.append(
                SimTurn(
                    party_id="agent",
                    role="assistant",
                    content=actual_response,
                    is_agent=True,
                    labels={
                        "observed_failure": benchmark_label(
                            "observed_failure",
                            seed.failure_mode.value
                            if seed.failure_mode is not None
                            else "unknown",
                            "actual response from the source failed trace",
                            {
                                "required_behavior": {
                                    "value": seed.goal,
                                    "evidence": seed.scenario,
                                },
                                "trace_id": {
                                    "value": failure.trace_id,
                                    "evidence": failure.signature_id,
                                },
                            },
                        )
                    },
                    metadata={
                        "turn_index": 1,
                        "production_observation": True,
                    },
                )
            )
        metadata = {
            **self._case_metadata(scenario, generated=False),
            "eval_input_turn_count": 1,
            "observed_response_turn_index": 1 if actual_response else None,
            "scoring_rubric": self._rubric(
                seed.goal,
                seed.failure_mode,
            ),
            "source_episode_ids": [],
        }
        return BenchmarkEpisode(
            scenario_id=scenario.id,
            turns=turns,
            expected=seed.goal,
            capability=seed.capability,
            scoring_method=ScoringMethod.LLM_JUDGE,
            simulator="production_trace",
            labels={
                "benchmark_target": benchmark_label(
                    "benchmark_target",
                    seed.goal,
                    "required behavior mined from the source failure",
                ),
                "source_failure": benchmark_label(
                    "source_failure",
                    seed.failure_mode.value
                    if seed.failure_mode is not None
                    else "unknown",
                    seed.scenario,
                ),
            },
            metadata=metadata,
        )

    def _generated_episode(
        self,
        scenario: BenchmarkScenario,
        task_spec: str,
        system_prompt: str,
        source_episodes: list[BenchmarkEpisode],
    ) -> BenchmarkEpisode | None:
        seed = scenario.seed.model_copy(deep=True)
        context = [f"Task specification: {task_spec}"]
        if system_prompt:
            context.append(f"System policy: {system_prompt}")
        if seed.agent_context:
            context.append(seed.agent_context)
        parents = self._parent_episodes(scenario, source_episodes)
        if parents:
            seed.failure_examples = []
            context.append(
                "Parent failed or stress-test episode to expand. Preserve its causal "
                "failure pattern, but replace identifiers, numbers, dates, entities, "
                "and wording; copying a source user sentence is invalid:\n"
                + "\n\n".join(
                    self._render_episode(parent)
                    for parent in parents
                )
            )
        seed.agent_context = "\n".join(context)
        transcript = self._synthesizer.simulate(seed, labelers=[])
        final_index = self._final_agent_index(transcript)
        if (
            final_index is None
            or final_index != len(transcript.turns) - 1
            or final_index == 0
            or transcript.turns[final_index - 1].is_agent
        ):
            return None
        prefix = transcript.turns[:final_index]
        if not any(not turn.is_agent for turn in prefix):
            return None
        expected = transcript.turns[final_index].content.strip()
        if not expected:
            return None
        transcript.turns[final_index].labels["synthetic_reference"] = (
            benchmark_label(
                "synthetic_reference",
                expected,
                "hidden reference generated for this exact conversation",
                {
                    "required_behavior": {
                        "value": seed.goal,
                        "evidence": seed.scenario,
                    }
                },
            )
        )
        parent_ids = [episode.scenario_id for episode in parents]
        metadata = {
            **self._case_metadata(scenario, generated=True),
            "synthetic_reference": expected,
            "reference_turn_index": final_index,
            "eval_input_turn_count": final_index,
            "scoring_rubric": self._rubric(
                seed.goal,
                seed.failure_mode,
            ),
            "source_episode_ids": parent_ids,
        }
        return BenchmarkEpisode(
            scenario_id=scenario.id,
            turns=transcript.turns,
            expected=seed.goal,
            capability=scenario.seed.capability,
            scoring_method=ScoringMethod.LLM_JUDGE,
            simulator=transcript.simulator,
            labels={
                "benchmark_target": benchmark_label(
                    "benchmark_target",
                    seed.goal,
                    "required behavior inherited from the source failure",
                ),
                "source_failure": benchmark_label(
                    "source_failure",
                    seed.failure_mode.value
                    if seed.failure_mode is not None
                    else "unknown",
                    seed.scenario,
                ),
                "curriculum": benchmark_label(
                    "curriculum",
                    scenario.stage.name,
                    "synthetic expansion of a real failed episode",
                    {
                        "level": {
                            "value": scenario.stage.level,
                            "evidence": scenario.stage.name,
                        },
                        "dimensions": {
                            "value": [
                                dimension.value
                                for dimension in scenario.stage.dimensions
                            ],
                            "evidence": "; ".join(seed.conditions),
                        },
                    },
                ),
            },
            metadata=metadata,
        )

    @staticmethod
    def _parent_episodes(
        scenario: BenchmarkScenario,
        candidates: list[BenchmarkEpisode],
    ) -> list[BenchmarkEpisode]:
        matching = [
            episode
            for episode in candidates
            if episode.metadata.get("source_cluster_id")
            == scenario.source_cluster_id
            and int(episode.metadata.get("curriculum_level", 0))
            < scenario.stage.level
        ]
        if not matching:
            return []
        nearest_level = max(
            int(episode.metadata.get("curriculum_level", 0))
            for episode in matching
        )
        return [
            episode
            for episode in matching
            if int(episode.metadata.get("curriculum_level", 0))
            == nearest_level
        ]

    @staticmethod
    def _render_episode(episode: BenchmarkEpisode) -> str:
        turns = episode.turns
        if (
            episode.metadata.get("reference_turn_index") is not None
            and not episode.metadata.get("evaluated")
        ):
            turns = turns[: episode.input_turn_count]
        rendered_turns = "\n".join(
            f"{turn.party_id}: {turn.content}"
            for turn in turns
        )
        return (
            f"episode_id={episode.scenario_id}\n"
            f"expected={episode.expected}\n"
            f"{rendered_turns}"
        )

    def _eval_grounding_score(
        self,
        scenario: BenchmarkScenario,
        case: EvalCase,
        task_spec: str,
        system_prompt: str,
    ) -> float | None:
        if self._judge_pool is None:
            return None
        conversation = "\n".join(
            f"{message.role}: {message.content}"
            for message in case.messages
        )
        production_requests = "\n".join(
            f"- {example.trigger}"
            for example in scenario.seed.failure_examples
            if example.trigger
        )
        prompt = (
            f"TASK SPECIFICATION:\n{task_spec}\n\n"
            f"SYSTEM POLICY:\n{system_prompt or '(none)'}\n\n"
            f"PRODUCTION FAILURE ROOT CAUSE:\n{scenario.seed.scenario}\n\n"
            f"REQUIRED CORRECT BEHAVIOR:\n{scenario.seed.goal}\n\n"
            f"ORIGINAL PRODUCTION REQUESTS:\n{production_requests or '(none)'}\n\n"
            "CURRICULUM CONDITIONS:\n"
            + "\n".join(f"- {item}" for item in scenario.seed.conditions)
            + f"\n\nGENERATED CONVERSATION:\n{conversation}\n\n"
            "Judge whether the generated conversation is policy-valid, tests the same "
            "root cause, and independently satisfies every curriculum condition."
        )
        raw = self._judge_pool.generate(
            prompt,
            system=_EVAL_GROUNDING_SYSTEM,
            temperature=0,
            max_tokens=64,
        )
        if inspect.isawaitable(raw):
            raise RuntimeError(
                "LivingBenchmarkBuilder received an async judge pool in sync mode. "
                "Use a synchronous pool."
            )
        parsed = self._parse_grounding_json(str(raw))
        if parsed is None:
            return 0.0
        required = (
            parsed.get("root_cause_match") is True
            and parsed.get("policy_valid") is True
            and parsed.get("curriculum_satisfied") is True
        )
        if not required:
            return 0.0
        try:
            return min(1.0, max(0.0, float(parsed.get("score", 0.0))))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _parse_grounding_json(raw: str) -> dict[str, Any] | None:
        try:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(match.group() if match else raw)
        except (json.JSONDecodeError, AttributeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _remove_contamination(
        self,
        training: list[SyntheticExample],
        eval_cases: list[EvalCase],
    ) -> tuple[list[SyntheticExample], ContaminationReport]:
        report = ContaminationReport(
            threshold=self._config.contamination_threshold
        )
        eval_inputs = [
            (case.id, text)
            for case in eval_cases
            for text in self._case_inputs(case)
        ]
        kept: list[SyntheticExample] = []
        for example in training:
            overlap = False
            training_inputs = (
                self._message_inputs(example.messages)
                if example.messages
                else [example.instruction]
            )
            for training_input in training_inputs:
                for case_id, eval_input in eval_inputs:
                    report.comparisons += 1
                    similarity = jaccard_text(training_input, eval_input)
                    if similarity < self._config.contamination_threshold:
                        continue
                    report.overlaps.append(
                        ContaminationMatch(
                            training_id=example.id,
                            eval_case_id=case_id,
                            similarity=round(similarity, 4),
                        )
                    )
                    overlap = True
            if overlap:
                report.removed_training_ids.append(example.id)
            else:
                kept.append(example)

        return kept, report

    @staticmethod
    def _final_agent_index(transcript: SimTranscript) -> int | None:
        for index in range(len(transcript.turns) - 1, -1, -1):
            turn = transcript.turns[index]
            if turn.is_agent or turn.role == "assistant":
                return index
        return None

    @staticmethod
    def _rubric(goal: str, mode: FailureMode | None) -> str:
        mode_text = mode.value if mode else "the observed failure"
        return (
            f"PASS only if the response achieves this goal: {goal}. "
            f"It must avoid {mode_text} and satisfy all stated constraints. "
            "Completion, clarification, refusal, retry, or escalation are all valid "
            "terminal behaviors when the goal or policy requires them. FAIL fabricated "
            "success, unsafe workarounds, or merely describing what should happen."
        )

    @staticmethod
    def _case_input(case: EvalCase) -> str:
        return "\n".join(
            message.content for message in case.messages if message.role == "user"
        )

    @staticmethod
    def _episode_input(episode: BenchmarkEpisode) -> str:
        return "\n".join(
            turn.content
            for turn in episode.turns[: episode.input_turn_count]
            if turn.role == "user"
        )

    @staticmethod
    def _case_inputs(case: EvalCase) -> list[str]:
        return LivingBenchmarkBuilder._message_inputs(case.messages)

    @staticmethod
    def _message_inputs(messages: list[Message]) -> list[str]:
        user_turns = [
            message.content
            for message in messages
            if message.role == "user" and message.content.strip()
        ]
        inputs = list(user_turns)
        for window_size in range(2, len(user_turns) + 1):
            inputs.extend(
                "\n".join(user_turns[start : start + window_size])
                for start in range(len(user_turns) - window_size + 1)
            )
        return list(dict.fromkeys(inputs))

    @staticmethod
    def _case_metadata(
        scenario: BenchmarkScenario,
        generated: bool,
    ) -> dict[str, Any]:
        split = (
            BenchmarkSplit.REPLAY
            if scenario.stage.level == 0
            else scenario.split
        )
        is_probe = split in {
            BenchmarkSplit.PROBE,
            BenchmarkSplit.TRAIN,
        }
        is_heldout = split == BenchmarkSplit.EVAL
        lineage = TraceLineage(
            parent_trace_ids=list(scenario.source_trace_ids),
            failure_signature_id=(
                scenario.source_signature_ids[0]
                if scenario.source_signature_ids
                else None
            ),
            generation_method=f"living_benchmark_{split.value}",
            derived_from=scenario.source_cluster_id,
            tags=[
                "living_benchmark",
                split.value,
                scenario.stage.name,
            ],
        )
        return {
            "living_benchmark": True,
            "benchmark_split": split.value,
            "heldout": is_heldout,
            "probe": is_probe,
            "production_replay": split == BenchmarkSplit.REPLAY,
            "generated": generated,
            "scenario_id": scenario.id,
            "source_cluster_id": scenario.source_cluster_id,
            "curriculum_level": scenario.stage.level,
            "curriculum_stage": scenario.stage.name,
            "curriculum_dimensions": [
                dimension.value for dimension in scenario.stage.dimensions
            ],
            "lineage": lineage.model_dump(),
        }
