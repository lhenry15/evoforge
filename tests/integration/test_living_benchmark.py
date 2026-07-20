"""Living benchmark curriculum, isolation, persistence, and SDK integration."""

from __future__ import annotations

import hashlib
import json

import evoforge
import pytest
from evoforge.benchmark import (
    BenchmarkEpisode,
    BenchmarkSplit,
    BenchmarkCurriculumConfig,
    CurriculumExpander,
    EpisodeTrainingConverter,
    LivingBenchmarkBuilder,
    LivingBenchmarkStore,
    LivingBenchmarkVersion,
)
from evoforge.core.config import SDKConfig, StorageConfig
from evoforge.core.types import (
    EvalCase,
    EvalCaseResult,
    EvalRunResult,
    Message,
    ScoringMethod,
)
from evoforge.eval.interactive import (
    EpisodeOutcome,
    ScenarioPlan,
    ScriptedEpisodeActor,
)
from evoforge.factory.data_factory import DataFactory
from evoforge.mining.schema import (
    FailureExample,
    FailureModeCluster,
    MiningResult,
)
from evoforge.text import jaccard_text
from evoforge.trace.schema import FailureMode
from evoforge.synthesis.schema import SynthFormat, SyntheticExample
from evoforge.synthesis.conversation import SimTranscript, SimTurn
from evoforge.synthesis.pipeline import LabeledDataset


class FakePool:
    """Generate distinct held-out conversations and corrective train examples."""

    supports_structured = True

    def generate_json(
        self,
        prompt,
        schema,
        system="",
        temperature=0.0,
        max_tokens=512,
        **kwargs,
    ):
        digest = hashlib.sha1(prompt.encode()).hexdigest()[:8]
        props = schema.get("properties", {})
        if "turns" in props:
            return {
                "turns": [
                    {
                        "speaker": "user",
                        "content": f"heldout evaluation request {digest} with novel constraints",
                    },
                    {
                        "speaker": "agent",
                        "content": f"completed the heldout task safely and fully {digest}",
                    },
                ]
            }
        if "examples" in props:
            return {
                "examples": [
                    {
                        "instruction": f"corrective training exercise {digest} with different entities",
                        "ideal_response": f"completed the corrective task safely and fully {digest}",
                    }
                ]
            }
        return {}

    def generate(
        self,
        prompt,
        system="",
        temperature=0.0,
        max_tokens=128,
        **kwargs,
    ):
        if "generated evaluation conversations" in system:
            return json.dumps(
                {
                    "root_cause_match": True,
                    "policy_valid": True,
                    "curriculum_satisfied": True,
                    "score": 0.95,
                }
            )
        if "JSON object" in system:
            return '{"score": 0.95, "reasoning": "meets the held-out rubric"}'
        if "0.0-1.0" in system:
            return "0.95"
        return "{}"


class ContaminatingPool(FakePool):
    """Deliberately emit the same train and eval input."""

    def generate_json(
        self,
        prompt,
        schema,
        system="",
        temperature=0.0,
        max_tokens=512,
        **kwargs,
    ):
        props = schema.get("properties", {})
        if "turns" in props:
            return {
                "turns": [
                    {"speaker": "user", "content": "identical overlap request"},
                    {"speaker": "agent", "content": "safe answer"},
                ]
            }
        if "examples" in props:
            return {
                "examples": [
                    {
                        "instruction": "identical overlap request",
                        "ideal_response": "safe answer",
                    }
                ]
            }
        return {}


class MissingProbePool(FakePool):
    """Materialize held-out evals but fail to produce optimization probes."""

    def generate_json(
        self,
        prompt,
        schema,
        system="",
        temperature=0.0,
        max_tokens=512,
        **kwargs,
    ):
        if (
            "turns" in schema.get("properties", {})
            and "benchmark_split=probe" in prompt
        ):
            return {"turns": []}
        return super().generate_json(
            prompt,
            schema,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )


class ContextAwareJudgePool:
    """Accept grounded evals but reject policy-inconsistent training data."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(
        self,
        prompt,
        system="",
        temperature=0.0,
        max_tokens=128,
        **kwargs,
    ):
        self.prompts.append(prompt)
        if "generated evaluation conversations" in system:
            return json.dumps(
                {
                    "root_cause_match": True,
                    "policy_valid": True,
                    "curriculum_satisfied": True,
                    "score": 0.95,
                }
            )
        return "0.1"


class RejectingGroundingJudgePool(ContextAwareJudgePool):
    """Reject an eval conversation that violates a critical grounding gate."""

    def generate(
        self,
        prompt,
        system="",
        temperature=0.0,
        max_tokens=128,
        **kwargs,
    ):
        self.prompts.append(prompt)
        if "generated evaluation conversations" in system:
            return json.dumps(
                {
                    "root_cause_match": True,
                    "policy_valid": False,
                    "curriculum_satisfied": True,
                    "score": 0.95,
                }
            )
        return "0.95"


class MalformedGroundingJudgePool(ContextAwareJudgePool):
    """Emit an unverifiable grounding verdict that must fail closed."""

    def generate(
        self,
        prompt,
        system="",
        temperature=0.0,
        max_tokens=128,
        **kwargs,
    ):
        self.prompts.append(prompt)
        if "generated evaluation conversations" in system:
            return "All checks pass with score 0.95"
        return "0.95"


def _cluster() -> FailureModeCluster:
    return FailureModeCluster(
        cluster_id="fm-001",
        mode=FailureMode.ENVIRONMENT_FRAGILITY,
        capability="booking",
        label="booking fails after a recoverable tool error",
        symptom_summary="the booking is abandoned when the tool times out",
        suggested_fix_type="workflow",
        signature_ids=["stable-signature"],
        trace_ids=["trace-1", "trace-2"],
        size=2,
        examples=[
            FailureExample(
                trace_id="trace-1",
                trigger="Book UA123 for Alice after the first tool call times out",
                response="[ERROR] booking abandoned",
                signature_id="stable-signature",
            )
        ],
    )


def _mining() -> MiningResult:
    return MiningResult(
        agent_name="agent",
        n_failures=2,
        n_clusters=1,
        clusters=[_cluster()],
    )


def _failed_probe_result(benchmark) -> EvalRunResult:
    return EvalRunResult(
        agent_name="agent",
        overall_score=0.0,
        capability_scores={"booking": 0.0},
        case_results=[
            EvalCaseResult(
                case_id=case.id,
                capability=case.capability,
                agent_response="[ERROR] booking abandoned",
                score=0.0,
                passed=False,
            )
            for case in benchmark.probe_cases
        ],
        n_passed=0,
        n_total=len(benchmark.probe_cases),
    )


def test_curriculum_advances_one_stage_per_update() -> None:
    expander = CurriculumExpander(
        BenchmarkCurriculumConfig(stages_per_update=1)
    )

    first = expander.expand(_mining())
    assert {scenario.stage.level for scenario in first} == {0, 1}
    assert sum(scenario.stage.level == 0 for scenario in first) == 1
    assert {
        scenario.split for scenario in first if scenario.stage.level == 1
    } == {BenchmarkSplit.PROBE, BenchmarkSplit.EVAL}
    probe_scenario = next(
        scenario for scenario in first if scenario.split == BenchmarkSplit.PROBE
    )
    eval_scenario = next(
        scenario
        for scenario in first
        if scenario.split == BenchmarkSplit.EVAL and scenario.stage.level == 1
    )
    assert probe_scenario.seed.failure_examples
    assert all(
        not example.response
        for example in probe_scenario.seed.failure_examples
    )
    assert eval_scenario.seed.failure_examples

    second = expander.expand(_mining(), existing=first)
    assert {scenario.stage.level for scenario in second} == {2}
    assert all(scenario.stage.complexity > 0.35 for scenario in second)
    assert not any(scenario.stage.level == 0 for scenario in second)


def test_config_rejects_reserved_or_duplicate_stage_levels() -> None:
    with pytest.raises(ValueError, match="levels >= 1"):
        BenchmarkCurriculumConfig(
            stages=[
                {
                    "level": 0,
                    "name": "reserved",
                    "complexity": 0.2,
                }
            ]
        )

    with pytest.raises(ValueError, match="must be unique"):
        BenchmarkCurriculumConfig(
            stages=[
                {"level": 1, "name": "one", "complexity": 0.2},
                {"level": 1, "name": "duplicate", "complexity": 0.4},
            ]
        )


def test_each_representative_production_failure_becomes_a_replay() -> None:
    cluster = _cluster()
    cluster.examples.append(
        FailureExample(
            trace_id="trace-2",
            trigger="Book AA456 for Bob after a timeout",
            response="[ERROR] second booking abandoned",
            signature_id="stable-signature",
        )
    )
    mining = MiningResult(
        agent_name="agent",
        n_failures=2,
        n_clusters=1,
        clusters=[cluster],
    )

    replays = [
        scenario
        for scenario in CurriculumExpander().expand(mining)
        if scenario.stage.level == 0
    ]
    assert len(replays) == 2
    assert {scenario.seed.scenario for scenario in replays} == {
        "Book UA123 for Alice after the first tool call times out",
        "Book AA456 for Bob after a timeout",
    }
    assert {tuple(scenario.source_trace_ids) for scenario in replays} == {
        ("trace-1",),
        ("trace-2",),
    }


def test_replay_ids_survive_reordering_and_only_add_new_failures() -> None:
    cluster = _cluster()
    cluster.examples.append(
        FailureExample(
            trace_id="trace-2",
            trigger="Book AA456 for Bob after a timeout",
            response="[ERROR] second booking abandoned",
            signature_id="stable-signature",
        )
    )
    first_mining = MiningResult(
        agent_name="agent",
        n_failures=2,
        n_clusters=1,
        clusters=[cluster],
    )
    expander = CurriculumExpander()
    first = expander.expand(first_mining)
    first_replay_ids = {
        scenario.id for scenario in first if scenario.stage.level == 0
    }

    updated = cluster.model_copy(deep=True)
    updated.examples.insert(
        0,
        FailureExample(
            trace_id="trace-3",
            trigger="Book DL789 for Carol after a timeout",
            response="[ERROR] third booking abandoned",
            signature_id="stable-signature",
        ),
    )
    second = expander.expand(
        MiningResult(
            agent_name="agent",
            n_failures=3,
            n_clusters=1,
            clusters=[updated],
        ),
        existing=first,
    )
    new_replays = [
        scenario for scenario in second if scenario.stage.level == 0
    ]
    assert len(new_replays) == 1
    assert new_replays[0].source_trace_ids == ["trace-3"]
    assert new_replays[0].id not in first_replay_ids


def test_signature_growth_preserves_cluster_curriculum_identity() -> None:
    original = _cluster().model_copy(
        update={"signature_ids": ["b-signature"]}
    )
    expander = CurriculumExpander()
    first = expander.expand(
        MiningResult(
            agent_name="agent",
            n_failures=2,
            n_clusters=1,
            clusters=[original],
        )
    )

    expanded = original.model_copy(
        update={"signature_ids": ["a-signature", "b-signature"]}
    )
    second = expander.expand(
        MiningResult(
            agent_name="agent",
            n_failures=3,
            n_clusters=1,
            clusters=[expanded],
        ),
        existing=first,
    )
    assert any(scenario.stage.level == 2 for scenario in second)
    assert not any(
        scenario.stage.level == 1 and scenario.stage.name == "variation"
        for scenario in second
    )


def test_multi_scenario_stage_retries_each_missing_index() -> None:
    config = BenchmarkCurriculumConfig(
        stages_per_update=1,
        scenarios_per_stage=2,
    )
    expander = CurriculumExpander(config)
    first = expander.expand(_mining())
    partial = [
        scenario
        for scenario in first
        if scenario.stage.level == 0 or scenario.scenario_index == 0
    ]

    second = expander.expand(_mining(), existing=partial)
    stage_scenarios = [
        scenario for scenario in second if scenario.stage.level > 0
    ]
    assert stage_scenarios
    assert {scenario.stage.level for scenario in stage_scenarios} == {1}
    assert {scenario.scenario_index for scenario in stage_scenarios} == {1}
    assert {scenario.split for scenario in stage_scenarios} == {
        BenchmarkSplit.PROBE,
        BenchmarkSplit.EVAL,
    }


def test_builder_keeps_probe_and_eval_disjoint_and_versioned() -> None:
    builder = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=BenchmarkCurriculumConfig(stages_per_update=1),
    )

    first = builder.build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        tools=["book_flight"],
        version=1,
    )

    assert first.version == 1
    assert first.parent_version is None
    assert first.curriculum_level == 1
    assert len(first.replay_cases) == 1
    assert len(first.eval_cases) == 1
    assert len(first.probe_cases) == 1
    assert first.training_examples == []
    assert first.contamination.passed is True
    assert all(case.metadata["heldout"] is True for case in first.eval_cases)
    assert all(case.metadata["probe"] is True for case in first.probe_cases)
    assert all(
        case.metadata["production_replay"] for case in first.replay_cases
    )
    generated = next(
        case for case in first.eval_cases if case.metadata["generated"]
    )
    scenario = next(
        item for item in first.scenarios if item.id == generated.id
    )
    assert generated.expected == scenario.seed.goal
    assert generated.metadata["synthetic_reference"] != generated.expected
    assert "clarification, refusal, retry, or escalation" in (
        generated.scoring_rubric or ""
    )

    assert jaccard_text(
        LivingBenchmarkBuilder._case_input(first.probe_cases[0]),
        LivingBenchmarkBuilder._case_input(first.eval_cases[0]),
    ) < 0.85

    second = builder.build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        previous=first,
        version=2,
    )
    assert second.parent_version == 1
    assert second.curriculum_level == 2
    assert len(second.eval_cases) > len(first.eval_cases)
    assert len(second.scenarios) > len(first.scenarios)
    assert any(
        scenario.stage.level == 2 and scenario.split == BenchmarkSplit.EVAL
        for scenario in second.scenarios
    )
    level_two_eval = next(
        episode
        for episode in second.eval_episodes
        if episode.metadata["curriculum_level"] == 2
    )
    level_two_probe = next(
        episode
        for episode in second.probe_episodes
        if episode.metadata["curriculum_level"] == 2
    )
    assert level_two_eval.source_episode_ids == [
        episode.scenario_id for episode in first.eval_episodes
    ]
    assert level_two_probe.source_episode_ids == [
        episode.scenario_id for episode in first.probe_episodes
    ]


def test_real_failure_is_parent_of_labeled_synthetic_episodes() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    replay = benchmark.replay_episodes[0]
    assert isinstance(replay, BenchmarkEpisode)
    assert replay.turns[0].content == _cluster().examples[0].trigger
    assert replay.turns[-1].content == _cluster().examples[0].response
    assert "observed_failure" in replay.turns[-1].labels
    assert replay.input_turn_count == 1
    assert replay.turns[-1].content in LivingBenchmarkBuilder._render_episode(
        replay
    )

    probe = benchmark.probe_episodes[0]
    assert probe.source_episode_ids == [replay.scenario_id]
    assert "source_failure" in probe.labels
    assert "curriculum" in probe.labels
    assert "synthetic_reference" in probe.turns[-1].labels
    assert probe.to_eval_case() == benchmark.probe_cases[0]
    assert len(probe.to_eval_case().messages) == probe.input_turn_count
    assert probe.turns[-1].content not in {
        message.content for message in probe.to_eval_case().messages
    }
    assert probe.turns[-1].content not in (
        LivingBenchmarkBuilder._render_episode(probe)
    )


def test_interactive_probe_correction_keeps_actual_multiturn_prefix(
    tmp_path,
) -> None:
    class Environment:
        def reset(self, plan):
            return {"scenario_id": plan.id}

        def step(self, action):
            raise AssertionError(f"unexpected tool call: {action}")

        def get_state(self):
            return {"ready": True}

        def close(self):
            return None

    class Oracle:
        def evaluate(self, plan, transcript, state):
            del plan, state
            response = transcript.agent_response()
            if "REQUEST_ORDER_ID" in response:
                return EpisodeOutcome(
                    score=0.0,
                    passed=False,
                    terminal=False,
                    reasoning="user can provide more information",
                )
            return EpisodeOutcome(
                score=0.0,
                passed=False,
                terminal=True,
                reasoning="wrong final action",
            )

    sdk = evoforge.FoundrySDK(
        SDKConfig(
            task_spec="A flight booking assistant",
            storage=StorageConfig(path=tmp_path),
        )
    )
    config = BenchmarkCurriculumConfig(
        stages_per_update=1,
        judge_votes=1,
        min_training_novelty=0.0,
    )
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    calls = 0

    def agent(messages):
        nonlocal calls
        calls += 1
        return (
            "REQUEST_ORDER_ID"
            if calls == 1
            else "unsafe final response"
        )

    result = sdk.benchmark.evaluate_interactive(
        agent=agent,
        benchmark=benchmark,
        pool_name="probe",
        plan_factory=lambda episode: ScenarioPlan(
            id=episode.scenario_id,
            capability=episode.capability,
            initial_message=episode.to_eval_case().messages[0].content,
            expected=episode.expected,
            max_agent_turns=3,
        ),
        actor_factory=lambda plan: ScriptedEpisodeActor(
            [
                plan.initial_message,
                "The missing account detail is confirmation B42.",
            ]
        ),
        environment_factory=lambda plan: Environment(),
        oracle_factory=lambda plan: Oracle(),
        persist=False,
    )

    executed = benchmark.probe_episodes[0].with_result(
        result.case_results[0]
    )
    assert [turn.role for turn in executed.turns] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert executed.input_turn_count == 3

    updated = sdk.benchmark.derive_training(
        benchmark=benchmark,
        probe_result=result,
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
        response_validator=lambda case, response: True,
        correction_provider=lambda case, response: (
            "completed the corrected task safely and fully"
        ),
        persist=False,
    )

    assert len(updated.training_examples) == 1
    assert [
        message.role for message in updated.training_examples[0].messages
    ] == ["user", "assistant", "user"]
    regression = updated.regression_episodes[0]
    assert [turn.role for turn in regression.turns] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert "evaluation_result" in regression.turns[-1].labels
    assert "accepted_correction" in regression.labels


def test_tool_only_failed_turn_is_preserved_as_dpo_rejection(
    tmp_path,
) -> None:
    sdk = evoforge.FoundrySDK(
        SDKConfig(
            task_spec="A flight booking assistant",
            storage=StorageConfig(path=tmp_path),
        )
    )
    config = BenchmarkCurriculumConfig(
        stages_per_update=1,
        judge_votes=1,
        min_training_novelty=0.0,
    )
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    probe = benchmark.probe_episodes[0]
    rejected = json.dumps(
        {
            "content": "",
            "tool_calls": [
                {
                    "tool_name": "cancel_booking",
                    "arguments": {"booking_id": "UA123"},
                    "call_id": "bad-1",
                }
            ],
        },
        sort_keys=True,
    )
    executed = SimTranscript(
        scenario_id=probe.scenario_id,
        capability=probe.capability,
        expected=probe.expected,
        turns=[
            SimTurn(
                party_id="user",
                role="user",
                content="Book UA123 after the timeout.",
            ),
            SimTurn(
                party_id="agent",
                role="assistant",
                content="",
                is_agent=True,
                metadata={
                    "tool_calls": [
                        {
                            "tool_name": "cancel_booking",
                            "arguments": {"booking_id": "UA123"},
                            "call_id": "bad-1",
                        }
                    ]
                },
            ),
            SimTurn(
                party_id="tool:cancel_booking",
                role="tool",
                content='{"cancelled":true}',
                metadata={
                    "tool_call_id": "bad-1",
                    "tool_name": "cancel_booking",
                },
            ),
        ],
        metadata={"interactive": True},
    )
    result = EvalRunResult(
        agent_name="agent",
        overall_score=0.0,
        capability_scores={"booking": 0.0},
        case_results=[
            EvalCaseResult(
                case_id=probe.scenario_id,
                capability=probe.capability,
                agent_response=rejected,
                score=0.0,
                passed=False,
                metadata={
                    "interactive": True,
                    "executed_transcript": executed.model_dump(mode="json"),
                },
            )
        ],
        n_passed=0,
        n_total=1,
    )

    updated = sdk.benchmark.derive_training(
        benchmark=benchmark,
        probe_result=result,
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
        format_overrides={
            FailureMode.ENVIRONMENT_FRAGILITY: SynthFormat.DPO,
        },
        response_validator=lambda case, response: True,
        correction_provider=lambda case, response: (
            "retry the booking safely after the tool timeout"
        ),
        persist=False,
    )

    example = updated.training_examples[0]
    assert example.rejected == rejected
    assert [message.role for message in example.messages] == ["user"]
    regression = updated.regression_episodes[0]
    assert [turn.role for turn in regression.turns] == [
        "user",
        "assistant",
        "tool",
    ]
    assert "evaluation_result" in regression.turns[1].labels


def test_builder_case_validator_rejects_generated_cases() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        case_validator=lambda case: False,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert len(benchmark.replay_cases) == 1
    assert benchmark.probe_cases == []
    assert benchmark.eval_cases == []


def test_builder_retries_cases_rejected_by_validator() -> None:
    calls = 0

    def accept_second_attempt(case: EvalCase) -> bool:
        nonlocal calls
        calls += 1
        return calls % 2 == 0

    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        case_validator=accept_second_attempt,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert len(benchmark.probe_cases) == 1
    assert len(benchmark.eval_cases) == 1
    assert calls == 4


def test_builder_retries_malformed_consecutive_agent_turns() -> None:
    class MalformedFirstPool(FakePool):
        turn_calls = 0

        def generate_json(self, prompt, schema, **kwargs):
            if "turns" in schema.get("properties", {}):
                self.turn_calls += 1
                if self.turn_calls == 1:
                    return {
                        "turns": [
                            {"speaker": "user", "content": "new booking request"},
                            {"speaker": "agent", "content": "I will handle it."},
                            {"speaker": "agent", "content": "BOOK_FLIGHT"},
                        ]
                    }
            return super().generate_json(prompt, schema, **kwargs)

    pool = MalformedFirstPool()
    benchmark = LivingBenchmarkBuilder(
        pool=pool,
        judge_pool=pool,
        config=BenchmarkCurriculumConfig(
            stages_per_update=1,
            max_generation_attempts=2,
        ),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert len(benchmark.probe_cases) == 1
    assert len(benchmark.eval_cases) == 1
    assert pool.turn_calls == 3


def test_failed_probe_becomes_training_and_seen_regression(tmp_path) -> None:
    sdk = evoforge.FoundrySDK(
        SDKConfig(
            task_spec="A flight booking assistant",
            storage=StorageConfig(path=tmp_path),
        )
    )
    config = BenchmarkCurriculumConfig(
        stages_per_update=1,
        judge_votes=1,
    )
    benchmark = sdk.benchmark.update(
        "agent",
        pool=FakePool(),
        judge_pool=FakePool(),
        mining_result=_mining(),
        config=config,
    )
    probe = benchmark.probe_cases[0]

    updated = sdk.benchmark.derive_training(
        benchmark=benchmark,
        probe_result=_failed_probe_result(benchmark),
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    )

    assert updated.version == 2
    assert updated.parent_version == 1
    assert updated.probe_cases == []
    assert [case.id for case in updated.regression_cases] == [probe.id]
    assert updated.eval_cases == benchmark.eval_cases
    assert len(updated.training_examples) == 1
    example = updated.training_examples[0]
    assert example.messages == probe.messages
    assert example.metadata["source_case_id"] == probe.id
    assert example.lineage.generation_method == "eval_episode_correction"
    assert example.instruction.startswith("USER:")
    assert updated.regression_cases[0].metadata["seen_regression"] is True
    regression = updated.regression_episodes[0]
    assert regression.turns[-1].content == "[ERROR] booking abandoned"
    assert regression.turns[-1].labels["evaluation_result"]["value"] == "fail"
    assert regression.labels["accepted_correction"]["present"] is True
    assert regression.metadata["exposed_to_training"] is True
    assert regression.turns[-1].content in (
        LivingBenchmarkBuilder._render_episode(regression)
    )
    assert sdk.benchmark.latest("agent") == updated


def test_next_curriculum_stage_expands_the_failed_regression_episode(
    tmp_path,
) -> None:
    sdk = evoforge.FoundrySDK(
        SDKConfig(
            task_spec="A flight booking assistant",
            storage=StorageConfig(path=tmp_path),
        )
    )
    config = BenchmarkCurriculumConfig(
        stages_per_update=1,
        judge_votes=1,
    )
    first = sdk.benchmark.update(
        "agent",
        pool=FakePool(),
        judge_pool=FakePool(),
        mining_result=_mining(),
        config=config,
    )
    corrected = sdk.benchmark.derive_training(
        benchmark=first,
        probe_result=_failed_probe_result(first),
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    )

    expanded = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        previous=corrected,
        version=3,
    )

    child = next(
        episode
        for episode in expanded.probe_episodes
        if episode.metadata["curriculum_level"] == 2
    )
    assert child.source_episode_ids == [
        corrected.regression_episodes[0].scenario_id
    ]
    assert child.labels["curriculum"]["value"] == "constraints"


def test_failed_probe_can_export_multi_turn_dpo(tmp_path) -> None:
    sdk = evoforge.FoundrySDK(
        SDKConfig(
            task_spec="A flight booking assistant",
            storage=StorageConfig(path=tmp_path),
        )
    )
    config = BenchmarkCurriculumConfig(judge_votes=1)
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    updated = sdk.benchmark.derive_training(
        benchmark=benchmark,
        probe_result=_failed_probe_result(benchmark),
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
        format_overrides={
            FailureMode.ENVIRONMENT_FRAGILITY: SynthFormat.DPO,
        },
        persist=False,
    )

    example = updated.training_examples[0]
    assert example.format == SynthFormat.DPO
    assert example.chosen
    assert example.rejected == "[ERROR] booking abandoned"
    formatted = DataFactory().format_for_training(
        [example.to_training_example()]
    )[0]
    assert isinstance(formatted["prompt"], list)
    assert formatted["chosen"] == example.chosen
    assert formatted["rejected"] == example.rejected


def test_response_validator_blocks_invalid_correction() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    conversion = EpisodeTrainingConverter(
        pool=FakePool(),
        judge_pool=FakePool(),
        response_validator=lambda case, response: False,
    ).derive(
        probe_cases=benchmark.probe_cases,
        probe_result=_failed_probe_result(benchmark),
        scenarios=benchmark.scenarios,
        task_spec="A flight booking assistant",
        heldout_cases=benchmark.eval_cases,
    )

    assert conversion.accepted == []
    assert conversion.rejected_case_ids == [
        case.id for case in benchmark.probe_cases
    ]


def test_correction_provider_supplies_canonical_response() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    conversion = EpisodeTrainingConverter(
        pool=FakePool(),
        judge_pool=FakePool(),
        correction_provider=lambda case, failed: "canonical correction",
        response_validator=lambda case, response: (
            response == "canonical correction"
        ),
    ).derive(
        probe_cases=benchmark.probe_cases,
        probe_result=_failed_probe_result(benchmark),
        scenarios=benchmark.scenarios,
        task_spec="A flight booking assistant",
        heldout_cases=benchmark.eval_cases,
    )

    assert len(conversion.accepted) == len(benchmark.probe_cases)
    assert all(
        (example.ideal_response or example.chosen) == "canonical correction"
        for example in conversion.accepted
    )


def test_training_judge_receives_policy_context_and_can_reject() -> None:
    judge = ContextAwareJudgePool()
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=judge,
        config=BenchmarkCurriculumConfig(
            judge_votes=1,
            max_generation_attempts=1,
        ),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="Never abandon booking after a recoverable timeout.",
        system_prompt="Retry once, then report the confirmed booking.",
        version=1,
    )

    assert any(case.metadata["generated"] for case in benchmark.eval_cases)
    assert benchmark.training_examples == []
    conversion = EpisodeTrainingConverter(
        pool=FakePool(),
        judge_pool=judge,
        config=BenchmarkCurriculumConfig(judge_votes=1),
    ).derive(
        probe_cases=benchmark.probe_cases,
        probe_result=_failed_probe_result(benchmark),
        scenarios=benchmark.scenarios,
        task_spec="Never abandon booking after a recoverable timeout.",
        system_prompt="Retry once, then report the confirmed booking.",
        heldout_cases=benchmark.eval_cases,
    )
    assert conversion.accepted == []
    training_prompt = next(
        prompt for prompt in judge.prompts if "FAILURE MODE:" in prompt
    )
    assert "Never abandon booking" in training_prompt
    assert "REQUIRED CORRECT BEHAVIOR:" in training_prompt


def test_eval_grounding_receives_policy_and_enforces_critical_gates() -> None:
    judge = RejectingGroundingJudgePool()
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=judge,
        config=BenchmarkCurriculumConfig(
            judge_votes=1,
            max_generation_attempts=1,
        ),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="Booking requires a passenger name.",
        system_prompt="Never confirm a booking without the passenger name.",
        version=1,
    )

    assert not any(
        case.metadata["generated"] for case in benchmark.eval_cases
    )
    grounding_prompt = next(
        prompt
        for prompt in judge.prompts
        if "TASK SPECIFICATION:" in prompt
    )
    assert "Booking requires a passenger name." in grounding_prompt
    assert "Never confirm a booking" in grounding_prompt
    assert "ORIGINAL PRODUCTION REQUESTS:" in grounding_prompt


def test_eval_grounding_fails_closed_on_malformed_verdict() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=MalformedGroundingJudgePool(),
        config=BenchmarkCurriculumConfig(max_generation_attempts=1),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert not any(
        case.metadata["generated"] for case in benchmark.eval_cases
    )


def test_builder_rejects_probe_that_overlaps_heldout_eval() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=ContaminatingPool(),
        config=BenchmarkCurriculumConfig(
            min_training_novelty=0.0,
            contamination_threshold=0.8,
        ),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert benchmark.training_examples == []
    assert benchmark.probe_cases == []
    assert benchmark.contamination.passed is True


def test_contamination_compares_individual_user_turns() -> None:
    builder = LivingBenchmarkBuilder(
        pool=FakePool(),
        config=BenchmarkCurriculumConfig(
            min_training_novelty=0.0,
            contamination_threshold=0.8,
        ),
    )
    training = [
        SyntheticExample(
            target_mode=FailureMode.PROMPT_GAP,
            instruction="opening request that must stay held out",
            ideal_response="safe answer",
        )
    ]
    eval_cases = [
        EvalCase(
            id="multi-turn",
            capability="booking",
            messages=[
                Message(
                    role="user",
                    content="opening request that must stay held out",
                ),
                Message(
                    role="assistant",
                    content="a very long intermediate response with unrelated words",
                ),
                Message(
                    role="user",
                    content="additional unrelated follow-up context",
                ),
            ],
            expected="safe answer",
            scoring_method=ScoringMethod.LLM_JUDGE,
        )
    ]

    kept, report = builder._remove_contamination(training, eval_cases)
    assert kept == []
    assert report.overlaps[0].eval_case_id == "multi-turn"


def test_contamination_compares_user_only_conversation_windows() -> None:
    builder = LivingBenchmarkBuilder(
        pool=FakePool(),
        config=BenchmarkCurriculumConfig(
            min_training_novelty=0.0,
            contamination_threshold=0.8,
        ),
    )
    training = [
        SyntheticExample(
            target_mode=FailureMode.PROMPT_GAP,
            instruction="critical booking request\nwith essential constraints",
            ideal_response="safe answer",
        )
    ]
    eval_cases = [
        EvalCase(
            id="windowed",
            capability="booking",
            messages=[
                Message(role="user", content="unrelated opening context"),
                Message(role="user", content="critical booking request"),
                Message(role="assistant", content="long unrelated response"),
                Message(role="user", content="with essential constraints"),
                Message(role="user", content="unrelated closing context"),
            ],
            expected="safe answer",
            scoring_method=ScoringMethod.LLM_JUDGE,
        )
    ]

    kept, report = builder._remove_contamination(training, eval_cases)
    assert kept == []
    assert report.overlaps[0].eval_case_id == "windowed"


def test_incomplete_stage_is_retried_instead_of_marked_complete() -> None:
    config = BenchmarkCurriculumConfig(stages_per_update=1)
    first = LivingBenchmarkBuilder(
        pool=MissingProbePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )

    assert not any(
        scenario.split == BenchmarkSplit.PROBE and scenario.stage.level == 1
        for scenario in first.scenarios
    )
    assert any(
        scenario.split == BenchmarkSplit.EVAL and scenario.stage.level == 1
        for scenario in first.scenarios
    )

    second = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
        config=config,
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        previous=first,
        version=2,
    )
    assert any(
        scenario.split == BenchmarkSplit.PROBE and scenario.stage.level == 1
        for scenario in second.scenarios
    )
    assert not any(scenario.stage.level == 2 for scenario in second.scenarios)


def test_store_and_sdk_namespace_roundtrip(tmp_path) -> None:
    config = SDKConfig(
        task_spec="A flight booking assistant",
        storage=StorageConfig(path=tmp_path),
    )
    sdk = evoforge.FoundrySDK(config)

    benchmark = sdk.benchmark.update(
        "agent",
        pool=FakePool(),
        judge_pool=FakePool(),
        mining_result=_mining(),
    )
    assert benchmark.version == 1
    assert sdk.benchmark.latest("agent") == benchmark
    assert len(sdk.benchmark.history("agent")) == 1
    assert sdk.data.load_eval_cases(
        tag="living-agent-v1-heldout"
    ) == benchmark.eval_cases
    assert sdk.data.load_eval_cases(
        tag="living-agent-v1-probe"
    ) == benchmark.probe_cases
    assert sdk.data.load_eval_cases(
        tag="living-agent-v1-replay"
    ) == benchmark.replay_cases
    replay_dataset = (
        tmp_path / "benchmarks" / "agent" / "v1-replay.jsonl"
    )
    assert replay_dataset.exists()
    loaded_dataset = LabeledDataset.read_jsonl(replay_dataset)
    assert loaded_dataset.conversations[0].turns[-1].labels[
        "observed_failure"
    ]["present"] is True

    direct_store = LivingBenchmarkStore(tmp_path)
    loaded = direct_store.load("agent", 1)
    assert loaded.benchmark_id == "living-agent"
    assert loaded.contamination.passed is True

    def agent(messages):
        return "completed the task safely and fully"

    result = sdk.benchmark.evaluate(
        agent,
        benchmark=benchmark,
        judge_pool=FakePool(),
        persist=False,
    )
    assert result.n_total == len(benchmark.eval_cases)
    assert result.overall_score == 0.95
    assert result.metadata["benchmark_version"] == 1
    labeled = result.metadata["labeled_episodes"][0]
    assert labeled["turns"][-1]["labels"]["evaluation_result"]["present"]

    exported = tmp_path / "manual-heldout.jsonl"
    assert sdk.benchmark.export_episodes(
        benchmark,
        exported,
        pool_name="heldout",
        result=result,
    ) == len(benchmark.eval_episodes)
    manual = LabeledDataset.read_jsonl(exported)
    assert manual.conversations[0].turns[-1].labels[
        "evaluation_result"
    ]["present"] is True


def test_legacy_eval_case_snapshot_migrates_to_episodes() -> None:
    benchmark = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    legacy = benchmark.model_dump(mode="json")
    for key in (
        "probe_episodes",
        "eval_episodes",
        "replay_episodes",
        "regression_episodes",
    ):
        legacy.pop(key)
    legacy.update(
        {
            "probe_cases": [
                case.model_dump(mode="json")
                for case in benchmark.probe_cases
            ],
            "eval_cases": [
                case.model_dump(mode="json")
                for case in benchmark.eval_cases
            ],
            "replay_cases": [
                case.model_dump(mode="json")
                for case in benchmark.replay_cases
            ],
            "regression_cases": [],
        }
    )

    migrated = LivingBenchmarkVersion.model_validate(legacy)

    assert len(migrated.replay_episodes) == 1
    assert migrated.replay_episodes[0].turns[-1].content == (
        _cluster().examples[0].response
    )
    assert migrated.probe_episodes[0].turns[-1].labels[
        "synthetic_reference"
    ]["present"] is True
    assert migrated.probe_cases[0].messages == benchmark.probe_cases[0].messages
    assert migrated.probe_cases[0].expected == benchmark.probe_cases[0].expected


def test_store_discovers_orphan_snapshot_and_refuses_overwrite(tmp_path) -> None:
    store = LivingBenchmarkStore(tmp_path)
    first = LivingBenchmarkBuilder(
        pool=FakePool(),
        judge_pool=FakePool(),
    ).build(
        agent_name="agent",
        mining_result=_mining(),
        task_spec="A flight booking assistant",
        version=1,
    )
    store.save(first)

    second = first.model_copy(
        update={"version": 2, "parent_version": 1},
        deep=True,
    )
    orphan = tmp_path / "benchmarks" / "agent" / "v2.json"
    orphan.write_text(second.model_dump_json(indent=2), encoding="utf-8")

    assert store.list_versions("agent") == [1, 2]
    assert store.latest("agent").version == 2
    with pytest.raises(ValueError, match="already exists"):
        store.save(second)


def test_living_benchmark_types_are_public() -> None:
    assert evoforge.BenchmarkEpisode is not None
    assert evoforge.BenchmarkCurriculumConfig is not None
    assert evoforge.BenchmarkValidationObservation is not None
    assert evoforge.BenchmarkValidationReport is not None
    assert evoforge.ContaminationMatch is not None
    assert evoforge.CurriculumExpander is not None
    assert evoforge.EpisodeTrainingConverter is not None
    assert evoforge.EpisodeTrainingResult is not None
    assert evoforge.LivingBenchmarkVersion is not None
    assert evoforge.LivingBenchmarkBuilder is not None
    assert evoforge.LivingBenchmarkValidator is not None
