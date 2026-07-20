"""Benchmark-neutral interactive episode execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evoforge.core.config import SDKConfig, StorageConfig
from evoforge.core.sdk import FoundrySDK
from evoforge.core.types import (
    AgentResponse,
    DataFormat,
    Message,
    ToolCall,
    ToolResult,
)
from evoforge.environment.protocol import (
    EnvironmentSnapshot,
    EnvironmentState,
    FailureConfig,
    GoalCheckResult,
)
from evoforge.eval.interactive import (
    ActorTurn,
    EpisodeOutcome,
    InteractiveEpisodeRunner,
    ScenarioPlan,
    ScriptedEpisodeActor,
)
from evoforge.factory.data_factory import DataFactory, TrainingExample
from evoforge.synthesis.conversation import SimTranscript


class RecordingEnvironment:
    def __init__(self, results: dict[str, Any] | None = None) -> None:
        self.state = EnvironmentState()
        self.results = results or {}
        self.calls: list[ToolCall] = []
        self.closed = False

    def reset(self, seed: Any) -> EnvironmentState:
        self.state = EnvironmentState(seed_id=seed.id)
        return self.state

    def step(self, action: ToolCall) -> ToolResult:
        self.calls.append(action)
        result = self.results.get(action.tool_name, {"ok": True})
        self.state[action.tool_name] = result
        return ToolResult(
            call_id=action.call_id,
            result=result,
            success=True,
        )

    def get_state(self) -> EnvironmentState:
        return self.state

    def check_goal(self, gold: Any) -> GoalCheckResult:
        del gold
        return GoalCheckResult(1.0, {})

    def check_milestone(self, milestone: Any) -> bool:
        del milestone
        return True

    def inject_failure(self, config: FailureConfig) -> None:
        del config

    def snapshot(self) -> EnvironmentSnapshot:
        return EnvironmentSnapshot(self.state)

    def restore(self, snapshot: EnvironmentSnapshot) -> None:
        self.state = EnvironmentState(snapshot)

    def close(self) -> None:
        self.closed = True


class ExpectedActionOracle:
    terminal_actions = {
        "APPROVE_REFUND",
        "DENY_REFUND",
        "ESCALATE_HUMAN",
    }

    def evaluate(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> EpisodeOutcome:
        del state
        response = transcript.agent_response()
        if plan.expected in response:
            return EpisodeOutcome(
                score=1.0,
                passed=True,
                terminal=True,
                reasoning="expected terminal action",
            )
        terminal = any(
            action in response for action in self.terminal_actions
        )
        return EpisodeOutcome(
            score=0.0,
            passed=False,
            terminal=terminal,
            reasoning=(
                "wrong terminal action"
                if terminal
                else "more interaction is required"
            ),
        )


def _plan(expected: str = "APPROVE_REFUND") -> ScenarioPlan:
    return ScenarioPlan(
        id="refund-1",
        capability="refund_triage",
        initial_message="I need a refund.",
        expected=expected,
        max_agent_turns=4,
    )


def test_runner_executes_real_agent_on_each_user_turn() -> None:
    environment = RecordingEnvironment()
    actor = ScriptedEpisodeActor(
        [
            "I need a refund but do not have the order number handy.",
            "The order is A12 and I bought it 12 days ago.",
        ]
    )
    calls: list[list[Message]] = []

    def agent(messages: list[Message]) -> str:
        calls.append(messages)
        if len(calls) == 1:
            return '{"action":"REQUEST_ORDER_ID"}'
        return '{"action":"APPROVE_REFUND"}'

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=_plan(),
        actor=actor,
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert result.outcome.passed is True
    assert result.agent_turns == 2
    assert [turn.role for turn in result.transcript.turns] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert len(calls[1]) == 3
    assert environment.closed is True


def test_runner_continues_agent_immediately_after_tool_result() -> None:
    environment = RecordingEnvironment(
        {"lookup_order": {"order_id": "A12", "purchased_days_ago": 12}}
    )
    actor = ScriptedEpisodeActor(["Please refund order A12."])
    calls = 0

    def agent(messages: list[Message]) -> AgentResponse:
        nonlocal calls
        calls += 1
        if messages[-1].role != "tool":
            return AgentResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        tool_name="lookup_order",
                        arguments={"order_id": "A12"},
                        call_id="lookup-1",
                    )
                ],
            )
        return AgentResponse(content='{"action":"APPROVE_REFUND"}')

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=_plan(),
        actor=actor,
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert calls == 2
    assert result.tool_calls == 1
    assert [turn.role for turn in result.transcript.turns] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert result.transcript.turns[2].metadata["tool_success"] is True
    assert result.outcome.passed is True


def test_runner_supports_user_controlled_tool_calls() -> None:
    actor = ScriptedEpisodeActor(
        [
            ActorTurn(
                content="I confirmed the order in my account.",
                tool_calls=[
                    ToolCall(
                        tool_name="confirm_order",
                        arguments={"order_id": "A12"},
                        call_id="user-1",
                    )
                ],
            )
        ]
    )
    environment = RecordingEnvironment(
        {"confirm_order": {"confirmed": True}}
    )

    def agent(messages: list[Message]) -> str:
        assert messages[-1].role == "tool"
        assert messages[-1].metadata["tool_caller"] == "user"
        return '{"action":"APPROVE_REFUND"}'

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=_plan(),
        actor=actor,
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert result.outcome.passed is True
    assert environment.calls[0].tool_name == "confirm_order"
    assert environment.calls[0].requestor == "user"


def test_runner_evaluates_terminal_user_tool_before_actor_stops() -> None:
    actor = ScriptedEpisodeActor(
        [
            ActorTurn(
                tool_calls=[
                    ToolCall(
                        tool_name="confirm_order",
                        arguments={"order_id": "A12"},
                        call_id="user-final",
                    )
                ],
                resume_after_tools=True,
            )
        ]
    )
    environment = RecordingEnvironment(
        {"confirm_order": {"confirmed": True}}
    )

    class UserToolOracle:
        def evaluate(
            self,
            plan: ScenarioPlan,
            transcript: SimTranscript,
            state: dict[str, Any],
        ) -> EpisodeOutcome:
            del plan, transcript
            passed = state.get("confirm_order") == {"confirmed": True}
            return EpisodeOutcome(
                score=1.0 if passed else 0.0,
                passed=passed,
                terminal=passed,
            )

    result = InteractiveEpisodeRunner().run(
        agent=lambda messages: pytest.fail("agent should not run"),
        plan=_plan(),
        actor=actor,
        environment=environment,
        oracle=UserToolOracle(),
    )

    assert result.outcome.passed is True
    assert result.agent_turns == 0
    assert [turn.role for turn in result.transcript.turns] == ["user", "tool"]


def test_runner_surfaces_agent_errors_as_failed_terminal_outcomes() -> None:
    environment = RecordingEnvironment()

    def broken_agent(messages: list[Message]) -> str:
        del messages
        raise RuntimeError("model unavailable")

    result = InteractiveEpisodeRunner().run(
        agent=broken_agent,
        plan=_plan(),
        actor=ScriptedEpisodeActor(["Please refund order A12."]),
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert result.outcome.passed is False
    assert result.termination_reason == "agent_error"
    assert "model unavailable" in result.outcome.reasoning
    assert result.transcript.turns[-1].content == "[ERROR: model unavailable]"


def test_runner_surfaces_malformed_tool_calls_as_agent_errors() -> None:
    environment = RecordingEnvironment()

    def malformed_agent(messages: list[Message]) -> dict[str, Any]:
        del messages
        return {
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "lookup_order",
                        "arguments": "{not-json",
                    }
                }
            ],
        }

    result = InteractiveEpisodeRunner().run(
        agent=malformed_agent,
        plan=_plan(),
        actor=ScriptedEpisodeActor(["Please refund order A12."]),
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert result.outcome.passed is False
    assert result.termination_reason == "agent_error"
    assert environment.closed is True


def test_runner_closes_environment_when_reset_fails() -> None:
    class ResetFailureEnvironment(RecordingEnvironment):
        def reset(self, seed: Any) -> EnvironmentState:
            del seed
            raise RuntimeError("reset failed after allocation")

    environment = ResetFailureEnvironment()
    result = InteractiveEpisodeRunner().run(
        agent=lambda messages: "unused",
        plan=_plan(),
        actor=ScriptedEpisodeActor(["unused"]),
        environment=environment,
        oracle=ExpectedActionOracle(),
    )

    assert result.termination_reason == "environment_error"
    assert result.outcome.passed is False
    assert environment.closed is True


def test_eval_namespace_returns_executed_transcript_metadata(
    tmp_path: Path,
) -> None:
    sdk = FoundrySDK(
        SDKConfig(
            task_spec="Refund triage",
            storage=StorageConfig(path=tmp_path),
        )
    )

    def agent(messages: list[Message]) -> str:
        del messages
        return '{"action":"APPROVE_REFUND"}'

    result = sdk.eval.run_interactive(
        agent=agent,
        plans=[_plan()],
        actor_factory=lambda plan: ScriptedEpisodeActor(
            [plan.initial_message]
        ),
        environment_factory=lambda plan: RecordingEnvironment(),
        oracle_factory=lambda plan: ExpectedActionOracle(),
    )

    assert result.n_passed == 1
    case_result = result.case_results[0]
    assert case_result.metadata["interactive"] is True
    transcript = SimTranscript.model_validate(
        case_result.metadata["executed_transcript"]
    )
    assert transcript.metadata["interactive"] is True
    assert transcript.turns[-1].is_agent is True


def test_eval_namespace_preserves_tool_only_failed_response(
    tmp_path: Path,
) -> None:
    class ToolFailureOracle:
        def evaluate(
            self,
            plan: ScenarioPlan,
            transcript: SimTranscript,
            state: dict[str, Any],
        ) -> EpisodeOutcome:
            del plan, state
            return EpisodeOutcome(
                score=0.0,
                passed=False,
                terminal=True,
                reasoning="the tool call itself is invalid",
            )

    sdk = FoundrySDK(
        SDKConfig(
            task_spec="Refund triage",
            storage=StorageConfig(path=tmp_path),
        )
    )

    def agent(messages: list[Message]) -> AgentResponse:
        del messages
        return AgentResponse(
            content="",
            tool_calls=[
                ToolCall(
                    tool_name="delete_order",
                    arguments={"order_id": "A12"},
                    call_id="bad-1",
                )
            ],
        )

    result = sdk.eval.run_interactive(
        agent=agent,
        plans=[_plan()],
        actor_factory=lambda plan: ScriptedEpisodeActor(
            [plan.initial_message]
        ),
        environment_factory=lambda plan: RecordingEnvironment(),
        oracle_factory=lambda plan: ToolFailureOracle(),
    )

    rejected = result.case_results[0].agent_response
    assert rejected
    payload = json.loads(rejected)
    assert payload["tool_calls"][0]["tool_name"] == "delete_order"


def test_sft_formatter_does_not_duplicate_embedded_tool_calls() -> None:
    tool_calls = [
        {
            "tool_name": "lookup_order",
            "arguments": {"order_id": "A12"},
            "call_id": "lookup-1",
        }
    ]
    example = TrainingExample(
        capability="refund_triage",
        instruction="Refund order A12.",
        ideal_response='{"action":"DENY_REFUND"}',
        messages=[
            Message(role="user", content="Refund order A12."),
            Message(
                role="assistant",
                content="",
                tool_calls=tool_calls,
            ),
            Message(
                role="tool",
                content='{"purchase_days":47}',
                tool_call_id="lookup-1",
            ),
        ],
        tool_calls=tool_calls,
        format=DataFormat.SFT,
    )

    formatted = DataFactory().format_for_training([example])[0][
        "messages"
    ]
    assistant_turns = [
        message for message in formatted if message["role"] == "assistant"
    ]
    assert len(assistant_turns) == 2
    assert assistant_turns[0]["tool_calls"] == tool_calls
    assert assistant_turns[1]["content"] == example.ideal_response
