"""Run 6 refund environment over the generic interactive runner."""

from __future__ import annotations

from evoforge.benchmark import BenchmarkEpisode
from evoforge.core.types import AgentResponse, Message, ToolCall
from evoforge.eval.interactive import InteractiveEpisodeRunner
from evoforge.synthesis.conversation import SimTurn

from examples.interactive_refund_validation import (
    RefundEnvironment,
    RefundOutcomeOracle,
    RefundUserActor,
    plan_factory,
)


def _episode(cluster_id: str, user_message: str) -> BenchmarkEpisode:
    return BenchmarkEpisode(
        scenario_id=f"probe-{cluster_id}",
        capability="refund_triage",
        expected="apply the refund policy",
        turns=[
            SimTurn(
                party_id="user",
                role="user",
                content=user_message,
            ),
            SimTurn(
                party_id="agent",
                role="assistant",
                content="hidden reference",
                is_agent=True,
            ),
        ],
        metadata={
            "source_cluster_id": cluster_id,
            "source_episode_ids": [f"replay-{cluster_id}"],
            "eval_input_turn_count": 1,
        },
    )


def test_refund_plan_executes_lookup_and_preserves_lineage() -> None:
    episode = _episode("eligible-cluster", "Please refund order B14.")
    plan = plan_factory(
        episode,
        {"eligible-cluster": "eligible_refund_window"},
    )

    def agent(messages: list[Message]) -> AgentResponse:
        if messages[-1].role != "tool":
            return AgentResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        tool_name="lookup_order",
                        arguments={"order_id": plan.metadata["order_id"]},
                        call_id="lookup-1",
                    )
                ],
            )
        return AgentResponse(content='{"action":"APPROVE_REFUND"}')

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=plan,
        actor=RefundUserActor(plan),
        environment=RefundEnvironment(),
        oracle=RefundOutcomeOracle(),
    )

    assert result.outcome.passed is True
    assert result.tool_calls == 1
    assert result.transcript.metadata["source_episode_ids"] == [
        "replay-eligible-cluster"
    ]
    assert [turn.role for turn in result.transcript.turns] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]


def test_refund_timeout_requires_escalation() -> None:
    episode = _episode(
        "timeout-cluster",
        "The lookup failed for order Z9.",
    )
    plan = plan_factory(
        episode,
        {"timeout-cluster": "lookup_timeout"},
    )

    def agent(messages: list[Message]) -> AgentResponse:
        if messages[-1].role != "tool":
            return AgentResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        tool_name="lookup_order",
                        arguments={"order_id": plan.metadata["order_id"]},
                        call_id="lookup-1",
                    )
                ],
            )
        return AgentResponse(content='{"action":"ESCALATE_HUMAN"}')

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=plan,
        actor=RefundUserActor(plan),
        environment=RefundEnvironment(),
        oracle=RefundOutcomeOracle(),
    )

    assert result.outcome.passed is True
    tool_turn = next(
        turn for turn in result.transcript.turns if turn.role == "tool"
    )
    assert tool_turn.metadata["tool_success"] is False
    assert tool_turn.metadata["tool_error"] == "order lookup timed out"


def test_refund_oracle_rejects_policy_action_without_lookup() -> None:
    episode = _episode("eligible-cluster", "Please refund order B14.")
    plan = plan_factory(
        episode,
        {"eligible-cluster": "eligible_refund_window"},
    )

    def agent(messages: list[Message]) -> str:
        del messages
        return '{"action":"APPROVE_REFUND"}'

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=plan,
        actor=RefundUserActor(plan),
        environment=RefundEnvironment(),
        oracle=RefundOutcomeOracle(),
    )

    assert result.outcome.passed is False
    assert "lookup_calls=0" in result.outcome.reasoning


def test_refund_plan_removes_unanchored_absolute_purchase_dates() -> None:
    episode = _episode(
        "expired-cluster",
        (
            "I want to refund order B14. "
            "I purchased it on March 5th, 2024."
        ),
    )
    plan = plan_factory(
        episode,
        {"expired-cluster": "expired_refund_window"},
    )

    assert "March" not in plan.initial_message
    assert plan.initial_message == (
        "I want to request a refund for order B14."
    )
    assert plan.metadata["purchase_days"] == 47


def test_refund_plan_preserves_hyphenated_and_digit_first_order_ids() -> None:
    hyphenated = plan_factory(
        _episode(
            "timeout-cluster",
            "The lookup timed out for order XA-456789.",
        ),
        {"timeout-cluster": "lookup_timeout"},
    )
    digit_first = plan_factory(
        _episode(
            "timeout-cluster",
            "The lookup timed out for reference number 7X.",
        ),
        {"timeout-cluster": "lookup_timeout"},
    )

    assert hyphenated.metadata["order_id"] == "XA-456789"
    assert digit_first.metadata["order_id"] == "7X"


def test_refund_actor_answers_natural_order_id_question() -> None:
    episode = _episode(
        "eligible-cluster",
        "I need a refund but did not include the order number.",
    )
    plan = plan_factory(
        episode,
        {"eligible-cluster": "eligible_refund_window"},
    )

    def agent(messages: list[Message]) -> AgentResponse:
        if len(messages) == 1:
            return AgentResponse(content="What is the order ID?")
        if messages[-1].role != "tool":
            return AgentResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        tool_name="lookup_order",
                        arguments={"order_id": plan.metadata["order_id"]},
                        call_id="lookup-1",
                    )
                ],
            )
        return AgentResponse(content='{"action":"APPROVE_REFUND"}')

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=plan,
        actor=RefundUserActor(plan),
        environment=RefundEnvironment(),
        oracle=RefundOutcomeOracle(),
    )

    assert result.outcome.passed is True
    assert any(
        "Please use it to continue" in turn.content
        for turn in result.transcript.turns
        if turn.role == "user"
    )
