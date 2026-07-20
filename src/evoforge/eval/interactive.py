"""Benchmark-neutral interactive episode execution.

The runner in this module owns no domain, benchmark, or model assumptions. A
scenario plan supplies the goal, an actor supplies user turns, an environment
executes tool calls, and an oracle evaluates the resulting world state and
conversation.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from evoforge.core.types import (
    AgentResponse,
    Message,
    ScoringMethod,
    ToolCall,
    ToolResult,
)
from evoforge.environment.protocol import EnvironmentProtocol
from evoforge.synthesis.conversation import SimTranscript, SimTurn


class ScenarioPlan(BaseModel):
    """Benchmark-neutral plan for one interactive episode."""

    id: str
    capability: str
    initial_message: str
    expected: str = ""
    max_agent_turns: int = Field(default=6, ge=1)
    scoring_method: ScoringMethod = ScoringMethod.LLM_JUDGE
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_transcript(cls, transcript: SimTranscript) -> "ScenarioPlan":
        """Create an interactive plan from a canonical transcript or episode."""

        raw_limit = transcript.metadata.get(
            "eval_input_turn_count",
            len(transcript.turns),
        )
        try:
            limit = max(0, min(int(raw_limit), len(transcript.turns)))
        except (TypeError, ValueError):
            limit = len(transcript.turns)
        prefix = transcript.turns[:limit]
        initial = next(
            (
                turn.content
                for turn in prefix
                if not turn.is_agent and turn.role == "user"
            ),
            "",
        )
        raw_max_turns = transcript.metadata.get("max_agent_turns", 6)
        try:
            max_agent_turns = max(1, int(raw_max_turns))
        except (TypeError, ValueError):
            max_agent_turns = 6
        return cls(
            id=transcript.scenario_id,
            capability=transcript.capability,
            initial_message=initial,
            expected=transcript.expected,
            max_agent_turns=max_agent_turns,
            scoring_method=transcript.scoring_method,
            metadata={
                **transcript.metadata,
                "source_episode_id": transcript.scenario_id,
                "episode_labels": transcript.labels,
            },
        )


class ActorTurn(BaseModel):
    """One user-side turn, optionally including user-controlled tool calls."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    resume_after_tools: bool = False
    done: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class EpisodeActor(Protocol):
    """Produces the next non-agent turn from the observed episode state."""

    party_id: str
    role: str

    def next_turn(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> ActorTurn | None:
        """Return the next turn, or ``None`` when the actor is finished."""
        ...


class EpisodeOutcome(BaseModel):
    """Oracle verdict for the current interactive trajectory."""

    score: float = Field(ge=0.0, le=1.0)
    passed: bool
    terminal: bool
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class OutcomeOracle(Protocol):
    """Evaluates the trajectory and decides whether the episode is terminal."""

    def evaluate(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> EpisodeOutcome:
        """Evaluate the current transcript and environment state."""
        ...


EpisodeEnvironment = EnvironmentProtocol
AgentFn = Callable[[list[Message]], Any]


class InteractiveEpisodeResult(BaseModel):
    """Full result of executing one interactive scenario."""

    plan: ScenarioPlan
    transcript: SimTranscript
    outcome: EpisodeOutcome
    termination_reason: str
    agent_turns: int
    tool_calls: int
    latency_ms: float

    def response_under_test(self) -> str:
        """Render the final assistant turn, preserving structured tool calls."""

        for turn in reversed(self.transcript.turns):
            if not turn.is_agent and turn.role != "assistant":
                continue
            raw_calls = turn.metadata.get("tool_calls", [])
            calls = raw_calls if isinstance(raw_calls, list) else []
            if calls:
                return json.dumps(
                    {
                        "content": turn.content,
                        "tool_calls": calls,
                    },
                    sort_keys=True,
                )
            return turn.content
        return ""


class PlanEpisodeActor:
    """Actor that emits only the plan's initial user message."""

    party_id = "user"
    role = "user"

    def __init__(self) -> None:
        self._emitted = False

    def next_turn(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> ActorTurn | None:
        del transcript, state
        if self._emitted:
            return None
        self._emitted = True
        return ActorTurn(content=plan.initial_message, done=True)


class ScriptedEpisodeActor:
    """Deterministic actor for offline tests and controlled studies."""

    party_id = "user"
    role = "user"

    def __init__(
        self,
        turns: list[str | ActorTurn],
        *,
        party_id: str = "user",
        role: str = "user",
    ) -> None:
        self.party_id = party_id
        self.role = role
        self._turns = [
            turn if isinstance(turn, ActorTurn) else ActorTurn(content=turn)
            for turn in turns
        ]
        self._index = 0

    def next_turn(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> ActorTurn | None:
        del plan, transcript, state
        if self._index >= len(self._turns):
            return None
        turn = self._turns[self._index].model_copy(deep=True)
        self._index += 1
        if self._index >= len(self._turns):
            turn.done = True
        return turn


class InteractiveEpisodeRunner:
    """Execute a real agent in a user-agent-tool loop."""

    def run(
        self,
        *,
        agent: AgentFn,
        plan: ScenarioPlan,
        actor: EpisodeActor,
        environment: EpisodeEnvironment,
        oracle: OutcomeOracle,
    ) -> InteractiveEpisodeResult:
        started = time.perf_counter()
        transcript = SimTranscript(
            scenario_id=plan.id,
            capability=plan.capability,
            expected=plan.expected,
            scoring_method=plan.scoring_method,
            simulator=type(actor).__name__,
            metadata={
                **plan.metadata,
                "interactive": True,
                "max_agent_turns": plan.max_agent_turns,
            },
        )
        outcome = EpisodeOutcome(
            score=0.0,
            passed=False,
            terminal=False,
            reasoning="episode has not reached a terminal outcome",
        )
        termination_reason = "actor_finished"
        agent_turns = 0
        tool_calls = 0
        actor_tool_resumptions = 0

        try:
            state = dict(environment.reset(plan))
        except Exception as exc:  # noqa: BLE001 - surfaced as a failed episode
            outcome = EpisodeOutcome(
                score=0.0,
                passed=False,
                terminal=True,
                reasoning=f"environment reset failed: {exc}",
                metadata={
                    "error": str(exc),
                    "exception_type": type(exc).__name__,
                },
            )
            termination_reason = "environment_error"
            transcript.metadata.update(
                {
                    "termination_reason": termination_reason,
                    "environment_state": {},
                    "agent_turns": 0,
                    "tool_calls_executed": 0,
                    "outcome": outcome.model_dump(mode="json"),
                }
            )
            try:
                return InteractiveEpisodeResult(
                    plan=plan,
                    transcript=transcript,
                    outcome=outcome,
                    termination_reason=termination_reason,
                    agent_turns=0,
                    tool_calls=0,
                    latency_ms=round(
                        (time.perf_counter() - started) * 1000,
                        1,
                    ),
                )
            finally:
                environment.close()

        try:
            while agent_turns < plan.max_agent_turns:
                actor_turn = actor.next_turn(plan, transcript, state)
                if actor_turn is None:
                    break
                actor_calls = self._route_tool_calls(
                    actor_turn.tool_calls,
                    actor.role,
                )
                transcript.turns.append(
                    SimTurn(
                        party_id=actor.party_id,
                        role=actor.role,
                        content=actor_turn.content,
                        is_agent=False,
                        metadata={
                            "turn_index": len(transcript.turns),
                            "interactive_execution": True,
                            "tool_calls": [
                                call.model_dump(mode="json")
                                for call in actor_calls
                            ],
                            **actor_turn.metadata,
                        },
                    )
                )
                if actor_calls:
                    tool_calls += self._execute_tools(
                        transcript,
                        actor_calls,
                        environment,
                        actor.party_id,
                        actor.role,
                    )
                    state = dict(environment.get_state())
                    outcome = oracle.evaluate(plan, transcript, state)
                    if outcome.terminal:
                        termination_reason = "oracle_terminal"
                        break
                    if actor_turn.resume_after_tools:
                        actor_tool_resumptions += 1
                        if actor_tool_resumptions >= plan.max_agent_turns:
                            termination_reason = "max_actor_tool_turns"
                            break
                        continue

                while agent_turns < plan.max_agent_turns:
                    response, error = self._call_agent(
                        agent,
                        self._messages(transcript),
                        agent_turns,
                    )
                    response = response.model_copy(
                        update={
                            "tool_calls": self._route_tool_calls(
                                response.tool_calls,
                                "assistant",
                            )
                        }
                    )
                    agent_turns += 1
                    transcript.turns.append(
                        SimTurn(
                            party_id="agent",
                            role="assistant",
                            content=response.content,
                            is_agent=True,
                            metadata={
                                "turn_index": len(transcript.turns),
                                "interactive_execution": True,
                                "agent_execution": True,
                                "tool_calls": [
                                    call.model_dump(mode="json")
                                    for call in response.tool_calls
                                ],
                                **response.metadata,
                            },
                        )
                    )
                    if error is not None:
                        outcome = EpisodeOutcome(
                            score=0.0,
                            passed=False,
                            terminal=True,
                            reasoning=f"agent execution failed: {error}",
                            metadata={"error": error},
                        )
                        termination_reason = "agent_error"
                        break

                    if response.tool_calls:
                        tool_calls += self._execute_tools(
                            transcript,
                            response.tool_calls,
                            environment,
                            "agent",
                            "assistant",
                        )
                        state = dict(environment.get_state())

                    outcome = oracle.evaluate(plan, transcript, state)
                    if outcome.terminal:
                        termination_reason = "oracle_terminal"
                        break
                    if not response.tool_calls:
                        break

                if outcome.terminal:
                    break
                if actor_turn.done:
                    termination_reason = "actor_finished"
                    break
            else:
                termination_reason = "max_agent_turns"

            if not outcome.terminal:
                outcome = EpisodeOutcome(
                    score=0.0,
                    passed=False,
                    terminal=True,
                    reasoning=(
                        f"episode ended without a terminal oracle verdict "
                        f"({termination_reason})"
                    ),
                    metadata={
                        **outcome.metadata,
                        "last_oracle_reasoning": outcome.reasoning,
                    },
                )
            final_state = dict(environment.get_state())
            transcript.metadata.update(
                {
                    "termination_reason": termination_reason,
                    "environment_state": final_state,
                    "agent_turns": agent_turns,
                    "tool_calls_executed": tool_calls,
                    "outcome": outcome.model_dump(mode="json"),
                }
            )
        finally:
            environment.close()

        return InteractiveEpisodeResult(
            plan=plan,
            transcript=transcript,
            outcome=outcome,
            termination_reason=termination_reason,
            agent_turns=agent_turns,
            tool_calls=tool_calls,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    @staticmethod
    def _call_agent(
        agent: AgentFn,
        messages: list[Message],
        turn_index: int,
    ) -> tuple[AgentResponse, str | None]:
        try:
            raw = agent(messages)
            response = InteractiveEpisodeRunner._coerce_agent_response(
                raw,
                turn_index,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as an explicit failed episode
            return AgentResponse(content=f"[ERROR: {exc}]"), str(exc)
        return response, None

    @staticmethod
    def _coerce_agent_response(raw: Any, turn_index: int) -> AgentResponse:
        if isinstance(raw, AgentResponse):
            return raw
        if isinstance(raw, str):
            return AgentResponse(content=raw)
        if isinstance(raw, Mapping):
            content = str(raw.get("content", ""))
            calls = [
                InteractiveEpisodeRunner._coerce_tool_call(
                    item,
                    turn_index,
                    index,
                )
                for index, item in enumerate(raw.get("tool_calls", []) or [])
            ]
            metadata = raw.get("metadata", {})
            return AgentResponse(
                content=content,
                tool_calls=calls,
                metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
            )
        return AgentResponse(content=str(raw))

    @staticmethod
    def _coerce_tool_call(
        raw: Any,
        turn_index: int,
        call_index: int,
    ) -> ToolCall:
        if isinstance(raw, ToolCall):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Unsupported tool call payload: {raw!r}")

        function = raw.get("function")
        if isinstance(function, Mapping):
            tool_name = str(function.get("name", ""))
            arguments_raw = function.get("arguments", {})
        else:
            tool_name = str(raw.get("tool_name", raw.get("name", "")))
            arguments_raw = raw.get("arguments", {})
        if isinstance(arguments_raw, str):
            parsed = json.loads(arguments_raw)
            arguments = dict(parsed) if isinstance(parsed, Mapping) else {}
        elif isinstance(arguments_raw, Mapping):
            arguments = dict(arguments_raw)
        else:
            raise TypeError(
                f"Tool call arguments must be an object: {arguments_raw!r}"
            )
        if not tool_name:
            raise ValueError(f"Tool call is missing a name: {raw!r}")
        return ToolCall(
            tool_name=tool_name,
            arguments=arguments,
            call_id=str(
                raw.get("call_id", raw.get("id", ""))
                or f"call-{turn_index}-{call_index}"
            ),
        )

    @staticmethod
    def _route_tool_calls(
        calls: list[ToolCall],
        requestor: str,
    ) -> list[ToolCall]:
        trusted_requestor = (
            "assistant" if requestor == "agent" else requestor
        )
        return [
            call.model_copy(update={"requestor": trusted_requestor})
            for call in calls
        ]

    @staticmethod
    def _execute_tools(
        transcript: SimTranscript,
        calls: list[ToolCall],
        environment: EpisodeEnvironment,
        caller: str,
        requestor: str,
    ) -> int:
        for call in calls:
            routed_call = call.model_copy(update={"requestor": requestor})
            try:
                result = environment.step(routed_call)
            except Exception as exc:  # noqa: BLE001 - tool failure becomes evidence
                result = ToolResult(
                    call_id=call.call_id,
                    result=None,
                    success=False,
                    error=str(exc),
                    metadata={"exception_type": type(exc).__name__},
                )
            content = (
                result.result
                if isinstance(result.result, str)
                else json.dumps(result.result, sort_keys=True)
            )
            transcript.turns.append(
                SimTurn(
                    party_id=f"tool:{call.tool_name}",
                    role="tool",
                    content=content,
                    is_agent=False,
                    metadata={
                        "turn_index": len(transcript.turns),
                        "interactive_execution": True,
                        "tool_call_id": call.call_id,
                        "tool_name": call.tool_name,
                        "tool_caller": caller,
                        "tool_success": result.success,
                        "tool_error": result.error,
                        "tool_result": result.model_dump(mode="json"),
                    },
                )
            )
        return len(calls)

    @staticmethod
    def _messages(transcript: SimTranscript) -> list[Message]:
        messages: list[Message] = []
        for turn in transcript.turns:
            metadata = dict(turn.metadata)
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
                    tool_calls=(
                        tool_calls
                        if isinstance(tool_calls, list) and tool_calls
                        else None
                    ),
                    metadata={
                        "party_id": turn.party_id,
                        "is_agent": turn.is_agent,
                        **metadata,
                    },
                )
            )
        return messages


__all__ = [
    "ActorTurn",
    "EpisodeActor",
    "EpisodeEnvironment",
    "EpisodeOutcome",
    "InteractiveEpisodeResult",
    "InteractiveEpisodeRunner",
    "OutcomeOracle",
    "PlanEpisodeActor",
    "ScenarioPlan",
    "ScriptedEpisodeActor",
]
