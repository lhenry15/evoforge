"""Native tau2 smoke coverage for Python 3.12 integration environments."""

from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest

from evoforge.core.types import ToolCall
from evoforge.integrations.tau2 import (
    Tau2EnvironmentAdapter,
    Tau2TaskAdapter,
    evaluate_tau2_transcript,
    load_tau2_tasks,
)
from evoforge.synthesis.conversation import SimTranscript, SimTurn

pytest.importorskip("tau2")
registry = import_module("tau2.registry").registry


def test_retail_gold_actions_match_native_reward_and_restore_state() -> None:
    task = next(task for task in load_tau2_tasks("retail") if task.id == "0")
    plan = Tau2TaskAdapter(
        domain="retail",
        official_split="base",
    ).to_plan(task)
    environment = Tau2EnvironmentAdapter(
        registry.get_env_constructor("retail")(solo_mode=False),
        task,
    )
    initial_state = environment.reset(plan)
    snapshot = environment.snapshot()
    transcript = SimTranscript(
        scenario_id=plan.id,
        capability=plan.capability,
        expected=plan.expected,
        scoring_method=plan.scoring_method,
        simulator="tau2-native-gold-smoke",
        turns=[
            SimTurn(
                party_id="user",
                role="user",
                content="Execute the requested retail task.",
                is_agent=False,
            )
        ],
    )

    for index, action in enumerate(task.evaluation_criteria.actions or []):
        call = ToolCall(
            tool_name=action.name,
            arguments=action.arguments,
            call_id=f"gold-{index}",
            requestor=str(action.requestor),
        )
        transcript.turns.append(
            SimTurn(
                party_id="agent",
                role="assistant",
                content="",
                is_agent=True,
                metadata={"tool_calls": [call.model_dump(mode="json")]},
            )
        )
        result = environment.step(call)
        transcript.turns.append(
            _tool_turn(call, result.result, result.success)
        )

    transcript.turns.append(
        SimTurn(
            party_id="agent",
            role="assistant",
            content="Done.",
            is_agent=True,
        )
    )
    reward, details = evaluate_tau2_transcript(
        task,
        domain="retail",
        transcript=transcript,
    )

    assert reward == 1.0
    assert details["db_check"]["db_match"] is True
    assert environment.get_state() != initial_state
    environment.restore(snapshot)
    assert environment.get_state() == initial_state
    environment.close()


def _tool_turn(
    call: ToolCall,
    result: Any,
    success: bool,
) -> SimTurn:
    return SimTurn(
        party_id=f"tool:{call.tool_name}",
        role="tool",
        content=str(result),
        is_agent=False,
        metadata={
            "tool_call_id": call.call_id,
            "tool_name": call.tool_name,
            "tool_caller": "agent",
            "tool_success": success,
        },
    )
