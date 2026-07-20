"""Tests for the optional, removable tau2 adapter boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module as load_module
from types import SimpleNamespace
from typing import Any

import pytest

from evoforge.core.types import AgentResponse, Message, ToolCall
from evoforge.eval.interactive import ActorTurn, InteractiveEpisodeRunner
from evoforge.environment.protocol import FailureConfig
from evoforge.integrations.tau2 import (
    NativeTau2MessageBridge,
    Tau2AgentAdapter,
    Tau2DependencyError,
    Tau2EnvironmentAdapter,
    Tau2OutcomeOracle,
    Tau2TaskAdapter,
    Tau2TemporalPartition,
    Tau2UserActor,
    build_tau2_temporal_manifest,
    build_tau2_episode,
    evaluate_tau2_transcript,
    load_tau2_task_splits,
    load_tau2_tasks,
    require_tau2,
    tau2_available,
    tau2_task_family,
)
from evoforge.synthesis.conversation import SimTranscript

tau2_adapter_module = load_module("evoforge.integrations.tau2.adapter")


@dataclass
class FakeNativeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    requestor: str


@dataclass
class FakeNativeMessage:
    content: str = ""
    tool_calls: list[FakeNativeToolCall] = field(default_factory=list)
    error: bool = False


class FakeMessageBridge:
    def initial_user_input(self) -> str:
        return "greeting"

    def initial_history(self, task: Any) -> list[Any]:
        del task
        return []

    def user_input(self, transcript: SimTranscript) -> Any:
        turn = transcript.turns[-1]
        if turn.role == "tool":
            return FakeNativeMessage(
                content=turn.content,
                error=not bool(turn.metadata["tool_success"]),
            )
        return FakeNativeMessage(content=turn.content)

    def actor_turn(self, message: FakeNativeMessage) -> ActorTurn:
        calls = [
            ToolCall(
                tool_name=call.name,
                arguments=call.arguments,
                call_id=call.id,
                requestor="user",
            )
            for call in message.tool_calls
        ]
        return ActorTurn(
            content=message.content,
            tool_calls=calls,
            resume_after_tools=bool(calls),
        )

    def is_user_stop(self, user: Any, message: FakeNativeMessage) -> bool:
        del user
        return message.content == "STOP"

    def tool_call(
        self,
        action: ToolCall,
        requestor: str,
    ) -> FakeNativeToolCall:
        return FakeNativeToolCall(
            id=action.call_id,
            name=action.tool_name,
            arguments=action.arguments,
            requestor=requestor,
        )

    def trajectory(self, transcript: SimTranscript) -> list[Any]:
        return list(transcript.turns)


class FakeUser:
    def get_init_state(self, message_history: list[Any]) -> list[Any]:
        return list(message_history)

    def generate_next_message(
        self,
        message: Any,
        state: list[Any],
    ) -> tuple[FakeNativeMessage, list[Any]]:
        state.append(message)
        if message == "greeting":
            response = FakeNativeMessage(
                tool_calls=[
                    FakeNativeToolCall(
                        id="user-lookup",
                        name="read_account",
                        arguments={"account_id": "A12"},
                        requestor="user",
                    )
                ]
            )
        else:
            response = FakeNativeMessage(content="My account confirms order A12.")
        state.append(response)
        return response, state

    @staticmethod
    def is_stop(message: FakeNativeMessage) -> bool:
        return message.content == "STOP"


class FakeToolkit:
    def __init__(self, name: str) -> None:
        self.name = name
        self.db = SimpleNamespace(
            model_dump=lambda mode=None: {"name": self.name}
        )

    def get_db_hash(self) -> str:
        return f"hash:{self.name}"

    def update_db(self, data: dict[str, Any]) -> None:
        self.name = str(data["name"])


class FakeEnvironment:
    def __init__(self) -> None:
        self.tools = FakeToolkit("agent")
        self.user_tools = FakeToolkit("user")
        self.calls: list[FakeNativeToolCall] = []
        self.closed = False

    def set_state(self, **kwargs: Any) -> None:
        self.reset_kwargs = kwargs

    def get_response(self, call: FakeNativeToolCall) -> FakeNativeMessage:
        self.calls.append(call)
        return FakeNativeMessage(content=f'{{"tool":"{call.name}"}}')

    def sync_tools(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def _task(task_id: str = "retail-1") -> SimpleNamespace:
    return SimpleNamespace(
        id=task_id,
        user_scenario=SimpleNamespace(
            instructions=SimpleNamespace(
                reason_for_call="Return order A12",
            )
        ),
        initial_state=None,
        description=SimpleNamespace(
            relevant_policies="Returns require an order lookup.",
        ),
        evaluation_criteria=SimpleNamespace(
            actions=[
                SimpleNamespace(name="lookup_order", requestor="assistant"),
                SimpleNamespace(name="refund_order", requestor="assistant"),
            ],
            env_assertions=[],
            reward_basis=["DB", "COMMUNICATE"],
        ),
        metadata={},
    )


def test_importing_adapter_does_not_require_tau2() -> None:
    if not tau2_available():
        with pytest.raises(Tau2DependencyError, match="Python 3.12"):
            require_tau2()


def test_task_adapter_preserves_ids_split_and_family() -> None:
    task = _task()
    plan = Tau2TaskAdapter(
        domain="retail",
        official_split="base",
    ).to_plan(task)

    assert plan.id == "tau2:retail:retail-1"
    assert plan.metadata["tau2"]["task_id"] == "retail-1"
    assert plan.metadata["tau2"]["official_split"] == "base"
    assert plan.metadata["tau2"]["family_id"] == tau2_task_family(
        task,
        "retail",
    )


def test_user_tools_resume_user_before_agent_and_route_requestors() -> None:
    task = _task()
    bridge = FakeMessageBridge()
    raw_environment = FakeEnvironment()
    environment = Tau2EnvironmentAdapter(
        raw_environment,
        task,
        bridge=bridge,
    )
    actor = Tau2UserActor(FakeUser(), task, bridge=bridge)
    oracle = Tau2OutcomeOracle(
        task,
        lambda native_task, transcript: (
            (1.0, {"reward": 1.0})
            if transcript.agent_response() == "DONE"
            else (0.0, {"reward": 0.0})
        ),
    )
    agent_calls = 0

    def agent(messages: list[Message]) -> AgentResponse:
        nonlocal agent_calls
        agent_calls += 1
        if messages[-1].role == "user":
            return AgentResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        tool_name="lookup_order",
                        arguments={"order_id": "A12"},
                        call_id="agent-lookup",
                        requestor="user",
                    )
                ],
            )
        return AgentResponse(content="DONE")

    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=Tau2TaskAdapter(domain="retail").to_plan(task),
        actor=actor,
        environment=environment,
        oracle=oracle,
    )

    assert result.outcome.passed is True
    assert agent_calls == 2
    assert [turn.role for turn in result.transcript.turns] == [
        "user",
        "tool",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [call.requestor for call in raw_environment.calls] == [
        "user",
        "assistant",
    ]
    assistant_call = next(
        turn.metadata["tool_calls"][0]
        for turn in result.transcript.turns
        if turn.role == "assistant" and turn.metadata.get("tool_calls")
    )
    assert assistant_call["requestor"] == "assistant"
    assert raw_environment.closed is True


def test_temporal_manifest_keeps_families_in_one_window() -> None:
    tasks = [
        SimpleNamespace(id=f"{family}-{index}", family=family)
        for family in ("returns", "exchange", "cancel", "shipping", "refund")
        for index in range(2)
    ]
    manifest = build_tau2_temporal_manifest(
        tasks,
        domain="retail",
        official_splits={
            task.id: (
                ["base", "train"]
                if index % 2 == 0
                else ["base", "test"]
            )
            for index, task in enumerate(tasks)
        },
        source_revision="cf71a80",
        family_resolver=lambda task, domain: f"{domain}:{task.family}",
    )

    family_windows: dict[str, set[Tau2TemporalPartition]] = {}
    for assignment in manifest.assignments:
        family_windows.setdefault(assignment.family_id, set()).add(
            assignment.partition
        )

    assert all(len(windows) == 1 for windows in family_windows.values())
    assert manifest.task_ids(Tau2TemporalPartition.HISTORICAL)
    assert manifest.task_ids(Tau2TemporalPartition.FUTURE)
    assert set(manifest.task_ids("historical")).isdisjoint(
        manifest.task_ids("future")
    )
    assert {tuple(item.official_splits) for item in manifest.assignments} == {
        ("base", "train"),
        ("base", "test"),
    }
    assert manifest.source_revision == "cf71a80"
    sealed = manifest.seal_future("private-test-secret")
    revealed = manifest.seal_future(
        "private-test-secret",
        reveal_future=True,
    )
    with pytest.raises(ValueError, match="sealed"):
        sealed.task_ids("future")
    assert all(
        item.task_id is None
        for item in sealed.assignments
        if item.partition == Tau2TemporalPartition.FUTURE
    )
    assert sealed.seed is None
    assert sealed.seed_commitment
    assert {
        item.task_commitment
        for item in sealed.assignments
        if item.partition == Tau2TemporalPartition.FUTURE
    } == {
        item.task_commitment
        for item in revealed.assignments
        if item.partition == Tau2TemporalPartition.FUTURE
    }
    assert all(
        item.task_id is None and item.family_id is None
        for item in sealed.assignments
        if item.partition
        in {
            Tau2TemporalPartition.FUTURE,
            Tau2TemporalPartition.RESERVED,
            Tau2TemporalPartition.DECOY,
        }
    )


def test_default_family_ignores_task_ids_and_instance_numbers() -> None:
    first = _task("retail-1")
    second = _task("retail-99")
    second.user_scenario.instructions.reason_for_call = "Return order B99"

    assert tau2_task_family(first, "retail") == tau2_task_family(
        second,
        "retail",
    )


def test_family_groups_target_workflow_not_incidental_reads() -> None:
    first = _task("retail-1")
    second = _task("retail-2")
    second.evaluation_criteria.actions = [
        SimpleNamespace(name="get_user_details", requestor="assistant"),
        SimpleNamespace(name="exchange_delivered_order_items", requestor="assistant"),
    ]
    first.evaluation_criteria.actions = [
        SimpleNamespace(name="find_user_id_by_name_zip", requestor="assistant"),
        SimpleNamespace(name="get_order_details", requestor="assistant"),
        SimpleNamespace(name="exchange_delivered_order_items", requestor="assistant"),
    ]
    assert tau2_task_family(first, "retail") == tau2_task_family(
        second,
        "retail",
    )

    telecom_one = SimpleNamespace(
        id="[mobile_data_issue]airplane_mode_on[PERSONA:None]",
        metadata={},
        description=None,
        evaluation_criteria=SimpleNamespace(
            actions=[SimpleNamespace(name="set_airplane_mode", requestor="user")]
        ),
    )
    telecom_two = SimpleNamespace(
        id="[mobile_data_issue]bad_vpn[PERSONA:Hard]",
        metadata={},
        description=None,
        evaluation_criteria=SimpleNamespace(
            actions=[SimpleNamespace(name="remove_vpn", requestor="user")]
        ),
    )
    assert tau2_task_family(telecom_one, "telecom") == tau2_task_family(
        telecom_two,
        "telecom",
    )

    cancellation = _task("airline-1")
    cancellation.user_scenario.instructions.reason_for_call = (
        "Please cancel my trip."
    )
    cancellation.evaluation_criteria.actions = [
        SimpleNamespace(name="cancel_reservation", requestor="assistant")
    ]
    refusal = _task("airline-2")
    refusal.user_scenario.instructions.reason_for_call = (
        "Please cancel my trip even though the policy forbids it."
    )
    refusal.evaluation_criteria.actions = [
        SimpleNamespace(name="get_reservation_details", requestor="assistant")
    ]
    assert tau2_task_family(cancellation, "airline") == tau2_task_family(
        refusal,
        "airline",
    )

    zero_action_refusal = _task("airline-3")
    zero_action_refusal.description.purpose = "Tests cancellation refusal."
    zero_action_refusal.user_scenario.instructions.reason_for_call = (
        "The trip was booked yesterday and is not eligible."
    )
    zero_action_refusal.evaluation_criteria.actions = []
    assert tau2_task_family(
        cancellation,
        "airline",
    ) == tau2_task_family(zero_action_refusal, "airline")


class FakeTauMessage:
    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        del mode
        return dict(self.__dict__)


def _native_modules() -> dict[str, Any]:
    messages = SimpleNamespace(
        AssistantMessage=FakeTauMessage,
        UserMessage=FakeTauMessage,
        ToolMessage=FakeTauMessage,
        MultiToolMessage=FakeTauMessage,
        ToolCall=FakeTauMessage,
    )
    return {
        "tau2.data_model.message": messages,
        "tau2.orchestrator.orchestrator": SimpleNamespace(
            DEFAULT_FIRST_AGENT_MESSAGE=FakeTauMessage(
                role="assistant",
                content="hello",
            )
        ),
    }


def test_native_message_bridge_converts_dual_control_trajectory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = _native_modules()
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )
    monkeypatch.setattr(tau2_adapter_module, "require_tau2", lambda: None)
    bridge = NativeTau2MessageBridge()
    initial = bridge.initial_user_input()
    task = SimpleNamespace(
        initial_state=SimpleNamespace(message_history=[initial])
    )
    assert bridge.initial_history(task)[0].content == "hello"

    native_user = FakeTauMessage(
        content="",
        tool_calls=[
            FakeTauMessage(
                id="user-call",
                name="read_account",
                arguments={"account_id": "A12"},
            )
        ],
    )
    actor_turn = bridge.actor_turn(native_user)
    assert actor_turn.resume_after_tools is True
    assert actor_turn.tool_calls[0].requestor == "user"
    assert bridge.is_user_stop(
        SimpleNamespace(is_stop=lambda message: False),
        native_user,
    ) is False
    assert bridge.is_user_stop(
        object(),
        FakeTauMessage(content="###STOP###"),
    ) is True

    transcript = SimTranscript(
        scenario_id="tau2:test",
        capability="retail",
        turns=[
            _sim_turn("system", "ignored"),
            _sim_turn(
                "user",
                "",
                tool_calls=[
                    {
                        "tool_name": "read_account",
                        "arguments": {"account_id": "A12"},
                        "call_id": "user-call",
                    }
                ],
            ),
            _sim_turn(
                "tool",
                '{"account_id":"A12"}',
                tool_call_id="user-call",
                tool_caller="user",
            ),
            _sim_turn(
                "assistant",
                "Done",
                is_agent=True,
                tool_calls=[
                    {
                        "tool_name": "lookup",
                        "arguments": {},
                        "call_id": "assistant-call",
                        "requestor": "user",
                    }
                ],
            ),
        ],
    )
    trajectory = bridge.trajectory(transcript)
    assert [message.role for message in trajectory] == [
        "user",
        "tool",
        "assistant",
    ]
    assert trajectory[0].tool_calls[0].requestor == "user"
    assert trajectory[1].requestor == "user"
    assert trajectory[2].tool_calls[0].requestor == "assistant"

    native_call = bridge.tool_call(
        ToolCall(
            tool_name="lookup",
            arguments={"id": "A12"},
            call_id="call-1",
        ),
        "assistant",
    )
    assert native_call.requestor == "assistant"
    assert bridge.user_input(transcript).content == "Done"

    transcript.turns.extend(
        [
            _sim_turn(
                "tool",
                "first",
                tool_call_id="one",
                tool_caller="user",
            ),
            _sim_turn(
                "tool",
                "second",
                tool_call_id="two",
                tool_caller="user",
            ),
        ]
    )
    multi_tool = bridge.user_input(transcript)
    assert [message.content for message in multi_tool.tool_messages] == [
        "first",
        "second",
    ]


def test_native_agent_adapter_converts_messages_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = _native_modules()
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )

    class FakeNativeAgent:
        def __init__(self) -> None:
            self.inputs: list[Any] = []

        def get_init_state(self, message_history: list[Any]) -> list[Any]:
            return list(message_history)

        def generate_next_message(
            self,
            message: Any,
            state: list[Any],
        ) -> tuple[Any, list[Any]]:
            self.inputs.append(message)
            return (
                FakeTauMessage(
                    content="",
                    tool_calls=[
                        FakeTauMessage(
                            id="lookup-1",
                            name="lookup",
                            arguments={"id": "A12"},
                        )
                    ],
                ),
                [*state, message],
            )

    native_agent = FakeNativeAgent()
    adapter = Tau2AgentAdapter(
        native_agent,
        SimpleNamespace(
            initial_state=SimpleNamespace(message_history=[])
        ),
    )

    response = adapter([Message(role="user", content="Help me")])

    assert response.tool_calls[0].tool_name == "lookup"
    assert response.tool_calls[0].arguments == {"id": "A12"}
    assert native_agent.inputs[0].role == "user"

    adapter(
        [
            Message(role="user", content="Help me"),
            Message(
                role="tool",
                content='{"id":"A12"}',
                tool_call_id="lookup-1",
                metadata={"tool_success": True},
            ),
        ]
    )
    assert native_agent.inputs[1].role == "tool"
    assert native_agent.inputs[1].id == "lookup-1"


def test_native_agent_adapter_recovers_qwen_textual_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = _native_modules()
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )

    class FakeNativeAgent:
        tools = [SimpleNamespace(name="get_user_details")]

        def get_init_state(
            self,
            message_history: list[Any],
        ) -> Any:
            return SimpleNamespace(messages=list(message_history))

        def generate_next_message(
            self,
            message: Any,
            state: Any,
        ) -> tuple[Any, Any]:
            response = FakeTauMessage(
                content=(
                    '{"type":"function","request":'
                    '{"name":"get_user_details",'
                    '"parameters":{"user_id":"user-1"}}}'
                )
            )
            state.messages.extend([message, response])
            return response, state

    adapter = Tau2AgentAdapter(
        FakeNativeAgent(),
        SimpleNamespace(
            initial_state=SimpleNamespace(message_history=[])
        ),
    )

    response = adapter([Message(role="user", content="Find my account")])

    assert response.content == ""
    assert response.tool_calls[0].tool_name == "get_user_details"
    assert response.tool_calls[0].arguments == {"user_id": "user-1"}
    rewritten = adapter._state.messages[-1]
    assert rewritten.content == ""
    assert rewritten.tool_calls[0].name == "get_user_details"


def test_native_agent_adapter_normalizes_qwen_schema_shaped_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modules = _native_modules()
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )

    class FakeNativeAgent:
        tools = [SimpleNamespace(name="list_all_product_types")]

        def get_init_state(
            self,
            message_history: list[Any],
        ) -> Any:
            return SimpleNamespace(messages=list(message_history))

        def generate_next_message(
            self,
            message: Any,
            state: Any,
        ) -> tuple[Any, Any]:
            response = FakeTauMessage(
                content=(
                    '{"name":null,"parameters":{"properties":{},'
                    '"title":"parameters","type":"object"},'
                    '"function_name":"list_all_product_types",'
                    '"type":"function"}'
                )
            )
            state.messages.extend([message, response])
            return response, state

    response = Tau2AgentAdapter(
        FakeNativeAgent(),
        SimpleNamespace(
            initial_state=SimpleNamespace(message_history=[])
        ),
    )([Message(role="user", content="List products")])

    assert response.content == ""
    assert response.tool_calls[0].tool_name == "list_all_product_types"
    assert response.tool_calls[0].arguments == {}


def test_robust_native_agent_decodes_double_encoded_tool_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMultiToolMessage:
        pass

    message_module = SimpleNamespace(
        MultiToolMessage=FakeMultiToolMessage,
        ToolCall=FakeTauMessage,
        AssistantMessage=FakeTauMessage,
    )
    raw_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(
            name="get_user_details",
            arguments='"{\\"user_id\\": \\"user-1\\"}"',
        ),
    )
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[raw_call],
                )
            )
        ]
    )
    modules = {
        "tau2.data_model.message": message_module,
        "tau2.utils.llm_utils": SimpleNamespace(
            to_litellm_messages=lambda messages: messages
        ),
        "litellm": SimpleNamespace(completion=lambda **kwargs: response),
    }
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )

    class FakeDelegate:
        tools = [
            SimpleNamespace(
                openai_schema={
                    "type": "function",
                    "function": {"name": "get_user_details"},
                }
            )
        ]
        llm = "ollama/qwen3.5:9b"
        llm_args = {"think": False}

        def get_init_state(self, message_history: list[Any]) -> Any:
            return SimpleNamespace(
                system_messages=[],
                messages=list(message_history),
            )

    robust = tau2_adapter_module._Tau2RobustLLMAgent(FakeDelegate())
    state = robust.get_init_state([])
    native_response, _ = robust.generate_next_message(
        SimpleNamespace(role="user", content="Find me"),
        state,
    )

    assert native_response.tool_calls[0].arguments == {"user_id": "user-1"}


def test_environment_protocol_helpers_and_error_paths() -> None:
    task = _task()
    bridge = FakeMessageBridge()
    raw_environment = FakeEnvironment()
    environment = Tau2EnvironmentAdapter(
        raw_environment,
        task,
        bridge=bridge,
    )
    environment.reset(SimpleNamespace())
    state = environment.get_state()["tau2"]
    goal = environment.check_goal(
        {
            "agent_db_hash": state["agent_db_hash"],
            "user_db_hash": "wrong",
        }
    )
    assert goal.score == 0.5
    assert environment.check_goal("not-a-mapping").score == 0.0
    assert environment.check_milestone(lambda native: native is raw_environment)
    assert environment.check_milestone("not-callable") is False
    with pytest.raises(NotImplementedError):
        environment.inject_failure(FailureConfig("timeout"))

    snapshot = environment.snapshot()
    raw_environment.tools.name = "mutated"
    environment.restore(snapshot)
    assert raw_environment.tools.name == "agent"

    raw_environment.get_response = lambda call: FakeNativeMessage(
        content="denied",
        error=True,
    )
    failed = environment.step(
        ToolCall(
            tool_name="refund",
            arguments={},
            call_id="failed",
        )
    )
    assert failed.success is False
    assert failed.error == "denied"


def test_oracle_native_factory_and_score_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_evaluate(
        task: Any,
        **kwargs: Any,
    ) -> tuple[float, dict[str, Any]]:
        calls.append({"task": task, **kwargs})
        return 1.5, {"reward": 1.5}

    monkeypatch.setattr(
        tau2_adapter_module,
        "evaluate_tau2_transcript",
        fake_evaluate,
    )
    task = _task()
    plan = Tau2TaskAdapter(domain="retail").to_plan(task)
    transcript = SimTranscript(
        scenario_id=plan.id,
        capability=plan.capability,
    )
    oracle = Tau2OutcomeOracle.native(
        task,
        domain="retail",
        bridge=FakeMessageBridge(),
        env_kwargs={"variant": "test"},
        strict_replay=False,
        evaluation_llm="ollama/qwen3.5:9b",
        evaluation_llm_args={"api_base": "http://localhost:11435"},
    )
    passed = oracle.evaluate(plan, transcript, {})
    assert passed.score == 1.0
    assert passed.passed is True
    assert calls[0]["strict_replay"] is False
    assert calls[0]["evaluation_llm"] == "ollama/qwen3.5:9b"
    assert calls[0]["evaluation_llm_args"] == {
        "api_base": "http://localhost:11435"
    }

    failed = Tau2OutcomeOracle(
        task,
        lambda native_task, native_transcript: (-0.5, {}),
    ).evaluate(plan, transcript, {})
    assert failed.score == 0.0
    assert failed.terminal is False


class FakeBuildEnvironment(FakeEnvironment):
    def get_user_tools(self, include: Any = None) -> list[str]:
        del include
        raise ValueError("no user tools")

    def get_tools(self) -> list[str]:
        return ["lookup"]

    def get_policy(self) -> str:
        return "retail policy"


class FakeRegistry:
    def __init__(self) -> None:
        self.environment = FakeBuildEnvironment()

    def get_env_constructor(self, domain: str) -> Any:
        assert domain == "retail"
        return lambda **kwargs: self.environment

    def get_user_constructor(self, name: str) -> Any:
        assert name == "user_simulator"
        return lambda **kwargs: SimpleNamespace(**kwargs)

    def get_tasks_loader(self, domain: str) -> Any:
        assert domain == "retail"
        return lambda split: [_task(f"{split or 'all'}-1")]

    def get_task_splits_loader(self, domain: str) -> Any:
        assert domain == "retail"
        return lambda: {"train": [1, 2], "test": [3]}


def test_native_build_and_loading_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = FakeRegistry()
    monkeypatch.setattr(tau2_adapter_module, "require_tau2", lambda: None)
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: SimpleNamespace(registry=registry),
    )

    tasks = load_tau2_tasks("retail", official_split="train")
    assert tasks[0].id == "train-1"
    assert load_tau2_task_splits("retail") == {
        "train": ["1", "2"],
        "test": ["3"],
    }
    components = build_tau2_episode(
        _task(),
        domain="retail",
        user_llm="test-user",
        env_kwargs={"variant": "test"},
    )
    assert components.plan.id == "tau2:retail:retail-1"
    assert components.assistant_tools == ("lookup",)
    assert components.domain_policy == "retail policy"

    registry.get_task_splits_loader = lambda domain: None
    assert load_tau2_task_splits("retail") == {}


def test_native_evaluator_bridge_uses_official_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeSimulationRun:
        def __init__(self, **kwargs: Any) -> None:
            captured["simulation"] = kwargs

    class FakeReward:
        reward = 0.75

        def model_dump(self, mode: str) -> dict[str, Any]:
            del mode
            return {"reward": self.reward}

    def evaluate_simulation(**kwargs: Any) -> FakeReward:
        captured["evaluation"] = kwargs
        return FakeReward()

    modules = {
        "tau2.data_model.simulation": SimpleNamespace(
            SimulationRun=FakeSimulationRun,
            TerminationReason=SimpleNamespace(AGENT_STOP="agent_stop"),
        ),
        "tau2.evaluator.evaluator": SimpleNamespace(
            evaluate_simulation=evaluate_simulation,
            EvaluationType=SimpleNamespace(ALL="all"),
        ),
        "tau2.orchestrator.modes": SimpleNamespace(
            CommunicationMode=SimpleNamespace(
                HALF_DUPLEX=SimpleNamespace(value="half_duplex")
            )
        ),
    }
    monkeypatch.setattr(tau2_adapter_module, "require_tau2", lambda: None)
    monkeypatch.setattr(
        tau2_adapter_module,
        "import_module",
        lambda name: modules[name],
    )
    bridge = FakeMessageBridge()
    reward, details = evaluate_tau2_transcript(
        _task(),
        domain="retail",
        transcript=SimTranscript(
            scenario_id="tau2:test",
            capability="retail",
        ),
        bridge=bridge,
        solo_mode=True,
        env_kwargs={"variant": "test"},
        strict_replay=False,
    )

    assert reward == 0.75
    assert details == {"reward": 0.75}
    assert captured["evaluation"]["solo_mode"] is True
    assert captured["evaluation"]["strict_replay"] is False


def test_temporal_validation_rejects_invalid_manifests() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        build_tau2_temporal_manifest(
            [SimpleNamespace(id="one"), SimpleNamespace(id="two")],
            domain="retail",
            historical_fraction=-0.1,
            calibration_fraction=0.5,
            future_fraction=0.6,
            family_resolver=lambda task, domain: task.id,
        )
    with pytest.raises(ValueError, match="sum to 1.0"):
        build_tau2_temporal_manifest(
            [SimpleNamespace(id="one"), SimpleNamespace(id="two")],
            domain="retail",
            historical_fraction=0.5,
            calibration_fraction=0.5,
            future_fraction=0.5,
            family_resolver=lambda task, domain: task.id,
        )
    with pytest.raises(ValueError, match="non-empty id"):
        build_tau2_temporal_manifest(
            [SimpleNamespace(id=""), SimpleNamespace(id="two")],
            domain="retail",
            family_resolver=lambda task, domain: task.id or "empty",
        )
    with pytest.raises(ValueError, match="at least 5"):
        build_tau2_temporal_manifest(
            [SimpleNamespace(id="one"), SimpleNamespace(id="two")],
            domain="retail",
            family_resolver=lambda task, domain: "same-family",
        )
    with pytest.raises(ValueError, match="non-empty id"):
        Tau2TaskAdapter(domain="retail").to_plan(SimpleNamespace(id=""))


def _sim_turn(
    role: str,
    content: str,
    *,
    is_agent: bool = False,
    tool_calls: list[dict[str, Any]] | None = None,
    tool_call_id: str | None = None,
    tool_caller: str | None = None,
) -> Any:
    from evoforge.synthesis.conversation import SimTurn

    metadata: dict[str, Any] = {}
    if tool_calls is not None:
        metadata["tool_calls"] = tool_calls
    if tool_call_id is not None:
        metadata["tool_call_id"] = tool_call_id
    if tool_caller is not None:
        metadata["tool_caller"] = tool_caller
        metadata["tool_success"] = True
    return SimTurn(
        party_id="agent" if is_agent else role,
        role=role,
        content=content,
        is_agent=is_agent,
        metadata=metadata,
    )
