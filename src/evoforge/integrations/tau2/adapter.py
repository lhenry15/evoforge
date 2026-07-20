"""Optional tau2 adapters for EvoForge's benchmark-neutral episode seams."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import import_module, util
import json
from typing import Any, Protocol
from uuid import uuid4

from evoforge.core.types import (
    AgentResponse,
    Message,
    ScoringMethod,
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
    ScenarioPlan,
)
from evoforge.synthesis.conversation import SimTranscript, SimTurn

from .temporal import FamilyResolver, tau2_task_family


class Tau2DependencyError(ImportError):
    """Raised when native tau2 execution is requested without tau2 installed."""


class Tau2MessageBridge(Protocol):
    """Converts between tau2 messages and EvoForge's canonical episode types."""

    def initial_user_input(self) -> Any:
        """Return the greeting used to start the tau2 user simulator."""
        ...

    def initial_history(self, task: Any) -> list[Any]:
        """Return the task's native initial message history."""
        ...

    def user_input(self, transcript: SimTranscript) -> Any:
        """Return the latest native message that should be sent to the user."""
        ...

    def actor_turn(self, message: Any) -> ActorTurn:
        """Convert a native user message to an EvoForge actor turn."""
        ...

    def is_user_stop(self, user: Any, message: Any) -> bool:
        """Return whether the native user ended the simulation."""
        ...

    def tool_call(self, action: ToolCall, requestor: str) -> Any:
        """Convert an EvoForge tool call to a native tau2 tool call."""
        ...

    def trajectory(self, transcript: SimTranscript) -> list[Any]:
        """Convert a canonical transcript to a native tau2 trajectory."""
        ...


RewardEvaluator = Callable[[Any, SimTranscript], tuple[float, dict[str, Any]]]


def tau2_available() -> bool:
    """Return whether the optional tau2 package can be imported."""

    return util.find_spec("tau2") is not None


def require_tau2() -> None:
    """Fail with an actionable message when the optional dependency is absent."""

    if not tau2_available():
        raise Tau2DependencyError(
            "The tau2 adapter requires Python 3.12+ and the optional dependency. "
            "Install it with `pip install 'evoforge[tau2]'` in a Python 3.12 environment."
        )


class NativeTau2MessageBridge:
    """Lazy native message conversion; importing EvoForge never imports tau2."""

    def initial_user_input(self) -> Any:
        require_tau2()
        module = import_module("tau2.orchestrator.orchestrator")
        return deepcopy(module.DEFAULT_FIRST_AGENT_MESSAGE)

    def initial_history(self, task: Any) -> list[Any]:
        initial_state = getattr(task, "initial_state", None)
        history = getattr(initial_state, "message_history", None)
        return list(history or [])

    def user_input(self, transcript: SimTranscript) -> Any:
        message_module = import_module("tau2.data_model.message")
        trailing_tools: list[SimTurn] = []
        for turn in reversed(transcript.turns):
            if turn.role == "tool" and turn.metadata.get("tool_caller") == "user":
                trailing_tools.append(turn)
                continue
            break
        if trailing_tools:
            tool_messages = [
                self._tool_message(turn, message_module)
                for turn in reversed(trailing_tools)
            ]
            if len(tool_messages) == 1:
                return tool_messages[0]
            return message_module.MultiToolMessage(
                role="tool",
                tool_messages=tool_messages,
            )

        for turn in reversed(transcript.turns):
            if turn.is_agent or turn.role == "assistant":
                return message_module.AssistantMessage(
                    role="assistant",
                    content=turn.content or None,
                    tool_calls=self._native_tool_calls(
                        turn,
                        "assistant",
                        message_module,
                    ),
                )
        return self.initial_user_input()

    def actor_turn(self, message: Any) -> ActorTurn:
        calls = [
            ToolCall(
                tool_name=str(getattr(call, "name")),
                arguments=dict(getattr(call, "arguments", {})),
                call_id=str(getattr(call, "id", "")),
                requestor="user",
            )
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        return ActorTurn(
            content=str(getattr(message, "content", "") or ""),
            tool_calls=calls,
            resume_after_tools=bool(calls),
            metadata={"tau2_message": _jsonable(message)},
        )

    def is_user_stop(self, user: Any, message: Any) -> bool:
        checker = getattr(user, "is_stop", None)
        if callable(checker):
            return bool(checker(message))
        content = str(getattr(message, "content", "") or "")
        return any(
            marker in content
            for marker in ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
        )

    def tool_call(self, action: ToolCall, requestor: str) -> Any:
        message_module = import_module("tau2.data_model.message")
        return message_module.ToolCall(
            id=action.call_id,
            name=action.tool_name,
            arguments=action.arguments,
            requestor=requestor,
        )

    def trajectory(self, transcript: SimTranscript) -> list[Any]:
        message_module = import_module("tau2.data_model.message")
        messages: list[Any] = []
        for turn in transcript.turns:
            if turn.role == "tool":
                messages.append(self._tool_message(turn, message_module))
                continue
            if turn.role not in {"assistant", "user"}:
                continue
            requestor = "assistant" if turn.role == "assistant" else "user"
            message_type = (
                message_module.AssistantMessage
                if turn.role == "assistant"
                else message_module.UserMessage
            )
            messages.append(
                message_type(
                    role=turn.role,
                    content=turn.content or None,
                    tool_calls=self._native_tool_calls(
                        turn,
                        requestor,
                        message_module,
                    ),
                )
            )
        return messages

    def _native_tool_calls(
        self,
        turn: SimTurn,
        requestor: str,
        message_module: Any,
    ) -> list[Any] | None:
        raw_calls = turn.metadata.get("tool_calls", [])
        if not isinstance(raw_calls, list) or not raw_calls:
            return None
        return [
            message_module.ToolCall(
                id=str(call.get("call_id", call.get("id", ""))),
                name=str(call.get("tool_name", call.get("name", ""))),
                arguments=dict(call.get("arguments", {})),
                requestor=requestor,
            )
            for call in raw_calls
            if isinstance(call, Mapping)
        ]

    @staticmethod
    def _tool_message(turn: SimTurn, message_module: Any) -> Any:
        caller = str(turn.metadata.get("tool_caller", "agent"))
        requestor = "assistant" if caller == "agent" else caller
        return message_module.ToolMessage(
            id=str(turn.metadata.get("tool_call_id", "")),
            role="tool",
            content=turn.content,
            requestor=requestor,
            error=not bool(turn.metadata.get("tool_success", True)),
        )


class Tau2TaskAdapter:
    """Map a tau2 task into a benchmark-neutral interactive scenario plan."""

    def __init__(
        self,
        *,
        domain: str,
        official_split: str | None = None,
        max_agent_turns: int = 24,
        family_resolver: FamilyResolver = tau2_task_family,
    ) -> None:
        self.domain = domain
        self.official_split = official_split
        self.max_agent_turns = max_agent_turns
        self.family_resolver = family_resolver

    def to_plan(self, task: Any) -> ScenarioPlan:
        """Convert one native task while retaining its IDs and split provenance."""

        task_id = str(_value(task, "id", ""))
        if not task_id:
            raise ValueError("A tau2 task must have a non-empty id")
        scenario = _value(task, "user_scenario")
        instructions = _value(scenario, "instructions", "")
        family_id = self.family_resolver(task, self.domain)
        return ScenarioPlan(
            id=f"tau2:{self.domain}:{task_id}",
            capability=f"tau2/{self.domain}/{family_id}",
            initial_message=_instruction_text(instructions),
            expected="native tau2 reward == 1.0",
            max_agent_turns=self.max_agent_turns,
            scoring_method=ScoringMethod.TOOL_CALL_CHECK,
            metadata={
                "integration": "tau2",
                "tau2": {
                    "domain": self.domain,
                    "task_id": task_id,
                    "official_split": self.official_split,
                    "family_id": family_id,
                    "task": _jsonable(task),
                },
            },
        )


class Tau2UserActor:
    """Adapt a half-duplex tau2 user simulator to EvoForge's actor protocol."""

    party_id = "user"
    role = "user"

    def __init__(
        self,
        user: Any,
        task: Any,
        *,
        bridge: Tau2MessageBridge | None = None,
    ) -> None:
        self.user = user
        self.task = task
        self.bridge = bridge or NativeTau2MessageBridge()
        self._state: Any = None
        self._started = False
        self._finished = False

    def next_turn(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> ActorTurn | None:
        del plan, state
        if self._finished:
            return None
        if self._state is None:
            history = self.bridge.initial_history(self.task)
            self._state = self.user.get_init_state(message_history=history)
        native_input = (
            self.bridge.initial_user_input()
            if not self._started
            else self.bridge.user_input(transcript)
        )
        self._started = True
        message, self._state = self.user.generate_next_message(
            native_input,
            self._state,
        )
        if self.bridge.is_user_stop(self.user, message):
            self._finished = True
            return None
        return self.bridge.actor_turn(message)


class _Tau2RobustLLMAgent:
    """Native-compatible tau2 agent with tolerant provider tool decoding."""

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self.tools = agent.tools
        self.llm = agent.llm
        self.llm_args = agent.llm_args

    def get_init_state(self, message_history: list[Any]) -> Any:
        return self._agent.get_init_state(message_history=message_history)

    def generate_next_message(
        self,
        message: Any,
        state: Any,
    ) -> tuple[Any, Any]:
        message_module = import_module("tau2.data_model.message")
        llm_utils = import_module("tau2.utils.llm_utils")
        litellm = import_module("litellm")
        if isinstance(message, message_module.MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)
        response = litellm.completion(
            model=self.llm,
            messages=llm_utils.to_litellm_messages(
                state.system_messages + state.messages
            ),
            tools=[tool.openai_schema for tool in self.tools] or None,
            tool_choice="auto" if self.tools else None,
            **self.llm_args,
        )
        raw_message = response.choices[0].message
        native_calls: list[Any] = []
        invalid_calls: list[dict[str, Any]] = []
        for raw_call in raw_message.tool_calls or []:
            raw_arguments = raw_call.function.arguments
            try:
                arguments = _decode_tool_arguments(raw_arguments)
            except ValueError as exc:
                invalid_calls.append(
                    {
                        "id": str(raw_call.id),
                        "name": str(raw_call.function.name),
                        "arguments": _jsonable(raw_arguments),
                        "error": str(exc),
                    }
                )
                continue
            native_calls.append(
                message_module.ToolCall(
                    id=str(raw_call.id),
                    name=str(raw_call.function.name),
                    arguments=arguments,
                    requestor="assistant",
                )
            )
        content = str(raw_message.content or "")
        if invalid_calls:
            marker = json.dumps(
                {"invalid_tool_calls": invalid_calls},
                sort_keys=True,
            )
            content = f"{content}\n{marker}".strip()
        if not content and not native_calls:
            content = json.dumps({"invalid_model_response": "empty"})
        native_response = message_module.AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=native_calls or None,
            raw_data=_jsonable(response),
        )
        state.messages.append(native_response)
        return native_response, state


class Tau2AgentAdapter:
    """Adapt a native tau2 half-duplex agent to EvoForge's callable seam."""

    def __init__(
        self,
        agent: Any,
        task: Any,
        *,
        bridge: Tau2MessageBridge | None = None,
        name: str = "tau2_agent",
    ) -> None:
        self.__name__ = name
        self.agent = agent
        self.task = task
        self.bridge = bridge or NativeTau2MessageBridge()
        self._allowed_tools = {
            str(getattr(tool, "name"))
            for tool in getattr(agent, "tools", [])
        }
        self._state = self.agent.get_init_state(
            message_history=self.bridge.initial_history(task)
        )

    def __call__(self, messages: list[Message]) -> AgentResponse:
        native_input = self._native_input(messages)
        native_response, self._state = self.agent.generate_next_message(
            native_input,
            self._state,
        )
        native_calls = getattr(native_response, "tool_calls", None) or []
        calls = [self._core_tool_call(call) for call in native_calls]
        content = str(getattr(native_response, "content", "") or "")
        recovered_text_tool_call = False
        if not calls:
            calls = self._recover_text_tool_calls(content)
            if calls:
                recovered_text_tool_call = True
                content = ""
                self._replace_last_native_response(calls)
        return AgentResponse(
            content=content,
            tool_calls=calls,
            metadata={
                "tau2_native_response": _jsonable(native_response),
                "tau2_recovered_text_tool_call": recovered_text_tool_call,
            },
        )

    def _core_tool_call(self, call: Any) -> ToolCall:
        return ToolCall(
            tool_name=str(getattr(call, "name")),
            arguments=self._normalize_tool_arguments(
                getattr(call, "arguments", {})
            ),
            call_id=str(getattr(call, "id", "") or uuid4()),
            requestor="assistant",
        )

    def _recover_text_tool_calls(self, content: str) -> list[ToolCall]:
        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(payload, Mapping):
            return []
        candidate: Any = payload
        if payload.get("type") == "function":
            nested = payload.get("request") or payload.get("function")
            if nested is not None:
                candidate = nested
        if not isinstance(candidate, Mapping):
            return []
        names = (
            candidate.get("name"),
            candidate.get("function_name"),
            candidate.get("title"),
            payload.get("function_name"),
            payload.get("title"),
        )
        name = next(
            (
                item
                for item in names
                if isinstance(item, str) and item in self._allowed_tools
            ),
            None,
        )
        arguments = (
            candidate.get("arguments")
            or candidate.get("parameters")
            or {}
        )
        if (
            name is None
            or not isinstance(arguments, Mapping)
        ):
            return []
        return [
            ToolCall(
                tool_name=name,
                arguments=self._normalize_tool_arguments(arguments),
                call_id=str(payload.get("id") or uuid4()),
                requestor="assistant",
            )
        ]

    @staticmethod
    def _normalize_tool_arguments(arguments: Any) -> dict[str, Any]:
        try:
            return _decode_tool_arguments(arguments)
        except ValueError:
            return {}

    def _replace_last_native_response(
        self,
        calls: Sequence[ToolCall],
    ) -> None:
        messages = getattr(self._state, "messages", None)
        if not messages:
            return
        message_module = import_module("tau2.data_model.message")
        messages[-1] = message_module.AssistantMessage(
            role="assistant",
            content="",
            tool_calls=[
                message_module.ToolCall(
                    id=call.call_id,
                    name=call.tool_name,
                    arguments=call.arguments,
                    requestor="assistant",
                )
                for call in calls
            ],
        )

    def _native_input(self, messages: list[Message]) -> Any:
        if not messages:
            raise ValueError("Tau2 agent requires at least one input message")
        message_module = import_module("tau2.data_model.message")
        trailing_tools: list[Message] = []
        for message in reversed(messages):
            if message.role != "tool":
                break
            trailing_tools.append(message)
        if trailing_tools:
            native_tools = [
                message_module.ToolMessage(
                    id=message.tool_call_id or "",
                    role="tool",
                    content=message.content,
                    requestor="assistant",
                    error=not bool(
                        message.metadata.get("tool_success", True)
                    ),
                )
                for message in reversed(trailing_tools)
            ]
            if len(native_tools) == 1:
                return native_tools[0]
            return message_module.MultiToolMessage(
                role="tool",
                tool_messages=native_tools,
            )
        latest = messages[-1]
        if latest.role != "user":
            raise ValueError(
                f"Unsupported tau2 agent input role: {latest.role!r}"
            )
        return message_module.UserMessage(
            role="user",
            content=latest.content,
        )


class Tau2EnvironmentAdapter:
    """Expose one native tau2 environment through ``EnvironmentProtocol``."""

    def __init__(
        self,
        environment: Any,
        task: Any,
        *,
        bridge: Tau2MessageBridge | None = None,
    ) -> None:
        self.environment = environment
        self.task = task
        self.bridge = bridge or NativeTau2MessageBridge()

    def reset(self, seed: Any) -> EnvironmentState:
        del seed
        initial_state = _value(self.task, "initial_state")
        self.environment.set_state(
            initialization_data=_value(initial_state, "initialization_data"),
            initialization_actions=_value(initial_state, "initialization_actions"),
            message_history=list(
                _value(initial_state, "message_history", None) or []
            ),
        )
        return self.get_state()

    def step(self, action: ToolCall) -> ToolResult:
        requestor = "user" if action.requestor == "user" else "assistant"
        native_call = self.bridge.tool_call(action, requestor)
        response = self.environment.get_response(native_call)
        error = bool(getattr(response, "error", False))
        return ToolResult(
            call_id=action.call_id,
            result=getattr(response, "content", None),
            success=not error,
            error=(
                str(getattr(response, "content", "tau2 tool call failed"))
                if error
                else None
            ),
            metadata={
                "tau2_requestor": requestor,
                "tau2_tool_message": _jsonable(response),
            },
        )

    def get_state(self) -> EnvironmentState:
        return EnvironmentState(
            {
                "tau2": {
                    "agent_db_hash": _database_hash(
                        _value(self.environment, "tools")
                    ),
                    "user_db_hash": _database_hash(
                        _value(self.environment, "user_tools")
                    ),
                }
            }
        )

    def check_goal(self, gold: Any) -> GoalCheckResult:
        expected = gold if isinstance(gold, Mapping) else {}
        state = self.get_state()["tau2"]
        checks = {
            key: state.get(key) == value
            for key, value in expected.items()
            if key in {"agent_db_hash", "user_db_hash"}
        }
        if not checks:
            return GoalCheckResult(0.0, {})
        return GoalCheckResult(
            sum(checks.values()) / len(checks),
            checks,
        )

    def check_milestone(self, milestone: Any) -> bool:
        return bool(milestone(self.environment)) if callable(milestone) else False

    def inject_failure(self, config: FailureConfig) -> None:
        del config
        raise NotImplementedError(
            "Native tau2 environments do not expose a generic failure injector"
        )

    def snapshot(self) -> EnvironmentSnapshot:
        return EnvironmentSnapshot(
            {
                "agent_db": _database_dump(_value(self.environment, "tools")),
                "user_db": _database_dump(
                    _value(self.environment, "user_tools")
                ),
            }
        )

    def restore(self, snapshot: EnvironmentSnapshot) -> None:
        _restore_database(
            _value(self.environment, "tools"),
            snapshot.get("agent_db"),
        )
        _restore_database(
            _value(self.environment, "user_tools"),
            snapshot.get("user_db"),
        )
        sync = getattr(self.environment, "sync_tools", None)
        if callable(sync):
            sync()

    def close(self) -> None:
        closer = getattr(self.environment, "close", None)
        if callable(closer):
            closer()


class Tau2OutcomeOracle:
    """Map native tau2 reward details into an executable episode outcome."""

    def __init__(
        self,
        task: Any,
        evaluator: RewardEvaluator,
        *,
        pass_threshold: float = 1.0,
    ) -> None:
        self.task = task
        self.evaluator = evaluator
        self.pass_threshold = pass_threshold

    @classmethod
    def native(
        cls,
        task: Any,
        *,
        domain: str,
        bridge: Tau2MessageBridge | None = None,
        solo_mode: bool = False,
        env_kwargs: Mapping[str, Any] | None = None,
        strict_replay: bool = True,
        evaluation_llm: str | None = None,
        evaluation_llm_args: Mapping[str, Any] | None = None,
    ) -> "Tau2OutcomeOracle":
        """Construct an oracle backed by tau2's official evaluator."""

        native_bridge = bridge or NativeTau2MessageBridge()

        def evaluator(
            native_task: Any,
            transcript: SimTranscript,
        ) -> tuple[float, dict[str, Any]]:
            return evaluate_tau2_transcript(
                native_task,
                domain=domain,
                transcript=transcript,
                bridge=native_bridge,
                solo_mode=solo_mode,
                env_kwargs=env_kwargs,
                strict_replay=strict_replay,
                evaluation_llm=evaluation_llm,
                evaluation_llm_args=evaluation_llm_args,
            )

        return cls(task, evaluator)

    def evaluate(
        self,
        plan: ScenarioPlan,
        transcript: SimTranscript,
        state: dict[str, Any],
    ) -> EpisodeOutcome:
        del plan, state
        reward, details = self.evaluator(self.task, transcript)
        bounded_reward = min(1.0, max(0.0, float(reward)))
        passed = bounded_reward >= self.pass_threshold
        return EpisodeOutcome(
            score=bounded_reward,
            passed=passed,
            terminal=passed,
            reasoning=(
                "native tau2 evaluator passed"
                if passed
                else "native tau2 evaluator has not passed"
            ),
            metadata={
                "tau2_reward": bounded_reward,
                "tau2_reward_info": details,
            },
        )


@dataclass(frozen=True)
class Tau2EpisodeComponents:
    """Fully wired native components for one EvoForge interactive episode."""

    plan: ScenarioPlan
    actor: Tau2UserActor
    environment: Tau2EnvironmentAdapter
    oracle: Tau2OutcomeOracle
    assistant_tools: Sequence[Any]
    domain_policy: str


def build_tau2_episode(
    task: Any,
    *,
    domain: str,
    user_llm: str,
    official_split: str | None = None,
    user_name: str = "user_simulator",
    user_llm_args: Mapping[str, Any] | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    evaluation_llm: str | None = None,
    evaluation_llm_args: Mapping[str, Any] | None = None,
    max_agent_turns: int = 24,
) -> Tau2EpisodeComponents:
    """Build shared native user/environment state for one half-duplex episode."""

    require_tau2()
    registry = import_module("tau2.registry").registry
    raw_environment = registry.get_env_constructor(domain)(
        solo_mode=False,
        **dict(env_kwargs or {}),
    )
    requested_user_tools = _value(task, "user_tools")
    try:
        user_tools = raw_environment.get_user_tools(
            include=requested_user_tools
        )
    except ValueError:
        user_tools = None
    user_constructor = registry.get_user_constructor(user_name)
    user = user_constructor(
        llm=user_llm,
        instructions=str(_value(task, "user_scenario", "")),
        tools=user_tools,
        llm_args=dict(user_llm_args or {}),
    )
    bridge = NativeTau2MessageBridge()
    return Tau2EpisodeComponents(
        plan=Tau2TaskAdapter(
            domain=domain,
            official_split=official_split,
            max_agent_turns=max_agent_turns,
        ).to_plan(task),
        actor=Tau2UserActor(user, task, bridge=bridge),
        environment=Tau2EnvironmentAdapter(
            raw_environment,
            task,
            bridge=bridge,
        ),
        oracle=Tau2OutcomeOracle.native(
            task,
            domain=domain,
            bridge=bridge,
            env_kwargs=env_kwargs,
            evaluation_llm=evaluation_llm,
            evaluation_llm_args=evaluation_llm_args,
        ),
        assistant_tools=tuple(raw_environment.get_tools()),
        domain_policy=str(raw_environment.get_policy()),
    )


def build_tau2_agent(
    components: Tau2EpisodeComponents,
    task: Any,
    *,
    agent_llm: str,
    agent_llm_args: Mapping[str, Any] | None = None,
    agent_name: str = "tau2_agent",
) -> Tau2AgentAdapter:
    """Build tau2's native tool-aware LLM agent behind EvoForge's agent seam."""

    require_tau2()
    agent_module = import_module("tau2.agent.llm_agent")
    native_agent = agent_module.LLMAgent(
        tools=list(components.assistant_tools),
        domain_policy=components.domain_policy,
        llm=agent_llm,
        llm_args=dict(agent_llm_args or {}),
    )
    return Tau2AgentAdapter(
        _Tau2RobustLLMAgent(native_agent),
        task,
        name=agent_name,
    )


def load_tau2_tasks(
    domain: str,
    *,
    official_split: str | None = None,
) -> list[Any]:
    """Load official tasks through tau2's registry without leaking its types."""

    require_tau2()
    registry = import_module("tau2.registry").registry
    return list(registry.get_tasks_loader(domain)(official_split))


def load_tau2_task_splits(domain: str) -> dict[str, list[str]]:
    """Load official split membership through tau2's registry."""

    require_tau2()
    registry = import_module("tau2.registry").registry
    loader = registry.get_task_splits_loader(domain)
    if loader is None:
        return {}
    return {
        str(split): [str(task_id) for task_id in task_ids]
        for split, task_ids in loader().items()
    }


def evaluate_tau2_transcript(
    task: Any,
    *,
    domain: str,
    transcript: SimTranscript,
    bridge: Tau2MessageBridge | None = None,
    solo_mode: bool = False,
    env_kwargs: Mapping[str, Any] | None = None,
    strict_replay: bool = True,
    evaluation_llm: str | None = None,
    evaluation_llm_args: Mapping[str, Any] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Evaluate an EvoForge trajectory with tau2's official reward implementation."""

    require_tau2()
    message_bridge = bridge or NativeTau2MessageBridge()
    simulation_module = import_module("tau2.data_model.simulation")
    evaluator_module = import_module("tau2.evaluator.evaluator")
    mode_module = import_module("tau2.orchestrator.modes")
    now = datetime.now(timezone.utc).isoformat()
    messages = [
        *message_bridge.initial_history(task),
        *message_bridge.trajectory(transcript),
    ]
    simulation = simulation_module.SimulationRun(
        id=str(uuid4()),
        task_id=str(_value(task, "id", "")),
        start_time=now,
        end_time=now,
        duration=0.0,
        termination_reason=simulation_module.TerminationReason.AGENT_STOP,
        messages=messages,
        mode=mode_module.CommunicationMode.HALF_DUPLEX.value,
    )
    nl_module = None
    original_llm = None
    original_llm_args = None
    if evaluation_llm is not None:
        nl_module = import_module("tau2.evaluator.evaluator_nl_assertions")
        original_llm = nl_module.DEFAULT_LLM_NL_ASSERTIONS
        original_llm_args = nl_module.DEFAULT_LLM_NL_ASSERTIONS_ARGS
        nl_module.DEFAULT_LLM_NL_ASSERTIONS = evaluation_llm
        nl_module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict(
            evaluation_llm_args or {}
        )
    try:
        reward_info = evaluator_module.evaluate_simulation(
            simulation=simulation,
            task=task,
            evaluation_type=evaluator_module.EvaluationType.ALL,
            solo_mode=solo_mode,
            domain=domain,
            mode=mode_module.CommunicationMode.HALF_DUPLEX,
            env_kwargs=dict(env_kwargs or {}),
            strict_replay=strict_replay,
        )
    finally:
        if nl_module is not None:
            nl_module.DEFAULT_LLM_NL_ASSERTIONS = original_llm
            nl_module.DEFAULT_LLM_NL_ASSERTIONS_ARGS = original_llm_args
    return float(reward_info.reward), dict(_jsonable(reward_info))


def _value(value: Any, name: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _jsonable(value: Any) -> Any:
    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        return dumper(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _decode_tool_arguments(arguments: Any) -> dict[str, Any]:
    value = arguments
    for _ in range(3):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("Tool arguments are not valid JSON.") from exc
    if not isinstance(value, Mapping):
        raise ValueError("Tool arguments must decode to an object.")
    schema_keys = {
        "additionalProperties",
        "description",
        "properties",
        "required",
        "title",
        "type",
    }
    if (
        "properties" in value
        and set(value).issubset(schema_keys)
        and isinstance(value["properties"], Mapping)
    ):
        return dict(value["properties"])
    return dict(value)


def _instruction_text(instructions: Any) -> str:
    if not isinstance(instructions, Mapping):
        return str(instructions)
    fields = (
        ("Reason for call", instructions.get("reason_for_call")),
        ("Known information", instructions.get("known_info")),
        ("Unknown information", instructions.get("unknown_info")),
        ("User behavior", instructions.get("task_instructions")),
    )
    return "\n".join(
        f"{label}: {value}" for label, value in fields if value
    )


def _database_hash(toolkit: Any) -> str | None:
    if toolkit is None:
        return None
    getter = getattr(toolkit, "get_db_hash", None)
    return str(getter()) if callable(getter) else None


def _database_dump(toolkit: Any) -> Any:
    database = _value(toolkit, "db")
    return _jsonable(database) if database is not None else None


def _restore_database(toolkit: Any, data: Any) -> None:
    if toolkit is None or data is None:
        return
    updater = getattr(toolkit, "update_db", None)
    if not callable(updater):
        raise TypeError("Tau2 toolkit does not support database restoration")
    updater(dict(data))


__all__ = [
    "NativeTau2MessageBridge",
    "RewardEvaluator",
    "Tau2DependencyError",
    "Tau2AgentAdapter",
    "Tau2EnvironmentAdapter",
    "Tau2EpisodeComponents",
    "Tau2MessageBridge",
    "Tau2OutcomeOracle",
    "Tau2TaskAdapter",
    "Tau2UserActor",
    "build_tau2_episode",
    "build_tau2_agent",
    "evaluate_tau2_transcript",
    "load_tau2_task_splits",
    "load_tau2_tasks",
    "require_tau2",
    "tau2_available",
]
