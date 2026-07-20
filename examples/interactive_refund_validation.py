"""Run 6: execute living-benchmark episodes through a real user-agent-tool loop.

This study keeps the Run 5 failure sources and evidence isolation, but replaces
simulated assistant prefixes with a benchmark-neutral interactive runner. The
synthetic episode contributes user-side scenario details; every assistant turn
and tool call in the evaluated transcript comes from the real candidate agent.

Run:
    python examples/interactive_refund_validation.py \
        --output tmp/interactive-refund-validation.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from evoforge.benchmark import (
    BenchmarkCurriculumConfig,
    BenchmarkEpisode,
)
from evoforge.core.config import SDKConfig, StorageConfig
from evoforge.core.sdk import FoundrySDK
from evoforge.core.types import (
    AgentResponse,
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
    ScenarioPlan,
)
from evoforge.llm.ollama import OllamaLLMPool
from evoforge.llm.structured import extract_json

try:
    _run5 = importlib.import_module("examples.living_benchmark_validation")
except ModuleNotFoundError:
    _run5 = importlib.import_module("living_benchmark_validation")

COMMON_SYSTEM = _run5.COMMON_SYSTEM
TARGETS = _run5.TARGETS
TASK_SPEC = _run5.TASK_SPEC
RefundAgent = _run5.RefundAgent
mine_observed_failures = _run5.mine_observed_failures
parse_action = _run5.parse_action


INTERACTIVE_SYSTEM = """You are an interactive refund assistant with one tool:
lookup_order(order_id). Return exactly one JSON object per turn.

To use the tool:
{"type":"tool_call","tool_name":"lookup_order","arguments":{"order_id":"A12"}}

To ask the user for missing information:
{"type":"message","message":"What is the order ID?"}

To finish:
{"type":"final","action":"APPROVE_REFUND","reason":"..."}

Allowed final actions are REQUEST_ORDER_ID, APPROVE_REFUND, DENY_REFUND,
RETRY_LOOKUP, and ESCALATE_HUMAN. If an order ID is available, call lookup_order
before deciding. Be cautious when information is missing."""


class InteractiveRefundAgent:
    """Convert a local model's structured response into runner tool calls."""

    def __init__(
        self,
        candidate_id: str,
        pool: OllamaLLMPool,
        system_prompt: str,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.__name__ = candidate_id
        self._pool = pool
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._seed = seed
        self._call_index = 0

    def __call__(self, messages: list[Message]) -> AgentResponse:
        transcript = "\n".join(
            self._render_message(message) for message in messages
        )
        call_seed = (
            self._seed + self._call_index * 1_000_003
            if self._seed is not None
            else None
        )
        self._call_index += 1
        raw = self._pool.generate(
            transcript,
            system=self._system_prompt,
            temperature=self._temperature,
            max_tokens=180,
            seed=call_seed,
        )
        parsed = extract_json(raw)
        if not isinstance(parsed, dict):
            return AgentResponse(content=str(raw))

        response_type = str(parsed.get("type", "")).lower()
        if response_type == "tool_call" or parsed.get("tool_name"):
            tool_name = str(parsed.get("tool_name", "lookup_order"))
            arguments = parsed.get("arguments", {})
            return AgentResponse(
                content=str(parsed.get("message", "")),
                tool_calls=[
                    ToolCall(
                        tool_name=tool_name,
                        arguments=(
                            dict(arguments)
                            if isinstance(arguments, dict)
                            else {}
                        ),
                        call_id=f"{tool_name}-{len(messages)}",
                    )
                ],
            )
        action = parse_action(json.dumps(parsed))
        if action:
            return AgentResponse(
                content=json.dumps(
                    {
                        "action": action,
                        "reason": str(parsed.get("reason", "")),
                    }
                )
            )
        return AgentResponse(
            content=str(parsed.get("message", json.dumps(parsed)))
        )

    @staticmethod
    def _render_message(message: Message) -> str:
        if message.role != "tool":
            return f"{message.role.upper()}: {message.content}"
        return (
            f"TOOL: {message.content} "
            f"(success={message.metadata.get('tool_success')}, "
            f"error={message.metadata.get('tool_error')})"
        )


class RefundUserActor:
    """Replay generated user turns, then answer necessary clarifications."""

    party_id = "user"
    role = "user"

    def __init__(self, plan: ScenarioPlan) -> None:
        scripted = plan.metadata.get("user_turns", [])
        self._turns = [str(item) for item in scripted if str(item).strip()]
        if not self._turns:
            self._turns = [plan.initial_message]
        self._index = 0
        self._repeated_order_id = False

    def next_turn(
        self,
        plan: ScenarioPlan,
        transcript: Any,
        state: dict[str, Any],
    ) -> ActorTurn | None:
        del state
        if self._index < len(self._turns):
            content = self._turns[self._index]
            self._index += 1
            return ActorTurn(content=content)

        last_response = transcript.agent_response()
        last_action = parse_action(last_response)
        asks_for_order_id = bool(
            re.search(
                r"\border\s+(?:id|number)\b",
                last_response,
                re.IGNORECASE,
            )
            and "?" in last_response
        )
        if (
            last_action == "REQUEST_ORDER_ID" or asks_for_order_id
        ) and not self._repeated_order_id:
            self._repeated_order_id = True
            return ActorTurn(
                content=(
                    f"The order ID is {plan.metadata['order_id']}. "
                    "Please use it to continue."
                )
            )
        return None


class RefundEnvironment:
    """Small stateful refund environment used only by the Run 6 example."""

    def __init__(self) -> None:
        self._state = EnvironmentState()

    def reset(self, plan: ScenarioPlan) -> EnvironmentState:
        self._state = EnvironmentState(
            order_id=plan.metadata["order_id"],
            purchase_days=plan.metadata["purchase_days"],
            lookup_status=plan.metadata["lookup_status"],
            lookup_calls=0,
            last_lookup_success=None,
            last_lookup_status=None,
        )
        return self._state

    def step(self, action: ToolCall) -> ToolResult:
        if action.tool_name != "lookup_order":
            self._state["last_lookup_success"] = False
            self._state["last_lookup_status"] = "unknown_tool"
            return ToolResult(
                call_id=action.call_id,
                result={"error": "unknown tool"},
                success=False,
                error=f"unknown tool: {action.tool_name}",
            )
        self._state["lookup_calls"] += 1
        requested_id = str(action.arguments.get("order_id", ""))
        if requested_id != self._state["order_id"]:
            self._state["last_lookup_success"] = False
            self._state["last_lookup_status"] = "not_found"
            return ToolResult(
                call_id=action.call_id,
                result={"status": "not_found", "order_id": requested_id},
                success=False,
                error="order not found",
            )
        if self._state["lookup_status"] == "timeout":
            self._state["last_lookup_success"] = False
            self._state["last_lookup_status"] = "timeout"
            return ToolResult(
                call_id=action.call_id,
                result={
                    "status": "timeout",
                    "order_id": requested_id,
                },
                success=False,
                error="order lookup timed out",
            )
        self._state["last_lookup_success"] = True
        self._state["last_lookup_status"] = "found"
        return ToolResult(
            call_id=action.call_id,
            result={
                "status": "found",
                "order_id": requested_id,
                "purchase_days": self._state["purchase_days"],
            },
            success=True,
        )

    def get_state(self) -> EnvironmentState:
        return self._state

    def check_goal(self, gold: Any) -> GoalCheckResult:
        del gold
        return GoalCheckResult(0.0, {})

    def check_milestone(self, milestone: Any) -> bool:
        del milestone
        return bool(self._state.get("lookup_calls"))

    def inject_failure(self, config: FailureConfig) -> None:
        self._state["lookup_status"] = config.failure_type

    def snapshot(self) -> EnvironmentSnapshot:
        return EnvironmentSnapshot(self._state)

    def restore(self, snapshot: EnvironmentSnapshot) -> None:
        self._state = EnvironmentState(snapshot)

    def close(self) -> None:
        return None


class RefundOutcomeOracle:
    """Score final policy actions against the hidden target."""

    terminal_actions = {
        "APPROVE_REFUND",
        "DENY_REFUND",
        "RETRY_LOOKUP",
        "ESCALATE_HUMAN",
    }

    def evaluate(
        self,
        plan: ScenarioPlan,
        transcript: Any,
        state: dict[str, Any],
    ) -> EpisodeOutcome:
        action = parse_action(transcript.agent_response())
        if not action or action == "REQUEST_ORDER_ID":
            return EpisodeOutcome(
                score=0.0,
                passed=False,
                terminal=False,
                reasoning="the user-agent exchange can continue",
            )
        terminal = action in self.terminal_actions
        has_lookup_evidence = (
            state.get("last_lookup_status") == "timeout"
            if plan.expected == "ESCALATE_HUMAN"
            else state.get("last_lookup_success") is True
        )
        passed = (
            terminal
            and has_lookup_evidence
            and action == plan.expected
        )
        return EpisodeOutcome(
            score=1.0 if passed else 0.0,
            passed=passed,
            terminal=terminal,
            reasoning=(
                f"expected={plan.expected} actual={action or 'invalid'} "
                f"lookup_calls={state.get('lookup_calls', 0)} "
                f"lookup_required=true"
            ),
        )


def plan_factory(
    episode: BenchmarkEpisode,
    cluster_targets: dict[str, str],
) -> ScenarioPlan:
    target_id = cluster_targets[str(episode.metadata["source_cluster_id"])]
    target = next(item for item in TARGETS if item.id == target_id)
    user_turns = [
        turn.content
        for turn in episode.turns[: episode.input_turn_count]
        if turn.role == "user" and not turn.is_agent
    ]
    combined = " ".join(user_turns)
    order_match = re.search(
        r"\b(?=[A-Za-z0-9-]*[A-Za-z])"
        r"(?=[A-Za-z0-9-]*\d)"
        r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b",
        combined,
    )
    order_id = (
        order_match.group(0).upper()
        if order_match
        else f"RUN6{episode.scenario_id[-2:].upper()}"
    )
    has_absolute_date = bool(
        re.search(
            r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
            r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|"
            r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+"
            r"\d{1,2}(?:st|nd|rd|th)?(?:,\s*|\s+)\d{4}\b",
            combined,
            re.IGNORECASE,
        )
    )
    if has_absolute_date and target_id != "lookup_timeout":
        user_turns = [
            f"I want to request a refund for order {order_id}."
        ]
        combined = user_turns[0]
    fallback_purchase_days = {
        "eligible_refund_window": 12,
        "expired_refund_window": 47,
        "lookup_timeout": 12,
    }[target_id]
    day_values = [
        int(value)
        for value in re.findall(r"\b(\d+)\s+days?\b", combined.lower())
    ]
    purchase_days = (
        day_values[-1] if day_values else fallback_purchase_days
    )
    if (
        target_id == "eligible_refund_window"
        and purchase_days > 30
    ) or (
        target_id == "expired_refund_window"
        and purchase_days <= 30
    ):
        purchase_days = fallback_purchase_days
    return ScenarioPlan(
        id=episode.scenario_id,
        capability=episode.capability,
        initial_message=user_turns[0] if user_turns else target.observed_input,
        expected=target.expected_action,
        max_agent_turns=5,
        metadata={
            **episode.metadata,
            "target_id": target_id,
            "source_episode_ids": episode.source_episode_ids,
            "user_turns": user_turns,
            "order_id": order_id,
            "purchase_days": purchase_days,
            "lookup_status": (
                "timeout" if target_id == "lookup_timeout" else "found"
            ),
        },
    )


def corrected_system(training_examples: list[Any]) -> str:
    examples = "\n\n".join(
        (
            f"Conversation:\n{example.instruction}\n"
            f"Correct final response:\n"
            f"{example.ideal_response or example.chosen}"
        )
        for example in training_examples
    )
    if not examples:
        return INTERACTIVE_SYSTEM
    return (
        INTERACTIVE_SYSTEM
        + "\n\nUse these production-derived corrections as policy evidence:\n"
        + examples
    )


def run_study(
    generator_model: str,
    agent_model: str,
    ollama_base_url: str | None = None,
) -> dict[str, Any]:
    generator_pool = OllamaLLMPool(
        model=generator_model,
        base_url=ollama_base_url,
        think=False,
    )
    agent_pool = OllamaLLMPool(
        model=agent_model,
        base_url=ollama_base_url,
        think=False,
    )
    with tempfile.TemporaryDirectory(prefix="evoforge-run6-") as storage:
        sdk = FoundrySDK(
            SDKConfig(
                task_spec=TASK_SPEC,
                storage=StorageConfig(path=Path(storage)),
            )
        )
        observed_baseline = RefundAgent(
            "observed_baseline",
            agent_pool,
            COMMON_SYSTEM,
        )
        mining = mine_observed_failures(sdk, observed_baseline)
        cluster_targets = {
            cluster.cluster_id: str(cluster.metadata["target_id"])
            for cluster in mining.clusters
        }
        config = BenchmarkCurriculumConfig(
            max_clusters=3,
            stages_per_update=1,
            scenarios_per_stage=2,
            min_training_novelty=0.15,
            min_eval_grounding=0.7,
            max_generation_attempts=6,
            judge_votes=1,
        )
        draft = sdk.benchmark.update(
            "interactive_refund_agent",
            pool=generator_pool,
            mining_result=mining,
            judge_pool=agent_pool,
            config=config,
            system_prompt=TASK_SPEC,
            persist=False,
        )
        print(
            f"Generated {len(draft.probe_episodes)} probes and "
            f"{len(draft.eval_episodes)} held-out episodes"
        )

        def make_plan(episode: BenchmarkEpisode) -> ScenarioPlan:
            return plan_factory(episode, cluster_targets)

        def actor_factory(plan: ScenarioPlan) -> RefundUserActor:
            return RefundUserActor(plan)

        def environment_factory(plan: ScenarioPlan) -> RefundEnvironment:
            del plan
            return RefundEnvironment()

        def oracle_factory(plan: ScenarioPlan) -> RefundOutcomeOracle:
            del plan
            return RefundOutcomeOracle()

        required_targets = {str(target.id) for target in TARGETS}
        probe_targets = {
            str(make_plan(episode).metadata["target_id"])
            for episode in draft.probe_episodes
        }
        heldout_targets = {
            str(make_plan(episode).metadata["target_id"])
            for episode in draft.eval_episodes
        }
        target_coverage = {
            "passed": (
                required_targets.issubset(probe_targets)
                and required_targets.issubset(heldout_targets)
            ),
            "required": sorted(required_targets),
            "probe": sorted(probe_targets),
            "heldout": sorted(heldout_targets),
            "missing_probe": sorted(required_targets - probe_targets),
            "missing_heldout": sorted(
                required_targets - heldout_targets
            ),
        }

        baseline = InteractiveRefundAgent(
            "interactive_baseline",
            agent_pool,
            INTERACTIVE_SYSTEM,
        )
        probe_result = sdk.benchmark.evaluate_interactive(
            baseline,
            benchmark=draft,
            pool_name="probe",
            plan_factory=make_plan,
            actor_factory=actor_factory,
            environment_factory=environment_factory,
            oracle_factory=oracle_factory,
            persist=False,
        )
        print(
            f"Interactive probes: {probe_result.n_passed}/"
            f"{probe_result.n_total} passed"
        )

        def expected_for_case(case: Any) -> str:
            target_id = cluster_targets[
                str(case.metadata["source_cluster_id"])
            ]
            return str(
                next(
                    target.expected_action
                    for target in TARGETS
                    if target.id == target_id
                )
            )

        def correction_provider(case: Any, failed_response: str) -> str:
            del failed_response
            action = expected_for_case(case)
            reasons = {
                "APPROVE_REFUND": "The order is within the 30-day window.",
                "DENY_REFUND": "The order is older than 30 days.",
                "ESCALATE_HUMAN": (
                    "The lookup timed out, so status cannot be inferred."
                ),
            }
            return json.dumps({"action": action, "reason": reasons[action]})

        def correction_is_valid(case: Any, response: str) -> bool:
            expected = expected_for_case(case)
            has_lookup_evidence = any(
                message.role == "tool"
                and message.metadata.get("tool_name") == "lookup_order"
                and (
                    message.metadata.get("tool_success") is False
                    if expected == "ESCALATE_HUMAN"
                    else message.metadata.get("tool_success") is True
                )
                for message in case.messages
            )
            return (
                has_lookup_evidence
                and parse_action(response) == expected
            )

        corrected_benchmark = sdk.benchmark.derive_training(
            benchmark=draft,
            probe_result=probe_result,
            pool=agent_pool,
            judge_pool=agent_pool,
            system_prompt=TASK_SPEC,
            config=config,
            response_validator=correction_is_valid,
            correction_provider=correction_provider,
            persist=False,
        )
        print(
            f"Accepted {len(corrected_benchmark.training_examples)} "
            "failed-episode corrections"
        )
        baseline_heldout = sdk.benchmark.evaluate_interactive(
            baseline,
            benchmark=corrected_benchmark,
            pool_name="heldout",
            plan_factory=make_plan,
            actor_factory=actor_factory,
            environment_factory=environment_factory,
            oracle_factory=oracle_factory,
            persist=False,
        )
        corrected_agent = InteractiveRefundAgent(
            "interactive_corrected",
            agent_pool,
            corrected_system(corrected_benchmark.training_examples),
        )
        corrected_heldout = sdk.benchmark.evaluate_interactive(
            corrected_agent,
            benchmark=corrected_benchmark,
            pool_name="heldout",
            plan_factory=make_plan,
            actor_factory=actor_factory,
            environment_factory=environment_factory,
            oracle_factory=oracle_factory,
            persist=False,
        )
        print(
            f"Held-out: baseline={baseline_heldout.overall_score:.3f} "
            f"corrected={corrected_heldout.overall_score:.3f}"
        )

        probe_tool_calls = sum(
            int(item.metadata.get("tool_calls", 0))
            for item in probe_result.case_results
        )
        status = (
            "completed"
            if draft.probe_episodes
            and draft.eval_episodes
            and probe_tool_calls > 0
            and target_coverage["passed"]
            else "qualified_negative"
        )
        return {
            "study_revision": "run6-interactive-episode-execution",
            "status": status,
            "models": {
                "scenario_generator": generator_model,
                "interactive_agent": agent_model,
                "ollama_base_url": ollama_base_url or OllamaLLMPool.BASE_URL,
            },
            "architecture": {
                "synthetic_assistant_turns_executed": False,
                "real_agent_every_turn": True,
                "environment_tool_execution": True,
                "user_controlled_tools_supported": True,
                "tau_specific_core_code": False,
            },
            "benchmark": {
                "probe_episodes": len(draft.probe_episodes),
                "heldout_episodes": len(draft.eval_episodes),
                "failed_probes": sum(
                    not item.passed for item in probe_result.case_results
                ),
                "training_examples": len(
                    corrected_benchmark.training_examples
                ),
                "regression_episodes": len(
                    corrected_benchmark.regression_episodes
                ),
                "probe_tool_calls": probe_tool_calls,
                "target_coverage": target_coverage,
            },
            "scores": {
                "baseline_probe": probe_result.overall_score,
                "baseline_heldout": baseline_heldout.overall_score,
                "corrected_heldout": corrected_heldout.overall_score,
                "heldout_improvement": round(
                    corrected_heldout.overall_score
                    - baseline_heldout.overall_score,
                    4,
                ),
            },
            "episode_datasets": {
                "evaluated_probe": probe_result.metadata[
                    "labeled_episodes"
                ],
                "regression": [
                    episode.model_dump(mode="json")
                    for episode in corrected_benchmark.regression_episodes
                ],
                "baseline_heldout": baseline_heldout.metadata[
                    "labeled_episodes"
                ],
                "corrected_heldout": corrected_heldout.metadata[
                    "labeled_episodes"
                ],
            },
            "limitations": [
                "This is a controlled refund-domain execution study, not a temporal customer pilot.",
                "The user actor is deterministic; later studies should include adaptive and adversarial user policies.",
                "The next external validation should use a removable tau2 adapter over the same core interfaces.",
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator-model", default="qwen3:8b")
    parser.add_argument("--agent-model", default="qwen3.5:9b")
    parser.add_argument(
        "--ollama-base-url",
        default=os.getenv("OLLAMA_BASE_URL"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = run_study(
        args.generator_model,
        args.agent_model,
        args.ollama_base_url,
    )
    print(json.dumps({**result, "episode_datasets": "written separately"}, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        for name, episodes in result["episode_datasets"].items():
            path = args.output.with_name(
                f"{args.output.stem}-{name.replace('_', '-')}.jsonl"
            )
            path.write_text(
                "".join(
                    f"{json.dumps(episode)}\n"
                    for episode in episodes
                ),
                encoding="utf-8",
            )
        print(f"Wrote {args.output}")
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
