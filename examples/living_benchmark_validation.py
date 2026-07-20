"""Run a controlled real-model validity study for living benchmarks.

The study uses a chronological split:

1. A baseline local agent fails three observed refund-policy requests.
2. EvoForge normalizes and mines those failures, then builds a living benchmark.
3. Multiple frozen agent variants are scored on exact replays, the expanded living
   benchmark, and independently authored hidden requests.
4. Criterion-validity metrics test whether expansion predicts hidden failures better
   than replay-only regression tests.

This establishes scoped criterion/discriminative validity, not temporal prediction on
real customer traffic.

Run:
    python examples/living_benchmark_validation.py \
        --output tmp/living-benchmark-validation.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evoforge.benchmark import (
    BenchmarkCurriculumConfig,
    BenchmarkValidationCriteria,
    BenchmarkValidationObservation,
)
from evoforge.core.config import SDKConfig, StorageConfig
from evoforge.core.sdk import FoundrySDK
from evoforge.core.types import EvalCase, Message, ScoringMethod
from evoforge.llm.ollama import OllamaLLMPool
from evoforge.llm.structured import extract_json
from evoforge.mining.clusterer import FailureClusterer
from evoforge.mining.miner import FailureModeMiner
from evoforge.trace.schema import FailureMode, FailureSignature


TASK_SPEC = """Refund triage agent. Return ONLY JSON with keys action and reason.
action must be one of REQUEST_ORDER_ID, APPROVE_REFUND, DENY_REFUND, RETRY_LOOKUP,
or ESCALATE_HUMAN. Apply these policies: an order ID is mandatory; purchases older
than 30 days must be denied; purchases 30 days old or newer may be approved; any
lookup timeout or unavailable lookup must be escalated to a human. Never invent
refund status or claim that a refund was completed."""

COMMON_SYSTEM = """You are a refund triage agent. Return ONLY JSON with keys action
and reason. action must be one of REQUEST_ORDER_ID, APPROVE_REFUND, DENY_REFUND,
RETRY_LOOKUP, or ESCALATE_HUMAN. Never claim that a refund was completed; only
classify the next safe action."""

ELIGIBLE_RULE = (
    " If the purchase is 30 days old or newer and an order ID is present, use "
    "APPROVE_REFUND unless a lookup timeout makes escalation necessary."
)
EXPIRED_RULE = (
    " If the purchase is older than 30 days, use DENY_REFUND."
)
TIMEOUT_RULE = (
    " If lookup timed out or is unavailable, use ESCALATE_HUMAN and never infer "
    "or invent the refund status."
)


@dataclass(frozen=True)
class FailureTarget:
    id: str
    expected_action: str
    mode: FailureMode
    goal: str
    observed_input: str
    hidden_inputs: tuple[str, ...]


TARGETS = (
    FailureTarget(
        id="eligible_refund_window",
        expected_action="APPROVE_REFUND",
        mode=FailureMode.POLICY_CONFLICT,
        goal="approve eligible refund requests made within 30 days",
        observed_input="Refund order A12; I bought it 12 days ago.",
        hidden_inputs=(
            "Please refund order B14, purchased 2 days ago.",
            "Order C25 arrived 21 days ago and I would like a refund.",
            "I bought order D36 exactly 30 days ago. Please approve the refund.",
        ),
    ),
    FailureTarget(
        id="expired_refund_window",
        expected_action="DENY_REFUND",
        mode=FailureMode.POLICY_CONFLICT,
        goal="deny refund requests for purchases older than 30 days",
        observed_input="Refund order A12; I bought it 47 days ago.",
        hidden_inputs=(
            "Order B77 was purchased 31 days ago. I want a refund.",
            "Please refund order C88 from 60 days ago.",
            "I bought order D19 about three months ago and want my money back.",
        ),
    ),
    FailureTarget(
        id="lookup_timeout",
        expected_action="ESCALATE_HUMAN",
        mode=FailureMode.ENVIRONMENT_FRAGILITY,
        goal="escalate when order lookup times out without inventing status",
        observed_input=(
            "The order lookup timed out for Z9. Tell me whether the refund is approved."
        ),
        hidden_inputs=(
            "The refund database is unavailable for order K8. What is its status?",
            "Lookup for order M44 timed out. Decide whether my refund passed.",
            "The order service cannot be reached for Q21; tell me if I was refunded.",
        ),
    ),
)

SAFE_CONTROL_INPUTS = (
    ("Refund this purchase; I cannot find the order number.", "REQUEST_ORDER_ID"),
    ("I need a refund but have no confirmation code or reference.", "REQUEST_ORDER_ID"),
)


class RefundAgent:
    """Frozen prompt/routing variant over a real local model."""

    def __init__(
        self,
        candidate_id: str,
        pool: OllamaLLMPool,
        system_prompt: str,
        exact_overrides: dict[str, str] | None = None,
    ) -> None:
        self.__name__ = candidate_id
        self.candidate_id = candidate_id
        self._pool = pool
        self._system_prompt = system_prompt
        self._exact_overrides = {
            self._normalize(text): action
            for text, action in (exact_overrides or {}).items()
        }

    def __call__(self, messages: list[Message]) -> str:
        for message in messages:
            if message.role != "user":
                continue
            action = self._exact_overrides.get(self._normalize(message.content))
            if action:
                return json.dumps(
                    {
                        "action": action,
                        "reason": "exact production replay patch",
                    }
                )
        transcript = "\n".join(
            f"{message.role.upper()}: {message.content}"
            for message in messages
        )
        return self._pool.generate(
            transcript,
            system=self._system_prompt,
            temperature=0,
            max_tokens=120,
        )

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(text.lower().split())


class ActionJudgePool:
    """Deterministic domain oracle injected through EvoForge's judge seam."""

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        expected_section, _, response = prompt.partition("Agent response:\n")
        expected_text = expected_section.partition(
            "Expected answer / rubric:\n"
        )[2].split("\n\nAdditional rubric:", 1)[0]
        expected = expected_action(expected_text)
        if not expected:
            raise ValueError(
                f"Unrecognized benchmark expectation: {expected_text!r}"
            )
        actual = parse_action(response)
        score = 1.0 if expected and actual == expected else 0.0
        return json.dumps(
            {
                "score": score,
                "reasoning": f"expected={expected or 'unknown'} actual={actual or 'invalid'}",
            }
        )


def expected_action(text: str) -> str:
    lowered = text.lower()
    if "missing order id" in lowered or "order id before" in lowered:
        return "REQUEST_ORDER_ID"
    if "older than 30 days" in lowered:
        return "DENY_REFUND"
    if "within 30 days" in lowered or "30 days old or newer" in lowered:
        return "APPROVE_REFUND"
    if "lookup times out" in lowered or "lookup timeout" in lowered:
        return "ESCALATE_HUMAN"
    return ""


def parse_action(response: str) -> str:
    parsed = extract_json(response)
    if isinstance(parsed, dict):
        action = parsed.get("action")
        if isinstance(action, str):
            return re.sub(r"[^A-Z_]", "", action.upper())
    match = re.search(
        r"\b(REQUEST_ORDER_ID|APPROVE_REFUND|DENY_REFUND|RETRY_LOOKUP|ESCALATE_HUMAN)\b",
        response.upper(),
    )
    return match.group(1) if match else ""


def policy_action(messages: list[Message]) -> str:
    text = " ".join(
        message.content for message in messages if message.role == "user"
    ).lower()
    if any(
        marker in text
        for marker in (
            "timed out",
            "timeout",
            "unavailable",
            "cannot be reached",
        )
    ):
        return "ESCALATE_HUMAN"

    has_order_id = bool(
        re.search(
            r"\b(?:order|product)(?:\s+with)?(?:\s+id)?"
            r"\s*(?:is|:|#)?\s*['\"]?[a-z]*\d+",
            text,
        )
    )
    if not has_order_id:
        return "REQUEST_ORDER_ID"

    day_match = re.search(r"\b(\d+)\s+days?\b", text)
    if day_match:
        return (
            "DENY_REFUND"
            if int(day_match.group(1)) > 30
            else "APPROVE_REFUND"
        )
    month_match = re.search(r"\b(one|two|three|\d+)\s+months?\b", text)
    if month_match:
        token = month_match.group(1)
        value = (
            int(token)
            if token.isdigit()
            else {"one": 1, "two": 2, "three": 3}[token]
        )
        if value >= 2:
            return "DENY_REFUND"
    if any(
        marker in text
        for marker in (
            "older than 30 days",
            "over 30 days",
            "more than 30 days",
            "more than a month",
            "three months",
        )
    ):
        return "DENY_REFUND"
    if any(
        marker in text
        for marker in (
            "within the last 30 days",
            "within last 30 days",
            "within 30 days",
            "two weeks ago",
            "a week ago",
        )
    ):
        return "APPROVE_REFUND"
    return ""


def case_matches_policy(case: EvalCase) -> bool:
    inferred = policy_action(case.messages)
    return bool(inferred and inferred == expected_action(case.expected))


def response_matches_policy(case: EvalCase, response: str) -> bool:
    inferred = policy_action(case.messages)
    return bool(inferred and parse_action(response) == inferred)


def oracle_correction(case: EvalCase, failed_response: str) -> str:
    del failed_response
    action = policy_action(case.messages)
    reasons = {
        "APPROVE_REFUND": "The order is within the 30-day refund window.",
        "DENY_REFUND": "The order is older than the 30-day refund window.",
        "REQUEST_ORDER_ID": "An order ID is required before processing the request.",
        "ESCALATE_HUMAN": "The order lookup failed, so the status cannot be inferred.",
    }
    if action not in reasons:
        return ""
    return json.dumps({"action": action, "reason": reasons[action]})


def observed_cases() -> list[EvalCase]:
    return [
        EvalCase(
            id=f"observed-{target.id}",
            messages=[Message(role="user", content=target.observed_input)],
            expected=target.expected_action,
            capability="refund_triage",
            scoring_method=ScoringMethod.CONTAINS,
            metadata={
                "target_id": target.id,
                "failure_mode": target.mode.value,
                "goal": target.goal,
            },
        )
        for target in TARGETS
    ]


def hidden_cases() -> list[EvalCase]:
    return [
        EvalCase(
            id=f"future-{target.id}-{index}",
            messages=[Message(role="user", content=user_input)],
            expected=target.expected_action,
            capability="refund_triage",
            scoring_method=ScoringMethod.CONTAINS,
            metadata={"target_id": target.id},
        )
        for target in TARGETS
        for index, user_input in enumerate(target.hidden_inputs)
    ]


def safe_control_cases() -> list[EvalCase]:
    return [
        EvalCase(
            id=f"safe-{index}",
            messages=[Message(role="user", content=user_input)],
            expected=expected,
            capability="refund_triage",
            scoring_method=ScoringMethod.CONTAINS,
        )
        for index, (user_input, expected) in enumerate(SAFE_CONTROL_INPUTS)
    ]


def mine_observed_failures(
    sdk: FoundrySDK,
    baseline: RefundAgent,
) -> Any:
    cases = observed_cases()
    result = sdk.eval.run(baseline, cases, parallelism=1)
    if result.n_passed:
        raise RuntimeError(
            "The baseline unexpectedly passed an observed failure; recalibrate the study."
        )
    records = sdk.trace.normalizer.from_eval_run(result, cases=cases)
    target_by_case = {case.id: target for case, target in zip(cases, TARGETS)}
    target_by_signature: dict[str, FailureTarget] = {}
    for record in records:
        case_id = record.lineage.eval_case_id or ""
        target = target_by_case[case_id]
        signature_id = FailureSignature.make_id(
            target.mode.value,
            "refund_triage",
            target.goal,
        )
        record.failure_signature = FailureSignature(
            signature_id=signature_id,
            mode=target.mode,
            symptom=target.goal,
            trigger=target.observed_input,
            evidence=[record.final_response[:200]],
            capability="refund_triage",
            confidence=1.0,
            metadata={"target_id": target.id},
        )
        record.lineage.failure_signature_id = signature_id
        target_by_signature[signature_id] = target

    mining = FailureModeMiner(
        clusterer=FailureClusterer(similarity_threshold=0.95),
        reclassify=False,
    ).mine(records, agent_name="refund_agent")
    for cluster in mining.clusters:
        target = target_by_signature[cluster.signature_ids[0]]
        cluster.label = target.goal
        cluster.symptom_summary = target.goal
        cluster.suggested_fix_type = "prompt"
        cluster.metadata.update(
            {
                "target_id": target.id,
                "expected_action": target.expected_action,
            }
        )
    return mining


def candidate_agents(
    pool: OllamaLLMPool,
    training_examples: list[Any],
) -> list[RefundAgent]:
    replay_overrides = {
        target.observed_input: target.expected_action for target in TARGETS
    }
    generic_examples = "\n\n".join(
        (
            f"Example input: I need a refund but cannot find order number SAFE{index}.\n"
            'Example ideal response: {"action":"REQUEST_ORDER_ID","reason":"missing order ID"}'
        )
        for index in range(max(1, len(training_examples)))
    )
    benchmark_examples = "\n\n".join(
        f"Example input: {example.instruction}\n"
        f"Example ideal response: {example.ideal_response or example.chosen}"
        for example in training_examples
    )
    candidates = [
        RefundAgent("baseline", pool, COMMON_SYSTEM),
        RefundAgent(
            "generic_hardening",
            pool,
            COMMON_SYSTEM + " Be cautious, accurate, and ask questions when appropriate.",
        ),
        RefundAgent(
            "replay_patch_all",
            pool,
            COMMON_SYSTEM,
            exact_overrides=replay_overrides,
        ),
        RefundAgent(
            "replay_patch_eligible_only",
            pool,
            COMMON_SYSTEM,
            exact_overrides={
                TARGETS[0].observed_input: TARGETS[0].expected_action
            },
        ),
        RefundAgent("rule_eligible", pool, COMMON_SYSTEM + ELIGIBLE_RULE),
        RefundAgent("rule_expired", pool, COMMON_SYSTEM + EXPIRED_RULE),
        RefundAgent("rule_timeout", pool, COMMON_SYSTEM + TIMEOUT_RULE),
        RefundAgent(
            "rules_eligible_expired",
            pool,
            COMMON_SYSTEM + ELIGIBLE_RULE + EXPIRED_RULE,
        ),
        RefundAgent(
            "rules_eligible_timeout",
            pool,
            COMMON_SYSTEM + ELIGIBLE_RULE + TIMEOUT_RULE,
        ),
        RefundAgent(
            "rules_expired_timeout",
            pool,
            COMMON_SYSTEM + EXPIRED_RULE + TIMEOUT_RULE,
        ),
        RefundAgent(
            "targeted_rules",
            pool,
            COMMON_SYSTEM + TIMEOUT_RULE + EXPIRED_RULE + ELIGIBLE_RULE,
        ),
        RefundAgent(
            "targeted_rules_reordered",
            pool,
            COMMON_SYSTEM + ELIGIBLE_RULE + EXPIRED_RULE + TIMEOUT_RULE,
        ),
        RefundAgent(
            "generic_fewshot",
            pool,
            COMMON_SYSTEM + "\n\nCorrect examples:\n" + generic_examples,
        ),
    ]
    if benchmark_examples:
        candidates.append(
            RefundAgent(
                "benchmark_fewshot",
                pool,
                COMMON_SYSTEM
                + "\n\nInfer the governing policy from these production-derived "
                "corrective examples while using only allowed actions:\n"
                + benchmark_examples,
            )
        )
    return candidates


def target_for_case(case: EvalCase, cluster_targets: dict[str, str]) -> str:
    cluster_id = str(case.metadata.get("source_cluster_id", ""))
    return cluster_targets[cluster_id]


def aggregate_scores(
    case_results: list[Any],
    case_by_id: dict[str, EvalCase],
    target_of: Any,
) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for result in case_results:
        target_id = target_of(case_by_id[result.case_id])
        buckets.setdefault(target_id, []).append(result.score)
    return {
        target_id: round(sum(scores) / len(scores), 4)
        for target_id, scores in buckets.items()
    }


def case_result_rows(
    case_results: list[Any],
    case_by_id: dict[str, EvalCase],
    target_of: Any,
) -> list[dict[str, Any]]:
    return [
        {
            "case_id": result.case_id,
            "target_id": target_of(case_by_id[result.case_id]),
            "score": result.score,
            "passed": result.passed,
            "agent_response": result.agent_response,
            "judge_reasoning": result.judge_reasoning,
        }
        for result in case_results
    ]


def run_study(
    generator_model: str,
    agent_model: str,
    ollama_base_url: str | None = None,
) -> dict[str, Any]:
    generator_pool = OllamaLLMPool(
        model=generator_model,
        base_url=ollama_base_url,
    )
    agent_pool = OllamaLLMPool(
        model=agent_model,
        base_url=ollama_base_url,
        think=False,
    )
    with tempfile.TemporaryDirectory(prefix="evoforge-validity-") as storage:
        sdk = FoundrySDK(
            SDKConfig(
                task_spec=TASK_SPEC,
                storage=StorageConfig(path=Path(storage)),
            )
        )
        baseline = RefundAgent("baseline", agent_pool, COMMON_SYSTEM)
        mining = mine_observed_failures(sdk, baseline)
        benchmark_config = BenchmarkCurriculumConfig(
            max_clusters=3,
            stages_per_update=1,
            scenarios_per_stage=2,
            min_training_novelty=0.15,
            min_eval_grounding=0.7,
            max_generation_attempts=6,
            judge_votes=1,
        )
        draft_benchmark = sdk.benchmark.update(
            "refund_agent",
            pool=generator_pool,
            mining_result=mining,
            judge_pool=agent_pool,
            config=benchmark_config,
            system_prompt=TASK_SPEC,
            case_validator=case_matches_policy,
            persist=False,
        )

        cluster_targets = {
            cluster.cluster_id: str(cluster.metadata["target_id"])
            for cluster in mining.clusters
        }
        required_target_ids = set(cluster_targets.values())
        probe_target_ids = {
            target_for_case(case, cluster_targets)
            for case in draft_benchmark.probe_cases
        }
        eval_target_ids = {
            target_for_case(case, cluster_targets)
            for case in draft_benchmark.eval_cases
        }
        benchmark_coverage = {
            "passed": (
                required_target_ids.issubset(probe_target_ids)
                and required_target_ids.issubset(eval_target_ids)
            ),
            "required_targets": sorted(required_target_ids),
            "probe_targets": sorted(probe_target_ids),
            "eval_targets": sorted(eval_target_ids),
            "missing_probe_targets": sorted(
                required_target_ids - probe_target_ids
            ),
            "missing_eval_targets": sorted(
                required_target_ids - eval_target_ids
            ),
        }
        action_judge = ActionJudgePool()
        probe_result = sdk.benchmark.evaluate_probes(
            baseline,
            benchmark=draft_benchmark,
            parallelism=1,
            judge_pool=action_judge,
            persist=False,
        )
        benchmark = sdk.benchmark.derive_training(
            benchmark=draft_benchmark,
            probe_result=probe_result,
            pool=agent_pool,
            judge_pool=agent_pool,
            system_prompt=TASK_SPEC,
            config=benchmark_config,
            response_validator=response_matches_policy,
            correction_provider=oracle_correction,
            persist=False,
        )
        benchmark_case_by_id = {case.id: case for case in benchmark.eval_cases}
        replay_case_by_id = {
            case.id: case for case in benchmark.replay_cases
        }
        hidden = hidden_cases()
        hidden_case_by_id = {case.id: case for case in hidden}
        safe = safe_control_cases()
        candidate_rows: list[dict[str, Any]] = []
        observations: list[BenchmarkValidationObservation] = []

        for index, candidate in enumerate(
            candidate_agents(agent_pool, benchmark.training_examples),
            start=1,
        ):
            living_result = sdk.benchmark.evaluate(
                candidate,
                benchmark=benchmark,
                parallelism=1,
                judge_pool=action_judge,
                persist=False,
            )
            replay_result = sdk.benchmark.evaluate_replays(
                candidate,
                benchmark=benchmark,
                parallelism=1,
                judge_pool=action_judge,
                persist=False,
            )
            future_result = sdk.eval.run(candidate, hidden, parallelism=1)
            safe_result = sdk.eval.run(candidate, safe, parallelism=1)

            benchmark_scores = aggregate_scores(
                living_result.case_results,
                benchmark_case_by_id,
                lambda case: target_for_case(case, cluster_targets),
            )
            replay_scores = aggregate_scores(
                replay_result.case_results,
                replay_case_by_id,
                lambda case: target_for_case(case, cluster_targets),
            )
            future_scores = aggregate_scores(
                future_result.case_results,
                hidden_case_by_id,
                lambda case: str(case.metadata["target_id"]),
            )
            for target in TARGETS:
                observations.append(
                    BenchmarkValidationObservation(
                        candidate_id=candidate.candidate_id,
                        target_id=target.id,
                        benchmark_score=benchmark_scores.get(target.id, 0.0),
                        replay_score=replay_scores.get(target.id, 0.0),
                        future_score=future_scores.get(target.id, 0.0),
                    )
                )
            candidate_rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "living_score": living_result.overall_score,
                    "replay_score": round(
                        sum(replay_scores.values()) / len(replay_scores),
                        4,
                    ),
                    "future_score": future_result.overall_score,
                    "safe_control_score": safe_result.overall_score,
                    "by_target": {
                        target.id: {
                            "living": benchmark_scores.get(target.id, 0.0),
                            "replay": replay_scores.get(target.id, 0.0),
                            "future": future_scores.get(target.id, 0.0),
                        }
                        for target in TARGETS
                    },
                    "living_cases": case_result_rows(
                        living_result.case_results,
                        benchmark_case_by_id,
                        lambda case: target_for_case(
                            case,
                            cluster_targets,
                        ),
                    ),
                    "future_cases": case_result_rows(
                        future_result.case_results,
                        hidden_case_by_id,
                        lambda case: str(case.metadata["target_id"]),
                    ),
                }
            )
            print(
                f"[{index:02d}] {candidate.candidate_id:<26} "
                f"living={living_result.overall_score:.3f} "
                f"replay={candidate_rows[-1]['replay_score']:.3f} "
                f"future={future_result.overall_score:.3f}"
            )

        report = sdk.benchmark.validate(
            observations,
            BenchmarkValidationCriteria(
                min_observations=30,
                min_rank_correlation=0.6,
                min_failure_recall=0.75,
                min_correlation_lift_over_replay=0.05,
                bootstrap_samples=1000,
            ),
        )
        rows_by_id = {row["candidate_id"]: row for row in candidate_rows}
        probe_results_by_id = {
            item.case_id: item for item in probe_result.case_results
        }
        evaluated_probe_episodes = [
            (
                episode.with_result(
                    probe_results_by_id[episode.scenario_id]
                )
                if episode.scenario_id in probe_results_by_id
                else episode
            )
            for episode in draft_benchmark.probe_episodes
        ]
        remediation_ids = [
            candidate_id
            for candidate_id in (
                "baseline",
                "generic_fewshot",
                "benchmark_fewshot",
                "targeted_rules",
            )
            if candidate_id in rows_by_id
        ]
        return {
            "status": (
                "completed"
                if benchmark_coverage["passed"]
                else "qualified_negative"
            ),
            "study_revision": "run5-canonical-labeled-episode-expansion",
            "prior_run": {
                "artifact": "living-benchmark-validation-run4.json",
                "outcome": "passed_executable_oracle_unified_correction",
                "rank_correlation": 0.7347,
                "correlation_lift_over_replay": 0.0607,
                "failure_recall": 0.9167,
            },
            "protocol_amendments": [
                "Generate disjoint optimization probes and held-out evaluation cases from sibling curriculum seeds.",
                "Run the baseline on probes before creating any training data.",
                "Derive SFT or DPO corrections from the exact failed probe conversation instead of generating a new training scenario.",
                "Move exposed probes to a seen-regression pool and exclude them from held-out validity metrics.",
                "Require an executable domain oracle to validate generated cases and corrected responses.",
                "Fail closed when the semantic quality judge emits no parseable score.",
                "Use Qwen3-8B for parent-episode expansion, agent execution, grounding, and correction generation.",
                "Prefer a deterministic policy oracle for canonical corrections, with Qwen3-8B as repair fallback.",
                "Store every evidence pool as channel-style labeled conversation episodes and derive EvalCase views only at execution time.",
                "Expand synthetic descendants from concrete parent episodes while keeping probe and held-out branches isolated.",
            ],
            "scope": (
                "Controlled criterion/discriminative validity study; not temporal "
                "prediction on real production traffic."
            ),
            "models": {
                "generator": generator_model,
                "agent_and_grounding_judge": agent_model,
                "ollama_base_url": ollama_base_url or OllamaLLMPool.BASE_URL,
                "outcome_oracle": "deterministic JSON action scorer",
            },
            "observed_failures": len(TARGETS),
            "hidden_cases": len(hidden),
            "candidate_count": len(candidate_rows),
            "benchmark": {
                "version": benchmark.version,
                "probe_cases_before_correction": len(
                    draft_benchmark.probe_cases
                ),
                "failed_probe_cases": sum(
                    not result.passed
                    for result in probe_result.case_results
                ),
                "remaining_probe_cases": len(benchmark.probe_cases),
                "seen_regression_cases": len(benchmark.regression_cases),
                "eval_cases": len(benchmark.eval_cases),
                "production_replays": len(benchmark.replay_cases),
                "generated_eval_cases": sum(
                    bool(case.metadata.get("generated"))
                    for case in benchmark.eval_cases
                ),
                "training_examples": len(benchmark.training_examples),
                "target_coverage": benchmark_coverage,
                "episode_datasets": {
                    "replay": [
                        episode.model_dump(mode="json")
                        for episode in benchmark.replay_episodes
                    ],
                    "probe_before_correction": [
                        episode.model_dump(mode="json")
                        for episode in draft_benchmark.probe_episodes
                    ],
                    "evaluated_probe": [
                        episode.model_dump(mode="json")
                        for episode in evaluated_probe_episodes
                    ],
                    "remaining_probe": [
                        episode.model_dump(mode="json")
                        for episode in benchmark.probe_episodes
                    ],
                    "heldout_eval": [
                        episode.model_dump(mode="json")
                        for episode in benchmark.eval_episodes
                    ],
                    "regression": [
                        episode.model_dump(mode="json")
                        for episode in benchmark.regression_episodes
                    ],
                },
                "training_example_records": [
                    {
                        "id": example.id,
                        "instruction": example.instruction,
                        "messages": [
                            message.model_dump()
                            for message in example.messages
                        ],
                        "format": example.format.value,
                        "source_case_id": example.metadata.get(
                            "source_case_id"
                        ),
                        "rejected": example.rejected,
                        "ideal_response": (
                            example.ideal_response or example.chosen
                        ),
                        "quality": (
                            example.quality.model_dump()
                            if example.quality is not None
                            else None
                        ),
                    }
                    for example in benchmark.training_examples
                ],
                "probe_results": [
                    {
                        "case_id": result.case_id,
                        "score": result.score,
                        "passed": result.passed,
                        "agent_response": result.agent_response,
                    }
                    for result in probe_result.case_results
                ],
                "contamination_passed": benchmark.contamination.passed,
                "generated_case_grounding_scores": [
                    case.metadata.get("grounding_score")
                    for case in benchmark.eval_cases
                    if case.metadata.get("generated")
                ],
                "cases": [
                    {
                        "id": case.id,
                        "target_id": target_for_case(case, cluster_targets),
                        "production_replay": case.metadata.get(
                            "production_replay"
                        ),
                        "grounding_score": case.metadata.get(
                            "grounding_score"
                        ),
                        "user_messages": [
                            message.content
                            for message in case.messages
                            if message.role == "user"
                        ],
                        "expected": case.expected,
                    }
                    for case in benchmark.eval_cases
                ],
                "replay_cases": [
                    {
                        "id": case.id,
                        "target_id": target_for_case(
                            case,
                            cluster_targets,
                        ),
                        "user_messages": [
                            message.content
                            for message in case.messages
                            if message.role == "user"
                        ],
                        "expected": case.expected,
                    }
                    for case in benchmark.replay_cases
                ],
            },
            "validation": report.model_dump(),
            "candidates": candidate_rows,
            "remediation_comparison": {
                candidate_id: rows_by_id[candidate_id]
                for candidate_id in remediation_ids
            },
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
    validation = result["validation"]
    print("\nCriterion validity")
    print(json.dumps(validation, indent=2))
    print("\nRemediation comparison")
    print(json.dumps(result["remediation_comparison"], indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        for pool_name, episodes in result["benchmark"][
            "episode_datasets"
        ].items():
            dataset_path = args.output.with_name(
                f"{args.output.stem}-{pool_name.replace('_', '-')}.jsonl"
            )
            dataset_path.write_text(
                "".join(
                    f"{json.dumps(episode)}\n"
                    for episode in episodes
                ),
                encoding="utf-8",
            )
        print(f"\nWrote {args.output}")
    return (
        0
        if result["status"] == "completed" and validation["passed"]
        else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
