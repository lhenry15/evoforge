"""EvalNamespace — sdk.eval interface (fully synchronous)."""

from __future__ import annotations

import json
import inspect
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from evoforge.core.sdk import FoundrySDK

from evoforge.core.types import (
    EvalCase,
    EvalCaseResult,
    EvalRunResult,
    ScoringMethod,
)


_LLM_JUDGE_SYSTEM = """You are an impartial AI evaluator.
Score how well the agent response satisfies the expected answer / rubric.
Reply with ONLY a JSON object: {"score": <float 0.0-1.0>, "reasoning": "<one sentence>"}
Be strict: 1.0 = perfect, 0.0 = completely wrong/irrelevant."""

_LLM_JUDGE_PROMPT = """Task context: {task_spec}

Conversation presented to the agent:
{conversation}

Expected answer / rubric:
{expected}

{rubric_section}

Agent response:
{response}

Score the agent response."""


class EvalNamespace:
    """
    sdk.eval — run eval cases against an agent and score results.

    All methods are synchronous. Uses thread pool for parallelism.
    """

    def __init__(self, sdk: "FoundrySDK") -> None:
        self._sdk = sdk

    def run(
        self,
        agent: Callable[..., Any],
        cases: list[EvalCase],
        parallelism: int = 4,
        judge_pool: Any = None,
    ) -> EvalRunResult:
        """Run eval cases against agent."""
        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            results = list(
                pool.map(
                    lambda c: self._eval_case(agent, c, judge_pool=judge_pool),
                    cases,
                )
            )

        return self._aggregate(agent.__name__, results)

    def run_multi_turn(
        self,
        agent: Callable[..., Any],
        scenarios: list[Any],
    ) -> EvalRunResult:
        """Run multi-turn eval scenarios."""
        from evoforge.eval.multi_turn import UserSimulator
        sim = UserSimulator()
        return sim.run_scenarios(agent=agent, scenarios=scenarios)

    def run_interactive(
        self,
        agent: Callable[..., Any],
        plans: list[Any],
        actor_factory: Callable[[Any], Any],
        environment_factory: Callable[[Any], Any],
        oracle_factory: Callable[[Any], Any],
        parallelism: int = 1,
    ) -> EvalRunResult:
        """Execute real agent turns against pluggable users, tools, and oracles."""

        from evoforge.eval.interactive import InteractiveEpisodeRunner

        def execute(plan: Any) -> Any:
            return InteractiveEpisodeRunner().run(
                agent=agent,
                plan=plan,
                actor=actor_factory(plan),
                environment=environment_factory(plan),
                oracle=oracle_factory(plan),
            )

        with ThreadPoolExecutor(max_workers=parallelism) as pool:
            interactive_results = list(pool.map(execute, plans))

        results = [
            EvalCaseResult(
                case_id=item.plan.id,
                capability=item.plan.capability,
                agent_response=item.response_under_test(),
                score=item.outcome.score,
                passed=item.outcome.passed,
                judge_reasoning=item.outcome.reasoning,
                latency_ms=item.latency_ms,
                metadata={
                    "interactive": True,
                    "termination_reason": item.termination_reason,
                    "agent_turns": item.agent_turns,
                    "tool_calls": item.tool_calls,
                    "outcome": item.outcome.model_dump(mode="json"),
                    "executed_transcript": item.transcript.model_dump(
                        mode="json"
                    ),
                },
            )
            for item in interactive_results
        ]
        name = str(getattr(agent, "__name__", type(agent).__name__))
        aggregate = self._aggregate(name, results)
        aggregate.metadata["interactive"] = True
        return aggregate

    def run_simulated(
        self,
        scenarios: list[Any],
        simulator: Any,
        agent: Callable[..., Any] | None = None,
        agent_name: str | None = None,
    ) -> EvalRunResult:
        """Run a pluggable conversation simulator and score the labeled transcripts.

        This activates the multi-party path: any object implementing
        :class:`~evoforge.eval.simulator.ConversationSimulator` (e.g. the built-in
        ``ScriptedSimulator`` or a pluggable connector) produces
        a labeled transcript per scenario; each transcript is converted to an
        :class:`~evoforge.core.types.EvalCase` and scored via the case's
        ``scoring_method``. The conversation is already simulated (the agent is one
        of the simulated parties), so no external agent call is made here.

        Args:
            scenarios: list of :class:`~evoforge.eval.simulator.SimScenario`.
            simulator: a :class:`~evoforge.eval.simulator.ConversationSimulator`.
            agent: optional agent passed through to interactive simulators.
            agent_name: label for the aggregate result (defaults to the simulator name).

        Returns:
            An :class:`~evoforge.core.types.EvalRunResult` over the transcripts.
        """
        from evoforge.eval.simulator import simulate_many

        transcripts = simulate_many(simulator, scenarios, agent)
        results: list[EvalCaseResult] = []
        for transcript in transcripts:
            case = transcript.to_eval_case()
            response = transcript.agent_response()
            score, reasoning = self._score(case, response)
            results.append(
                EvalCaseResult(
                    case_id=case.id,
                    capability=case.capability,
                    agent_response=response,
                    score=score,
                    passed=score >= 0.6,
                    judge_reasoning=reasoning,
                    metadata={"simulated": True, "labels": transcript.labels},
                )
            )
        name = str(agent_name or getattr(simulator, "name", "simulator"))
        return self._aggregate(name, results)

    def run_full(
        self,
        agent: Callable[..., Any],
        cases: list[EvalCase] | None = None,
        scenarios: list[Any] | None = None,
        parallelism: int = 4,
    ) -> EvalRunResult:
        """Run both single-turn and multi-turn eval, merge results."""
        results: list[EvalCaseResult] = []

        if cases:
            st = self.run(agent, cases, parallelism)
            results.extend(st.case_results)

        if scenarios:
            mt = self.run_multi_turn(agent, scenarios)
            results.extend(mt.case_results)

        return self._aggregate(agent.__name__, results)

    def _eval_case(
        self,
        agent: Callable[..., Any],
        case: EvalCase,
        judge_pool: Any = None,
    ) -> EvalCaseResult:
        """Evaluate a single case (synchronous)."""
        t0 = time.perf_counter()
        try:
            response = agent(case.messages)
        except Exception as e:
            response = f"[ERROR: {e}]"
        latency_ms = (time.perf_counter() - t0) * 1000

        score, reasoning = self._score(
            case,
            str(response),
            judge_pool=judge_pool,
        )
        return EvalCaseResult(
            case_id=case.id,
            capability=case.capability,
            agent_response=str(response),
            score=score,
            passed=score >= 0.6,
            judge_reasoning=reasoning,
            latency_ms=round(latency_ms, 1),
        )

    def _score(
        self,
        case: EvalCase,
        response: str,
        judge_pool: Any = None,
    ) -> tuple[float, str]:
        """Score a response using the configured method."""
        method = case.scoring_method

        if method == ScoringMethod.EXACT_MATCH:
            match = response.strip().lower() == case.expected.strip().lower()
            return (1.0 if match else 0.0), ("exact match" if match else "no match")

        if method == ScoringMethod.CONTAINS:
            found = case.expected.lower() in response.lower()
            return (1.0 if found else 0.0), ("found" if found else "not found")

        if method == ScoringMethod.REGEX:
            found = bool(re.search(case.expected, response, re.IGNORECASE))
            return (1.0 if found else 0.0), ("pattern matched" if found else "no match")

        if method == ScoringMethod.TOOL_CALL_CHECK:
            required = [t.strip() for t in case.expected.split(",")]
            hit = sum(1 for t in required if t.lower() in response.lower())
            score = hit / len(required) if required else 0.0
            return score, f"{hit}/{len(required)} required tools called"

        # Default: LLM_JUDGE
        return self._llm_judge(case, response, pool=judge_pool)

    def _llm_judge(
        self,
        case: EvalCase,
        response: str,
        pool: Any = None,
    ) -> tuple[float, str]:
        """Score using LLM judge (synchronous Ollama call)."""
        if pool is None:
            from evoforge.llm.ollama import OllamaLLMPool
            pool = OllamaLLMPool()
        rubric_section = (
            f"Additional rubric:\n{case.scoring_rubric}" if case.scoring_rubric else ""
        )
        prompt = _LLM_JUDGE_PROMPT.format(
            task_spec=self._sdk.config.task_spec,
            conversation="\n".join(
                f"{message.role}: {message.content}"
                for message in case.messages
            ),
            expected=case.expected,
            rubric_section=rubric_section,
            response=response,
        )
        raw = pool.generate(prompt, system=_LLM_JUDGE_SYSTEM, temperature=0)
        if inspect.isawaitable(raw):
            raise RuntimeError(
                "EvalNamespace received an async judge pool in sync mode. "
                "Use a synchronous pool."
            )
        try:
            m = re.search(r'\{[^}]+\}', raw, re.DOTALL)
            obj = json.loads(m.group() if m else raw)
            return float(obj.get("score", 0.0)), obj.get("reasoning", "")
        except Exception:
            return 0.5, f"judge parse error: {raw[:100]}"

    def _aggregate(self, agent_name: str, results: list[EvalCaseResult]) -> EvalRunResult:
        """Aggregate case results into EvalRunResult."""
        cap_buckets: dict[str, list[float]] = {}
        for r in results:
            cap_buckets.setdefault(r.capability, []).append(r.score)
        capability_scores = {k: sum(v) / len(v) for k, v in cap_buckets.items()}
        overall = sum(capability_scores.values()) / len(capability_scores) if capability_scores else 0.0

        return EvalRunResult(
            agent_name=agent_name,
            overall_score=round(overall, 4),
            capability_scores={k: round(v, 4) for k, v in capability_scores.items()},
            case_results=results,
            n_passed=sum(1 for r in results if r.passed),
            n_total=len(results),
        )
