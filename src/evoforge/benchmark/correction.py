"""Derive corrective training data from failed benchmark probe episodes."""

from __future__ import annotations

from typing import Any, Callable

from evoforge.benchmark.schema import (
    BenchmarkCurriculumConfig,
    BenchmarkScenario,
    BenchmarkSplit,
    ContaminationMatch,
    ContaminationReport,
    EpisodeTrainingResult,
)
from evoforge.core.types import EvalCase, EvalRunResult, Message
from evoforge.llm.structured import generate_structured
from evoforge.synthesis.quality import QualityGate
from evoforge.synthesis.schema import (
    QualityReport,
    SynthFormat,
    SyntheticExample,
    default_format_for,
)
from evoforge.text import jaccard_text
from evoforge.trace.schema import FailureMode, TraceLineage


_CORRECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "corrected_response": {"type": "string"},
    },
    "required": ["corrected_response"],
}

_CORRECTION_SYSTEM = """You correct a failed AI-agent episode. Keep the exact
conversation and environment state unchanged. Return only the response the agent
should have produced next. Obey the task and system policy, achieve the required
behavior, and never invent tool results or successful completion."""


class EpisodeTrainingConverter:
    """Convert failed probe results into grounded SFT, DPO, or tool-trace data."""

    def __init__(
        self,
        pool: Any,
        judge_pool: Any = None,
        config: BenchmarkCurriculumConfig | None = None,
        min_dpo_margin: float = 0.2,
        response_validator: Callable[[EvalCase, str], bool] | None = None,
        correction_provider: Callable[[EvalCase, str], str] | None = None,
    ) -> None:
        self._pool = pool
        self._judge_pool = judge_pool
        self._config = config or BenchmarkCurriculumConfig()
        self._min_dpo_margin = min_dpo_margin
        self._response_validator = response_validator
        self._correction_provider = correction_provider

    def derive(
        self,
        probe_cases: list[EvalCase],
        probe_result: EvalRunResult,
        scenarios: list[BenchmarkScenario],
        task_spec: str,
        system_prompt: str = "",
        existing_training: list[SyntheticExample] | None = None,
        heldout_cases: list[EvalCase] | None = None,
        format_overrides: dict[FailureMode, SynthFormat] | None = None,
    ) -> EpisodeTrainingResult:
        case_by_id = {case.id: case for case in probe_cases}
        scenario_by_id = {scenario.id: scenario for scenario in scenarios}
        existing_training = list(existing_training or [])
        heldout_cases = list(heldout_cases or [])
        source_case_ids = {
            str(example.metadata.get("source_case_id"))
            for example in existing_training
            if example.metadata.get("source_case_id")
        }
        gate = QualityGate(
            corpus_instructions=[
                text
                for case in heldout_cases
                for text in self._case_inputs(case)
            ],
            judge_pool=self._judge_pool,
            min_novelty=self._config.min_training_novelty,
            judge_votes=self._config.judge_votes,
        )

        accepted: list[SyntheticExample] = []
        rejected_case_ids: list[str] = []
        for result in probe_result.case_results:
            if result.passed or result.case_id in source_case_ids:
                continue
            case = case_by_id.get(result.case_id)
            scenario = scenario_by_id.get(result.case_id)
            if case is None or scenario is None:
                rejected_case_ids.append(result.case_id)
                continue

            correction = str(case.metadata.get("synthetic_reference", "")).strip()
            if self._correction_provider is not None:
                try:
                    correction = str(
                        self._correction_provider(
                            case,
                            result.agent_response,
                        )
                    ).strip()
                except Exception:
                    correction = ""
            example = self._example(
                case,
                scenario,
                result.agent_response,
                correction,
                format_overrides,
            )
            report = self._evaluate(
                example,
                scenario,
                task_spec,
                system_prompt,
                gate,
                [*existing_training, *accepted],
            )

            if not report.accepted or not self._response_is_valid(
                case,
                correction,
            ):
                correction = self._generate_correction(
                    case,
                    scenario,
                    failed_response=result.agent_response,
                    draft=correction,
                    task_spec=task_spec,
                    system_prompt=system_prompt,
                )
                example = self._example(
                    case,
                    scenario,
                    result.agent_response,
                    correction,
                    format_overrides,
                )
                report = self._evaluate(
                    example,
                    scenario,
                    task_spec,
                    system_prompt,
                    gate,
                    [*existing_training, *accepted],
                )

            if not report.accepted or not self._response_is_valid(
                case,
                correction,
            ):
                rejected_case_ids.append(result.case_id)
                continue

            if (
                example.format == SynthFormat.DPO
                and report.consistency - result.score < self._min_dpo_margin
            ):
                example.format = SynthFormat.SFT
                example.ideal_response = example.chosen or ""
                example.chosen = None
                example.rejected = None
            accepted.append(example)

        isolated, contamination = self._remove_contamination(
            accepted,
            heldout_cases,
        )
        retained_ids = {
            str(example.metadata.get("source_case_id"))
            for example in isolated
        }
        rejected_case_ids.extend(
            case_id
            for case_id in (
                str(example.metadata.get("source_case_id"))
                for example in accepted
            )
            if case_id not in retained_ids
        )
        return EpisodeTrainingResult(
            accepted=isolated,
            exposed_case_ids=sorted(retained_ids),
            rejected_case_ids=list(dict.fromkeys(rejected_case_ids)),
            contamination=contamination,
        )

    def _response_is_valid(
        self,
        case: EvalCase,
        response: str,
    ) -> bool:
        if not response.strip():
            return False
        if self._response_validator is None:
            return True
        try:
            return bool(self._response_validator(case, response))
        except Exception:
            return False

    def _evaluate(
        self,
        example: SyntheticExample,
        scenario: BenchmarkScenario,
        task_spec: str,
        system_prompt: str,
        gate: QualityGate,
        accepted: list[SyntheticExample],
    ) -> QualityReport:
        if not (example.ideal_response or example.chosen or "").strip():
            report = QualityReport(
                accepted=False,
                reasons=["empty correction"],
            )
            example.quality = report
            return report
        correctness_context = (
            f"AGENT TASK:\n{task_spec}\n\n"
            f"SYSTEM PROMPT:\n{system_prompt or '(none)'}\n\n"
            f"REQUIRED CORRECT BEHAVIOR:\n{scenario.seed.goal}\n\n"
            "SCENARIO CONDITIONS:\n"
            + "\n".join(f"- {item}" for item in scenario.seed.conditions)
        )
        report = gate.evaluate(
            example,
            accepted,
            correctness_context=correctness_context,
        )
        example.quality = report
        return report

    def _generate_correction(
        self,
        case: EvalCase,
        scenario: BenchmarkScenario,
        failed_response: str,
        draft: str,
        task_spec: str,
        system_prompt: str,
    ) -> str:
        conversation = self._render_messages(case.messages)
        prompt = (
            f"AGENT TASK:\n{task_spec}\n\n"
            f"SYSTEM POLICY:\n{system_prompt or '(none)'}\n\n"
            f"REQUIRED CORRECT BEHAVIOR:\n{scenario.seed.goal}\n\n"
            f"CONVERSATION PREFIX:\n{conversation}\n\n"
            f"FAILED AGENT RESPONSE:\n{failed_response}\n\n"
            f"INITIAL CORRECTION DRAFT:\n{draft or '(none)'}\n\n"
            "Produce the corrected next agent response for this exact episode."
        )
        parsed = generate_structured(
            self._pool,
            prompt,
            _CORRECTION_SCHEMA,
            system=_CORRECTION_SYSTEM,
            temperature=0.2,
            max_tokens=1000,
        )
        if not isinstance(parsed, dict):
            return ""
        return str(parsed.get("corrected_response", "")).strip()

    def _example(
        self,
        case: EvalCase,
        scenario: BenchmarkScenario,
        failed_response: str,
        correction: str,
        format_overrides: dict[FailureMode, SynthFormat] | None,
    ) -> SyntheticExample:
        mode = scenario.seed.failure_mode or FailureMode.UNKNOWN
        fmt = (format_overrides or {}).get(mode) or default_format_for(mode)
        tool_calls = [
            tool_call
            for message in case.messages
            for tool_call in (message.tool_calls or [])
        ]
        lineage = TraceLineage(
            parent_trace_ids=list(scenario.source_trace_ids),
            failure_signature_id=(
                scenario.source_signature_ids[0]
                if scenario.source_signature_ids
                else None
            ),
            generation_method="eval_episode_correction",
            derived_from=case.id,
            tags=[
                "living_benchmark",
                "probe_correction",
                scenario.stage.name,
                mode.value,
            ],
        )
        messages = [
            message.model_copy(deep=True) for message in case.messages
        ]
        metadata = {
            "living_benchmark": True,
            "benchmark_split": BenchmarkSplit.TRAIN.value,
            "source_case_id": case.id,
            "scenario_id": scenario.id,
            "curriculum_level": scenario.stage.level,
            "curriculum_stage": scenario.stage.name,
            "failed_response": failed_response,
            "derived_from_failed_probe": True,
        }
        if fmt == SynthFormat.DPO:
            return SyntheticExample(
                target_mode=mode,
                target_cluster_id=scenario.source_cluster_id,
                capability=case.capability,
                format=fmt,
                instruction=self._render_messages(case.messages),
                messages=messages,
                chosen=correction,
                rejected=failed_response,
                tool_calls=tool_calls,
                lineage=lineage,
                metadata=metadata,
            )
        return SyntheticExample(
            target_mode=mode,
            target_cluster_id=scenario.source_cluster_id,
            capability=case.capability,
            format=fmt,
            instruction=self._render_messages(case.messages),
            messages=messages,
            ideal_response=correction,
            tool_calls=tool_calls,
            lineage=lineage,
            metadata=metadata,
        )

    def _remove_contamination(
        self,
        training: list[SyntheticExample],
        eval_cases: list[EvalCase],
    ) -> tuple[list[SyntheticExample], ContaminationReport]:
        report = ContaminationReport(
            threshold=self._config.contamination_threshold
        )
        eval_inputs = [
            (case.id, text)
            for case in eval_cases
            for text in self._case_inputs(case)
        ]
        kept: list[SyntheticExample] = []
        for example in training:
            overlap = False
            for training_input in self._example_inputs(example):
                for case_id, eval_input in eval_inputs:
                    report.comparisons += 1
                    similarity = jaccard_text(training_input, eval_input)
                    if similarity < self._config.contamination_threshold:
                        continue
                    report.overlaps.append(
                        ContaminationMatch(
                            training_id=example.id,
                            eval_case_id=case_id,
                            similarity=round(similarity, 4),
                        )
                    )
                    overlap = True
            if overlap:
                report.removed_training_ids.append(example.id)
            else:
                kept.append(example)
        return kept, report

    @classmethod
    def _example_inputs(cls, example: SyntheticExample) -> list[str]:
        if not example.messages:
            return [example.instruction]
        return cls._message_inputs(example.messages)

    @classmethod
    def _case_inputs(cls, case: EvalCase) -> list[str]:
        return cls._message_inputs(case.messages)

    @staticmethod
    def _message_inputs(messages: list[Message]) -> list[str]:
        user_turns = [
            message.content
            for message in messages
            if message.role == "user" and message.content.strip()
        ]
        inputs = list(user_turns)
        for window_size in range(2, len(user_turns) + 1):
            inputs.extend(
                "\n".join(user_turns[start : start + window_size])
                for start in range(len(user_turns) - window_size + 1)
            )
        return list(dict.fromkeys(inputs))

    @staticmethod
    def _render_messages(messages: list[Message]) -> str:
        return "\n".join(
            f"{message.role.upper()}: {message.content}"
            for message in messages
            if message.content.strip()
        )
