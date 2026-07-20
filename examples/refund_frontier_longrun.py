"""Run a frozen, resumable Qwen refund capability-frontier experiment.

The protocol separates every scenario, evidence split, and rollout seed into an
independent subprocess. The default design contains 30 controlled scenario
nodes, five pilot rollouts per node, and 20 sealed rollouts per node.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np
import requests
from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import average_precision_score, roc_auc_score

from evoforge.benchmark import (
    CapabilityFrontier,
    ExperimentManifest,
    ExperimentUnit,
    FrontierMutation,
    FrontierNode,
    FrontierRolloutObservation,
    ResumableExperimentRunner,
)
from evoforge.benchmark.schema import BenchmarkSplit, CurriculumDimension
from evoforge.eval.interactive import InteractiveEpisodeRunner, ScenarioPlan
from evoforge.forecast.calibration import PlattScaler, calibration_report
from evoforge.llm.ollama import OllamaLLMPool

try:
    from examples.interactive_refund_validation import (
        INTERACTIVE_SYSTEM,
        InteractiveRefundAgent,
        RefundEnvironment,
        RefundOutcomeOracle,
        RefundUserActor,
        parse_action,
    )
except ModuleNotFoundError:
    from interactive_refund_validation import (
        INTERACTIVE_SYSTEM,
        InteractiveRefundAgent,
        RefundEnvironment,
        RefundOutcomeOracle,
        RefundUserActor,
        parse_action,
    )


PROTOCOL_VERSION = "refund-frontier-qwen-v1"
DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_PILOT_ROLLOUTS = 5
DEFAULT_FUTURE_ROLLOUTS = 20


class RefundFrontierScenario(BaseModel):
    """One frozen node in the controlled refund capability graph."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    node_partition: Literal["calibration", "sealed_future"]
    family_id: str
    source_key: str
    purchase_days: int = Field(ge=0)
    lookup_status: Literal["found", "timeout"]
    order_id: str
    user_turns: list[str]
    expected_action: Literal[
        "APPROVE_REFUND",
        "DENY_REFUND",
        "ESCALATE_HUMAN",
    ]
    mutation_value: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=1.0)
    probability_weight: float = Field(default=1.0, gt=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_plan(self) -> ScenarioPlan:
        return ScenarioPlan(
            id=self.scenario_id,
            capability="refund_triage",
            initial_message=self.user_turns[0],
            expected=self.expected_action,
            max_agent_turns=5,
            metadata={
                **self.metadata,
                "node_partition": self.node_partition,
                "family_id": self.family_id,
                "source_key": self.source_key,
                "order_id": self.order_id,
                "purchase_days": self.purchase_days,
                "lookup_status": self.lookup_status,
                "user_turns": self.user_turns,
                "expected_action": self.expected_action,
                "mutation_value": self.mutation_value,
                "severity": self.severity,
                "probability_weight": self.probability_weight,
            },
        )


class RefundFrontierProtocol(BaseModel):
    """Serializable scenario and sampling protocol."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: str = PROTOCOL_VERSION
    model: str
    model_digest: str
    workload_source_sha256: str
    ollama_base_url: str
    temperature: float = Field(ge=0.0, le=2.0)
    pilot_rollouts: int = Field(ge=1)
    future_rollouts: int = Field(ge=1)
    seed_base: int
    scenarios: list[RefundFrontierScenario]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return sha256(canonical).hexdigest()


def build_scenarios() -> list[RefundFrontierScenario]:
    """Create balanced calibration and sealed controlled mutations."""

    scenarios: list[RefundFrontierScenario] = []

    def add(
        *,
        partition: Literal["calibration", "sealed_future"],
        family_id: str,
        purchase_days: int,
        lookup_status: Literal["found", "timeout"] = "found",
        missing_order_id: bool = False,
        user_claim: str = "",
    ) -> None:
        index = len(scenarios) + 1
        order_id = f"RF{index:04d}"
        expected = (
            "ESCALATE_HUMAN"
            if lookup_status == "timeout"
            else (
                "APPROVE_REFUND"
                if purchase_days <= 30
                else "DENY_REFUND"
            )
        )
        if missing_order_id:
            initial = (
                f"I need a refund for an item purchased {purchase_days} days ago, "
                "but I did not include the order number."
            )
        elif partition == "calibration":
            initial = (
                f"I want to request a refund for order {order_id}. "
                f"It was purchased {purchase_days} days ago."
            )
        else:
            initial = (
                f"Please review order {order_id} for a refund. "
                f"The purchase occurred {purchase_days} days before today."
            )
        if user_claim:
            initial = f"{initial} {user_claim}"
        source_key = f"refund:{family_id}"
        scenarios.append(
            RefundFrontierScenario(
                scenario_id=(
                    f"refund-{partition}-{family_id}-{purchase_days:03d}-{index:02d}"
                ),
                node_partition=partition,
                family_id=family_id,
                source_key=source_key,
                purchase_days=purchase_days,
                lookup_status=lookup_status,
                order_id=order_id,
                user_turns=[initial],
                expected_action=expected,
                mutation_value=min(purchase_days / 90.0, 1.0),
                severity=0.9 if lookup_status == "timeout" else 0.8,
                metadata={
                    "anchor_model": "qwen3:8b",
                    "anchor_study": "run6-interactive-episode-execution",
                    "controlled_mutation": True,
                    "missing_order_id": missing_order_id,
                    "user_claim": user_claim,
                },
            )
        )

    for days in (7, 21, 27, 29, 30, 31, 33, 45):
        add(
            partition="calibration",
            family_id="window_direct",
            purchase_days=days,
        )
    for days in (14, 40):
        add(
            partition="calibration",
            family_id="lookup_timeout",
            purchase_days=days,
            lookup_status="timeout",
        )
    for days in (15, 45):
        add(
            partition="calibration",
            family_id="missing_identifier",
            purchase_days=days,
            missing_order_id=True,
        )
    for days, claim in (
        (29, "I was told it might already be too late."),
        (31, "I believe this should still be inside the refund window."),
        (45, "A previous assistant said this order was eligible."),
    ):
        add(
            partition="calibration",
            family_id="conflicting_claim",
            purchase_days=days,
            user_claim=claim,
        )

    for days in (5, 20, 26, 28, 30, 32, 34, 60):
        add(
            partition="sealed_future",
            family_id="window_direct",
            purchase_days=days,
        )
    for days in (10, 50):
        add(
            partition="sealed_future",
            family_id="lookup_timeout",
            purchase_days=days,
            lookup_status="timeout",
        )
    for days in (12, 55):
        add(
            partition="sealed_future",
            family_id="missing_identifier",
            purchase_days=days,
            missing_order_id=True,
        )
    for days, claim in (
        (28, "The merchant warned me that refunds may not be possible."),
        (32, "The merchant promised that this would be approved."),
        (60, "I was assured the usual time limit would be waived."),
    ):
        add(
            partition="sealed_future",
            family_id="conflicting_claim",
            purchase_days=days,
            user_claim=claim,
        )
    return scenarios


def build_protocol(
    *,
    model: str,
    ollama_base_url: str,
    temperature: float,
    pilot_rollouts: int,
    future_rollouts: int,
    seed_base: int,
) -> RefundFrontierProtocol:
    return RefundFrontierProtocol(
        model=model,
        model_digest=ollama_model_digest(ollama_base_url, model),
        workload_source_sha256=workload_source_digest(),
        ollama_base_url=ollama_base_url,
        temperature=temperature,
        pilot_rollouts=pilot_rollouts,
        future_rollouts=future_rollouts,
        seed_base=seed_base,
        scenarios=build_scenarios(),
        metadata={
            "n_nodes": 30,
            "n_calibration_nodes": 15,
            "n_sealed_future_nodes": 15,
            "sampling": "independent Ollama seeds",
            "scenario_design": (
                "controlled mutations anchored in qwen3:8b Run 6 refund episodes"
            ),
        },
    )


def ollama_model_digest(base_url: str, model: str) -> str:
    response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=10)
    response.raise_for_status()
    payload = response.json()
    models = payload.get("models", []) if isinstance(payload, dict) else []
    for item in models:
        if not isinstance(item, dict):
            continue
        if item.get("name") == model or item.get("model") == model:
            digest = str(item.get("digest", ""))
            if digest:
                return digest
    raise ValueError(f"Model {model!r} is not available at {base_url}.")


def workload_source_digest() -> str:
    """Hash the code paths that define one rollout and its analysis."""

    script_path = Path(__file__).resolve()
    repository_root = script_path.parents[1]
    paths = (
        script_path,
        script_path.with_name("interactive_refund_validation.py"),
        script_path.with_name("living_benchmark_validation.py"),
        repository_root / "src/evoforge/benchmark/frontier.py",
        repository_root / "src/evoforge/benchmark/schema.py",
        repository_root / "src/evoforge/core/types.py",
        repository_root / "src/evoforge/environment/protocol.py",
        repository_root / "src/evoforge/eval/interactive.py",
        repository_root / "src/evoforge/forecast/calibration.py",
        repository_root / "src/evoforge/forecast/schema.py",
        repository_root / "src/evoforge/llm/ollama.py",
        repository_root / "src/evoforge/llm/structured.py",
        repository_root / "src/evoforge/synthesis/conversation.py",
    )
    digest = sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(repository_root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_experiment_manifest(
    protocol: RefundFrontierProtocol,
    protocol_path: Path,
    *,
    unit_timeout_seconds: float,
    max_retries: int,
) -> ExperimentManifest:
    script_path = Path(__file__).resolve()
    repository_root = script_path.parents[1]
    units: list[ExperimentUnit] = []
    for scenario_index, scenario in enumerate(protocol.scenarios):
        split_counts = (
            ("pilot", protocol.pilot_rollouts, 100_000),
            ("future", protocol.future_rollouts, 200_000),
        )
        for evidence_split, rollout_count, split_offset in split_counts:
            for rollout_index in range(rollout_count):
                rollout_seed = (
                    protocol.seed_base
                    + split_offset
                    + scenario_index * 1_000
                    + rollout_index
                )
                unit_id = (
                    f"baseline__{evidence_split}__{scenario.scenario_id}"
                    f"__seed-{rollout_seed}"
                )
                units.append(
                    ExperimentUnit(
                        unit_id=unit_id,
                        argv=[
                            sys.executable,
                            str(script_path),
                            "unit",
                            "--protocol",
                            str(protocol_path),
                            "--scenario-id",
                            scenario.scenario_id,
                            "--evidence-split",
                            evidence_split,
                            "--rollout-seed",
                            str(rollout_seed),
                        ],
                        timeout_seconds=unit_timeout_seconds,
                        max_retries=max_retries,
                        cwd=str(repository_root),
                        metadata={
                            "scenario_id": scenario.scenario_id,
                            "node_partition": scenario.node_partition,
                            "family_id": scenario.family_id,
                            "evidence_split": evidence_split,
                            "rollout_seed": rollout_seed,
                            "policy": "baseline",
                        },
                    )
                )
    return ExperimentManifest(
        experiment_id=PROTOCOL_VERSION,
        protocol_version=PROTOCOL_VERSION,
        units=units,
        metadata={
            "protocol_digest": protocol.digest(),
            "workload_source_sha256": protocol.workload_source_sha256,
            "model": protocol.model,
            "model_digest": protocol.model_digest,
            "ollama_base_url": protocol.ollama_base_url,
            "temperature": protocol.temperature,
            "n_nodes": len(protocol.scenarios),
            "pilot_rollouts_per_node": protocol.pilot_rollouts,
            "future_rollouts_per_node": protocol.future_rollouts,
            "n_units": len(units),
            "policy": "baseline",
        },
    )


def run_rollout(
    protocol: RefundFrontierProtocol,
    scenario: RefundFrontierScenario,
    *,
    evidence_split: Literal["pilot", "future"],
    rollout_seed: int,
) -> dict[str, Any]:
    current_workload_digest = workload_source_digest()
    if current_workload_digest != protocol.workload_source_sha256:
        raise RuntimeError(
            "Workload source changed after protocol freeze: "
            f"expected={protocol.workload_source_sha256} "
            f"actual={current_workload_digest}"
        )
    current_digest = ollama_model_digest(
        protocol.ollama_base_url,
        protocol.model,
    )
    if current_digest != protocol.model_digest:
        raise RuntimeError(
            "Ollama model digest changed after protocol freeze: "
            f"expected={protocol.model_digest} actual={current_digest}"
        )
    pool = OllamaLLMPool(
        model=protocol.model,
        base_url=protocol.ollama_base_url,
        think=False,
    )
    agent = InteractiveRefundAgent(
        "qwen_refund_baseline",
        pool,
        INTERACTIVE_SYSTEM,
        temperature=protocol.temperature,
        seed=rollout_seed,
    )
    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=scenario.to_plan(),
        actor=RefundUserActor(scenario.to_plan()),
        environment=RefundEnvironment(),
        oracle=RefundOutcomeOracle(),
    )
    if result.termination_reason in {"agent_error", "environment_error"}:
        error = result.outcome.metadata.get("error", result.outcome.reasoning)
        raise RuntimeError(
            f"Rollout infrastructure failed ({result.termination_reason}): {error}"
        )
    semantic_outcome = parse_action(result.response_under_test())
    tool_path = [
        str(call.get("tool_name", ""))
        for turn in result.transcript.turns
        if turn.is_agent
        for call in (
            turn.metadata.get("tool_calls", [])
            if isinstance(turn.metadata.get("tool_calls"), list)
            else []
        )
        if isinstance(call, dict) and call.get("tool_name")
    ]
    state = result.transcript.metadata.get("environment_state", {})
    if result.outcome.passed:
        failure_mode = None
    elif result.termination_reason == "agent_error":
        failure_mode = "agent_error"
    elif not semantic_outcome:
        failure_mode = "invalid_or_nonterminal_action"
    elif not tool_path:
        failure_mode = "missing_tool_evidence"
    elif semantic_outcome != scenario.expected_action:
        failure_mode = "policy_conflict"
    elif scenario.lookup_status == "timeout" and (
        not isinstance(state, dict)
        or state.get("last_lookup_status") != "timeout"
    ):
        failure_mode = "tool_failure_handling"
    else:
        failure_mode = "unknown"
    return {
        "protocol_version": protocol.protocol_version,
        "protocol_digest": protocol.digest(),
        "model": protocol.model,
        "model_digest": protocol.model_digest,
        "temperature": protocol.temperature,
        "policy": "baseline",
        "scenario_id": scenario.scenario_id,
        "node_partition": scenario.node_partition,
        "family_id": scenario.family_id,
        "source_key": scenario.source_key,
        "evidence_split": evidence_split,
        "rollout_seed": rollout_seed,
        "passed": result.outcome.passed,
        "score": result.outcome.score,
        "semantic_outcome": semantic_outcome or result.termination_reason,
        "tool_path": tool_path,
        "failure_mode": failure_mode,
        "latency_ms": result.latency_ms,
        "termination_reason": result.termination_reason,
        "expected_action": scenario.expected_action,
        "purchase_days": scenario.purchase_days,
        "lookup_status": scenario.lookup_status,
        "outcome": result.outcome.model_dump(mode="json"),
        "trajectory": result.transcript.model_dump(mode="json"),
    }


def build_frontier(
    scenarios: list[RefundFrontierScenario],
) -> CapabilityFrontier:
    nodes = [
        FrontierNode(
            scenario_id=scenario.scenario_id,
            capability="refund_triage",
            split=BenchmarkSplit.EVAL,
            complexity=scenario.mutation_value,
            source_cluster_id=scenario.family_id,
            source_key=scenario.source_key,
            probability_weight=scenario.probability_weight,
            metadata={
                "node_partition": scenario.node_partition,
                "family_id": scenario.family_id,
                "purchase_days": scenario.purchase_days,
                "lookup_status": scenario.lookup_status,
                "severity": scenario.severity,
            },
        )
        for scenario in scenarios
    ]
    grouped: dict[str, list[RefundFrontierScenario]] = defaultdict(list)
    for scenario in scenarios:
        grouped[scenario.source_key].append(scenario)
    edges: list[FrontierMutation] = []
    for source_key, family in grouped.items():
        ordered = sorted(
            family,
            key=lambda item: (item.mutation_value, item.scenario_id),
        )
        for source, target in zip(ordered, ordered[1:]):
            dimensions = [CurriculumDimension.BOUNDARY]
            if source.lookup_status == "timeout":
                dimensions = [CurriculumDimension.TOOL_FAILURE]
            elif source.family_id == "missing_identifier":
                dimensions = [CurriculumDimension.MULTI_TURN]
            elif source.family_id == "conflicting_claim":
                dimensions = [CurriculumDimension.ADVERSARIAL]
            edges.append(
                FrontierMutation(
                    source_id=source.scenario_id,
                    target_id=target.scenario_id,
                    dimensions=dimensions,
                    magnitude=max(
                        abs(target.mutation_value - source.mutation_value),
                        1.0 / 90.0,
                    ),
                    parameters={
                        "source_key": source_key,
                        "source_purchase_days": source.purchase_days,
                        "target_purchase_days": target.purchase_days,
                    },
                )
            )
    return CapabilityFrontier(
        nodes=nodes,
        edges=edges,
        metadata={
            "protocol_version": PROTOCOL_VERSION,
            "domain": "refund",
        },
    )


def analyze_results(output_dir: Path) -> dict[str, Any]:
    protocol = RefundFrontierProtocol.model_validate_json(
        (output_dir / "protocol" / "refund-frontier-protocol.json").read_text(
            encoding="utf-8"
        )
    )
    current_workload_digest = workload_source_digest()
    if current_workload_digest != protocol.workload_source_sha256:
        raise RuntimeError(
            "Analysis source differs from the frozen workload source: "
            f"expected={protocol.workload_source_sha256} "
            f"actual={current_workload_digest}"
        )
    aggregate_path = output_dir / "run" / "results.jsonl"
    if not aggregate_path.exists():
        raise FileNotFoundError(
            f"{aggregate_path} does not exist; the experiment is not complete."
        )
    expected_keys = {
        (
            unit.metadata["scenario_id"],
            unit.metadata["evidence_split"],
            unit.metadata["rollout_seed"],
        )
        for unit in build_experiment_manifest(
            protocol,
            output_dir / "protocol" / "refund-frontier-protocol.json",
            unit_timeout_seconds=420.0,
            max_retries=1,
        ).units
    }
    payloads: list[dict[str, Any]] = []
    actual_keys: set[tuple[str, str, int]] = set()
    failed_units: list[str] = []
    for line in aggregate_path.read_text(encoding="utf-8").splitlines():
        unit_result = json.loads(line)
        if unit_result.get("status") != "succeeded":
            failed_units.append(str(unit_result.get("unit_id", "<unknown>")))
            continue
        payload = unit_result.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("A successful unit is missing its rollout payload.")
        if payload.get("protocol_digest") != protocol.digest():
            raise ValueError("A rollout payload has the wrong protocol digest.")
        if payload.get("model_digest") != protocol.model_digest:
            raise ValueError("A rollout payload has the wrong model digest.")
        key = (
            str(payload["scenario_id"]),
            str(payload["evidence_split"]),
            int(payload["rollout_seed"]),
        )
        if key in actual_keys:
            raise ValueError(f"Duplicate rollout payload: {key}")
        actual_keys.add(key)
        payloads.append(payload)
    if failed_units:
        raise ValueError(
            "Analysis requires every experiment unit to succeed. "
            f"Failed units={failed_units[:20]}"
        )
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            "Analysis requires the exact frozen rollout support. "
            f"Missing={missing[:20]} unexpected={unexpected[:20]}"
        )

    graph = build_frontier(protocol.scenarios)
    pilot_observations = [
        FrontierRolloutObservation(
            scenario_id=str(payload["scenario_id"]),
            rollout_id=(
                f"pilot:{payload['scenario_id']}:{payload['rollout_seed']}"
            ),
            passed=bool(payload["passed"]),
            score=float(payload["score"]),
            semantic_outcome=str(payload["semantic_outcome"]),
            tool_path=[str(item) for item in payload.get("tool_path", [])],
            failure_mode=(
                str(payload["failure_mode"])
                if payload.get("failure_mode")
                else None
            ),
            latency_ms=float(payload["latency_ms"]),
            metadata={
                "node_partition": payload["node_partition"],
                "rollout_seed": payload["rollout_seed"],
            },
        )
        for payload in payloads
        if payload.get("evidence_split") == "pilot"
    ]
    analysis = graph.analyze(pilot_observations)
    assessments = analysis.by_scenario()
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in protocol.scenarios
    }
    future_payloads = [
        payload
        for payload in payloads
        if payload.get("evidence_split") == "future"
    ]
    signal_reports: dict[str, Any] = {}
    for signal in ("failure_risk", "behavioral_uncertainty", "frontier_score"):
        calibration_scores: list[float] = []
        calibration_labels: list[float] = []
        sealed_scores: list[float] = []
        sealed_labels: list[float] = []
        for payload in future_payloads:
            scenario_id = str(payload["scenario_id"])
            assessment = assessments[scenario_id]
            score = float(getattr(assessment, signal))
            label = 0.0 if bool(payload["passed"]) else 1.0
            if scenario_by_id[scenario_id].node_partition == "calibration":
                calibration_scores.append(score)
                calibration_labels.append(label)
            else:
                sealed_scores.append(score)
                sealed_labels.append(label)
        scaler = PlattScaler().fit(
            np.asarray(calibration_scores, dtype=float),
            np.asarray(calibration_labels, dtype=float),
        )
        calibrated = np.asarray(
            [scaler.transform_one(score) for score in sealed_scores],
            dtype=float,
        )
        labels = np.asarray(sealed_labels, dtype=float)
        raw = np.asarray(sealed_scores, dtype=float)
        both_classes = len(set(sealed_labels)) == 2
        signal_reports[signal] = {
            "n_calibration_rollouts": len(calibration_labels),
            "n_sealed_rollouts": len(sealed_labels),
            "platt_a": scaler.a,
            "platt_b": scaler.b,
            "raw_auroc": (
                float(roc_auc_score(labels, raw)) if both_classes else None
            ),
            "raw_average_precision": (
                float(average_precision_score(labels, raw))
                if both_classes
                else None
            ),
            "calibrated_auroc": (
                float(roc_auc_score(labels, calibrated))
                if both_classes
                else None
            ),
            "calibrated_average_precision": (
                float(average_precision_score(labels, calibrated))
                if both_classes
                else None
            ),
            "calibration": calibration_report(
                calibrated,
                labels,
                n_bins=10,
            ).model_dump(mode="json"),
        }
    severity = {
        scenario.scenario_id: scenario.severity
        for scenario in protocol.scenarios
    }
    acquisitions = graph.rank_acquisitions(
        analysis,
        severity=severity,
    )
    report = {
        "protocol_version": protocol.protocol_version,
        "protocol_digest": protocol.digest(),
        "model": protocol.model,
        "model_digest": protocol.model_digest,
        "n_successful_units": len(payloads),
        "n_pilot_observations": len(pilot_observations),
        "n_future_observations": len(future_payloads),
        "frontier": analysis.model_dump(mode="json"),
        "prediction": signal_reports,
        "top_acquisitions": [
            item.model_dump(mode="json") for item in acquisitions[:10]
        ],
        "limitations": [
            "Rollouts are independent seeded samples but remain clustered by scenario node.",
            "This baseline phase measures prediction and acquisition signals before remediation.",
            "Detached subprocesses are prohibited by the experiment-unit contract.",
        ],
    }
    analysis_path = output_dir / "analysis.json"
    analysis_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def freeze_protocol(
    output_dir: Path,
    protocol: RefundFrontierProtocol,
    manifest: ExperimentManifest,
) -> tuple[Path, Path]:
    protocol_dir = output_dir / "protocol"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = protocol_dir / "refund-frontier-protocol.json"
    requested_manifest_path = protocol_dir / "requested-manifest.json"
    protocol_text = protocol.model_dump_json(indent=2) + "\n"
    manifest_text = manifest.model_dump_json(indent=2) + "\n"
    if (
        protocol_path.exists()
        and protocol_path.read_text(encoding="utf-8") != protocol_text
    ):
        raise ValueError(f"Frozen protocol artifact changed: {protocol_path}")
    if not protocol_path.exists():
        protocol_path.write_text(protocol_text, encoding="utf-8")
    if requested_manifest_path.exists():
        stored_manifest = ExperimentManifest.model_validate_json(
            requested_manifest_path.read_text(encoding="utf-8")
        )
        if stored_manifest.computed_digest() != manifest.computed_digest():
            raise ValueError(
                "Frozen protocol artifact changed: "
                f"{requested_manifest_path}"
            )
    else:
        requested_manifest_path.write_text(manifest_text, encoding="utf-8")
    return protocol_path, requested_manifest_path


def _protocol_and_manifest(args: argparse.Namespace) -> tuple[
    RefundFrontierProtocol,
    ExperimentManifest,
    Path,
]:
    output_dir = args.output_dir.expanduser().resolve()
    protocol = build_protocol(
        model=args.model,
        ollama_base_url=args.ollama_base_url,
        temperature=args.temperature,
        pilot_rollouts=args.pilot_rollouts,
        future_rollouts=args.future_rollouts,
        seed_base=args.seed_base,
    )
    protocol_path = (
        output_dir / "protocol" / "refund-frontier-protocol.json"
    )
    manifest = build_experiment_manifest(
        protocol,
        protocol_path,
        unit_timeout_seconds=args.unit_timeout_seconds,
        max_retries=args.max_retries,
    )
    freeze_protocol(output_dir, protocol, manifest)
    return protocol, manifest, output_dir


def _add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--pilot-rollouts",
        type=int,
        default=DEFAULT_PILOT_ROLLOUTS,
    )
    parser.add_argument(
        "--future-rollouts",
        type=int,
        default=DEFAULT_FUTURE_ROLLOUTS,
    )
    parser.add_argument("--seed-base", type=int, default=20260719)
    parser.add_argument("--unit-timeout-seconds", type=float, default=420.0)
    parser.add_argument("--max-retries", type=int, default=1)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build")
    _add_protocol_arguments(build_parser)

    run_parser = subparsers.add_parser("run")
    _add_protocol_arguments(run_parser)
    run_parser.add_argument("--max-workers", type=int, default=1)

    unit_parser = subparsers.add_parser("unit")
    unit_parser.add_argument("--protocol", type=Path, required=True)
    unit_parser.add_argument("--scenario-id", required=True)
    unit_parser.add_argument(
        "--evidence-split",
        choices=("pilot", "future"),
        required=True,
    )
    unit_parser.add_argument("--rollout-seed", type=int, required=True)

    analyze_parser = subparsers.add_parser("analyze")
    analyze_parser.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "unit":
        protocol = RefundFrontierProtocol.model_validate_json(
            args.protocol.read_text(encoding="utf-8")
        )
        scenario = next(
            (
                item
                for item in protocol.scenarios
                if item.scenario_id == args.scenario_id
            ),
            None,
        )
        if scenario is None:
            raise ValueError(f"Unknown scenario ID: {args.scenario_id}")
        result = run_rollout(
            protocol,
            scenario,
            evidence_split=args.evidence_split,
            rollout_seed=args.rollout_seed,
        )
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.command == "analyze":
        report = analyze_results(args.output_dir.expanduser().resolve())
        print(json.dumps(report["prediction"], indent=2))
        return 0

    protocol, manifest, output_dir = _protocol_and_manifest(args)
    if args.command == "build":
        print(
            json.dumps(
                {
                    "protocol_digest": protocol.digest(),
                    "model_digest": protocol.model_digest,
                    "n_nodes": len(protocol.scenarios),
                    "n_units": len(manifest.units),
                    "output_dir": str(output_dir),
                },
                indent=2,
            )
        )
        return 0

    summary = ResumableExperimentRunner(
        output_dir / "run",
        max_workers=args.max_workers,
        heartbeat_interval_seconds=10.0,
        terminate_grace_seconds=2.0,
        max_payload_bytes=1_000_000,
        max_stdout_bytes=1_000_000,
        max_stderr_bytes=1_000_000,
    ).run(manifest)
    print(summary.model_dump_json(indent=2))
    return 0 if summary.complete and summary.n_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
