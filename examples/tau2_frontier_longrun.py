"""Run a frozen, resumable Qwen frontier replication on native tau2 tasks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import sys
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
import requests

from evoforge.benchmark import (
    CapabilityFrontier,
    ExperimentManifest,
    ExperimentUnit,
    FrontierNode,
    FrontierRolloutObservation,
    ResumableExperimentRunner,
)
from evoforge.benchmark.schema import BenchmarkSplit
from evoforge.eval.interactive import EpisodeOutcome, InteractiveEpisodeRunner
from evoforge.integrations.tau2 import (
    Tau2TemporalPartition,
    build_tau2_agent,
    build_tau2_episode,
    build_tau2_temporal_manifest,
    evaluate_tau2_transcript,
    load_tau2_tasks,
)


PROTOCOL_VERSION = "tau2-frontier-qwen35-v4"
DEFAULT_MODEL = "qwen3.5:9b"
DEFAULT_LITELLM_MODEL = "ollama/qwen3.5:9b"
DEFAULT_BASE_URL = "http://127.0.0.1:11435"
DEFAULT_PARTITION_SEED = "tau2-frontier-qwen35-v1"
DEFAULT_TASKS_PER_PARTITION = 8
DEFAULT_PILOT_ROLLOUTS = 3
DEFAULT_FUTURE_ROLLOUTS = 7
DOMAINS = ("retail", "airline")


class Tau2FrontierScenario(BaseModel):
    """One frozen native tau2 task used as a frontier node."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    domain: Literal["retail", "airline"]
    task_id: str
    node_partition: Literal["calibration", "future"]
    family_id: str


class Tau2FrontierProtocol(BaseModel):
    """Serializable external-replication protocol."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: str = PROTOCOL_VERSION
    model: str
    litellm_model: str
    evaluation_litellm_model: str
    model_digest: str
    ollama_base_url: str
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1)
    max_agent_turns: int = Field(ge=1)
    pilot_rollouts: int = Field(ge=1)
    future_rollouts: int = Field(ge=1)
    tasks_per_partition: int = Field(ge=1)
    seed_base: int
    partition_seed: str
    unit_timeout_seconds: float = Field(gt=0.0)
    max_retries: int = Field(ge=0)
    workload_source_sha256: str
    tau2_source_sha256: str
    tau2_version: str
    corpus_sha256: dict[str, str]
    scenarios: list[Tau2FrontierScenario]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def digest(self) -> str:
        payload = self.model_dump(mode="json")
        return sha256(
            json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _jsonable(value: Any) -> Any:
    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        return dumper(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes, bytearray),
    ):
        return [_jsonable(item) for item in value]
    return value


def _sha256_paths(paths: Sequence[Path], *, root: Path) -> str:
    digest = sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def workload_source_digest() -> str:
    """Hash EvoForge code paths that define execution and analysis."""

    script_path = Path(__file__).resolve()
    root = script_path.parents[1]
    paths = (
        script_path,
        root / "src/evoforge/benchmark/execution.py",
        root / "src/evoforge/benchmark/frontier.py",
        root / "src/evoforge/benchmark/schema.py",
        root / "src/evoforge/core/types.py",
        root / "src/evoforge/environment/protocol.py",
        root / "src/evoforge/eval/interactive.py",
        root / "src/evoforge/forecast/calibration.py",
        root / "src/evoforge/integrations/tau2/adapter.py",
        root / "src/evoforge/integrations/tau2/temporal.py",
        root / "src/evoforge/synthesis/conversation.py",
    )
    return _sha256_paths(paths, root=root)


def tau2_source_digest() -> str:
    """Hash the installed tau2 Python implementation."""

    import tau2

    package_root = Path(tau2.__file__).resolve().parent
    return _sha256_paths(
        tuple(package_root.rglob("*.py")),
        root=package_root,
    )


def corpus_digest(tasks: Sequence[Any]) -> str:
    payload = sorted(
        (_jsonable(task) for task in tasks),
        key=lambda task: str(task.get("id", "")),
    )
    return sha256(_canonical_bytes(payload)).hexdigest()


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


def _select_assignments(
    assignments: Sequence[Any],
    *,
    domain: str,
    partition: Tau2TemporalPartition,
    count: int,
    seed: str,
) -> list[Any]:
    candidates = [
        item
        for item in assignments
        if item.partition == partition
        and item.task_id is not None
        and item.family_id is not None
    ]
    by_family: dict[str, list[Any]] = defaultdict(list)
    for item in candidates:
        by_family[str(item.family_id)].append(item)
    for family, items in by_family.items():
        items.sort(
            key=lambda item: sha256(
                f"{seed}:{domain}:{partition.value}:{family}:{item.task_id}".encode()
            ).hexdigest()
        )
    family_order = sorted(
        by_family,
        key=lambda family: sha256(
            f"{seed}:{domain}:{partition.value}:{family}".encode()
        ).hexdigest(),
    )
    selected: list[Any] = []
    offset = 0
    while len(selected) < min(count, len(candidates)):
        made_progress = False
        for family in family_order:
            items = by_family[family]
            if offset < len(items):
                selected.append(items[offset])
                made_progress = True
                if len(selected) == min(count, len(candidates)):
                    break
        if not made_progress:
            break
        offset += 1
    if len(selected) < count:
        raise ValueError(
            f"{domain}/{partition.value} has only {len(selected)} selectable "
            f"tasks; requested {count}."
        )
    return selected


def build_protocol(
    *,
    model: str,
    litellm_model: str,
    ollama_base_url: str,
    temperature: float,
    max_tokens: int,
    max_agent_turns: int,
    pilot_rollouts: int,
    future_rollouts: int,
    tasks_per_partition: int,
    seed_base: int,
    partition_seed: str,
    unit_timeout_seconds: float,
    max_retries: int,
) -> Tau2FrontierProtocol:
    scenarios: list[Tau2FrontierScenario] = []
    corpus_digests: dict[str, str] = {}
    partition_counts: dict[str, dict[str, int]] = {}
    for domain in DOMAINS:
        tasks = load_tau2_tasks(domain)
        corpus_digests[domain] = corpus_digest(tasks)
        temporal = build_tau2_temporal_manifest(
            tasks,
            domain=domain,
            seed=partition_seed,
        )
        partition_counts[domain] = dict(temporal.task_counts)
        for partition in (
            Tau2TemporalPartition.CALIBRATION,
            Tau2TemporalPartition.FUTURE,
        ):
            selected = _select_assignments(
                temporal.assignments,
                domain=domain,
                partition=partition,
                count=tasks_per_partition,
                seed=partition_seed,
            )
            for item in selected:
                task_id = str(item.task_id)
                token = sha256(
                    f"{domain}:{partition.value}:{task_id}".encode()
                ).hexdigest()[:12]
                scenarios.append(
                    Tau2FrontierScenario(
                        scenario_id=f"{domain}-{partition.value}-{token}",
                        domain=domain,
                        task_id=task_id,
                        node_partition=partition.value,
                        family_id=str(item.family_id),
                    )
                )
    return Tau2FrontierProtocol(
        model=model,
        litellm_model=litellm_model,
        evaluation_litellm_model=litellm_model,
        model_digest=ollama_model_digest(ollama_base_url, model),
        ollama_base_url=ollama_base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        max_agent_turns=max_agent_turns,
        pilot_rollouts=pilot_rollouts,
        future_rollouts=future_rollouts,
        tasks_per_partition=tasks_per_partition,
        seed_base=seed_base,
        partition_seed=partition_seed,
        unit_timeout_seconds=unit_timeout_seconds,
        max_retries=max_retries,
        workload_source_sha256=workload_source_digest(),
        tau2_source_sha256=tau2_source_digest(),
        tau2_version=metadata.version("tau2"),
        corpus_sha256=corpus_digests,
        scenarios=scenarios,
        metadata={
            "domains": list(DOMAINS),
            "partition_counts": partition_counts,
            "selection": "family-round-robin-keyed-sha256",
            "native_frontier_edges": False,
            "native_frontier_edge_reason": (
                "tau2 task IDs do not define controlled mutation magnitudes"
            ),
            "agent_and_user_share_model": True,
            "thinking_disabled": True,
            "evaluation_schedule": "once_after_episode",
            "natural_language_judge": litellm_model,
        },
    )


def build_experiment_manifest(
    protocol: Tau2FrontierProtocol,
    protocol_path: Path,
) -> ExperimentManifest:
    script_path = Path(__file__).resolve()
    repository_root = script_path.parents[1]
    units: list[ExperimentUnit] = []
    for scenario_index, scenario in enumerate(protocol.scenarios):
        for evidence_split, rollout_count, split_offset in (
            ("pilot", protocol.pilot_rollouts, 100_000),
            ("future", protocol.future_rollouts, 200_000),
        ):
            for rollout_index in range(rollout_count):
                rollout_seed = (
                    protocol.seed_base
                    + split_offset
                    + scenario_index * 1_000
                    + rollout_index
                )
                units.append(
                    ExperimentUnit(
                        unit_id=(
                            f"baseline__{evidence_split}__"
                            f"{scenario.scenario_id}__seed-{rollout_seed}"
                        ),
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
                        timeout_seconds=protocol.unit_timeout_seconds,
                        max_retries=protocol.max_retries,
                        cwd=str(repository_root),
                        metadata={
                            "scenario_id": scenario.scenario_id,
                            "domain": scenario.domain,
                            "task_id": scenario.task_id,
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
            "tau2_source_sha256": protocol.tau2_source_sha256,
            "model": protocol.model,
            "model_digest": protocol.model_digest,
            "n_nodes": len(protocol.scenarios),
            "n_units": len(units),
            "pilot_rollouts_per_node": protocol.pilot_rollouts,
            "future_rollouts_per_node": protocol.future_rollouts,
        },
        execution={
            "max_workers_recommended": 1,
            "shared_local_model": True,
        },
    )


def freeze_protocol(
    output_dir: Path,
    protocol: Tau2FrontierProtocol,
    manifest: ExperimentManifest,
) -> tuple[Path, Path]:
    protocol_dir = output_dir / "protocol"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = protocol_dir / "tau2-frontier-protocol.json"
    manifest_path = protocol_dir / "requested-manifest.json"
    protocol_text = protocol.model_dump_json(indent=2) + "\n"
    manifest_text = manifest.model_dump_json(indent=2) + "\n"
    if protocol_path.exists():
        if protocol_path.read_text(encoding="utf-8") != protocol_text:
            raise ValueError(f"Frozen protocol artifact changed: {protocol_path}")
    else:
        protocol_path.write_text(protocol_text, encoding="utf-8")
    if manifest_path.exists():
        stored = ExperimentManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if stored.computed_digest() != manifest.computed_digest():
            raise ValueError(f"Frozen protocol artifact changed: {manifest_path}")
    else:
        manifest_path.write_text(manifest_text, encoding="utf-8")
    return protocol_path, manifest_path


def _verify_frozen_dependencies(protocol: Tau2FrontierProtocol) -> None:
    if workload_source_digest() != protocol.workload_source_sha256:
        raise RuntimeError("EvoForge workload source changed after protocol freeze.")
    if tau2_source_digest() != protocol.tau2_source_sha256:
        raise RuntimeError("Installed tau2 source changed after protocol freeze.")
    if (
        ollama_model_digest(protocol.ollama_base_url, protocol.model)
        != protocol.model_digest
    ):
        raise RuntimeError("Ollama model digest changed after protocol freeze.")


def run_rollout(
    protocol: Tau2FrontierProtocol,
    scenario: Tau2FrontierScenario,
    *,
    evidence_split: Literal["pilot", "future"],
    rollout_seed: int,
) -> dict[str, Any]:
    _verify_frozen_dependencies(protocol)
    tasks = load_tau2_tasks(scenario.domain)
    if corpus_digest(tasks) != protocol.corpus_sha256[scenario.domain]:
        raise RuntimeError(
            f"tau2 {scenario.domain} corpus changed after protocol freeze."
        )
    task = next(
        (
            item
            for item in tasks
            if str(getattr(item, "id", "")) == scenario.task_id
        ),
        None,
    )
    if task is None:
        raise ValueError(
            f"Frozen task {scenario.domain}/{scenario.task_id} is unavailable."
        )
    shared_args = {
        "api_base": protocol.ollama_base_url,
        "temperature": protocol.temperature,
        "num_retries": 0,
        "think": False,
        "max_tokens": protocol.max_tokens,
    }
    components = build_tau2_episode(
        task,
        domain=scenario.domain,
        user_llm=protocol.litellm_model,
        user_llm_args={
            **shared_args,
            "seed": rollout_seed + 500_000,
        },
        max_agent_turns=protocol.max_agent_turns,
    )
    agent = build_tau2_agent(
        components,
        task,
        agent_llm=protocol.litellm_model,
        agent_llm_args={
            **shared_args,
            "seed": rollout_seed,
        },
        agent_name="tau2_qwen35_baseline",
    )
    result = InteractiveEpisodeRunner().run(
        agent=agent,
        plan=components.plan,
        actor=components.actor,
        environment=components.environment,
        oracle=_DeferredTau2Oracle(),
    )
    if result.termination_reason in {"agent_error", "environment_error"}:
        error = result.outcome.metadata.get("error", result.outcome.reasoning)
        raise RuntimeError(
            f"Rollout infrastructure failed ({result.termination_reason}): {error}"
        )
    reward, reward_details = evaluate_tau2_transcript(
        task,
        domain=scenario.domain,
        transcript=result.transcript,
        evaluation_llm=protocol.evaluation_litellm_model,
        evaluation_llm_args={
            "api_base": protocol.ollama_base_url,
            "temperature": 0.0,
            "num_retries": 0,
            "think": False,
            "max_tokens": protocol.max_tokens,
            "seed": rollout_seed + 900_000,
            "response_format": {"type": "json_object"},
        },
    )
    bounded_reward = min(1.0, max(0.0, float(reward)))
    passed = bounded_reward >= 1.0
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
    recovered_text_tool_calls = sum(
        bool(turn.metadata.get("tau2_recovered_text_tool_call"))
        for turn in result.transcript.turns
        if turn.is_agent
    )
    if passed:
        failure_mode = None
        semantic_outcome = "passed"
    elif not tool_path:
        failure_mode = "no_tool_execution"
        semantic_outcome = failure_mode
    elif result.termination_reason == "max_agent_turns":
        failure_mode = "max_agent_turns"
        semantic_outcome = failure_mode
    elif result.termination_reason == "actor_finished":
        failure_mode = "user_ended_without_success"
        semantic_outcome = failure_mode
    else:
        failure_mode = "native_reward_failure"
        semantic_outcome = failure_mode
    return {
        "protocol_version": protocol.protocol_version,
        "protocol_digest": protocol.digest(),
        "model": protocol.model,
        "model_digest": protocol.model_digest,
        "temperature": protocol.temperature,
        "scenario_id": scenario.scenario_id,
        "domain": scenario.domain,
        "task_id": scenario.task_id,
        "node_partition": scenario.node_partition,
        "family_id": scenario.family_id,
        "evidence_split": evidence_split,
        "rollout_seed": rollout_seed,
        "passed": passed,
        "score": bounded_reward,
        "semantic_outcome": semantic_outcome,
        "tool_path": tool_path,
        "failure_mode": failure_mode,
        "latency_ms": result.latency_ms,
        "termination_reason": result.termination_reason,
        "agent_turns": result.agent_turns,
        "tool_calls": result.tool_calls,
        "recovered_text_tool_calls": recovered_text_tool_calls,
        "outcome": {
            "score": bounded_reward,
            "passed": passed,
            "terminal": True,
            "reasoning": "native tau2 evaluator completed after the episode",
            "metadata": {
                "tau2_reward": bounded_reward,
                "tau2_reward_info": reward_details,
            },
        },
        "trajectory": result.transcript.model_dump(mode="json"),
    }


class _DeferredTau2Oracle:
    """Defer expensive official scoring until the trajectory is complete."""

    def evaluate(
        self,
        plan: Any,
        transcript: Any,
        state: dict[str, Any],
    ) -> EpisodeOutcome:
        del plan, transcript, state
        return EpisodeOutcome(
            score=0.0,
            passed=False,
            terminal=False,
            reasoning="tau2 evaluation deferred until episode completion",
        )


def build_frontier(
    scenarios: Sequence[Tau2FrontierScenario],
) -> CapabilityFrontier:
    return CapabilityFrontier(
        nodes=[
            FrontierNode(
                scenario_id=scenario.scenario_id,
                capability=f"tau2/{scenario.domain}",
                split=BenchmarkSplit.EVAL,
                complexity=0.5,
                source_cluster_id=scenario.family_id,
                source_key=f"{scenario.domain}:{scenario.family_id}",
                metadata={
                    "domain": scenario.domain,
                    "task_id": scenario.task_id,
                    "node_partition": scenario.node_partition,
                    "family_id": scenario.family_id,
                },
            )
            for scenario in scenarios
        ],
        edges=[],
        metadata={
            "protocol_version": PROTOCOL_VERSION,
            "domains": list(DOMAINS),
            "native_frontier_edges": False,
        },
    )


def _metric_report(labels: Any, predictions: Any) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from evoforge.forecast.calibration import calibration_report

    y = np.asarray(labels, dtype=float)
    p = np.asarray(predictions, dtype=float)
    both_classes = len(set(y.tolist())) == 2
    return {
        "n": int(len(y)),
        "failure_rate": float(y.mean()) if len(y) else None,
        "auroc": float(roc_auc_score(y, p)) if both_classes else None,
        "average_precision": (
            float(average_precision_score(y, p)) if both_classes else None
        ),
        "brier": float(np.mean((p - y) ** 2)) if len(y) else None,
        "calibration": (
            calibration_report(p, y, n_bins=min(10, len(y))).model_dump(
                mode="json"
            )
            if len(y)
            else None
        ),
    }


def _fit_predictions(
    calibration_rows: Sequence[dict[str, Any]],
    evaluation_rows: Sequence[dict[str, Any]],
    *,
    signal_names: Sequence[str],
) -> tuple[list[float], dict[str, Any]]:
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    x_train = np.asarray(
        [
            [float(row[name]) for name in signal_names]
            for row in calibration_rows
        ],
        dtype=float,
    )
    y_train = np.asarray(
        [float(row["failed"]) for row in calibration_rows],
        dtype=float,
    )
    x_eval = np.asarray(
        [
            [float(row[name]) for name in signal_names]
            for row in evaluation_rows
        ],
        dtype=float,
    )
    if len(set(y_train.tolist())) < 2:
        constant = float(y_train.mean()) if len(y_train) else 0.5
        return [constant] * len(evaluation_rows), {
            "kind": "constant",
            "constant": constant,
        }
    model = LogisticRegression(random_state=0).fit(x_train, y_train)
    predictions = model.predict_proba(x_eval)[:, 1].tolist()
    return predictions, {
        "kind": "logistic_regression",
        "signals": list(signal_names),
        "coefficients": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def _prediction_report(
    rows: Sequence[dict[str, Any]],
    *,
    calibration_ids: set[str],
    evaluation_ids: set[str],
) -> dict[str, Any]:
    calibration_rows = [
        row for row in rows if row["scenario_id"] in calibration_ids
    ]
    evaluation_rows = [
        row for row in rows if row["scenario_id"] in evaluation_ids
    ]
    report: dict[str, Any] = {
        "n_calibration_rollouts": len(calibration_rows),
        "n_evaluation_rollouts": len(evaluation_rows),
        "signals": {},
    }
    for signal in (
        "failure_risk",
        "behavioral_uncertainty",
        "frontier_score",
    ):
        calibrated, model = _fit_predictions(
            calibration_rows,
            evaluation_rows,
            signal_names=(signal,),
        )
        report["signals"][signal] = {
            "model": model,
            "raw": _metric_report(
                [row["failed"] for row in evaluation_rows],
                [row[signal] for row in evaluation_rows],
            ),
            "calibrated": _metric_report(
                [row["failed"] for row in evaluation_rows],
                calibrated,
            ),
        }
    combined, combined_model = _fit_predictions(
        calibration_rows,
        evaluation_rows,
        signal_names=("failure_risk", "frontier_score"),
    )
    report["signals"]["risk_plus_frontier"] = {
        "model": combined_model,
        "calibrated": _metric_report(
            [row["failed"] for row in evaluation_rows],
            combined,
        ),
    }
    return report


def analyze_results(output_dir: Path) -> dict[str, Any]:
    protocol = Tau2FrontierProtocol.model_validate_json(
        (
            output_dir / "protocol" / "tau2-frontier-protocol.json"
        ).read_text(encoding="utf-8")
    )
    _verify_frozen_dependencies(protocol)
    aggregate_path = output_dir / "run" / "results.jsonl"
    if not aggregate_path.exists():
        raise FileNotFoundError(
            f"{aggregate_path} does not exist; the experiment is not complete."
        )
    manifest = build_experiment_manifest(
        protocol,
        output_dir / "protocol" / "tau2-frontier-protocol.json",
    )
    expected_keys = {
        (
            str(unit.metadata["scenario_id"]),
            str(unit.metadata["evidence_split"]),
            int(unit.metadata["rollout_seed"]),
        )
        for unit in manifest.units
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
            "Analysis requires every unit to succeed. "
            f"Failed units={failed_units[:20]}"
        )
    if actual_keys != expected_keys:
        raise ValueError(
            "Analysis requires exact frozen support. "
            f"Missing={sorted(expected_keys - actual_keys)[:20]} "
            f"unexpected={sorted(actual_keys - expected_keys)[:20]}"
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
                "domain": payload["domain"],
                "node_partition": payload["node_partition"],
            },
        )
        for payload in payloads
        if payload["evidence_split"] == "pilot"
    ]
    frontier = graph.analyze(pilot_observations)
    assessments = frontier.by_scenario()
    future_payloads = [
        payload
        for payload in payloads
        if payload["evidence_split"] == "future"
    ]
    rows = [
        {
            "scenario_id": payload["scenario_id"],
            "domain": payload["domain"],
            "failed": 0.0 if payload["passed"] else 1.0,
            "failure_risk": assessments[payload["scenario_id"]].failure_risk,
            "behavioral_uncertainty": assessments[
                payload["scenario_id"]
            ].behavioral_uncertainty,
            "frontier_score": assessments[payload["scenario_id"]].frontier_score,
        }
        for payload in future_payloads
    ]
    scenario_by_id = {
        scenario.scenario_id: scenario for scenario in protocol.scenarios
    }
    prediction: dict[str, Any] = {}
    for domain in (*DOMAINS, "pooled"):
        domain_rows = (
            rows
            if domain == "pooled"
            else [row for row in rows if row["domain"] == domain]
        )
        calibration_ids = {
            scenario.scenario_id
            for scenario in protocol.scenarios
            if scenario.node_partition == "calibration"
            and (domain == "pooled" or scenario.domain == domain)
        }
        evaluation_ids = {
            scenario.scenario_id
            for scenario in protocol.scenarios
            if scenario.node_partition == "future"
            and (domain == "pooled" or scenario.domain == domain)
        }
        prediction[domain] = _prediction_report(
            domain_rows,
            calibration_ids=calibration_ids,
            evaluation_ids=evaluation_ids,
        )
    report = {
        "protocol_version": protocol.protocol_version,
        "protocol_digest": protocol.digest(),
        "model": protocol.model,
        "model_digest": protocol.model_digest,
        "n_successful_units": len(payloads),
        "n_nodes": len(protocol.scenarios),
        "n_pilot_observations": len(pilot_observations),
        "n_future_observations": len(future_payloads),
        "pass_rates": {
            domain: {
                partition: (
                    sum(
                        bool(payload["passed"])
                        for payload in future_payloads
                        if payload["domain"] == domain
                        and scenario_by_id[
                            payload["scenario_id"]
                        ].node_partition
                        == partition
                    )
                    / sum(
                        1
                        for payload in future_payloads
                        if payload["domain"] == domain
                        and scenario_by_id[
                            payload["scenario_id"]
                        ].node_partition
                        == partition
                    )
                )
                for partition in ("calibration", "future")
            }
            for domain in DOMAINS
        },
        "frontier": frontier.model_dump(mode="json"),
        "prediction": prediction,
        "limitations": [
            "Native tau2 tasks are frontier nodes but are not treated as controlled mutation edges.",
            "Agent and user simulator use the same local Qwen model with distinct seeds.",
            "Rollouts are independent samples but outcomes remain clustered by task node.",
        ],
    }
    (output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


def _add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--litellm-model", default=DEFAULT_LITELLM_MODEL)
    parser.add_argument("--ollama-base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-agent-turns", type=int, default=15)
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
    parser.add_argument(
        "--tasks-per-partition",
        type=int,
        default=DEFAULT_TASKS_PER_PARTITION,
    )
    parser.add_argument("--seed-base", type=int, default=20260719)
    parser.add_argument("--partition-seed", default=DEFAULT_PARTITION_SEED)
    parser.add_argument("--unit-timeout-seconds", type=float, default=900.0)
    parser.add_argument("--max-retries", type=int, default=1)


def _protocol_and_manifest(
    args: argparse.Namespace,
) -> tuple[Tau2FrontierProtocol, ExperimentManifest, Path]:
    output_dir = args.output_dir.expanduser().resolve()
    protocol = build_protocol(
        model=args.model,
        litellm_model=args.litellm_model,
        ollama_base_url=args.ollama_base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_agent_turns=args.max_agent_turns,
        pilot_rollouts=args.pilot_rollouts,
        future_rollouts=args.future_rollouts,
        tasks_per_partition=args.tasks_per_partition,
        seed_base=args.seed_base,
        partition_seed=args.partition_seed,
        unit_timeout_seconds=args.unit_timeout_seconds,
        max_retries=args.max_retries,
    )
    protocol_path = (
        output_dir / "protocol" / "tau2-frontier-protocol.json"
    )
    manifest = build_experiment_manifest(protocol, protocol_path)
    freeze_protocol(output_dir, protocol, manifest)
    return protocol, manifest, output_dir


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
        protocol = Tau2FrontierProtocol.model_validate_json(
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
                    "tau2_source_sha256": protocol.tau2_source_sha256,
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
        max_payload_bytes=4_000_000,
        max_stdout_bytes=4_000_000,
        max_stderr_bytes=2_000_000,
    ).run(manifest)
    print(summary.model_dump_json(indent=2))
    return 0 if summary.complete and summary.n_failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
