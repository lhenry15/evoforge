"""Leakage-safe pseudo-temporal task partitioning for tau2."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class Tau2TemporalPartition(str, Enum):
    """Evidence windows used by the pseudo-temporal study."""

    HISTORICAL = "historical"
    CALIBRATION = "calibration"
    FUTURE = "future"
    RESERVED = "reserved"
    DECOY = "decoy"


class Tau2TemporalAssignment(BaseModel):
    """Assignment of one task to a family-isolated evidence window."""

    task_id: str | None = None
    task_commitment: str
    family_id: str | None = None
    partition: Tau2TemporalPartition
    official_splits: list[str] = Field(default_factory=list)


class Tau2TemporalManifest(BaseModel):
    """Frozen task manifest for a leakage-safe pseudo-temporal study."""

    benchmark: str = "tau2"
    domain: str
    seed: str | None = None
    seed_commitment: str | None = None
    family_strategy: str
    official_split: str | None = None
    source_revision: str | None = None
    assignments: list[Tau2TemporalAssignment]
    task_counts: dict[str, int] = Field(default_factory=dict)
    family_counts: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_isolation(self) -> "Tau2TemporalManifest":
        commitments = [item.task_commitment for item in self.assignments]
        if len(commitments) != len(set(commitments)):
            raise ValueError("A tau2 task may appear in only one temporal partition")

        family_partitions: dict[str, set[Tau2TemporalPartition]] = defaultdict(set)
        for item in self.assignments:
            if item.family_id is None:
                continue
            family_partitions[item.family_id].add(item.partition)
        leaked = [
            family
            for family, partitions in family_partitions.items()
            if len(partitions) > 1
        ]
        if leaked:
            raise ValueError(
                "Tau2 task families cross temporal partitions: "
                + ", ".join(sorted(leaked))
            )
        return self

    def task_ids(self, partition: Tau2TemporalPartition | str) -> list[str]:
        """Return task IDs assigned to one evidence window."""

        selected = Tau2TemporalPartition(partition)
        assignments = [
            item for item in self.assignments if item.partition == selected
        ]
        if any(item.task_id is None for item in assignments):
            raise ValueError(
                f"{selected.value} task IDs are sealed; rebuild or reveal the manifest"
            )
        return [
            item.task_id
            for item in assignments
            if item.task_id is not None
        ]

    def seal_future(
        self,
        commitment_secret: str,
        *,
        reveal_future: bool = False,
    ) -> "Tau2TemporalManifest":
        """Hide blind-window identities behind keyed commitments."""

        if not commitment_secret:
            raise ValueError("A non-empty commitment secret is required")
        blind_partitions = {
            Tau2TemporalPartition.RESERVED,
            Tau2TemporalPartition.DECOY,
        }
        if not reveal_future:
            blind_partitions.add(Tau2TemporalPartition.FUTURE)

        assignments: list[Tau2TemporalAssignment] = []
        for item in self.assignments:
            if item.partition == Tau2TemporalPartition.FUTURE:
                if item.task_id is None:
                    raise ValueError(
                        "Cannot securely seal an assignment without its private task id"
                    )
                commitment = _secret_commitment(
                    commitment_secret,
                    self.domain,
                    item.task_id,
                )
                if reveal_future:
                    assignments.append(
                        item.model_copy(
                            update={"task_commitment": commitment},
                            deep=True,
                        )
                    )
                    continue
            if item.partition not in blind_partitions:
                assignments.append(item.model_copy(deep=True))
                continue
            if item.task_id is None:
                raise ValueError(
                    "Cannot securely seal an assignment without its private task id"
                )
            assignments.append(
                item.model_copy(
                    update={
                        "task_id": None,
                        "task_commitment": _secret_commitment(
                            commitment_secret,
                            self.domain,
                            item.task_id,
                        ),
                        "family_id": None,
                        "official_splits": [],
                    },
                    deep=True,
                )
            )

        return self.model_copy(
            update={
                "seed": None,
                "seed_commitment": _secret_commitment(
                    commitment_secret,
                    self.domain,
                    self.seed or "",
                ),
                "assignments": assignments,
            },
            deep=True,
        )


FamilyResolver = Callable[[Any, str], str]


def tau2_task_family(task: Any, domain: str) -> str:
    """Derive a stable workflow family without using task-specific identifiers."""

    metadata = _mapping(_value(task, "metadata", {}))
    explicit = metadata.get("task_family") or metadata.get("family_id")
    if explicit:
        return str(explicit)

    description = _value(task, "description")
    criteria = _value(task, "evaluation_criteria")
    policies = _normalize_text(_value(description, "relevant_policies", ""))
    actions = [
        {
            "name": str(_value(action, "name", "")),
            "requestor": str(_value(action, "requestor", "assistant")),
        }
        for action in (_value(criteria, "actions", None) or [])
    ]
    task_group = _task_group(str(_value(task, "id", "")))
    action_names = [item["name"] for item in actions if item["name"]]
    target_actions = [
        name for name in action_names if not _is_scaffolding_action(name)
    ]
    target_workflows = sorted(
        {
            token
            for action_name in target_actions
            for token in _workflow_tokens(action_name)
        }
    )

    signature: dict[str, Any] = {"domain": domain}
    if task_group:
        signature["task_group"] = task_group
    else:
        signature["policies"] = policies
        if target_workflows:
            signature["target_workflows"] = target_workflows
        else:
            scenario = _value(task, "user_scenario")
            instructions = _value(scenario, "instructions", "")
            reason = _value(instructions, "reason_for_call", instructions)
            purpose = _value(description, "purpose", "")
            scenario_workflows = _workflow_tokens(f"{purpose} {reason}")
            signature["target_workflows"] = (
                scenario_workflows
                if scenario_workflows
                else sorted(set(action_names))
            )
    if (
        not task_group
        and not policies
        and not action_names
        and not signature.get("target_workflows")
    ):
        scenario = _value(task, "user_scenario")
        instructions = _value(scenario, "instructions", "")
        reason = _value(instructions, "reason_for_call", instructions)
        signature["scenario_pattern"] = _normalize_text(reason)

    digest = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return f"tau2-{domain}-{digest}"


def build_tau2_temporal_manifest(
    tasks: Sequence[Any],
    *,
    domain: str,
    seed: str | None = None,
    official_split: str | None = None,
    official_splits: Mapping[str, Sequence[str] | str] | None = None,
    source_revision: str | None = None,
    historical_fraction: float = 0.40,
    calibration_fraction: float = 0.20,
    future_fraction: float = 0.25,
    reserved_fraction: float = 0.10,
    decoy_fraction: float = 0.05,
    family_resolver: FamilyResolver = tau2_task_family,
) -> Tau2TemporalManifest:
    """Partition complete task families into historical, calibration, and future windows."""

    resolved_seed = seed or secrets.token_hex(32)
    fractions = {
        Tau2TemporalPartition.HISTORICAL: historical_fraction,
        Tau2TemporalPartition.CALIBRATION: calibration_fraction,
        Tau2TemporalPartition.FUTURE: future_fraction,
        Tau2TemporalPartition.RESERVED: reserved_fraction,
        Tau2TemporalPartition.DECOY: decoy_fraction,
    }
    if any(value < 0.0 for value in fractions.values()):
        raise ValueError("Temporal partition fractions must be non-negative")
    if not 0.999999 <= sum(fractions.values()) <= 1.000001:
        raise ValueError("Temporal partition fractions must sum to 1.0")

    families: dict[str, list[str]] = defaultdict(list)
    for task in tasks:
        task_id = str(_value(task, "id", ""))
        if not task_id:
            raise ValueError("Every tau2 task must have a non-empty id")
        families[family_resolver(task, domain)].append(task_id)
    active_partitions = sum(
        fraction > 0.0 for fraction in fractions.values()
    )
    if len(families) < active_partitions:
        raise ValueError(
            "Pseudo-temporal validation requires at least "
            f"{active_partitions} independent task families"
        )

    ordered_families = sorted(
        families,
        key=lambda family: hashlib.sha256(
            f"{resolved_seed}:{family}".encode("utf-8")
        ).hexdigest(),
    )
    total_tasks = sum(len(task_ids) for task_ids in families.values())
    targets = {
        partition: total_tasks * fraction
        for partition, fraction in fractions.items()
    }
    counts = {partition: 0 for partition in fractions}
    family_partition: dict[str, Tau2TemporalPartition] = {}

    bootstrap_order = [
        Tau2TemporalPartition.HISTORICAL,
        Tau2TemporalPartition.FUTURE,
        Tau2TemporalPartition.CALIBRATION,
        Tau2TemporalPartition.RESERVED,
        Tau2TemporalPartition.DECOY,
    ]
    active_bootstrap = [
        partition
        for partition in bootstrap_order
        if fractions[partition] > 0.0
    ]
    for family, partition in zip(ordered_families, active_bootstrap):
        family_partition[family] = partition
        counts[partition] += len(families[family])

    for family in ordered_families[len(active_bootstrap) :]:
        eligible = [
            partition
            for partition, fraction in fractions.items()
            if fraction > 0.0
        ]
        partition = max(
            eligible,
            key=lambda item: (
                targets[item] - counts[item],
                -counts[item],
                item.value,
            ),
        )
        family_partition[family] = partition
        counts[partition] += len(families[family])

    assignments = [
        Tau2TemporalAssignment(
            task_id=task_id,
            task_commitment=_task_commitment(
                resolved_seed,
                domain,
                task_id,
            ),
            family_id=family,
            partition=family_partition[family],
            official_splits=_official_memberships(
                task_id,
                official_split=official_split,
                official_splits=official_splits,
            ),
        )
        for family in ordered_families
        for task_id in sorted(families[family])
    ]
    family_counts = {
        partition.value: sum(
            assigned == partition for assigned in family_partition.values()
        )
        for partition in fractions
    }
    return Tau2TemporalManifest(
        domain=domain,
        seed=resolved_seed,
        family_strategy="policy+target-workflow-v3",
        official_split=official_split,
        source_revision=source_revision,
        assignments=assignments,
        task_counts={
            partition.value: count for partition, count in counts.items()
        },
        family_counts=family_counts,
    )


def _value(value: Any, name: str, default: Any = None) -> Any:
    if value is None:
        return default
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _normalize_text(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\b\d{4}-\d{1,2}-\d{1,2}\b", "<date>", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", text)
    return " ".join(text.split())


def _task_group(task_id: str) -> str:
    match = re.match(r"^\[([^\]]+)\]", task_id)
    return _normalize_text(match.group(1)) if match else ""


def _is_scaffolding_action(action_name: str) -> bool:
    return action_name in {"calculate", "think"} or action_name.startswith(
        (
            "find_",
            "get_",
            "list_",
            "search_",
            "check_",
            "verify_",
            "lookup_",
        )
    )


def _workflow_tokens(value: str) -> list[str]:
    normalized = value.lower().replace("_", " ").replace("-", " ")
    patterns = (
        ("cancel", r"\bcancel(?:lation|led|ing)?\b"),
        ("exchange", r"\bexchange(?:d|s|ing)?\b"),
        ("return", r"\breturn(?:ed|s|ing)?\b"),
        ("refund", r"\brefund(?:ed|s|ing)?\b"),
        ("modify", r"\b(?:modify|modified|change|changed|update|updated)\b"),
        ("book", r"\b(?:book|booked|booking|reserve|reserved)\b"),
        ("transfer", r"\btransfer(?:red|s|ring)?\b"),
        ("payment", r"\b(?:pay|paid|payment)\b"),
        ("activate", r"\bactivat(?:e|ed|ion)\b"),
        ("deactivate", r"\bdeactivat(?:e|ed|ion)\b"),
        ("suspend", r"\bsuspend(?:ed|s|ing)?\b"),
        ("replace", r"\breplac(?:e|ed|ement)\b"),
        ("remove", r"\bremov(?:e|ed|al)\b"),
        ("add", r"\badd(?:ed|s|ing)?\b"),
    )
    tokens = [
        token for token, pattern in patterns if re.search(pattern, normalized)
    ]
    if len(tokens) > 1 and "book" in tokens:
        tokens.remove("book")
    return tokens


def _task_commitment(seed: str, domain: str, task_id: str) -> str:
    return hashlib.sha256(
        f"{seed}:{domain}:{task_id}".encode("utf-8")
    ).hexdigest()


def _secret_commitment(secret: str, domain: str, value: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        f"{domain}:{value}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _official_memberships(
    task_id: str,
    *,
    official_split: str | None,
    official_splits: Mapping[str, Sequence[str] | str] | None,
) -> list[str]:
    if official_splits is None:
        return [official_split] if official_split is not None else []
    memberships = official_splits.get(task_id, [])
    if isinstance(memberships, str):
        return [memberships]
    return sorted(str(item) for item in memberships)


__all__ = [
    "FamilyResolver",
    "Tau2TemporalAssignment",
    "Tau2TemporalManifest",
    "Tau2TemporalPartition",
    "build_tau2_temporal_manifest",
    "tau2_task_family",
]
