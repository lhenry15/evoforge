"""Freeze a family-isolated tau2 pseudo-temporal task manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path

from evoforge.integrations.tau2 import (
    Tau2TaskAdapter,
    Tau2TemporalManifest,
    build_tau2_temporal_manifest,
    load_tau2_task_splits,
    load_tau2_tasks,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", default="retail")
    parser.add_argument("--official-split")
    parser.add_argument(
        "--seed",
        help="Private partition seed. Defaults to a cryptographically random value.",
    )
    parser.add_argument("--source-revision")
    parser.add_argument(
        "--sealed-state",
        type=Path,
        required=True,
        help="Private seed/key state. Keep this outside the development workspace.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tmp/tau2-temporal-manifest.json"),
    )
    parser.add_argument(
        "--plans-output",
        type=Path,
        default=Path("tmp/tau2-temporal-development-plans.jsonl"),
    )
    parser.add_argument(
        "--reveal-future",
        action="store_true",
        help="Include future task contents in plans-output after the study is frozen.",
    )
    args = parser.parse_args()

    if args.reveal_future:
        if not args.sealed_state.exists():
            raise FileNotFoundError(
                f"Sealed state not found: {args.sealed_state}"
            )
        sealed_state = json.loads(
            args.sealed_state.read_text(encoding="utf-8")
        )
        if sealed_state.get("domain") != args.domain:
            raise ValueError("Sealed state domain does not match --domain")
        if (
            args.source_revision
            and sealed_state.get("source_revision") != args.source_revision
        ):
            raise ValueError(
                "Sealed state source revision does not match --source-revision"
            )
        seed = str(sealed_state["seed"])
        commitment_secret = str(sealed_state["commitment_secret"])
        source_revision = sealed_state.get("source_revision")
    else:
        seed = args.seed or secrets.token_hex(32)
        commitment_secret = secrets.token_hex(32)
        source_revision = args.source_revision

    tasks = load_tau2_tasks(
        args.domain,
        official_split=args.official_split,
    )
    official_splits: dict[str, list[str]] = {}
    for split, task_ids in load_tau2_task_splits(args.domain).items():
        for task_id in task_ids:
            official_splits.setdefault(task_id, []).append(split)
    corpus_digest = _corpus_digest(
        tasks,
        domain=args.domain,
        official_split=args.official_split,
        official_splits=official_splits,
        source_revision=source_revision,
    )
    if args.reveal_future:
        if sealed_state.get("corpus_digest") != corpus_digest:
            raise ValueError(
                "Current tau2 task corpus or split configuration does not "
                "match the frozen study"
            )
        revealed_manifest = Tau2TemporalManifest.model_validate(
            sealed_state["revealed_manifest"]
        )
    else:
        revealed_manifest = build_tau2_temporal_manifest(
            tasks,
            domain=args.domain,
            seed=seed,
            official_split=args.official_split,
            official_splits=official_splits,
            source_revision=source_revision,
        )
    manifest = revealed_manifest.seal_future(
        commitment_secret,
        reveal_future=args.reveal_future,
    )
    if not args.reveal_future:
        args.sealed_state.parent.mkdir(parents=True, exist_ok=True)
        args.sealed_state.write_text(
            json.dumps(
                {
                    "domain": args.domain,
                    "seed": seed,
                    "commitment_secret": commitment_secret,
                    "source_revision": source_revision,
                    "corpus_digest": corpus_digest,
                    "revealed_manifest": revealed_manifest.model_dump(
                        mode="json"
                    ),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        args.sealed_state.chmod(0o600)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )
    args.plans_output.parent.mkdir(parents=True, exist_ok=True)
    assignments = {
        item.task_id: item
        for item in revealed_manifest.assignments
        if item.task_id is not None
    }
    with args.plans_output.open("w", encoding="utf-8") as handle:
        for task in tasks:
            task_id = str(getattr(task, "id"))
            assignment = assignments[task_id]
            partition = assignment.partition.value
            if partition == "reserved":
                continue
            if partition == "decoy":
                continue
            if partition == "future" and not args.reveal_future:
                continue
            if assignment.family_id is None:
                raise ValueError(
                    f"Frozen task {task_id} is missing its private family id"
                )
            adapter = Tau2TaskAdapter(
                domain=args.domain,
                official_split=(
                    args.official_split
                    or (
                        ",".join(sorted(official_splits.get(task_id, [])))
                        or None
                    )
                ),
            )
            plan = adapter.to_plan(task)
            plan.capability = (
                f"tau2/{args.domain}/{assignment.family_id}"
            )
            plan.metadata["tau2"]["family_id"] = assignment.family_id
            plan.metadata["tau2"]["temporal_partition"] = partition
            handle.write(plan.model_dump_json())
            handle.write("\n")

    print(manifest.model_dump_json(indent=2))

def _corpus_digest(
    tasks: list[object],
    *,
    domain: str,
    official_split: str | None,
    official_splits: dict[str, list[str]],
    source_revision: str | None,
) -> str:
    payload = {
        "domain": domain,
        "official_split": official_split,
        "official_splits": official_splits,
        "source_revision": source_revision,
        "tasks": sorted(
            (_jsonable(task) for task in tasks),
            key=lambda task: str(task.get("id", "")),
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _jsonable(value: object) -> dict[str, object]:
    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        dumped = dumper(mode="json")
        if isinstance(dumped, dict):
            return dumped
    if isinstance(value, dict):
        return value
    raise TypeError(f"Unsupported tau2 task type: {type(value).__name__}")


if __name__ == "__main__":
    main()
