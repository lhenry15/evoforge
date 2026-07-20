"""Frozen protocol construction for the long-running refund frontier study."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.refund_frontier_longrun import (
    analyze_results,
    build_experiment_manifest,
    build_frontier,
    build_protocol,
    build_scenarios,
    freeze_protocol,
    run_rollout,
)


def test_refund_frontier_protocol_has_balanced_sealed_nodes(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.ollama_model_digest",
        lambda base_url, model: "model-digest",
    )

    protocol = build_protocol(
        model="qwen3.5:9b",
        ollama_base_url="http://127.0.0.1:11434",
        temperature=0.7,
        pilot_rollouts=5,
        future_rollouts=20,
        seed_base=100,
    )

    assert len(protocol.scenarios) == 30
    assert sum(
        item.node_partition == "calibration"
        for item in protocol.scenarios
    ) == 15
    assert sum(
        item.node_partition == "sealed_future"
        for item in protocol.scenarios
    ) == 15
    assert {
        item.expected_action for item in protocol.scenarios
    } == {
        "APPROVE_REFUND",
        "DENY_REFUND",
        "ESCALATE_HUMAN",
    }


def test_refund_frontier_manifest_is_unit_isolated(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.ollama_model_digest",
        lambda base_url, model: "model-digest",
    )
    protocol = build_protocol(
        model="qwen3.5:9b",
        ollama_base_url="http://127.0.0.1:11434",
        temperature=0.7,
        pilot_rollouts=5,
        future_rollouts=20,
        seed_base=100,
    )

    manifest = build_experiment_manifest(
        protocol,
        tmp_path / "protocol.json",
        unit_timeout_seconds=420,
        max_retries=1,
    )

    assert len(manifest.units) == 750
    assert len({unit.unit_id for unit in manifest.units}) == 750
    assert all(unit.max_retries == 1 for unit in manifest.units)
    assert all(unit.timeout_seconds == 420 for unit in manifest.units)
    assert {
        unit.metadata["evidence_split"] for unit in manifest.units
    } == {"pilot", "future"}


def test_refund_frontier_graph_connects_controlled_families() -> None:
    scenarios = build_scenarios()

    graph = build_frontier(scenarios)

    assert len(graph.nodes) == 30
    assert graph.edges
    assert all(edge.magnitude > 0 for edge in graph.edges)
    assert {
        node.metadata["node_partition"] for node in graph.nodes
    } == {"calibration", "sealed_future"}


def test_protocol_freeze_ignores_manifest_creation_time(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.ollama_model_digest",
        lambda base_url, model: "model-digest",
    )
    protocol = build_protocol(
        model="qwen3.5:9b",
        ollama_base_url="http://127.0.0.1:11434",
        temperature=0.7,
        pilot_rollouts=1,
        future_rollouts=1,
        seed_base=100,
    )
    protocol_path = (
        tmp_path / "protocol" / "refund-frontier-protocol.json"
    )
    first = build_experiment_manifest(
        protocol,
        protocol_path,
        unit_timeout_seconds=420,
        max_retries=1,
    )
    second = first.model_copy(update={"created_at": "2099-01-01T00:00:00Z"})

    freeze_protocol(tmp_path, protocol, first)
    freeze_protocol(tmp_path, protocol, second)


def test_rollout_rejects_changed_workload_source(monkeypatch) -> None:
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.ollama_model_digest",
        lambda base_url, model: "model-digest",
    )
    protocol = build_protocol(
        model="qwen3.5:9b",
        ollama_base_url="http://127.0.0.1:11434",
        temperature=0.7,
        pilot_rollouts=1,
        future_rollouts=1,
        seed_base=100,
    )
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.workload_source_digest",
        lambda: "changed",
    )

    try:
        run_rollout(
            protocol,
            protocol.scenarios[0],
            evidence_split="pilot",
            rollout_seed=100,
        )
    except RuntimeError as exc:
        assert "Workload source changed" in str(exc)
    else:  # pragma: no cover - assertion aid
        raise AssertionError("Changed workload source was accepted.")


def test_analysis_rejects_incomplete_rollout_support(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "examples.refund_frontier_longrun.ollama_model_digest",
        lambda base_url, model: "model-digest",
    )
    protocol = build_protocol(
        model="qwen3.5:9b",
        ollama_base_url="http://127.0.0.1:11434",
        temperature=0.7,
        pilot_rollouts=1,
        future_rollouts=1,
        seed_base=100,
    )
    protocol_path = (
        tmp_path / "protocol" / "refund-frontier-protocol.json"
    )
    manifest = build_experiment_manifest(
        protocol,
        protocol_path,
        unit_timeout_seconds=420,
        max_retries=1,
    )
    freeze_protocol(tmp_path, protocol, manifest)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "results.jsonl").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="exact frozen rollout support"):
        analyze_results(tmp_path)
