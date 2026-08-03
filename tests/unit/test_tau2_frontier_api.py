"""Provider-neutral configuration for the tau2 frontier runner."""

import json
from pathlib import Path
import sys

import examples.tau2_frontier_longrun as tau2_frontier
from examples.tau2_frontier_longrun import (
    Tau2FrontierProtocol,
    Tau2FrontierScenario,
    _llm_args,
    _trajectory_api_usage,
    build_experiment_manifest,
    main,
)
from evoforge.synthesis.conversation import SimTranscript, SimTurn


def _api_protocol() -> Tau2FrontierProtocol:
    return Tau2FrontierProtocol(
        provider="azure_openai",
        agent_litellm_model="azure/o3-mini-agent",
        user_litellm_model="azure/o3-mini-user",
        evaluation_litellm_model="azure/o3-mini-evaluator",
        api_base="https://example.openai.azure.com/",
        model_identity="o3-mini-deployments-2026-07-21",
        azure_api_version="2025-01-01-preview",
        azure_authentication="entra_id",
        agent_llm_args={"reasoning_effort": "low"},
        credential_environment_keys=[
            "AZURE_CLIENT_ID",
            "AZURE_TENANT_ID",
            "AZURE_CLIENT_SECRET",
        ],
        temperature=0.3,
        max_tokens=2048,
        max_agent_turns=15,
        pilot_rollouts=1,
        future_rollouts=1,
        tasks_per_partition=1,
        seed_base=10,
        partition_seed="test",
        unit_timeout_seconds=30,
        max_retries=0,
        workload_source_sha256="workload",
        tau2_source_sha256="tau2",
        tau2_version="1.0.1",
        corpus_sha256={"retail": "retail", "airline": "airline"},
        scenarios=[
            Tau2FrontierScenario(
                scenario_id="retail-calibration-1",
                domain="retail",
                task_id="1",
                node_partition="calibration",
                family_id="family-1",
            )
        ],
    )


def test_api_protocol_uses_role_specific_models_and_args(monkeypatch) -> None:
    protocol = _api_protocol()
    token_provider = object()
    monkeypatch.setattr(
        "evoforge.llm.azure_openai.AzureOpenAIAPI.token_provider",
        lambda self: token_provider,
    )

    assert protocol.resolved_agent_model == "azure/o3-mini-agent"
    assert protocol.resolved_user_model == "azure/o3-mini-user"
    assert _llm_args(
        protocol,
        protocol.resolved_agent_model,
        protocol.agent_llm_args,
        temperature=protocol.temperature,
        seed=42,
    ) == {
        "temperature": 0.3,
        "num_retries": 0,
        "max_tokens": 2048,
        "seed": 42,
        "api_base": "https://example.openai.azure.com/",
        "api_version": "2025-01-01-preview",
        "azure_ad_token_provider": token_provider,
        "reasoning_effort": "low",
    }


def test_api_credentials_are_inherited_by_every_unit(tmp_path: Path) -> None:
    protocol = _api_protocol()

    manifest = build_experiment_manifest(protocol, tmp_path / "protocol.json")

    assert len(manifest.units) == 2
    assert all(
        "AZURE_CLIENT_ID" in unit.inherit_env_keys for unit in manifest.units
    )
    assert manifest.metadata["provider"] == "azure_openai"
    assert manifest.execution["shared_local_model"] is False


def test_trajectory_api_usage_aggregates_request_metadata() -> None:
    transcript = SimTranscript(
        scenario_id="scenario-1",
        capability="tau2/retail",
        turns=[
            SimTurn(
                role="assistant",
                party_id="agent",
                content="done",
                metadata={
                    "tau2_native_response": {
                        "raw_data": {
                            "id": "request-1",
                            "model": "gpt-5.4-mini-2026-03-17",
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 20,
                                "total_tokens": 120,
                            },
                        }
                    }
                },
            ),
            SimTurn(
                role="user",
                party_id="user",
                content="thanks",
                metadata={
                    "tau2_message": {
                        "cost": 0.01,
                        "raw_data": {
                            "id": "request-2",
                            "model": "gpt-5.4-mini-2026-03-17",
                            "usage": {
                                "prompt_tokens": 50,
                                "completion_tokens": 10,
                                "total_tokens": 60,
                            },
                        },
                    }
                },
            ),
        ]
    )

    usage = _trajectory_api_usage(transcript)

    assert usage["request_ids"] == ["request-1", "request-2"]
    assert usage["prompt_tokens"] == 150
    assert usage["completion_tokens"] == 30
    assert usage["total_tokens"] == 180
    assert usage["reported_cost"] == 0.01


def test_unit_command_keeps_dependency_output_off_stdout(
    monkeypatch,
    capsys,
    tmp_path: Path,
) -> None:
    protocol = _api_protocol()
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(protocol.model_dump_json(), encoding="utf-8")

    def noisy_rollout(*args, **kwargs):
        del args, kwargs
        print("dependency chatter")
        return {"score": 1.0}

    monkeypatch.setattr(tau2_frontier, "run_rollout", noisy_rollout)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tau2_frontier_longrun.py",
            "unit",
            "--protocol",
            str(protocol_path),
            "--scenario-id",
            protocol.scenarios[0].scenario_id,
            "--evidence-split",
            "pilot",
            "--rollout-seed",
            "10",
        ],
    )

    assert main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"score": 1.0}
    assert "dependency chatter" in captured.err