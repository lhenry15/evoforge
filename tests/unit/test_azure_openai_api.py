"""Azure OpenAI API configuration tests."""

from evoforge.llm.azure_openai import AzureOpenAIAPI


def test_azure_api_builds_native_and_litellm_configuration(monkeypatch) -> None:
    token_provider = object()
    api = AzureOpenAIAPI(
        endpoint="https://example.openai.azure.com",
        deployment="o3-mini",
        api_version="2025-01-01-preview",
        model_identity="o3-mini-2026-07-21",
    )
    monkeypatch.setattr(api.__class__, "token_provider", lambda self: token_provider)

    assert api.endpoint == "https://example.openai.azure.com/"
    assert api.litellm_model == "azure/o3-mini"
    assert api.litellm_args() == {
        "api_base": "https://example.openai.azure.com/",
        "api_version": "2025-01-01-preview",
        "azure_ad_token_provider": token_provider,
    }


def test_azure_api_reads_deployment_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("ENDPOINT_URL", "https://example.openai.azure.com/")
    monkeypatch.setenv("DEPLOYMENT_NAME", "o3-mini")

    api = AzureOpenAIAPI.from_environment(model_identity="frozen-identity")

    assert api.deployment == "o3-mini"
    assert api.model_identity == "frozen-identity"