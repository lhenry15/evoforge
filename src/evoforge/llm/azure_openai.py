"""Azure OpenAI configuration with Entra ID authentication."""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator


DEFAULT_COGNITIVE_SERVICES_SCOPE = (
    "https://cognitiveservices.azure.com/.default"
)


@lru_cache(maxsize=4)
def _entra_token_provider(scope: str) -> Any:
    try:
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider
    except ImportError as exc:
        raise RuntimeError(
            "Azure Entra ID authentication requires the azure-openai extra: "
            "pip install 'evoforge[azure-openai]'"
        ) from exc
    return get_bearer_token_provider(DefaultAzureCredential(), scope)


class AzureOpenAIAPI(BaseModel):
    """Serializable Azure deployment identity and runtime client factory."""

    model_config = ConfigDict(extra="forbid")

    endpoint: str
    deployment: str
    api_version: str = "2025-01-01-preview"
    model_identity: str
    scope: str = DEFAULT_COGNITIVE_SERVICES_SCOPE
    credential_environment_keys: list[str] = Field(default_factory=list)

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("Azure OpenAI endpoint must use HTTPS")
        return value.rstrip("/") + "/"

    @field_validator("deployment", "api_version", "model_identity")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Azure OpenAI configuration values must be non-empty")
        return value

    @classmethod
    def from_environment(
        cls,
        *,
        model_identity: str,
        endpoint_variable: str = "ENDPOINT_URL",
        deployment_variable: str = "DEPLOYMENT_NAME",
        api_version_variable: str = "AZURE_OPENAI_API_VERSION",
    ) -> "AzureOpenAIAPI":
        endpoint = os.getenv(endpoint_variable)
        deployment = os.getenv(deployment_variable)
        if not endpoint or not deployment:
            raise EnvironmentError(
                f"{endpoint_variable} and {deployment_variable} must be set"
            )
        return cls(
            endpoint=endpoint,
            deployment=deployment,
            api_version=os.getenv(
                api_version_variable,
                "2025-01-01-preview",
            ),
            model_identity=model_identity,
        )

    @property
    def litellm_model(self) -> str:
        return f"azure/{self.deployment}"

    def token_provider(self) -> Any:
        return _entra_token_provider(self.scope)

    def litellm_args(self) -> dict[str, Any]:
        return {
            "api_base": self.endpoint,
            "api_version": self.api_version,
            "azure_ad_token_provider": self.token_provider(),
        }

    def create_client(self) -> Any:
        try:
            from openai import AzureOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Azure OpenAI requires the azure-openai extra: "
                "pip install 'evoforge[azure-openai]'"
            ) from exc
        return AzureOpenAI(
            azure_endpoint=self.endpoint,
            azure_ad_token_provider=self.token_provider(),
            api_version=self.api_version,
        )

    def chat_completion(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_completion_tokens: int,
        **kwargs: Any,
    ) -> Any:
        return self.create_client().chat.completions.create(
            model=self.deployment,
            messages=list(messages),
            max_completion_tokens=max_completion_tokens,
            **kwargs,
        )