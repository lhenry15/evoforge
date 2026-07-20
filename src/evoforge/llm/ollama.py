"""Ollama LLM pool — local inference via Ollama REST API (fully synchronous)."""

from __future__ import annotations

from typing import Any, Optional

import requests


class OllamaLLMPool:
    """
    LLM pool backed by a local Ollama instance.

    Uses the Ollama REST API directly (no async, no OpenAI SDK dependency).
    This avoids all event loop conflicts when called from CLI or sync code.

    Usage::

        pool = OllamaLLMPool(model="qwen2.5:3b")
        response = pool.generate("What is 2+2?")
        responses = pool.generate_ensemble("Name a color.", n=3)
    """

    BASE_URL = "http://localhost:11434"

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: Optional[str] = None,
        think: bool | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url or self.BASE_URL
        self._think = think

    @property
    def available_models(self) -> list[str]:
        return [self._model]

    def generate(
        self,
        prompt: str,
        model: str | None = None,
        temperature: float = 0.7,
        system: str = "You are a helpful AI assistant.",
        **kwargs: Any,
    ) -> str:
        """Generate a response synchronously."""
        payload: dict[str, Any] = {
            "model": model or self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": self._generation_options(temperature, kwargs),
        }
        think = kwargs.get("think", self._think)
        if think is not None:
            payload["think"] = bool(think)
        resp = requests.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()
        data = resp.json()
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response did not contain a message object.")
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response message has no string content.")
        return content

    # Alias for backward compatibility
    generate_sync = generate

    # Ollama supports schema-constrained decoding via the `format` field.
    supports_structured = True

    def generate_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        model: str | None = None,
        temperature: float = 0.7,
        system: str = "You are a helpful AI assistant.",
        **kwargs: Any,
    ) -> Any:
        """Generate JSON constrained to ``schema`` (Ollama structured outputs).

        Returns the parsed object, or ``None`` if the response can't be parsed.
        Guarantees well-formed JSON for small models, eliminating the common
        double-wrapped-array failure.
        """
        payload: dict[str, Any] = {
            "model": model or self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "format": schema,
            "options": self._generation_options(temperature, kwargs),
        }
        think = kwargs.get("think", self._think)
        if think is not None:
            payload["think"] = bool(think)
        resp = requests.post(
            f"{self._base_url}/api/chat",
            json=payload,
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        message = data.get("message") if isinstance(data, dict) else None
        if not isinstance(message, dict):
            raise RuntimeError("Ollama response did not contain a message object.")
        content = message.get("content")
        if not isinstance(content, str):
            raise RuntimeError("Ollama response message has no string content.")
        from evoforge.llm.structured import extract_json
        return extract_json(content)

    def generate_ensemble(
        self,
        prompt: str,
        n: int = 3,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> list[str]:
        """Generate N responses with varied temperatures for diversity."""
        temps = [max(0.0, temperature - 0.3), temperature, min(1.5, temperature + 0.3)]
        return [
            self.generate(prompt, temperature=temps[i % len(temps)], **kwargs)
            for i in range(n)
        ]

    @staticmethod
    def _generation_options(
        temperature: float,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": kwargs.get("max_tokens", 1024),
        }
        for name in ("seed", "top_k", "top_p", "repeat_penalty"):
            value = kwargs.get(name)
            if value is not None:
                options[name] = value
        return options
