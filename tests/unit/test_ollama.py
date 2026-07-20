"""Ollama request behavior."""

from typing import Any

from evoforge.llm.ollama import OllamaLLMPool


class _Response:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"message": {"content": '{"answer":"ok"}'}}


class _MalformedResponse(_Response):
    def json(self) -> dict[str, Any]:
        return {"message": {}}


def test_pool_can_disable_thinking(monkeypatch) -> None:
    requests: list[dict[str, Any]] = []

    def fake_post(url, json, timeout):
        requests.append(json)
        return _Response()

    monkeypatch.setattr("evoforge.llm.ollama.requests.post", fake_post)
    pool = OllamaLLMPool(model="qwen3:8b", think=False)

    assert pool.generate("hello") == '{"answer":"ok"}'
    assert requests[0]["think"] is False


def test_call_can_override_thinking_default(monkeypatch) -> None:
    requests: list[dict[str, Any]] = []

    def fake_post(url, json, timeout):
        requests.append(json)
        return _Response()

    monkeypatch.setattr("evoforge.llm.ollama.requests.post", fake_post)
    pool = OllamaLLMPool(model="qwen3:8b", think=False)

    pool.generate_json(
        "hello",
        {"type": "object"},
        think=True,
    )
    assert requests[0]["think"] is True


def test_generation_options_include_reproducibility_controls(
    monkeypatch,
) -> None:
    requests: list[dict[str, Any]] = []

    def fake_post(url, json, timeout):
        requests.append(json)
        return _Response()

    monkeypatch.setattr("evoforge.llm.ollama.requests.post", fake_post)
    pool = OllamaLLMPool(model="qwen3.5:9b", think=False)

    pool.generate(
        "hello",
        temperature=0.6,
        seed=42,
        top_p=0.9,
        top_k=20,
    )

    assert requests[0]["options"] == {
        "temperature": 0.6,
        "num_predict": 1024,
        "seed": 42,
        "top_k": 20,
        "top_p": 0.9,
    }


def test_missing_ollama_content_is_an_infrastructure_error(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "evoforge.llm.ollama.requests.post",
        lambda url, json, timeout: _MalformedResponse(),
    )
    pool = OllamaLLMPool(model="qwen3.5:9b", think=False)

    try:
        pool.generate("hello")
    except RuntimeError as exc:
        assert "string content" in str(exc)
    else:  # pragma: no cover - assertion aid
        raise AssertionError("Malformed Ollama response was accepted.")
