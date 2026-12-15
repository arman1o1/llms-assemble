"""Offline unit tests for MultiProviderClient REST adapters and config management."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from llms_assemble.catalog import DEFAULT_MODELS, SUPPORTED_PROVIDERS
from llms_assemble.providers import MultiProviderClient, ProviderConfig, SessionConfig


def _make_config(keys: dict[str, str] | None = None) -> SessionConfig:
    key_map = keys if keys is not None else {p: f"key-{p.lower()}" for p in SUPPORTED_PROVIDERS}
    return SessionConfig(
        providers={
            p: ProviderConfig(api_key=key_map.get(p, ""), model=DEFAULT_MODELS[p])
            for p in SUPPORTED_PROVIDERS
        }
    )


def test_all_five_provider_adapters_request_and_response() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        host = request.url.host
        if "anthropic.com" in host:
            return httpx.Response(200, json={"content": [{"type": "text", "text": "anthropic-ok"}]})
        if "googleapis.com" in host:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "google-ok"}]}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"{host}-ok"}}]},
        )

    client = MultiProviderClient(_make_config(), transport=httpx.MockTransport(handler))

    expected_outputs = {
        "OpenAI": "api.openai.com-ok",
        "Anthropic": "anthropic-ok",
        "Google": "google-ok",
        "xAI": "api.x.ai-ok",
        "Perplexity": "api.perplexity.ai-ok",
    }

    for provider, expected in expected_outputs.items():
        resp = client.query(provider, "Hello world", temperature=0.25, max_tokens=256)
        assert resp.ok is True
        assert resp.text == expected
        assert resp.error is None

    assert len(captured) == 5

    # Verify provider-specific headers, URLs, and generation parameters.
    openai_url, openai_hdrs, openai_body = captured[0]
    assert openai_url == "https://api.openai.com/v1/chat/completions"
    assert openai_hdrs["authorization"] == "Bearer key-openai"
    assert openai_body["temperature"] == 0.25
    assert openai_body["max_completion_tokens"] == 256

    anth_url, anth_hdrs, anth_body = captured[1]
    assert anth_url == "https://api.anthropic.com/v1/messages"
    assert anth_hdrs["x-api-key"] == "key-anthropic"
    assert anth_hdrs["anthropic-version"] == "2026-10-21"
    assert anth_body["max_tokens"] == 256
    assert "temperature" not in anth_body

    goog_url, goog_hdrs, goog_body = captured[2]
    assert "generativelanguage.googleapis.com" in goog_url
    assert goog_hdrs["x-goog-api-key"] == "key-google"
    assert goog_body["generationConfig"]["temperature"] == 0.25
    assert goog_body["generationConfig"]["maxOutputTokens"] == 256

    xai_url, xai_hdrs, xai_body = captured[3]
    assert xai_url == "https://api.x.ai/v1/chat/completions"
    assert xai_hdrs["authorization"] == "Bearer key-xai"
    assert xai_body["max_completion_tokens"] == 256

    pplx_url, pplx_hdrs, pplx_body = captured[4]
    assert pplx_url == "https://api.perplexity.ai/orchestrator/v1/chat/completions"
    assert pplx_hdrs["authorization"] == "Bearer key-perplexity"
    assert pplx_body["max_completion_tokens"] == 256


def test_http_error_and_timeout_handling() -> None:
    def error_handler(request: httpx.Request) -> httpx.Response:
        if "openai.com" in request.url.host:
            return httpx.Response(503, text="Service Unavailable")
        raise httpx.ReadTimeout("timed out", request=request)

    client = MultiProviderClient(_make_config(), transport=httpx.MockTransport(error_handler))

    http_err = client.query("OpenAI", "ping")
    assert http_err.ok is False
    assert "HTTP 503" in (http_err.error or "")

    timeout_err = client.query("Anthropic", "ping")
    assert timeout_err.ok is False
    assert "timed out" in (timeout_err.error or "")


def test_update_and_clear_api_key_in_memory() -> None:
    client = MultiProviderClient(_make_config({"OpenAI": "sk-initial"}))
    assert client.configured_providers() == ["OpenAI"]

    assert client.update_provider("Anthropic", api_key="sk-anth", model="claude-opus-5-5") is True
    assert client.configured_providers() == ["OpenAI", "Anthropic"]
    assert client.config.providers["Anthropic"].model == "claude-opus-5-5"

    assert client.update_provider("OpenAI", clear_key=True) is True
    assert client.configured_providers() == ["Anthropic"]

    unconfigured = client.query("OpenAI", "hello")
    assert unconfigured.ok is False
    assert "API key not configured" in (unconfigured.error or "")

    assert client.update_provider("NonExistent", api_key="abc") is False


def test_session_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("PERPLEXITY_API_KEY", raising=False)

    cfg = SessionConfig.from_env(load_dotenv_file=False)
    assert cfg.providers["OpenAI"].api_key == "env-openai-key"
    assert cfg.providers["Anthropic"].api_key == ""


def test_google_thought_filtering_and_empty_candidates_choices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if "googleapis.com" in host:
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["contents"][0]["parts"][0]["text"]
            if prompt == "empty":
                return httpx.Response(200, json={"candidates": []})
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"thought": True, "text": "hidden reasoning"},
                                    {"text": "visible answer"},
                                ]
                            }
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"choices": []})

    client = MultiProviderClient(_make_config(), transport=httpx.MockTransport(handler))

    goog_ok = client.query("Google", "thought test")
    assert goog_ok.ok is True
    assert goog_ok.text == "visible answer"

    goog_empty = client.query("Google", "empty")
    assert goog_empty.ok is False
    assert "Empty candidates" in (goog_empty.error or "")

    openai_empty = client.query("OpenAI", "empty choices")
    assert openai_empty.ok is False
    assert "Empty choices" in (openai_empty.error or "")


def test_invalid_generation_params_validation() -> None:
    def fail_if_called(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"Unexpected HTTP call to {request.url}")

    client = MultiProviderClient(_make_config(), transport=httpx.MockTransport(fail_if_called))

    for temp in (float("nan"), -0.1):
        resp = client.query("OpenAI", "hello", temperature=temp)
        assert resp.ok is False
        assert "temperature" in (resp.error or "")
        with pytest.raises(ValueError, match="temperature"):
            client.update_settings(temperature=temp)

    resp_tok = client.query("OpenAI", "hello", max_tokens=0)
    assert resp_tok.ok is False
    assert "max_tokens" in (resp_tok.error or "")
    with pytest.raises(ValueError, match="max_tokens"):
        client.update_settings(max_tokens=0)
