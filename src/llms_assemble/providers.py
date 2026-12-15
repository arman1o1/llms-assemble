"""Native httpx REST client for OpenAI, Anthropic, Google Gemini, xAI, and Perplexity."""

from __future__ import annotations

import math
import os
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

import httpx
from dotenv import load_dotenv

from llms_assemble.catalog import DEFAULT_MODELS, ENV_VAR_MAP, SUPPORTED_PROVIDERS

OPENAI_COMPAT_URLS: dict[str, str] = {
    "OpenAI": "https://api.openai.com/v1/chat/completions",
    "xAI": "https://api.x.ai/v1/chat/completions",
    "Perplexity": "https://api.perplexity.ai/orchestrator/v1/chat/completions",
}

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"
GEMINI_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


def _validate_generation_params(temperature: float | None, max_tokens: int | None) -> None:
    """Ensure generation hyperparameters are finite and within valid bounds."""
    if temperature is not None:
        temp = float(temperature)
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError("temperature must be a finite non-negative number")
    if max_tokens is not None:
        tokens = int(max_tokens)
        if tokens <= 0:
            raise ValueError("max_tokens must be positive")


@dataclass(slots=True)
class ProviderConfig:
    """In-memory credentials and model choice for one provider."""

    api_key: str = ""
    model: str = ""


@dataclass(slots=True)
class SessionConfig:
    """In-memory session configuration (never written to disk)."""

    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    active_providers: list[str] = field(default_factory=lambda: list(SUPPORTED_PROVIDERS))
    temperature: float = 0.7
    max_tokens: int = 1000
    chairman_provider: str = "OpenAI"
    timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> SessionConfig:
        """Initialize configuration from environment variables only."""
        if load_dotenv_file:
            load_dotenv()
        providers = {
            provider: ProviderConfig(
                api_key=os.getenv(ENV_VAR_MAP[provider], ""),
                model=DEFAULT_MODELS[provider],
            )
            for provider in SUPPORTED_PROVIDERS
        }
        return cls(providers=providers)


@dataclass(slots=True)
class ProviderResponse:
    """Result from querying a single provider."""

    provider: str
    model: str
    text: str
    ok: bool
    latency_seconds: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the provider response into a JSON-compatible dictionary."""
        return {
            "provider": self.provider,
            "model": self.model,
            "text": self.text,
            "ok": self.ok,
            "latency_seconds": round(self.latency_seconds, 4),
            "error": self.error,
        }


class MultiProviderClient:
    """Thread-safe multi-provider HTTP client using httpx with explicit timeouts."""

    def __init__(
        self,
        config: SessionConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.config = config if config is not None else SessionConfig.from_env()
        self._transport = transport

    def _make_client(self, timeout_seconds: float) -> httpx.Client:
        return httpx.Client(timeout=timeout_seconds, transport=self._transport)

    def configured_providers(self) -> list[str]:
        """Return list of providers that currently have a non-empty API key."""
        with self._lock:
            return [
                name
                for name in SUPPORTED_PROVIDERS
                if name in self.config.providers and bool(self.config.providers[name].api_key)
            ]

    def active_providers(self) -> list[str]:
        """Return a thread-safe snapshot of currently active providers."""
        with self._lock:
            return list(self.config.active_providers)

    def chairman_provider(self) -> str:
        """Return the configured Chairman provider in a thread-safe manner."""
        with self._lock:
            return self.config.chairman_provider

    def provider_model(self, provider: str) -> str:
        """Return the configured model ID for a provider, or empty string if unknown."""
        with self._lock:
            entry = self.config.providers.get(provider)
            return entry.model if entry is not None else ""

    def update_provider(
        self,
        provider: str,
        *,
        api_key: str | None = None,
        model: str | None = None,
        clear_key: bool = False,
    ) -> bool:
        """Update or clear a provider's in-memory API key and/or model."""
        with self._lock:
            if provider not in self.config.providers:
                return False
            entry = self.config.providers[provider]
            if clear_key:
                entry.api_key = ""
            elif api_key is not None and api_key.strip():
                entry.api_key = api_key.strip()
            if model is not None and model.strip():
                entry.model = model.strip()
            return True

    def update_settings(
        self,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        active_providers: list[str] | None = None,
        chairman_provider: str | None = None,
    ) -> None:
        """Update generation and council settings in memory."""
        _validate_generation_params(temperature, max_tokens)
        with self._lock:
            if temperature is not None:
                self.config.temperature = float(temperature)
            if max_tokens is not None:
                self.config.max_tokens = int(max_tokens)
            if active_providers is not None:
                self.config.active_providers = [
                    p for p in active_providers if p in SUPPORTED_PROVIDERS
                ]
            if chairman_provider is not None and chairman_provider in SUPPORTED_PROVIDERS:
                self.config.chairman_provider = chairman_provider

    def _snapshot(
        self,
        provider: str,
        temperature: float | None,
        max_tokens: int | None,
    ) -> tuple[str, str, float, int, float]:
        with self._lock:
            if provider not in self.config.providers:
                raise KeyError(f"Unknown provider: {provider}")
            entry = self.config.providers[provider]
            return (
                entry.api_key,
                entry.model,
                self.config.temperature if temperature is None else float(temperature),
                self.config.max_tokens if max_tokens is None else int(max_tokens),
                self.config.timeout_seconds,
            )

    def query(
        self,
        provider: str,
        prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ProviderResponse:
        """Query a single provider and return a structured :class:`ProviderResponse`."""
        start = time.perf_counter()
        try:
            api_key, model, temp, max_tok, timeout = self._snapshot(
                provider, temperature, max_tokens
            )
        except KeyError as exc:
            return ProviderResponse(
                provider=provider,
                model="",
                text=str(exc),
                ok=False,
                latency_seconds=0.0,
                error=str(exc),
            )

        if not api_key:
            msg = f"API key not configured for {provider}"
            return ProviderResponse(
                provider=provider,
                model=model,
                text=msg,
                ok=False,
                latency_seconds=0.0,
                error=msg,
            )

        try:
            _validate_generation_params(temp, max_tok)
        except ValueError as exc:
            msg = str(exc)
            return ProviderResponse(
                provider=provider,
                model=model,
                text=msg,
                ok=False,
                latency_seconds=0.0,
                error=msg,
            )

        try:
            with self._make_client(timeout) as client:
                if provider in OPENAI_COMPAT_URLS:
                    text = self._call_openai_compat(
                        client, OPENAI_COMPAT_URLS[provider], api_key, model, prompt, temp, max_tok
                    )
                elif provider == "Anthropic":
                    text = self._call_anthropic(client, api_key, model, prompt, max_tok)
                elif provider == "Google":
                    text = self._call_google(client, api_key, model, prompt, temp, max_tok)
                else:
                    raise ValueError(f"Unsupported provider: {provider}")

            return ProviderResponse(
                provider=provider,
                model=model,
                text=text,
                ok=True,
                latency_seconds=time.perf_counter() - start,
            )
        except httpx.TimeoutException:
            err = f"{provider} Error: Request timed out after {timeout:.0f}s."
            return ProviderResponse(
                provider=provider,
                model=model,
                text=err,
                ok=False,
                latency_seconds=time.perf_counter() - start,
                error=err,
            )
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:240].strip()
            err = f"{provider} Error (HTTP {exc.response.status_code}): {detail}"
            return ProviderResponse(
                provider=provider,
                model=model,
                text=err,
                ok=False,
                latency_seconds=time.perf_counter() - start,
                error=err,
            )
        except Exception as exc:
            err = f"{provider} Error: {exc}"
            return ProviderResponse(
                provider=provider,
                model=model,
                text=err,
                ok=False,
                latency_seconds=time.perf_counter() - start,
                error=err,
            )

    @staticmethod
    def _call_openai_compat(
        client: httpx.Client,
        url: str,
        api_key: str,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
        }
        resp = client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Empty choices in provider response")
        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            return "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            ).strip()
        return str(content) if content is not None else ""

    @staticmethod
    def _call_anthropic(
        client: httpx.Client,
        api_key: str,
        model: str,
        prompt: str,
        max_tokens: int,
    ) -> str:
        # Anthropic API 2026-10-21 and Claude 5.x reject deprecated sampling parameters (temperature).
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        resp = client.post(
            ANTHROPIC_URL,
            headers={
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        blocks = data.get("content", [])
        texts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(texts).strip()

    @staticmethod
    def _call_google(
        client: httpx.Client,
        api_key: str,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = GEMINI_URL_TEMPLATE.format(model=urllib.parse.quote(model, safe=""))
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        resp = client.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("Empty candidates in Google Gemini response")
        first_candidate = candidates[0] if isinstance(candidates[0], dict) else {}
        content = first_candidate.get("content")
        parts = content.get("parts", []) if isinstance(content, dict) else []
        if not isinstance(parts, list):
            parts = []
        dict_parts = [p for p in parts if isinstance(p, dict)]
        visible_parts = [p for p in dict_parts if not p.get("thought")]
        target_parts = visible_parts if visible_parts else dict_parts
        return "".join(str(p.get("text", "")) for p in target_parts).strip()
