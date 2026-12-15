"""Offline tests for CouncilOrchestrator and the llms-assemble CLI."""

from __future__ import annotations

import json
import random
from typing import Any

import httpx
import pytest

from llms_assemble.catalog import DEFAULT_MODELS, SUPPORTED_PROVIDERS
from llms_assemble.cli import main
from llms_assemble.council import CouncilOrchestrator
from llms_assemble.providers import MultiProviderClient, ProviderConfig, SessionConfig


def _recording_client(
    recorded_payloads: list[tuple[str, dict[str, Any]]],
    *,
    active_providers: list[str] | None = None,
) -> MultiProviderClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content.decode("utf-8"))
        host = request.url.host
        recorded_payloads.append((host, body))
        if "anthropic.com" in host:
            return httpx.Response(
                200, json={"content": [{"type": "text", "text": "Anthropic answer"}]}
            )
        if "googleapis.com" in host:
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "Google answer"}]}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"{host} answer"}}]},
        )

    cfg = SessionConfig(
        providers={
            p: ProviderConfig(api_key=f"key-{p.lower()}", model=DEFAULT_MODELS[p])
            for p in SUPPORTED_PROVIDERS
        },
        active_providers=active_providers
        if active_providers is not None
        else list(SUPPORTED_PROVIDERS),
    )
    return MultiProviderClient(cfg, transport=httpx.MockTransport(handler))


def test_query_providers_respects_active_providers() -> None:
    payloads: list[tuple[str, dict[str, Any]]] = []
    client = _recording_client(payloads, active_providers=["OpenAI", "Anthropic"])
    orchestrator = CouncilOrchestrator(client)

    results = orchestrator.query_providers(
        "Compare Python and Rust", temperature=0.2, max_tokens=150
    )
    assert list(results.keys()) == ["OpenAI", "Anthropic"]
    assert all(r.ok for r in results.values())
    assert len(payloads) == 2
    by_host = dict(payloads)
    assert by_host["api.openai.com"]["temperature"] == 0.2
    assert by_host["api.openai.com"]["max_completion_tokens"] == 150
    assert by_host["api.anthropic.com"]["max_tokens"] == 150
    assert "temperature" not in by_host["api.anthropic.com"]


def test_council_single_participant_populates_anonymized_answers() -> None:
    payloads: list[tuple[str, dict[str, Any]]] = []
    client = _recording_client(payloads, active_providers=["OpenAI"])
    orchestrator = CouncilOrchestrator(client, rng=random.Random(42))

    result = orchestrator.run_council(
        "What is CAP theorem?",
        participants=["OpenAI"],
        chairman="OpenAI",
        temperature=0.35,
        max_tokens=300,
    )

    assert result.participants == ["OpenAI"]
    assert result.anonymized_answers == {"Response A": "api.openai.com answer"}
    assert result.label_to_provider == {"Response A": "OpenAI"}
    assert result.critiques == {}
    assert result.verdict is not None and result.verdict.ok is True
    # 1 Stage 1 call + 1 Stage 3 verdict call, both honoring temperature & max_completion_tokens.
    assert len(payloads) == 2
    assert all(
        body["temperature"] == 0.35 and body["max_completion_tokens"] == 300 for _, body in payloads
    )


def test_council_multi_participant_runs_all_three_stages() -> None:
    payloads: list[tuple[str, dict[str, Any]]] = []
    client = _recording_client(payloads, active_providers=["OpenAI", "Anthropic", "Google"])
    orchestrator = CouncilOrchestrator(client, rng=random.Random(7))

    result = orchestrator.run_council(
        "SQLite vs Postgres?",
        participants=["OpenAI", "Anthropic", "Google"],
        chairman="OpenAI",
        temperature=0.15,
        max_tokens=400,
    )

    assert len(result.initial_answers) == 3
    assert len(result.anonymized_answers) == 3
    assert set(result.anonymized_answers.keys()) == {"Response A", "Response B", "Response C"}
    assert len(result.critiques) == 3
    assert result.verdict is not None and result.verdict.ok is True
    # 3 initial answers + 3 critiques + 1 chairman verdict = 7 calls.
    assert len(payloads) == 7


def test_cli_models_ask_and_council_mock(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "--json"]) == 0
    models_out = json.loads(capsys.readouterr().out)
    assert set(models_out.keys()) == set(SUPPORTED_PROVIDERS)

    assert main(["ask", "Hello council", "--providers", "OpenAI,Google", "--mock", "--json"]) == 0
    ask_out = json.loads(capsys.readouterr().out)
    assert list(ask_out.keys()) == ["OpenAI", "Google"]
    assert ask_out["OpenAI"]["ok"] is True
    assert ask_out["Google"]["ok"] is True

    assert (
        main(
            [
                "council",
                "Best testing strategy?",
                "--participants",
                "OpenAI,Anthropic",
                "--chairman",
                "OpenAI",
                "--mock",
                "--json",
            ]
        )
        == 0
    )
    council_out = json.loads(capsys.readouterr().out)
    assert council_out["chairman"] == "OpenAI"
    assert len(council_out["anonymized_answers"]) == 2
    assert len(council_out["critiques"]) == 2
    assert council_out["verdict"]["ok"] is True

    assert main(["ask", "Hello", "--providers", "InvalidProvider", "--mock"]) == 2


def test_cli_validation_and_failed_stage1_council(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["ask", "   ", "--mock"]) == 2
    assert main(["ask", "Hello", "--temperature", "nan", "--mock"]) == 2
    assert main(["ask", "Hello", "--max-tokens", "0", "--mock"]) == 2
    assert main(["council", "   ", "--mock"]) == 2
    assert main(["council", "Q", "--chairman", "OpenAI,Anthropic", "--mock"]) == 2
    capsys.readouterr()

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="Upstream Gateway Error")

    failing_cfg = SessionConfig(
        providers={
            p: ProviderConfig(api_key="test-key", model=DEFAULT_MODELS[p])
            for p in SUPPORTED_PROVIDERS
        }
    )
    failing_client = MultiProviderClient(
        failing_cfg, transport=httpx.MockTransport(failing_handler)
    )
    monkeypatch.setattr("llms_assemble.cli.MultiProviderClient", lambda: failing_client)

    rc = main(
        ["council", "Will this fail?", "--participants", "OpenAI,Google", "--chairman", "OpenAI"]
    )
    assert rc == 1
    out = capsys.readouterr().out
    assert "[ERROR]" in out
    assert "HTTP 502" in out
