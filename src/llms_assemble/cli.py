"""Command-line interface for LLMs-Assemble."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

import httpx

from llms_assemble.catalog import DEFAULT_MODELS, ENV_VAR_MAP, PROVIDER_MODELS, SUPPORTED_PROVIDERS
from llms_assemble.council import CouncilOrchestrator
from llms_assemble.providers import MultiProviderClient, ProviderConfig, SessionConfig


def _parse_provider_list(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip():
        return None
    lookup = {name.lower(): name for name in SUPPORTED_PROVIDERS}
    parsed: list[str] = []
    for item in raw.split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in lookup:
            supported = ", ".join(SUPPORTED_PROVIDERS)
            raise ValueError(f"Unknown provider '{item.strip()}'. Supported: {supported}")
        parsed.append(lookup[key])
    return parsed


def _validate_generation_args(temperature: float | None, max_tokens: int | None) -> str | None:
    if temperature is not None and (not math.isfinite(temperature) or temperature < 0.0):
        return "temperature must be a finite non-negative number."
    if max_tokens is not None and max_tokens <= 0:
        return "max_tokens must be positive."
    return None


def build_mock_client() -> MultiProviderClient:
    """Create an offline MultiProviderClient backed by httpx.MockTransport."""

    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        payload: dict[str, Any] = json.loads(request.content.decode("utf-8"))
        if "anthropic.com" in host:
            model = str(payload.get("model", DEFAULT_MODELS["Anthropic"]))
            prompt = str(payload["messages"][0]["content"])
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "text",
                            "text": f"[Mock Anthropic/{model}] Response to: {prompt[:80]}",
                        }
                    ]
                },
            )
        if "googleapis.com" in host:
            prompt = str(payload["contents"][0]["parts"][0]["text"])
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": f"[Mock Google] Response to: {prompt[:80]}"}]
                            }
                        }
                    ]
                },
            )
        model = str(payload.get("model", "mock-model"))
        prompt = str(payload["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": f"[Mock {host}/{model}] Response to: {prompt[:80]}"}}
                ]
            },
        )

    config = SessionConfig(
        providers={
            provider: ProviderConfig(api_key="mock-api-key", model=DEFAULT_MODELS[provider])
            for provider in SUPPORTED_PROVIDERS
        }
    )
    return MultiProviderClient(config=config, transport=httpx.MockTransport(_handler))


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argparse parser."""
    parser = argparse.ArgumentParser(
        prog="llms-assemble",
        description="Compare multiple LLM providers concurrently or run Chairman Mode.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    models_parser = subparsers.add_parser("models", help="List supported providers and models.")
    models_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    ask_parser = subparsers.add_parser("ask", help="Query one or more providers concurrently.")
    ask_parser.add_argument("prompt", help="Prompt text to send to providers.")
    ask_parser.add_argument(
        "--providers",
        default=None,
        help="Comma-separated provider names (default: all configured active providers).",
    )
    ask_parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    ask_parser.add_argument("--max-tokens", type=int, default=None, help="Maximum output tokens.")
    ask_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline using httpx.MockTransport instead of live provider APIs.",
    )
    ask_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    council_parser = subparsers.add_parser(
        "council", help="Run 3-stage anonymized Chairman Mode deliberation."
    )
    council_parser.add_argument("question", help="Question for the LLM council.")
    council_parser.add_argument(
        "--participants",
        default=None,
        help="Comma-separated participant providers.",
    )
    council_parser.add_argument(
        "--chairman",
        default=None,
        help="Chairman provider responsible for final synthesis.",
    )
    council_parser.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature."
    )
    council_parser.add_argument(
        "--max-tokens", type=int, default=None, help="Maximum output tokens."
    )
    council_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline using httpx.MockTransport instead of live provider APIs.",
    )
    council_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    ui_parser = subparsers.add_parser("ui", help="Launch the Gradio web interface.")
    ui_parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind.")
    ui_parser.add_argument("--port", type=int, default=7860, help="Port to listen on.")
    ui_parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio share link."
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning an integer exit code."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        catalog_data = {
            provider: {
                "env_var": ENV_VAR_MAP[provider],
                "default_model": DEFAULT_MODELS[provider],
                "models": list(PROVIDER_MODELS[provider]),
            }
            for provider in SUPPORTED_PROVIDERS
        }
        if args.json:
            print(json.dumps(catalog_data, indent=2, allow_nan=False))
        else:
            for provider, info in catalog_data.items():
                print(
                    f"{provider} ({info['env_var']}): default={info['default_model']} "
                    f"| models={', '.join(info['models'])}"
                )
        return 0

    if args.command == "ui":
        from llms_assemble.ui import launch_app

        try:
            launch_app(host=args.host, port=args.port, share=args.share)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        return 0

    client = build_mock_client() if args.mock else MultiProviderClient()
    orchestrator = CouncilOrchestrator(client)

    if args.command == "ask":
        if not args.prompt.strip():
            print("Prompt must not be empty.", file=sys.stderr)
            return 2
        if (err := _validate_generation_args(args.temperature, args.max_tokens)) is not None:
            print(err, file=sys.stderr)
            return 2
        try:
            providers = _parse_provider_list(args.providers)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        responses = orchestrator.query_providers(
            args.prompt,
            providers=providers,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if not responses:
            print(
                "No configured providers available. Set API keys or pass --mock for offline testing.",
                file=sys.stderr,
            )
            return 1

        if args.json:
            payload = {name: resp.to_dict() for name, resp in responses.items()}
            print(json.dumps(payload, indent=2, allow_nan=False))
        else:
            for name, resp in responses.items():
                status = "OK" if resp.ok else "ERROR"
                print(f"=== {name} ({resp.model}) [{status}] ===\n{resp.text}\n")
        return 0 if all(r.ok for r in responses.values()) else 1

    if args.command == "council":
        if not args.question.strip():
            print("Question must not be empty.", file=sys.stderr)
            return 2
        if (err := _validate_generation_args(args.temperature, args.max_tokens)) is not None:
            print(err, file=sys.stderr)
            return 2
        try:
            participants = _parse_provider_list(args.participants)
            chairman_list = _parse_provider_list(args.chairman)
            if chairman_list and len(chairman_list) > 1:
                raise ValueError("--chairman must specify a single provider.")
            chairman = chairman_list[0] if chairman_list else None
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        result = orchestrator.run_council(
            args.question,
            participants=participants,
            chairman=chairman,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if not result.initial_answers:
            print(
                "No configured participants available. Set API keys or pass --mock for offline testing.",
                file=sys.stderr,
            )
            return 1

        if args.json:
            print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
        else:
            print(f"Council Participants: {', '.join(result.participants)}")
            print(f"Chairman: {result.chairman}\n")
            if not result.anonymized_answers:
                for name, resp in result.initial_answers.items():
                    print(f"=== {name} ({resp.model}) [ERROR] ===\n{resp.text}\n")
            else:
                for label, answer in result.anonymized_answers.items():
                    print(f"--- {label} ---\n{answer}\n")
            if result.verdict is not None:
                print(
                    f"=== Chairman Verdict ({result.verdict.provider}) ===\n{result.verdict.text}"
                )
        return 0 if (result.verdict is not None and result.verdict.ok) else 1

    return 2
