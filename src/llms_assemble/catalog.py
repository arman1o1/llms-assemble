"""Supported LLM providers, model catalogs, and environment variable mappings."""

from __future__ import annotations

SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "OpenAI",
    "Anthropic",
    "Google",
    "xAI",
    "Perplexity",
)

ENV_VAR_MAP: dict[str, str] = {
    "OpenAI": "OPENAI_API_KEY",
    "Anthropic": "ANTHROPIC_API_KEY",
    "Google": "GOOGLE_API_KEY",
    "xAI": "XAI_API_KEY",
    "Perplexity": "PERPLEXITY_API_KEY",
}

OPENAI_MODELS: tuple[str, ...] = (
    "gpt-6.3-astra",
    "gpt-6.2-astra",
    "gpt-6.2-sol",
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "gpt-6-luna",
)

ANTHROPIC_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
)

GOOGLE_MODELS: tuple[str, ...] = (
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-argon",
    "gemini-4-hydrogen",
)

XAI_MODELS: tuple[str, ...] = (
    "grok-4.7",
    "grok-4.6",
    "grok-4.5",
    "grok-4.3",
    "grok-4.20-reasoning",
    "grok-4.20-non-reasoning",
)

PERPLEXITY_MODELS: tuple[str, ...] = (
    "perplexity/sonar",
    "perplexity/auto",
    "perplexity/glm-5.3",
    "perplexity/deepseek-v4-pro-0813",
    "perplexity/kimi-k3",
)

PROVIDER_MODELS: dict[str, tuple[str, ...]] = {
    "OpenAI": OPENAI_MODELS,
    "Anthropic": ANTHROPIC_MODELS,
    "Google": GOOGLE_MODELS,
    "xAI": XAI_MODELS,
    "Perplexity": PERPLEXITY_MODELS,
}

DEFAULT_MODELS: dict[str, str] = {
    "OpenAI": "gpt-6.2-sol",
    "Anthropic": "claude-sonnet-5-5",
    "Google": "gemini-4-neon",
    "xAI": "grok-4.7",
    "Perplexity": "perplexity/sonar",
}
