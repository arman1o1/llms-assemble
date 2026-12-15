"""Concurrent multi-provider querying and 3-stage anonymized Chairman Mode orchestration."""

from __future__ import annotations

import random
import string
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from llms_assemble.providers import MultiProviderClient, ProviderResponse


@dataclass(slots=True)
class CouncilResult:
    """Structured output from a Chairman Mode council session."""

    prompt: str
    participants: list[str]
    chairman: str
    initial_answers: dict[str, ProviderResponse] = field(default_factory=dict)
    anonymized_answers: dict[str, str] = field(default_factory=dict)
    label_to_provider: dict[str, str] = field(default_factory=dict)
    critiques: dict[str, ProviderResponse] = field(default_factory=dict)
    verdict: ProviderResponse | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the council result into a JSON-compatible dictionary."""
        return {
            "prompt": self.prompt,
            "participants": list(self.participants),
            "chairman": self.chairman,
            "initial_answers": {k: v.to_dict() for k, v in self.initial_answers.items()},
            "anonymized_answers": dict(self.anonymized_answers),
            "label_to_provider": dict(self.label_to_provider),
            "critiques": {k: v.to_dict() for k, v in self.critiques.items()},
            "verdict": None if self.verdict is None else self.verdict.to_dict(),
        }


class CouncilOrchestrator:
    """Runs parallel provider queries and 3-stage anonymized Chairman Mode deliberations."""

    def __init__(
        self,
        client: MultiProviderClient,
        *,
        rng: random.Random | None = None,
        max_workers: int = 5,
    ) -> None:
        self.client = client
        self._rng = rng if rng is not None else random.Random()
        self._max_workers = max(1, max_workers)

    def resolve_providers(self, providers: Sequence[str] | None = None) -> list[str]:
        """Return configured providers filtered by explicit list or session active_providers."""
        configured = set(self.client.configured_providers())
        requested = list(providers) if providers is not None else self.client.active_providers()
        seen: set[str] = set()
        resolved: list[str] = []
        for provider in requested:
            if provider in configured and provider not in seen:
                seen.add(provider)
                resolved.append(provider)
        return resolved

    def query_providers(
        self,
        prompt: str,
        *,
        providers: Sequence[str] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, ProviderResponse]:
        """Query selected providers concurrently and return results in requested order."""
        selected = self.resolve_providers(providers)
        if not selected:
            return {}

        results: dict[str, ProviderResponse] = {}
        worker_count = min(self._max_workers, len(selected))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_map = {
                executor.submit(
                    self.client.query,
                    provider,
                    prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                ): provider
                for provider in selected
            }
            for future in as_completed(future_map):
                provider = future_map[future]
                results[provider] = future.result()

        return {provider: results[provider] for provider in selected}

    def run_council(
        self,
        prompt: str,
        *,
        participants: Sequence[str] | None = None,
        chairman: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> CouncilResult:
        """Execute Stage 1 (answers), Stage 2 (peer critiques), and Stage 3 (Chairman verdict)."""
        selected = self.resolve_providers(participants)
        configured = self.client.configured_providers()
        chosen_chairman = chairman or self.client.chairman_provider()
        if chosen_chairman not in configured and selected:
            chosen_chairman = selected[0]

        result = CouncilResult(
            prompt=prompt,
            participants=selected,
            chairman=chosen_chairman,
        )
        if not selected:
            return result

        # Stage 1: concurrent initial answers from all council participants.
        result.initial_answers = self.query_providers(
            prompt,
            providers=selected,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        successful = [p for p in selected if result.initial_answers[p].ok]
        if not successful:
            return result

        # Anonymize all successful responses (including single-participant runs).
        shuffled = list(successful)
        self._rng.shuffle(shuffled)
        for idx, provider in enumerate(shuffled):
            label = f"Response {string.ascii_uppercase[idx]}"
            result.anonymized_answers[label] = result.initial_answers[provider].text
            result.label_to_provider[label] = provider

        # Stage 2: concurrent peer critiques when at least two participants succeeded.
        if len(successful) >= 2:
            critique_prompt = self._build_critique_prompt(prompt, result.anonymized_answers)
            result.critiques = self.query_providers(
                critique_prompt,
                providers=successful,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        # Stage 3: Chairman synthesis.
        verdict_prompt = self._build_verdict_prompt(
            prompt,
            result.anonymized_answers,
            result.critiques,
        )
        result.verdict = self.client.query(
            chosen_chairman,
            verdict_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result

    @staticmethod
    def _build_critique_prompt(prompt: str, anonymized_answers: dict[str, str]) -> str:
        sections = [f"### {label}\n{text}" for label, text in anonymized_answers.items()]
        answers_block = "\n\n".join(sections)
        return (
            "You are a member of an LLM council reviewing anonymized peer answers.\n\n"
            f"Original Question:\n{prompt}\n\n"
            f"Anonymized Answers:\n{answers_block}\n\n"
            "Evaluate each response for accuracy, completeness, and clarity. "
            "Point out strengths, factual errors, or omissions, and rank them from best to worst."
        )

    @staticmethod
    def _build_verdict_prompt(
        prompt: str,
        anonymized_answers: dict[str, str],
        critiques: dict[str, ProviderResponse],
    ) -> str:
        answers_block = "\n\n".join(
            f"### {label}\n{text}" for label, text in anonymized_answers.items()
        )
        critique_parts = [
            f"### Critique from {provider}\n{resp.text}"
            for provider, resp in critiques.items()
            if resp.ok
        ]
        if critique_parts:
            critiques_block = "\n\n".join(critique_parts)
        elif not critiques:
            critiques_block = "No peer critiques were generated (single participant)."
        else:
            critiques_block = "No peer critiques succeeded."
        return (
            "You are the Chairman of an LLM council. Synthesize the strongest, most accurate "
            "final answer based on the original question, anonymized candidate responses, "
            "and peer critiques.\n\n"
            f"Original Question:\n{prompt}\n\n"
            f"Anonymized Candidate Responses:\n{answers_block}\n\n"
            f"Peer Critiques:\n{critiques_block}\n\n"
            "Provide a clear, authoritative final verdict that resolves contradictions and "
            "combines the best insights."
        )
