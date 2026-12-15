"""Optional Gradio web UI for LLMs-Assemble (lazy-imports gradio)."""

from __future__ import annotations

from typing import Any

from llms_assemble.catalog import DEFAULT_MODELS, PROVIDER_MODELS, SUPPORTED_PROVIDERS
from llms_assemble.council import CouncilOrchestrator
from llms_assemble.providers import MultiProviderClient


def _format_provider_outputs(responses: dict[str, Any]) -> str:
    if not responses:
        return "No configured active providers. Add at least one API key in Settings."
    blocks: list[str] = []
    for provider, resp in responses.items():
        status = "OK" if resp.ok else "ERROR"
        header = f"### {provider} (`{resp.model}`) - {status} ({resp.latency_seconds:.2f}s)"
        blocks.append(f"{header}\n\n{resp.text}")
    return "\n\n---\n\n".join(blocks)


def build_app(client: MultiProviderClient | None = None) -> Any:
    """Build and return the Gradio Blocks application."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            'Gradio is not installed. Install UI dependencies with: pip install "llms-assemble[ui]"'
        ) from exc

    active_client = client if client is not None else MultiProviderClient()
    orchestrator = CouncilOrchestrator(active_client)

    def handle_parallel_chat(
        prompt: str,
        selected_providers: list[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        if not prompt.strip():
            return "Enter a prompt to query the selected providers."
        active_client.update_settings(
            active_providers=selected_providers,
            temperature=temperature,
            max_tokens=int(max_tokens),
        )
        responses = orchestrator.query_providers(
            prompt.strip(),
            providers=selected_providers,
            temperature=temperature,
            max_tokens=int(max_tokens),
        )
        return _format_provider_outputs(responses)

    def handle_council(
        question: str,
        participants: list[str],
        chairman: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, str, str]:
        if not question.strip():
            return ("Enter a question for the council.", "", "")
        active_client.update_settings(
            temperature=temperature,
            max_tokens=int(max_tokens),
            chairman_provider=chairman,
        )
        result = orchestrator.run_council(
            question.strip(),
            participants=participants,
            chairman=chairman,
            temperature=temperature,
            max_tokens=int(max_tokens),
        )
        if not result.initial_answers:
            return (
                "No configured participants available. Add API keys in the Settings tab.",
                "",
                "",
            )
        stage1 = _format_provider_outputs(result.initial_answers)
        stage2 = (
            _format_provider_outputs(result.critiques)
            if result.critiques
            else "Peer critiques require at least 2 successful participant responses."
        )
        verdict = (
            f"### Chairman: {result.verdict.provider} (`{result.verdict.model}`)\n\n"
            f"{result.verdict.text}"
            if result.verdict is not None
            else "No verdict generated."
        )
        return (stage1, stage2, verdict)

    def handle_update_provider(
        provider: str,
        api_key: str,
        model: str,
        clear_key: bool,
    ) -> str:
        updated = active_client.update_provider(
            provider,
            api_key=api_key,
            model=model,
            clear_key=clear_key,
        )
        if not updated:
            return f"Unknown provider: {provider}"
        configured = ", ".join(active_client.configured_providers()) or "none"
        return f"Updated {provider} (model={active_client.provider_model(provider)}). Configured providers: {configured}"

    def handle_provider_change(provider: str) -> Any:
        models = list(PROVIDER_MODELS.get(provider, ()))
        current_model = active_client.provider_model(provider) or (models[0] if models else None)
        return gr.update(choices=models, value=current_model)

    with gr.Blocks(title="LLMs-Assemble") as demo:
        gr.Markdown("# LLMs-Assemble\nCompare LLMs side-by-side or run Chairman Mode.")

        with gr.Row():
            temperature_slider = gr.Slider(
                minimum=0.0,
                maximum=1.5,
                value=active_client.config.temperature,
                step=0.1,
                label="Temperature",
            )
            max_tokens_slider = gr.Slider(
                minimum=128,
                maximum=4096,
                value=active_client.config.max_tokens,
                step=64,
                label="Max Tokens",
            )

        with gr.Tab("Parallel Chat"):
            chat_providers = gr.CheckboxGroup(
                choices=list(SUPPORTED_PROVIDERS),
                value=list(active_client.config.active_providers),
                label="Active Providers",
            )
            chat_prompt = gr.Textbox(
                label="Prompt", lines=3, placeholder="Ask all active models..."
            )
            chat_button = gr.Button("Ask Providers", variant="primary")
            chat_output = gr.Markdown(label="Responses")
            chat_button.click(
                fn=handle_parallel_chat,
                inputs=[chat_prompt, chat_providers, temperature_slider, max_tokens_slider],
                outputs=[chat_output],
            )

        with gr.Tab("Chairman Mode"):
            council_participants = gr.CheckboxGroup(
                choices=list(SUPPORTED_PROVIDERS),
                value=list(active_client.config.active_providers),
                label="Council Participants",
            )
            chairman_dropdown = gr.Dropdown(
                choices=list(SUPPORTED_PROVIDERS),
                value=active_client.config.chairman_provider,
                label="Chairman Provider",
            )
            council_question = gr.Textbox(
                label="Council Question",
                lines=3,
                placeholder="Pose a question for anonymized peer review and Chairman verdict...",
            )
            council_button = gr.Button("Assemble Council", variant="primary")
            stage1_out = gr.Markdown(label="Stage 1: Initial Answers")
            stage2_out = gr.Markdown(label="Stage 2: Peer Critiques")
            verdict_out = gr.Markdown(label="Stage 3: Chairman Verdict")
            council_button.click(
                fn=handle_council,
                inputs=[
                    council_question,
                    council_participants,
                    chairman_dropdown,
                    temperature_slider,
                    max_tokens_slider,
                ],
                outputs=[stage1_out, stage2_out, verdict_out],
            )

        with gr.Tab("Settings & API Keys"):
            provider_select = gr.Dropdown(
                choices=list(SUPPORTED_PROVIDERS),
                value=SUPPORTED_PROVIDERS[0],
                label="Provider",
            )
            model_select = gr.Dropdown(
                choices=list(PROVIDER_MODELS[SUPPORTED_PROVIDERS[0]]),
                value=DEFAULT_MODELS[SUPPORTED_PROVIDERS[0]],
                label="Model",
            )
            api_key_input = gr.Textbox(
                label="API Key (stored in memory only)",
                type="password",
                placeholder="Paste key to update",
            )
            clear_key_checkbox = gr.Checkbox(label="Clear stored API key", value=False)
            save_button = gr.Button("Update Provider Settings")
            settings_status = gr.Markdown()

            provider_select.change(
                fn=handle_provider_change,
                inputs=[provider_select],
                outputs=[model_select],
            )
            save_button.click(
                fn=handle_update_provider,
                inputs=[provider_select, api_key_input, model_select, clear_key_checkbox],
                outputs=[settings_status],
            )

    return demo


def launch_app(
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
    client: MultiProviderClient | None = None,
) -> None:
    """Build and launch the Gradio web UI."""
    demo = build_app(client=client)
    demo.launch(server_name=host, server_port=port, share=share)
