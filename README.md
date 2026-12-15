# LLMs-Assemble

Compare responses from **OpenAI**, **Anthropic**, **Google Gemini**, **xAI Grok**, and **Perplexity** side-by-side, or run **Chairman Mode** for 3-stage anonymized peer critique and final synthesis.

Inspired by Andrej Karpathy's [llm-council](https://github.com/karpathy/llm-council).

![LLMs-Assemble](llm-assemble-meme.png)

## Features

- **Direct `httpx` REST adapters** – zero vendor SDK lock-in (replaces `openai`, `anthropic`, and deprecated `google-generativeai` SDKs) with explicit timeouts and structured error reporting.
- **Parallel Chat** – query any subset of configured providers concurrently via `ThreadPoolExecutor`.
- **Chairman Mode (3-Stage Council)**:
  1. **Stage 1 (Initial Answers):** All participating models answer concurrently.
  2. **Stage 2 (Anonymized Peer Critiques):** Answers are shuffled and labeled (`Response A`, `Response B`, ...) for unbiased peer critique.
  3. **Stage 3 (Chairman Verdict):** A selected Chairman model synthesizes the final response from the anonymized answers and peer critiques.
- **Unified CLI & Optional Gradio UI** – run from the terminal (`llms-assemble`) or launch the interactive web UI (`llms-assemble ui`).
- **In-Memory API Key Management** – keys are read from environment variables (or `.env`) and can be updated or cleared in memory without writing secrets to disk.

## Installation

Requires Python 3.10+.

```bash
# Core library + CLI (using uv)
uv venv && uv pip install -e .

# With Gradio web UI
uv pip install -e ".[ui]"

# With development tools (pytest, ruff, mypy)
uv pip install -e ".[dev]"
```

Standard `pip` works the same way (`pip install -e ".[ui]"`).

## Environment Variables

Set any combination of the following variables (or place them in a local `.env` file):

| Provider | Environment Variable | Default Model |
| :--- | :--- | :--- |
| OpenAI | `OPENAI_API_KEY` | `gpt-6.2-sol` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| Google | `GOOGLE_API_KEY` | `gemini-4-neon` |
| xAI | `XAI_API_KEY` | `grok-4.7` |
| Perplexity | `PERPLEXITY_API_KEY` | `perplexity/sonar` |

## Usage

### CLI

```bash
# List supported providers and models
llms-assemble models

# Query providers concurrently (add --mock for offline testing)
llms-assemble ask "Explain KV caching in two sentences." --providers OpenAI,Anthropic --mock

# Run 3-stage Chairman Mode deliberation
llms-assemble council "Should we use SQLite or Postgres for a single-node app?" --chairman OpenAI --mock

# Launch the Gradio web UI (requires `pip install -e ".[ui]"`)
llms-assemble ui --host 127.0.0.1 --port 7860
```

### Python API

```python
from llms_assemble import CouncilOrchestrator, MultiProviderClient

client = MultiProviderClient()
orchestrator = CouncilOrchestrator(client)

# Parallel query across configured active providers
answers = orchestrator.query_providers("Compare LoRA and QLoRA.", temperature=0.3, max_tokens=512)

# Full 3-stage Chairman Mode council
result = orchestrator.run_council(
    "What are the trade-offs of microservices vs. modular monoliths?",
    chairman="OpenAI",
    temperature=0.4,
    max_tokens=800,
)
if result.verdict:
    print(result.verdict.text)
```

## Development & Verification

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest
```

## License

MIT – see [LICENSE](LICENSE).
