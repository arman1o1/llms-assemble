"""LLMs-Assemble: multi-provider parallel LLM comparison and Chairman Mode council."""

from llms_assemble.catalog import (
    DEFAULT_MODELS,
    ENV_VAR_MAP,
    PROVIDER_MODELS,
    SUPPORTED_PROVIDERS,
)
from llms_assemble.council import CouncilOrchestrator, CouncilResult
from llms_assemble.providers import (
    MultiProviderClient,
    ProviderConfig,
    ProviderResponse,
    SessionConfig,
)

__all__ = [
    "DEFAULT_MODELS",
    "ENV_VAR_MAP",
    "PROVIDER_MODELS",
    "SUPPORTED_PROVIDERS",
    "CouncilOrchestrator",
    "CouncilResult",
    "MultiProviderClient",
    "ProviderConfig",
    "ProviderResponse",
    "SessionConfig",
]

__version__ = "0.2.0"
