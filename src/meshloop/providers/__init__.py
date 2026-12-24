"""Model providers, and turning a model string such as ``"groq/llama-3.3-70b-versatile"``
into a provider plus the model name that provider expects.

The string splits on the first slash only: ``"openrouter/anthropic/claude-sonnet-4.5"`` is
provider ``openrouter`` with model ``anthropic/claude-sonnet-4.5``. A model with no known
prefix needs ``base_url=``: any OpenAI-compatible server, for example an InferRoute gateway.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from ..errors import ConfigError
from .base import Provider
from .openai_compat import OpenAICompatible


@dataclass(frozen=True, slots=True)
class Preset:
    base_url: str
    key_env: str | None  # None: the server needs no key (a local vLLM or Ollama)
    key_required: bool


PRESETS: dict[str, Preset] = {
    "openai": Preset("https://api.openai.com/v1", "OPENAI_API_KEY", True),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", True),
    "openrouter": Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True),
    "inferroute": Preset("http://localhost:8070/v1", "INFERROUTE_API_KEY", False),
    "vllm": Preset("http://localhost:8000/v1", "VLLM_API_KEY", False),
    "ollama": Preset("http://localhost:11434/v1", None, False),
}


def resolve(
    model: str, *, base_url: str | None = None, api_key: str | None = None
) -> tuple[Provider, str]:
    """A provider for ``model`` and the model name to send it."""
    prefix, _, rest = model.partition("/")
    preset = PRESETS.get(prefix) if rest else None
    if preset is not None:
        wire_model = rest
        url = base_url or os.environ.get(f"AGENTMESH_{prefix.upper()}_BASE_URL") or preset.base_url
        key = api_key or (os.environ.get(preset.key_env) if preset.key_env else None)
        if preset.key_required and not key:
            raise ConfigError(
                f"model {model!r} needs an API key: set {preset.key_env} or pass api_key="
            )
    elif base_url:
        wire_model, url, key = model, base_url, api_key
    else:
        known = ", ".join(sorted(PRESETS))
        raise ConfigError(
            f"cannot tell which server runs model {model!r}. Write it as 'provider/model' "
            f"(providers: {known}), pass base_url= for any OpenAI-compatible server, "
            "or pass provider=."
        )
    return OpenAICompatible(base_url=url, api_key=key), wire_model


__all__ = ["PRESETS", "OpenAICompatible", "Preset", "Provider", "resolve"]
