"""Model providers, and turning a model string such as ``"groq/llama-3.3-70b-versatile"``
into a provider plus the model name that provider expects.

There are two ways to say which server runs a model:

* A preset, with no ``base_url=``: write ``"<provider>/<model>"``. The string splits on the
  first slash only, so ``"openrouter/anthropic/claude-sonnet-4.5"`` is provider
  ``openrouter`` with model ``anthropic/claude-sonnet-4.5``. The preset gives the server's
  URL (``MESHLOOP_<PROVIDER>_BASE_URL`` can move it, to a proxy for example), the variable
  the key is read from, and the request field for the output-token limit.
* ``base_url=``: any OpenAI-compatible server, such as a local vLLM or an InferRoute
  gateway. Presets do not apply then: the model string is sent exactly as written and only
  ``api_key=`` is sent. So ``"openai/gpt-oss-20b"`` on a local vLLM stays
  ``"openai/gpt-oss-20b"``, and it needs no ``OPENAI_API_KEY``.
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
    max_tokens_param: str = "max_tokens"  # the request field for the output-token limit


PRESETS: dict[str, Preset] = {
    # OpenAI's reasoning models (o1, o3, o4-mini, gpt-5) refuse max_tokens, and every
    # OpenAI chat model reads max_completion_tokens.
    "openai": Preset("https://api.openai.com/v1", "OPENAI_API_KEY", True, "max_completion_tokens"),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", True),
    "openrouter": Preset("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True),
    "inferroute": Preset("http://localhost:8070/v1", "INFERROUTE_API_KEY", False),
    "vllm": Preset("http://localhost:8000/v1", "VLLM_API_KEY", False),
    "ollama": Preset("http://localhost:11434/v1", None, False),
}


def resolve(
    model: str, *, base_url: str | None = None, api_key: str | None = None
) -> tuple[Provider, str]:
    """A provider for ``model`` and the model name to send it (see the module docstring)."""
    if base_url is not None:
        return OpenAICompatible(base_url=base_url, api_key=api_key), model
    prefix, _, rest = model.partition("/")
    preset = PRESETS.get(prefix) if rest else None
    if preset is None:
        known = ", ".join(sorted(PRESETS))
        raise ConfigError(
            f"cannot tell which server runs model {model!r}. Write it as 'provider/model' "
            f"(providers: {known}), pass base_url= for any OpenAI-compatible server, "
            "or pass provider=."
        )
    key = api_key or (os.environ.get(preset.key_env) if preset.key_env else None)
    if preset.key_required and not (key and key.strip()):
        raise ConfigError(
            f"model {model!r} needs an API key: set {preset.key_env} or pass api_key="
        )
    url = os.environ.get(f"MESHLOOP_{prefix.upper()}_BASE_URL") or preset.base_url
    provider = OpenAICompatible(base_url=url, api_key=key, max_tokens_param=preset.max_tokens_param)
    return provider, rest


__all__ = ["PRESETS", "OpenAICompatible", "Preset", "Provider", "resolve"]
