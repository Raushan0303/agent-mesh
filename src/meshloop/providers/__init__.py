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

``"anthropic/<model>"`` (with no ``base_url=``) is Claude through Anthropic's own Messages
API: an ``AnthropicProvider``, which needs the optional extra
(``pip install 'meshloop[anthropic]'``). Its key is ``api_key=``, else
``ANTHROPIC_API_KEY``, else whatever the ``anthropic`` SDK finds (``ant auth login``);
``MESHLOOP_ANTHROPIC_BASE_URL`` can move it, as for the presets. A ``client=`` option
brings its own key and address, so then neither variable is read. ``import meshloop`` never
imports the SDK: ``AnthropicProvider`` is loaded the first time it is asked for.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..errors import ConfigError
from .base import CountingProvider, Provider, StreamingProvider
from .openai_compat import OpenAICompatible

if TYPE_CHECKING:
    from .anthropic import AnthropicProvider


@dataclass(frozen=True, slots=True)
class Preset:
    base_url: str
    key_env: str | None  # None: the server needs no key (a local vLLM or Ollama)
    key_required: bool
    max_tokens_param: str = "max_tokens"  # the request field for the output-token limit
    # Whether the server reports each reply's cost (OpenAICompatible's reports_cost): None
    # when it is not known. False makes a budget without a price a ConfigError (LEAD-1(b)).
    reports_cost: bool | None = None


PRESETS: dict[str, Preset] = {
    # OpenAI's reasoning models (o1, o3, o4-mini, gpt-5) refuse max_tokens, and every
    # OpenAI chat model reads max_completion_tokens.
    "openai": Preset(
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        True,
        "max_completion_tokens",
        reports_cost=False,
    ),
    "groq": Preset("https://api.groq.com/openai/v1", "GROQ_API_KEY", True, reports_cost=False),
    "openrouter": Preset(
        "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True, reports_cost=True
    ),
    # InferRoute reports each reply's cost (cost_usd, null when it cannot price the call) and
    # the model it routed to (x_routing.model).
    "inferroute": Preset(
        "http://localhost:8070/v1", "INFERROUTE_API_KEY", False, reports_cost=True
    ),
    "vllm": Preset("http://localhost:8000/v1", "VLLM_API_KEY", False, reports_cost=False),
    "ollama": Preset("http://localhost:11434/v1", None, False, reports_cost=False),
}


def resolve(
    model: str, *, base_url: str | None = None, api_key: str | None = None, **options: Any
) -> tuple[Provider, str]:
    """A provider for ``model`` and the model name to send it (see the module docstring).

    ``options`` go to the provider as they are: to ``OpenAICompatible``, such as
    ``read_timeout_s=600`` or ``max_retries=4`` (``max_tokens_param=`` and
    ``reports_cost=`` replace a preset's own), or for ``"anthropic/..."`` to
    ``AnthropicProvider``, such as ``cache="1h"`` or ``fallbacks="default"``. An option the
    provider does not take raises ``TypeError``.
    """
    if base_url is not None:
        return OpenAICompatible(base_url=base_url, api_key=api_key, **options), model
    prefix, _, rest = model.partition("/")
    if prefix == "anthropic" and rest:
        from .anthropic import AnthropicProvider

        if options.get("client") is not None:
            # The client carries its own key and address, so neither variable is read.
            return AnthropicProvider(api_key=api_key, **options), rest
        key = api_key or os.environ.get("ANTHROPIC_API_KEY") or None
        url = os.environ.get("MESHLOOP_ANTHROPIC_BASE_URL") or None
        return AnthropicProvider(api_key=key, base_url=url, **options), rest
    preset = PRESETS.get(prefix) if rest else None
    if preset is None:
        known = ", ".join(sorted([*PRESETS, "anthropic"]))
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
    settings: dict[str, Any] = {"max_tokens_param": preset.max_tokens_param}
    if preset.reports_cost is not None:
        settings["reports_cost"] = preset.reports_cost
    settings.update(options)  # an option the caller passes wins over the preset's own
    return OpenAICompatible(base_url=url, api_key=key, **settings), rest


def __getattr__(name: str) -> Any:
    """``AnthropicProvider``, imported the first time it is asked for, so that ``import
    meshloop`` loads nothing of the Anthropic provider (its SDK is an optional extra)."""
    if name == "AnthropicProvider":
        from .anthropic import AnthropicProvider

        return AnthropicProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PRESETS",
    "AnthropicProvider",
    "CountingProvider",
    "OpenAICompatible",
    "Preset",
    "Provider",
    "StreamingProvider",
    "resolve",
]
