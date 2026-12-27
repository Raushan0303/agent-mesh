"""Telling "this request does not fit the model" from every other refusal, for both providers.

Servers have no common code for it. Each phrase below is one a server is known to answer with; a
wording nobody has met yet is not recognised, and the run then ends with ``error``, as it would
for any refusal.
"""

from __future__ import annotations

import re

# 413: the request's body is over what the server takes, which only a shorter request can fix.
_BODY_TOO_LARGE = 413
_REFUSED = frozenset({400, 422})
_SAYS_TOO_LONG = re.compile(
    r"context_length_exceeded"  # OpenAI's code, and the servers that copy it
    r"|exceed_context_size"  # llama.cpp's
    r"|(prompt|input) is too long"  # Anthropic; Claude and others on Bedrock
    r"|maximum (context|prompt|model) length"  # OpenAI, vLLM, Mistral, xAI
    r"|exceeds? (the )?(available )?context (size|limit|window|length)"  # llama.cpp, Anthropic
    r"|exceeds the maximum number of tokens"  # Gemini
    r"|reduce the length of the (messages|prompt|input)",  # Groq, older OpenAI
    re.IGNORECASE,
)


def says_too_long(status: int | None, text: str) -> bool:
    """Whether a server's answer means that the request, with the room asked for its reply, does
    not fit the model. ``text`` is the answer as it came, before any cut."""
    if status == _BODY_TOO_LARGE:
        return True
    return status in _REFUSED and _SAYS_TOO_LONG.search(text) is not None
