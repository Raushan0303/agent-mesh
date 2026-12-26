"""Secrets registered once: tools get them by name, and meshloop masks them in what it writes.

    from meshloop.secrets import RedactSecrets, SecretRegistry

    secrets = SecretRegistry()
    secrets.add("stripe", os.environ["STRIPE_KEY"])

    @tool(side_effect=True, idempotent=True)
    async def charge(cents: int, ctx: ToolContext) -> str:
        \"\"\"Charge the customer's card.\"\"\"
        key = secrets.get("stripe").reveal()   # only here, where it is sent
        ...

    agent = Agent(..., tools=[charge], hooks=[RedactSecrets()])

The model never sees a secret this way: it is in no prompt and no argument. A ``Secret`` shows
as ``***`` in an f-string, a ``repr`` and a traceback, so only ``reveal()`` gives it away. If the
value comes back all the same, quoted by an API in its reply or its error, it becomes ``***``.

**What is masked**, from ``add`` on, in the whole process (not per registry or per agent):

* the error of a tool, before it is cut, and what a verifier says: always;
* the result of a tool that succeeded: with ``RedactSecrets()`` in the agent's ``hooks=``;
* every line that meshloop itself logs, tracebacks included: always. For the lines of other
  libraries (httpx logs each URL), add ``SecretLogFilter()`` to your handlers.

The next request to the model, a trace and an export are made from those texts, so a value that
came from a tool or a verifier is in none of them either.

It is found as it is, JSON-escaped, percent-encoded, HTML-escaped, in hexadecimal and in
base64, also inside a longer base64 string (``Basic base64(user:password)``).

**What is not**, so that nobody counts on it:

* A **model provider's error** that quotes a registered value is stored in the run's log and given
  back in ``result.error`` as it came. (Each provider masks its own API key there.)
* What you or the model write is stored and sent as it is: the system prompt, the run's input,
  a reply, a call's arguments, a hook's reason, an ``outcomes=`` report. Never put a secret there.
* A value changed in another way passes: split over two fields, reversed, encrypted, hashed,
  compressed, or encoded twice. This catches accidents. It does not stop a tool, or code the
  model wrote, that means to leak: give those no secret (``meshloop.sandbox``).
* What was written before ``add`` stays written. Register every secret before the first run.
* The value is in this process's memory, and in the locals of the function that revealed it: an
  error reporter that records locals sees it. ``extra=`` fields of a log record are not read.
"""

from __future__ import annotations

import logging
import threading
from typing import NoReturn

from ._redact import MASK, forget, mask_cut, mask_known, redact, remember
from .agent import Hooks
from .errors import ConfigError
from .tools import ToolContext, ToolOutcome
from .types import ToolCall

MIN_CHARS = 8
_CUT_NOTICE = "\n[truncated: showing "  # what meshloop.tools.cap writes after a cut

# Every logger meshloop writes to. ``getLogger`` gives the module that is imported later the
# same object, so the filter is there before its first line (a test keeps this list complete).
_LOGGERS = (
    "meshloop.agent",
    "meshloop.evals",
    "meshloop.journal_postgres",
    "meshloop.journal_sqlite",
    "meshloop.mcp",
    "meshloop.memory",
    "meshloop.otel",
    "meshloop.providers.anthropic",
    "meshloop.sandbox",
    "meshloop.tools",
    "meshloop.verify",
)


class Secret:
    """A secret's value that does not show itself: ``str``, ``repr`` and an f-string give
    ``***``. ``reveal()`` gives the value; call it where the value is sent, and nowhere else."""

    __slots__ = ("_value", "name")

    def __init__(self, name: str, value: str) -> None:
        self.name = name
        self._value = value

    def reveal(self) -> str:
        return self._value

    def __str__(self) -> str:
        return MASK

    def __repr__(self) -> str:
        return f"Secret({self.name!r}, {MASK})"

    def __reduce_ex__(self, protocol: object) -> NoReturn:
        # A pickle would hold the value in clear. This also refuses copy and deepcopy.
        raise TypeError(f"{self!r} cannot be pickled or copied: that would write its value")


class SecretRegistry:
    """The app's secrets, by name. Safe to share between threads, agents and runs."""

    def __init__(self) -> None:
        self._secrets: dict[str, Secret] = {}
        self._masked: list[str] = []  # each value this registry had masked, replaced ones too
        self._lock = threading.Lock()

    def add(self, name: str, value: str) -> Secret:
        """Register ``value`` under ``name``, and mask it from now on.

        Adding a name again replaces its value (a rotated key). The old value stays masked:
        the outside system may still quote it. A value under 8 characters is refused, since
        masking it would blank out ordinary words that hold it."""
        if not isinstance(name, str) or not name:
            raise ConfigError("a secret needs a name: secrets.add('stripe', value)")
        if not isinstance(value, str):
            raise ConfigError(f"secret {name!r} must be text, not {type(value).__name__}")
        # An environment variable read from a file often ends in a newline, which the API's
        # echo of the key would not have.
        value = value.strip()
        if len(value) < MIN_CHARS:
            raise ConfigError(
                f"secret {name!r} has {len(value)} characters, and needs {MIN_CHARS} or more: "
                "a shorter value is part of ordinary words, and masking it would blank them "
                "out. Is the variable it comes from set?"
            )
        secret = Secret(name, value)
        with self._lock:
            _watch_own_loggers()
            remember(value)
            self._masked.append(value)
            self._secrets[name] = secret
        return secret

    def get(self, name: str) -> Secret:
        """The secret called ``name``. ``ConfigError`` when there is none."""
        with self._lock:
            secret = self._secrets.get(name)
            if secret is None:
                known = ", ".join(sorted(self._secrets)) or "none"
                raise ConfigError(f"no secret is named {name!r}. Registered: {known}.")
            return secret

    def clear(self) -> None:
        """Forget every secret, and stop masking their values: for the end of a test. A
        service has no reason to call it."""
        with self._lock:
            for value in self._masked:
                forget(value)
            self._masked.clear()
            self._secrets.clear()

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._secrets

    def __repr__(self) -> str:
        with self._lock:
            return f"SecretRegistry({', '.join(sorted(self._secrets))})"


class RedactSecrets(Hooks):
    """Masks the registered secrets in every tool result before it is stored and sent. Give
    it first in ``hooks=``, so that no other hook reads one."""

    def on_tool_result(self, call: ToolCall, outcome: ToolOutcome, ctx: ToolContext) -> str:
        # The result was already cut at the tool's max_output_chars, and the cut can fall
        # inside a secret: its start, right before the notice, is masked too.
        text = mask_known(outcome.output)
        return mask_cut(text, text.rfind(_CUT_NOTICE))


class SecretLogFilter(logging.Filter):
    """Masks secrets in log records: the registered ones, and what ``meshloop._redact`` knows
    by its shape (a key in a URL, a Bearer header). Add it to a handler, and it covers every
    line that handler writes, whichever library logged it::

        logging.basicConfig()
        for handler in logging.getLogger().handlers:
            handler.addFilter(SecretLogFilter())

    A record with nothing to hide is left as it is. In one with something, the arguments are
    merged into the message, and the exception is replaced by its masked traceback text."""

    _formatter = logging.Formatter()

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # logging would report the broken call on stderr, arguments and all
            record.msg, record.args = "a log line that could not be formatted", ()
            return True
        shown = redact(message)
        if shown != message:
            record.msg, record.args = shown, ()
        trace = record.exc_text
        if record.exc_info and record.exc_info[1] is not None:
            trace = trace or self._formatter.formatException(record.exc_info)
        if trace:
            shown = redact(trace)
            if shown != trace:  # a Formatter writes exc_text; exc_info would show the value
                record.exc_info, record.exc_text = None, shown
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


_own_filter = SecretLogFilter()


def _watch_own_loggers() -> None:
    """Mask what meshloop logs. On the loggers, not on a handler: which handlers there are is
    the app's choice, and a filter on a parent logger does not see its children's lines."""
    for name in _LOGGERS:
        logging.getLogger(name).addFilter(_own_filter)  # adding it again changes nothing


__all__ = ["RedactSecrets", "Secret", "SecretLogFilter", "SecretRegistry"]
