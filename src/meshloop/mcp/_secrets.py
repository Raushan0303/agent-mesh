"""The client's own credentials, kept out of what its server sends back (T-18).

A client gives its server credentials: an ``Authorization`` header, a token in ``env``, a key in
the URL. A server can repeat one in an answer that is no error at all: a debug tool that echoes
its request headers, an ``env`` tool, a page that quotes the URL it was fetched from. The answer
is stored in the log, sent to the model and, with content capture on, exported to a trace. None
of the three needs the client's own key, so it is masked before the answer goes anywhere.

Only a credential is masked, not every value the client was configured with: hiding
``production`` because ``env={"STAGE": "production"}`` would garble honest answers. A value is a
credential when its name says so (``Authorization``, ``X-Api-Key``, ``GITHUB_TOKEN``,
``DB_PASSWORD``) or when it reads like a generated key, and when it has 8 characters or more: a
shorter one stands in too many innocent places. What an ``auth=`` adds to a request is judged by
the same rule. Each part of such a value that a server may quote alone counts too: one cookie of
a ``Cookie`` header, the token in ``Token token="..."``, the secret of ``user:secret``. It is
masked in the forms that ``meshloop.secrets`` masks: as it is, JSON-escaped, percent-encoded, in
base64 and in hexadecimal.

Not every part is a credential. ``algorithm=SHA-256`` in a signed header is a setting
(``_PLAIN_PARTS``), and so is a cookie of ordinary words, ``env=production``, unless its name says
otherwise, as in ``sid=...`` (``_is_setting``). The words that such a header is written in, its
``username=`` and ``Signature=``, are never masked in a result: a result has fields of those names.

What it cannot see: a credential in a program's arguments (``Stdio("server", "--key", k)``),
which ``repr`` shows anyway, one the server was given some other way, and one the server spells
out in a form of its own; ``meshloop.secrets.Secrets`` masks a value that you name.

What it masks for nothing: a name can mislead, so the value of ``AUTH_MODE`` is masked, though it
is no secret. The names and values known to be innocent are left out: ``PWD``, ``PRIMARY_KEY``, a
path to a key file (``_PLAIN_NAME``, ``_PATH``).
"""

from __future__ import annotations

import base64
import collections
import re
import urllib.parse
from collections.abc import Iterable
from typing import Any

from .._redact import _TOKEN, _looks_random, forms_of, mask

MIN_CHARS = 8
_SECRET_NAME = re.compile(
    r"(?:^|[_-])(?:auth|cookie|dsn|jwt|pass|passphrase|pat|pwd|sig)(?:$|[_-])"
    r"|(?:authorization|credential|key|password|passwd|secret|signature|token)s?(?:$|[_-])",
    re.IGNORECASE,
)
# The shell's working directory, and the keys that are the names of a column or of an entry.
_PLAIN_NAME = re.compile(
    r"(?:OLD)?PWD|(?:.*[_-])?(?:cache|foreign|group|partition|primary|public|routing|sort)[_-]?keys?",
    re.IGNORECASE,
)
# A path of ordinary words and numbers. base64 can start with a "/" too, but does not read so.
_PLAIN_WORD = r"(?:[A-Z]?[a-z]+|[0-9]+)"
_PATH = re.compile(rf"(?:~|\.{{0,2}})(?:/\.?{_PLAIN_WORD}(?:[._ -]{_PLAIN_WORD})*){{2,}}/?")
# What people write, as against what is generated: words, numbers and dates.
_ORDINARY = re.compile(rf"{_PLAIN_WORD}(?:[ ._:/+T-]{_PLAIN_WORD})*Z?")
_TIMESTAMP = re.compile(r"[0-9]{8}T[0-9]{6}Z")  # X-Amz-Date; it reads like a key
_SESSION_NAME = re.compile(
    r"(?:^|[._-])(?:s?sid|csrf|xsrf|sess)(?:$|[._-])|session|sessid|remember", re.IGNORECASE
)
# What follows a "=" or a ":" in a value, in quotes or up to the next separator. The match itself is
# empty after the sign, so in "a=b:c" both "b:c" and "c" are found.
_PAIR = re.compile(
    r"""(?<![\w.-])(?P<name>[\w.-]*+)(?P<sign>["']?[ ]?[=:])"""
    r"""(?=[ ]?(?:"([^"]*)"|'([^']*)'|([^\s,;&"'{}]+)))"""
)
_WORD = re.compile(r"""[^\s,;&"'{}=:]+""")
# Parts of a credential that say where or for whom it is good, or how it was made.
_PLAIN_PARTS = frozenset(
    [
        "alg",
        "algorithm",
        "charset",
        "created",
        "database",
        "dbname",
        "domain",
        "expires",
        "headers",
        "host",
        "hostname",
        "http",
        "https",
        "nc",
        "oauth_signature_method",
        "oauth_timestamp",
        "oauth_version",
        "path",
        "qop",
        "realm",
        "signedheaders",
        "uri",
        "url",
        "user",
        "username",
    ]
)


def named(name: str) -> bool:
    """Whether a header, a variable or a URL parameter of this name holds a credential."""
    return _SECRET_NAME.search(name) is not None and _PLAIN_NAME.fullmatch(name) is None


def looks_like_a_key(value: str) -> bool:
    if _TIMESTAMP.fullmatch(value):
        return False
    return _looks_random(value) or _TOKEN.search(value) is not None


def credentials_of(value: str) -> list[str]:
    """``value`` and the credentials inside it that a server may quote alone: what follows an
    auth scheme (``Bearer <token>``), the ``user:password`` that ``Basic`` and some others encode
    and its password, and the password of a URL (``postgres://user:password@host``)."""
    found = [value]
    scheme, _, rest = value.partition(" ")
    if rest and scheme.isalpha():
        found.append(rest.strip())
        try:
            decoded = base64.b64decode(rest.strip(), validate=True).decode("utf-8")
        except ValueError:  # not base64, or not UTF-8 (binascii.Error is a ValueError)
            decoded = ""
        if ":" in decoded and decoded.isprintable():
            found += [decoded, decoded.partition(":")[2]]
    if "://" in value and "@" in value:
        userinfo = value.partition("://")[2].partition("/")[0].rpartition("@")[0]
        password = userinfo.partition(":")[2]
        found += [password, urllib.parse.unquote(password)]
    return [part for part in found if part]


def parts_of(value: str) -> list[str]:
    """The parts of a credential's value that are one themselves: what stands after a name in it
    (``session=...``, ``token="..."``, ``user:...``), and every word that reads like a key."""
    found = []
    for pair in _PAIR.finditer(value):
        name, sign, *quoted_or_not = pair.groups()
        part = next(filter(None, quoted_or_not), "")
        if not _is_setting(name, sign, part):
            found += [part, part.rstrip("="), urllib.parse.unquote(part)]
    return found + [word for word in _WORD.findall(value) if looks_like_a_key(word)]


def _is_setting(name: str, sign: str, part: str) -> bool:
    """Whether ``name=part`` inside a credential is a setting. After a bare ``:`` stands a
    password (``bot:correct-horse``), and what is before it is a user, not the name of it."""
    if name.lower() in _PLAIN_PARTS:
        return True
    if sign == ":" or named(name) or _SESSION_NAME.search(name):
        return False
    text = urllib.parse.unquote(part)
    return _ORDINARY.fullmatch(text) is not None and not looks_like_a_key(text)


def credentials_in(settings: Iterable[tuple[str, str]]) -> list[str]:
    """The credentials among settings given as (name, value)."""
    found: list[str] = []
    for name, value in settings:
        parts = credentials_of(value)
        has_password = "://" in value and len(parts) > 1
        is_path = _PATH.fullmatch(value) is not None and not looks_like_a_key(value)
        if named(name) and not is_path:
            found += [*parts, *(part for whole in parts for part in parts_of(whole))]
        else:
            found += parts if has_password else filter(looks_like_a_key, parts)
    return found


class Mask:
    """Replaces the credentials it knows by ``***``, in a text or in the texts of a JSON value."""

    def __init__(self, credentials: Iterable[str]) -> None:
        self._forms = forms_of(c for c in credentials if len(c) >= MIN_CHARS)

    def text(self, text: str) -> str:
        return mask(text, self._forms) if self._forms else text

    def value(self, value: Any) -> Any:
        """``value`` with every string in it masked, keys included. A server chooses how deep
        its value goes, so this keeps a stack of its own instead of calling itself."""
        if not self._forms:
            return value
        done: list[Any] = [None]
        todo: list[tuple[Any, Any, Any]] = [(done, 0, value)]  # (where it goes, its key, it)
        while todo:
            into, key, item = todo.pop()
            if isinstance(item, str):
                into[key] = self.text(item)
            elif isinstance(item, dict):
                names = self._names(item)
                into[key] = copy = dict.fromkeys(names)
                todo += [(copy, name, v) for name, v in zip(names, item.values(), strict=True)]
            elif isinstance(item, list | tuple):
                into[key] = items = [None] * len(item)
                todo += [(items, index, each) for index, each in enumerate(item)]
            else:
                into[key] = item
        return done[0]

    def _names(self, item: dict[Any, Any]) -> list[Any]:
        """The keys of ``item``, masked, and still all different: two that both read ``***``
        would leave one value for the two of them."""
        masked = [self.text(key) if isinstance(key, str) else key for key in item]
        taken = {name for name, key in zip(masked, item, strict=True) if name == key}
        seen: collections.Counter[Any] = collections.Counter()
        names = []
        for name, key in zip(masked, item, strict=True):
            unique = name
            while name != key and unique in taken:
                seen[name] += 1  # goes on from the last one, so many keys take no longer each
                unique = f"{name} ({seen[name] + 1})"
            taken.add(unique)
            names.append(unique)
        return names
