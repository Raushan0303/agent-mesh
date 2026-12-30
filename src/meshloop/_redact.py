"""Taking secrets out of text that meshloop is about to log, store or send.

Two kinds of secret, found in two ways:

* **Known values.** ``meshloop.secrets`` registers them with ``remember``; ``mask_known``
  replaces each one, in every form listed at ``_forms``, wherever it stands. It changes
  nothing else, so it is safe on any text, a tool's successful output included.
* **Shapes.** A secret nobody registered can still be recognised by where it stands: in a URL,
  after ``Authorization:`` or ``password=``, or by a vendor's prefix. ``redact`` looks for
  these as well. A shape can be wrong about harmless text, so it is only for error text and
  log lines, never for a tool's successful output.

Shapes are a net with holes: a password in the middle of a sentence has none. Text that is hidden
wrongly costs the model a detail; text that is shown wrongly costs a key. So where the two
pull apart, these rules hide.

Every pattern here runs on the event loop, over text a stranger may have written, so each
takes time in proportion to the text: a repeat that could run to the end of the text either
always matches there, or cannot start again inside what it scanned, or has a fixed limit. A new
one goes into ``test_the_time_grows_with_the_length_of_the_text``.
"""

from __future__ import annotations

import base64
import collections
import html
import json
import re
import threading
import urllib.parse
from collections.abc import Iterable, Iterator

MASK = "***"


def redact(text: str) -> str:
    """``text`` without the registered secrets and without anything shaped like one. Doing
    it twice changes nothing more."""
    text = mask_known(text)
    text = _PRIVATE_KEY.sub(MASK, text)
    text = _QUOTE_IN_PASSWORD.sub(rf"\1{MASK}@", text)
    text = _URL.sub(_redact_url, text)
    text = _TARGET.sub(lambda m: m[1] + _redact_target(m[2]), text)
    text = _PARAMETER.sub(rf"\1{MASK}", text)
    text = _PORT.sub(rf"\1{MASK}", text)
    text = _WEBHOOK_PATH.sub(_redact_webhook_path, text)
    text = _AUTHORIZATION.sub(_redact_authorization, text)
    text = _SCHEME.sub(_redact_scheme, text)
    text = _COOKIE.sub(lambda m: m[1] + MASK, text)
    text = _NAMED.sub(_redact_named, text)
    return _TOKEN.sub(MASK, text)


LONGEST_SECRET = 4_096  # characters: what redact_start takes a secret to be at most
_SPACE = re.compile(r"\s")
_NOT_SHOWN = "\n[cut: the rest was not searched for secrets]"


def redact_start(text: str, limit: int) -> str:
    """``redact`` for a text of any length: of one longer than ``limit``, only that much is
    searched, and nothing after it is returned. The limit can fall inside a secret and
    leave a start that no rule recognises ("postgresql://app:SEKR"), so the last word, up to
    ``LONGEST_SECRET`` characters of it, goes too. A password taken for a port may have spaces
    in it, and only its closing quote says where it ends, so it is hidden up to the limit. The
    note at the end matters when the text was mostly secrets: what is left may then be too short
    for the caller's own cut.

    The rest is not searched on its own instead: apart from its start, the end of a private
    key, or of "Authorization: Bearer <key>", has no shape either."""
    if len(text) <= limit:
        return redact(text)
    start = mask_cut(text[:limit], limit)
    # Only on the last line: a port error on an earlier one has its closing quote, or never had it.
    line = start.rfind("\n") + 1
    shown = redact(start[:line] + _PORT_TO_THE_END.sub(rf"\1{MASK}", start[line:]))
    unfinished = _SPACE.split(shown[-LONGEST_SECRET:])[-1]
    return shown[: len(shown) - len(unfinished)].rstrip() + _NOT_SHOWN


# ---- URLs ----------------------------------------------------------------------------------

# A scheme, "://" (or ":\/\/", as PHP and some JSON encoders write it), then everything up to
# a space or a quote. The scheme is matched up to 32 characters: a longer one is still found,
# from a letter nearer its "://". Unbounded, every letter of a long run of letters and digits
# with no "://" (a hex dump in an error) began a scan to the end of the run.
_SCHEME_AND_SLASHES = r"[A-Za-z][A-Za-z0-9+.-]{0,31}:\\?/\\?/"
_URL = re.compile(rf"({_SCHEME_AND_SLASHES})([^\s'\"<>`]+)")
# "scheme://user:pa'ss@": a password with a quote or a "<" in it, where _URL would stop. It
# runs to the first "@", or to a later one that no "/", comma or bracket parts from it. Digits
# up to the quote are a port, and the quote then ends the URL. The lengths bound the scan.
_QUOTE_IN_PASSWORD = re.compile(
    rf"({_SCHEME_AND_SLASHES})[^\s'\"<>`:/?#@\[]{{0,200}}:(?!\d{{1,5}}(?:[/?#'\"<>`]))"
    r"[^\s'\"<>`@]{0,200}['\"<>`][^\s@]{0,200}@(?:[^\s@,:;(){}\[\]/?#]{0,200}@)*"
)
# A request target without its host, as urllib3 ("with url: /bot123:abc/getMe"), access logs
# ("GET /v1?key=abc") and http.client ("URL can't contain control characters. '/v1?q=a b'")
# quote it. A quoted path on its own is far more often a file's, so it is not enough.
_TARGET = re.compile(
    r"(\b(?:(?:[Uu][Rr][Ll]|target)[ ]?[:=][ ]{0,2}(?:b?['\"])?|control characters\.[ ]['\"]"
    r"|(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)[ ]))"
    r"(/[^\s'\"<>`]+)"
)
# "&name=value" wherever it stands. A space nobody escaped ("?q=New Delhi&key=abc") ends the
# URL for the rules above, and what follows it still holds the other parameters.
_PARAMETER = re.compile(r"([?&](?:amp;)?[\w.%\[\]-]{1,64}=)[^\s&#'\"<>`]+")
# What Python took for a port: it is part of the password when a URL's user and password
# reach http.client ("nonnumeric port: 'secret@host'") or have a "/" in them. A password may hold
# the quote it is printed in, or start with it, so it runs to the last such quote on the line. With
# no other quote it runs to the line's end, unless nothing stands between the first two.
_PORT_ERROR = (
    r"((?:[Nn]onnumeric port:|[Ii]nvalid port:|[Pp]ort could not be cast to integer value as)"
    r"[ ](\\?['\"]))"
)
_PORT = re.compile(rf"{_PORT_ERROR}(?:[^\n]+(?=\2)|(?!\2)[^\n]+)")
_PORT_TO_THE_END = re.compile(rf"{_PORT_ERROR}.*", re.DOTALL)
# "user:password" where a host should be: a colon, then something that is not a port. A web
# address may well have a port, then an "@" in its path, and so may a repository's
# ("git+https://host:8443/repo@v1") or an image's. In any other URL (a database's), an "@" after
# the digits means that they started a password. So no other "name+https" is on the list:
# databases have those too ("clickhouse+https://").
_NOT_A_PORT = re.compile(r"[^:\[]*:(?!\d{0,5}$)")
_WEB = re.compile(r"(?:(?:git|hg|svn|bzr)\+)?(?:https?|wss?):|(?:docker|oci):", re.IGNORECASE)
_BOT_TOKEN = re.compile(r"(bot)\d+(?::|%3a).+", re.IGNORECASE)  # Telegram's /bot<id>:<token>/
# Slack's and Discord's webhook paths, which name themselves without a host.
_WEBHOOK_PATH = re.compile(
    r"(/|%2[Ff])(?:(services)\1T[A-Z0-9]+\1B[A-Z0-9]+\1\w+|(webhooks)\1\d{15,20}\1[\w-]{40,})"
)
_VALUE_IN_PATH = re.compile(r"=[^;,=]+")  # /key=abc and ;jsessionid=abc
# After one of these path segments comes the part that is the credential: whoever knows a
# webhook's URL can post to it.
_SECRET_AFTER = frozenset({"hook", "hooks", "webhook", "webhooks", "webhookb2", "invite", "token"})


def _redact_url(match: re.Match[str]) -> str:
    """One URL with every place a secret can hide in it replaced: the user and password, each
    query value, the fragment, and the path's segments that look like a credential. The
    names, the host and the ordinary segments stay, so the reader still sees what went wrong
    (``https://***@api.example/v1/charge?q=***&appid=***``)."""
    scheme, rest = match.groups()
    end = next((i for i, ch in enumerate(rest) if ch in "/?#\\"), len(rest))
    authority, target = rest[:end], rest[end:]
    if "@" in authority:
        authority = f"{MASK}@{authority.rsplit('@', 1)[1]}"
    elif "@" in target and (
        _NOT_A_PORT.match(authority) or (":" in authority and not _WEB.match(scheme))
    ):
        # A password with a "/", "?" or "#" in it that nobody escaped: "u:pa/ss@host/db".
        # What comes before the "/" is no host then, so everything up to the "@" goes.
        host, slash, tail = target.rsplit("@", 1)[1].partition("/")
        authority, target = f"{MASK}@{host}", slash + tail
    host = authority.rpartition("@")[2].lower()
    return scheme + authority + _redact_target(target, hook=host.startswith(("hooks.", "webhook")))


def _redact_target(target: str, *, hook: bool = False) -> str:
    """The part of a URL after its host. ``hook``: the host only serves webhooks, so all of
    the path after its first segment is the credential (``/services/***/***/***``)."""
    rest, hash_mark, fragment = target.partition("#")
    path, mark, query = rest.partition("?")
    if fragment:  # nothing sends it to a server, but a sign-in redirect puts its token there
        fragment = _redact_pairs(fragment) if "=" in fragment else MASK
    return _redact_path(path, hook) + mark + _redact_pairs(query) + hash_mark + fragment


def _redact_webhook_path(match: re.Match[str]) -> str:
    slash, slack, discord = match.groups()
    return slash + slash.join([slack, MASK, MASK, MASK] if slack else [discord, MASK, MASK])


def _redact_pairs(query: str) -> str:
    """``name=value&...`` with every value replaced, and a part without ``=`` replaced when
    it looks like a token (``?<token>``)."""
    parts = []
    for part in query.split("&"):
        name, equals, _ = part.partition("=")
        parts.append(f"{name}={MASK}" if equals else MASK if _looks_random(part) else part)
    return "&".join(parts)


def _redact_path(path: str, hook: bool) -> str:
    segments = path.split("/")  # the first is empty: a path starts with "/"
    secret = False
    for i, written in enumerate(segments):
        segment = written.rstrip("\\")  # "\/" is a "/" in some JSON
        if not segment:
            continue
        segments[i] = (MASK if secret else _redact_segment(segment)) + written[len(segment) :]
        secret = secret or hook or segment.lower() in _SECRET_AFTER
    return "/".join(segments)


def _redact_segment(segment: str) -> str:
    if _BOT_TOKEN.fullmatch(segment):
        return f"{segment[:3]}{MASK}"
    # A URL inside a URL's path. Split, not matched: a pattern for "a colon, then an @" tried
    # every start and every colon, and a path of colons stopped the event loop for minutes.
    before, _, host = segment.rpartition("@")
    if ":" in before:
        segment = f"{MASK}@{host}"
    if _looks_random(segment):
        return MASK
    return _VALUE_IN_PATH.sub(f"={MASK}", segment)


_PIECE = re.compile(r"[A-Za-z0-9]+")
# Letters as people write them: "weather", "Weather", "WEATHER", "getUserProfile".
_WORDS = re.compile(r"[A-Z]+|[a-z]*(?:[A-Z][a-z]{2,})*")


def _looks_random(text: str) -> bool:
    """Whether a path segment reads like a generated key rather than a name someone chose:
    16 characters or more with a piece of 8 or more that is neither a word nor a number, or
    24 letters of one case in a row. So ``gpt-5.2-2025-12-11`` and ``IMG_20261226_0001.jpg``
    stay. A UUID goes: it may be only an order's id, but it is also what some webhooks use
    as their key, and nothing in it says which."""
    if len(text) < 16:
        return False
    for piece in _PIECE.findall(text):
        if len(piece) >= 24 and not piece.isdigit() and piece in (piece.lower(), piece.upper()):
            return True
        if len(piece) >= 8 and not piece.isdigit() and not _WORDS.fullmatch(piece):
            return True
    return False


# ---- Headers, settings and vendors' tokens ---------------------------------------------------

# Between a name and its value: "Name: v", "name=v", '"name": "v"', "('Name', b'v')", with the
# value's own opening quote.
_TO_VALUE = (
    r"""(?:["'\\]{1,3}[ ]{0,2},|["'\\]{0,3}[ \t]{0,4}(?:=>|[:=]))[ \t]{0,4}"""
    r"""(?:b(?=["']))?\\?["']?"""
)
_AUTHORIZATION = re.compile(
    rf"(authorization{_TO_VALUE})"
    r"(?:(digest|aws4-hmac-sha256)\b[^\r\n]*"  # these spread over the whole line
    r"|(bearer|basic|token|apikey|negotiate)[ \t]+[^\s\"'<>,;\\]+"
    r"|(?!\*\*\*)[^\s\"'<>,;\\]+(?:[ \t]+[^\s\"'<>,;\\]+)?)",  # a scheme nobody listed, and its value
    re.IGNORECASE,
)
_SCHEME = re.compile(r"\b(bearer|basic)([ \t]+)([^\s\"'<>,;\\]+)", re.IGNORECASE)
_COOKIE = re.compile(rf"(\b(?:set-)?cookie{_TO_VALUE})[^\r\n\"']+", re.IGNORECASE)
_NAMED = re.compile(
    r"(?=[acejpst])"  # the names' first letters, which skips most of a text at once
    r"((?:password|passwd|passphrase|secret|token|credentials?|signature(?!\s*[:=]\s*\w*\()|sessionid"
    r"|(?:api|access|secret|private|signing|encryption|subscription|account|auth|session)"
    r"[_ -]?key(?:[_-]?id|[ ]provided)?|session[_-]id|(?<![A-Za-z])(?:pwd|pass|sig|jwt))"
    r"[\"'\\]{0,3}[ \t]{0,4})(=>|[:=])"
    r"(?!(?<=\w=)[ \t]{1,4}\w{1,64}=[^\s=])"  # "password= host=db": there is no value
    r"([ \t]{0,4}(?:b(?=[\"']))?)"
    # Quoted, by plain or escaped quotes, up to the closing one or the line's end; or one word.
    # A backslash may be the line's last character: a shell's continuation, or a cut in an escape.
    r"(?:(\\?\")((?:[^\"\\\n]|\\[^\"\n])*)(\\?(?:\"|(?=\n)|\Z))"
    r"|(\\?')((?:[^'\\\n]|\\[^'\n])*)(\\?(?:'|(?=\n)|\Z))"
    r"|([^\s;&\"'<>\\{\[(][^\s;&\"'<>\\]*))",
    re.IGNORECASE,
)
_PROSE = re.compile(r"[A-Za-z]?[a-z]{1,15}[.,:!?)\]}]*")  # few words are longer
_CLOSING = ".,:!?)]}"  # what may follow a value and is no part of it
# The usual cause of the failure, not a secret: the setting has no value.
_NO_VALUE = frozenset({"", "none", "null", "nil", "undefined", "true", "false"})
_TALLY = re.compile(r"\d{1,6}")  # "tests: pass=3 fail=2"
# "Bearer realm=...": a server's challenge, which says how to sign in and holds no secret.
_CHALLENGE = re.compile(r"(?:realm|error|scope|charset)=", re.IGNORECASE)
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----.*?(?:-----END [A-Z ]{0,40}PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
# Keys that name their vendor, so they need no context to be recognised.
_TOKEN = re.compile(
    r"(?<![\w-])(?:"
    r"sk-[\w-]{16,}|[rs]k_(?:live|test)_\w{8,}|whsec_\w{16,}"  # OpenAI, Anthropic, Stripe
    r"|(?:gsk_|xai-|pplx-|r8_)[A-Za-z0-9]{20,}"  # Groq, xAI, Perplexity, Replicate
    r"|sk_[0-9a-f]{32,}|pcsk_\w{20,}|tvly-[\w-]{16,}"  # ElevenLabs, Pinecone, Tavily
    r"|lsv2_[a-z]{2}_\w{20,}|dapi[0-9a-f]{32}"  # LangSmith, Databricks
    r"|gh[a-z]_\w{20,}|github_pat_\w{20,}|gl(?:pat|dt|rt|ptt|cbt)-[\w-]{16,}"  # GitHub, GitLab
    r"|npm_\w{20,}|pypi-[\w-]{50,}|dckr_pat_[\w-]{16,}|hf_\w{20,}"
    r"|xox[a-z]-[\w-]{10,}|xapp-[\w-]{10,}"  # Slack
    r"|A(?:KI|SI)A[0-9A-Z]{16}|AIza[\w-]{30,}|ya29\.[\w-]{20,}|GOCSPX-[\w-]{20,}"  # AWS, Google
    r"|do[opr]_v1_[0-9a-f]{32,}|hvs\.[\w-]{20,}|sbp_[0-9a-f]{32,}"  # DigitalOcean, Vault, Supabase
    r"|SG\.[\w-]{16,}\.[\w-]{16,}|key-[0-9a-f]{32}|[0-9a-f]{32}-us\d{1,2}\b"  # SendGrid, Mailgun, Mailchimp
    r"|re_(?=[A-Za-z]{0,30}\d)[A-Za-z0-9]{8}_[A-Za-z0-9]{16,}"  # Resend
    r"|shp(?:at|ca|pa|ss)_[0-9a-f]{32}|sq0(?:atp|csp)-[\w-]{20,}"  # Shopify, Square
    r"|lin_api_\w{20,}|ntn_[A-Za-z0-9]{20,}|figd_[\w-]{20,}"  # Linear, Notion, Figma
    r"|glsa_\w{32,}|NRAK-[0-9A-Z]{20,}|PMAK-[0-9a-f-]{32,}|sntry[su]_[\w=+/-]{32,}"  # Grafana, New Relic, Postman, Sentry
    r"|eyJ[\w-]{8,}\.[\w-]{8,}(?:\.[\w-]*)?"  # a JSON Web Token
    r")"
    # A Telegram bot's token, also right after the "bot" of a path without its host.
    r"|(?:(?<![\w-])\d{6,20}|(?<=bot)\d{1,20})(?::|%3[Aa])[\w-]{30,}"
)


def _redact_authorization(match: re.Match[str]) -> str:
    scheme = match[2] or match[3]
    return f"{match[1]}{scheme} {MASK}" if scheme else f"{match[1]}{MASK}"


def _redact_scheme(match: re.Match[str]) -> str:
    """``Bearer <token>`` with no header name before it. "bearer authentication failed" is
    prose, and stays."""
    scheme, space, value = match.groups()
    if _PROSE.fullmatch(value) or _CHALLENGE.match(value):
        return match[0]
    if scheme.lower() == "basic" and len(value) < 8:  # "Basic plan-2", not base64
        return match[0]
    return f"{scheme}{space}{MASK}"


def _redact_named(match: re.Match[str]) -> str:
    name, separator, space, *quoted, word = match.groups()
    if word is not None:
        if word.startswith(MASK):  # an earlier rule was here, and knew where the value ends
            return match[0]
        if separator == ":" and _PROSE.fullmatch(word):  # "password: must be 8 characters"
            return match[0]
        # Not a search for "closing characters, then the end": over a long run of them that ends
        # in a letter, it began again at each one, and 20,000 dots held the event loop for seconds.
        value = word.rstrip(_CLOSING)
        opened, closed = "", word[len(value) :]
        if name.rstrip().lower().endswith("pass") and _TALLY.fullmatch(value):
            return match[0]
    else:
        opened, value, closed = quoted[:3] if quoted[0] is not None else quoted[3:]
    if value.lower() in _NO_VALUE:
        return match[0]
    return f"{name}{separator}{space}{opened}{MASK}{closed}"


# ---- Registered values ---------------------------------------------------------------------

_lock = threading.Lock()
_held: collections.Counter[str] = collections.Counter()  # value -> how often it is registered
# Every form of every value. Replaced whole, never changed, so a reader needs no lock.
_known: tuple[str, ...] = ()


def remember(value: str) -> None:
    """Mask ``value`` in every text from now on, until as many ``forget`` calls."""
    global _known
    with _lock:
        _held[value] += 1
        _known = _all_forms()


def forget(value: str) -> None:
    global _known
    with _lock:
        _held[value] -= 1
        if _held[value] <= 0:
            del _held[value]
        _known = _all_forms()


def _all_forms() -> tuple[str, ...]:
    return forms_of(_held)


def forms_of(values: Iterable[str]) -> tuple[str, ...]:
    """Every form of every value, for ``mask``."""
    return tuple(sorted({form for value in values for form in _forms(value)}))


def mask_known(text: str) -> str:
    """``text`` with every registered value replaced by ``***``."""
    return mask(text, _known)


def mask(text: str, forms: Iterable[str]) -> str:
    """``text`` with each of ``forms`` replaced by ``***``. All of them are found in the text
    as it was given, and only then replaced, so of two that overlap neither leaves its end
    behind."""
    spans = sorted(span for form in forms for span in _found(form, text))
    if not spans:
        return text
    pieces, shown, hidden = [], 0, 0  # shown: copied up to here; hidden: masked up to here
    for start, end in spans:
        if start >= hidden:
            pieces += [text[shown:start], MASK]
        hidden = max(hidden, end)
        shown = hidden
    return "".join(pieces) + text[shown:]


_MIN_START = 4  # fewer characters than this say nothing about a secret


def mask_cut(text: str, end: int) -> str:
    """``text``, cut at ``end`` by someone who did not know the secrets, without the start of
    a registered value that the cut left there. A negative ``end`` means it was not cut."""
    if end < 0:
        return text
    first = end
    for form in _known:
        opening = form[:_MIN_START]
        start = text.find(opening, max(0, end - len(form)), first)
        while start != -1 and not form.startswith(text[start:end]):
            start = text.find(opening, start + 1, first)
        first = start if start != -1 else first
    return text if first == end else text[:first] + MASK + text[end:]


def _found(form: str, text: str) -> Iterator[tuple[int, int]]:
    start = text.find(form)
    while start != -1:
        yield start, start + len(form)
        start = text.find(form, start + 1)


_MIN_LINE = 16  # a line of a multi-line secret (a PEM key) this long is masked on its own


def _forms(value: str) -> set[str]:
    """How ``value`` may be written in a text: as it is, JSON-escaped (with and without
    ``\\/`` and ``\\u`` escapes), percent-encoded, HTML-escaped, in hexadecimal, and in base64,
    alone or inside a longer string (``Basic base64(user:password)``)."""
    raw = value.encode("utf-8", "surrogatepass")
    quoted = [
        urllib.parse.quote(raw, safe=safe).replace("%20", space)
        for safe in ("", "/")
        for space in ("%20", "+")
    ]
    forms = {
        value,
        json.dumps(value)[1:-1],
        json.dumps(value, ensure_ascii=False)[1:-1],
        json.dumps(value)[1:-1].replace("/", "\\/"),
        *quoted,
        *(re.sub(r"%[0-9A-F]{2}", lambda m: m[0].lower(), q) for q in quoted),
        html.escape(value),
        raw.hex(),
        raw.hex().upper(),
        *_base64_forms(raw),
    }
    lines = value.splitlines()
    if len(lines) > 1:
        forms |= {line for line in lines if len(line) >= _MIN_LINE and not line.startswith("---")}
    return forms


def _base64_forms(raw: bytes) -> Iterator[str]:
    """The base64 characters that ``raw`` alone decides, for each of the three places it can
    start in a group of three bytes. The characters it shares with its neighbours are left
    out, so the rest is the same whatever stands around it."""
    for before in range(3):
        encoded = base64.b64encode(bytes(before) + raw).decode()
        first = (before * 8 + 5) // 6  # the first character with none of the bytes before
        last = (before + len(raw)) * 8 // 6  # past the last character raw fills alone
        yield encoded[first:last]
        yield encoded[first:last].replace("+", "-").replace("/", "_")
