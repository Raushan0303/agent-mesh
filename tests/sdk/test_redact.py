"""meshloop._redact: secrets taken out of text by where they stand (N6, SEC-2). The registered
values have their own tests in test_secrets.py."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import random
import string
import time
from functools import partial

import pytest

from meshloop import Agent, JsonlJournal, ToolFinished, tool
from meshloop._redact import redact, redact_start
from meshloop.prompt import render
from meshloop.secrets import SecretRegistry
from meshloop.testing import FakeLLM, call, calls, reply
from meshloop.tools import Toolbox, ToolContext, ToolFailure, ToolOutcome, _exception_text

URL_SECRET = "a secret in a URL in a tool's error reaches neither the model nor the log"
SEARCH_END = "no part of a secret at the point where the search of a long error ends is stored, sent or logged"
LINEAR = "removing the secrets from an error takes time in proportion to its length"

# Made up, every one: no service knows them. The last part is what must never be shown.
LEAKS = {
    "a user and password": ("https://bot:hunter2@api.example/x", "https://***@api.example/x"),
    "a query value": ("https://api.example/v1?q=Pune&appid=k3y", "https://api.example/v1?q=***&appid=***"),
    "a query that is only a token": ("https://x.test/cb?9f8a7b6c5d4e3f2a", "https://x.test/cb?***"),
    "a token in a fragment": (
        "https://x.test/#access_token=SEKRET6&state=1",
        "https://x.test/#access_token=***&state=***",
    ),
    "a sign-in code in a fragment": (
        "https://x.test/#code=SEKRET6&state=1",
        "https://x.test/#code=***&state=***",
    ),
    "a fragment that is only a token": ("https://x.test/app#SEKRET6", "https://x.test/app#***"),
    "a fragment after a query": ("https://x.test/a?b=1#tok", "https://x.test/a?b=***#***"),
    "a Telegram bot's token": (
        "https://api.telegram.org/bot123:SEKRET2/sendMessage",
        "https://api.telegram.org/bot***/sendMessage",
    ),
    "a Telegram token with its colon encoded": (
        "https://api.telegram.org/bot123%3ASEKRET2/getMe",
        "https://api.telegram.org/bot***/getMe",
    ),
    "a Slack webhook": (
        "https://hooks.slack.com/services/T0/B0/SEKRET3",
        "https://hooks.slack.com/services/***/***/***",
    ),
    "a webhook with JSON-escaped slashes": (
        r'{"url":"https:\/\/hooks.slack.com\/services\/T0\/B0\/SEKRET3"}',
        r'{"url":"https:\/\/hooks.slack.com\/services\/***\/***\/***"}',
    ),
    "a Discord webhook": (
        "https://discord.com/api/webhooks/1234/SEKRET",
        "https://discord.com/api/webhooks/***/***",
    ),
    "a key as a path segment": (
        "https://rpc.example/v3/9aa3d95b3bc440fa88ea12eaa4456161",
        "https://rpc.example/v3/***",
    ),
    "a base64url key as a path segment": (
        "https://x.test/s/dGhpc0-lzYVJhbmRv_bVRva2Vu/mcp",
        "https://x.test/s/***/mcp",
    ),
    "a session in a path parameter": (
        "https://x.test/cart;jsessionid=SEKRET/pay",
        "https://x.test/cart;jsessionid=***/pay",
    ),
    "a URL inside a URL's path": (
        "https://proxy.test/https://bot:pw@api.example/x",
        "https://proxy.test/https://***@api.example/x",
    ),
    "a URL without its host": (
        "Max retries exceeded with url: /bot123:SEKRET2/getMe (Caused by timeout)",
        "Max retries exceeded with url: /bot***/getMe (Caused by timeout)",
    ),
    "a request line": ("GET /v1/x?key=SEKRET HTTP/1.1", "GET /v1/x?key=*** HTTP/1.1"),
    "a database URL": (
        "postgresql://app:SEKRET5@db.internal:5432/shop?sslmode=require",
        "postgresql://***@db.internal:5432/shop?sslmode=***",
    ),
    "a database password with a slash in it": (
        "postgresql+psycopg://app:SEK/RET#5@db.internal/shop",
        "postgresql+psycopg://***@db.internal/shop",
    ),
    "a database connection string": (
        "connection failed: host=db user=u password=SEKRET5 dbname=x",
        "connection failed: host=db user=u password=*** dbname=x",
    ),
    "a quoted password": ("password='SEK RET5' host=db", "password='***' host=db"),
    "an ODBC string": ("Server=db;Uid=u;Pwd=SEKRET5;Encrypt=yes", "Server=db;Uid=u;Pwd=***;Encrypt=yes"),
    "a Bearer header": (
        "bad header Authorization: Bearer SEKRET4 was refused",
        "bad header Authorization: Bearer *** was refused",
    ),
    "a Basic header": ("authorization: Basic Ym90OnB3", "authorization: Basic ***"),
    "a header of an unknown scheme": ("Authorization: Hawk SEKRET4", "Authorization: ***"),
    "a header with no scheme": ("Authorization: SEKRET4", "Authorization: ***"),
    "a Digest header": (
        'Authorization: Digest username="u", response="SEKRET4"\nHost: x',
        "Authorization: Digest ***\nHost: x",
    ),
    "headers as a dict": (
        "{'Authorization': 'Bearer SEKRET4', 'x-api-key': 'SEKRET7', 'accept': 'json'}",
        "{'Authorization': 'Bearer ***', 'x-api-key': '***', 'accept': 'json'}",
    ),
    "headers as pairs of bytes": (
        "[(b'authorization', b'Bearer SEKRET4'), (b'host', b'x.test')]",
        "[(b'authorization', b'Bearer ***'), (b'host', b'x.test')]",
    ),
    "a bearer token on its own": ("sent Bearer SEKRET4, got 401", "sent Bearer ***, got 401"),
    "a cookie": ("Cookie: sid=SEKRET; theme=dark", "Cookie: ***"),
    "a JSON field": ('{"api_key": "SEKRET7", "n": 1}', '{"api_key": "***", "n": 1}'),
    "a JSON field inside a string": (
        r'"{\"client_secret\": \"SEKRET7\", \"n\": 1}"',
        r'"{\"client_secret\": \"***\", \"n\": 1}"',
    ),
    "an environment variable": ("AWS_SECRET_ACCESS_KEY=SEKRET7", "AWS_SECRET_ACCESS_KEY=***"),
    "a password in prose form": ("password: Hunter-2.", "password: ***."),
    "a value cut before its closing quote": ('token="SEKRET', 'token="***'),
    "a vendor's key on its own": (
        "Incorrect API key provided: sk-proj-abcdefghijklmnop1234.",
        "Incorrect API key provided: ***.",
    ),
    "a JSON Web Token": ("got eyJhbGciOiJI.eyJzdWIiOiIx.c2ln here", "got *** here"),
    "a password with a quote in it": (
        "OperationalError: postgresql://app:pa'SEKRET5@db.internal/shop",
        "OperationalError: postgresql://***@db.internal/shop",
    ),
    "a password with a < and an @ in it": (
        "amqp://app:a<b@c'SEKRET5@mq.internal/x",
        "amqp://***@mq.internal/x",
    ),
    "a password of digits and a slash": (
        "postgresql://app:2024/SEKRET5@db.internal/shop",
        "postgresql://***@db.internal/shop",
    ),
    "a password of more digits than a port": (
        "https://app:123456/SEKRET5@x.test/a",
        "https://***@x.test/a",
    ),
    "a password http.client took for a port": (
        "InvalidURL: nonnumeric port: 'SEKRET5@api.example'",
        "InvalidURL: nonnumeric port: '***'",
    ),
    "a password urllib took for a port": (
        "Port could not be cast to integer value as 'SEKRET5'",
        "Port could not be cast to integer value as '***'",
    ),
    "a password with a quote in it http.client took for a port": (
        "InvalidURL: nonnumeric port: 'it's SEKRET5@db.internal'",
        "InvalidURL: nonnumeric port: '***'",
    ),
    "a password with a quote in it urllib took for a port": (
        "Port could not be cast to integer value as \"it'SEKRET5\"",
        'Port could not be cast to integer value as "***"',
    ),
    "a password with a quote in it taken for a port, inside JSON": (
        r'''{"error": "Port could not be cast to integer value as \"it'SEKRET5\"", "n": 1}''',
        r'''{"error": "Port could not be cast to integer value as \"***\"", "n": 1}''',
    ),
    "a password taken for a port and cut before its closing quote": (
        "InvalidURL: nonnumeric port: 'it is SEKRET5",
        "InvalidURL: nonnumeric port: '***",
    ),
    "a password that starts with a quote http.client took for a port": (
        "InvalidURL: nonnumeric port: ''SEKRET99@db.internal'",
        "InvalidURL: nonnumeric port: '***'",
    ),
    "a password that is a quote, a space and more http.client took for a port": (
        "InvalidURL: nonnumeric port: '' SEKRET99@db.internal'",
        "InvalidURL: nonnumeric port: '***'",
    ),
    "a database's HTTP password of digits and a slash": (
        "clickhouse+http://app:2024/SEKRET5@db.internal/shop",
        "clickhouse+http://***@db.internal/shop",
    ),
    "a parameter after a space nobody escaped": (
        "control characters. '/data?q=New Delhi&appid=SEKRET' (found at least ' ')",
        "control characters. '/data?q=*** Delhi&appid=***' (found at least ' ')",
    ),
    "a key in the path http.client quotes": (
        f"control characters. '/v3/{'9aa3d95b' * 4}/a b' (found",
        "control characters. '/v3/***/a b' (found",
    ),
    "a Telegram path on its own": (
        f"httpcore request path='/bot1234567890:{'SEKRET_9' * 4}/getMe'",
        "httpcore request path='/bot***/getMe'",
    ),
    "a Telegram URL with no scheme": (
        f"api.telegram.org/bot1234567890:{'SEKRET_9' * 4}/getMe refused",
        "api.telegram.org/bot***/getMe refused",
    ),
    "a Telegram URL, percent-encoded": (
        f"next=https%3A%2F%2Fapi.telegram.org%2Fbot1234567890%3A{'SEKRET_9' * 4}%2FgetMe",
        "next=https%3A%2F%2Fapi.telegram.org%2Fbot***%2FgetMe",
    ),
    "a Slack webhook's path on its own": (
        "path='/services/T0ABCDEF12/B0ABCDEF12/SEKRET3'",
        "path='/services/***/***/***'",
    ),
    "a Slack webhook with no scheme": (
        "hooks.slack.com/services/T0ABCDEF12/B0ABCDEF12/SEKRET3 refused",
        "hooks.slack.com/services/***/***/*** refused",
    ),
    "a Discord webhook's path on its own": (
        f"'/api/webhooks/123456789012345678/{'SEKRET-9' * 8}'",
        "'/api/webhooks/***/***'",
    ),
    "a private key": (
        "x -----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY----- y",
        "x *** y",
    ),
}  # fmt: skip


@pytest.mark.parametrize(("text", "redacted"), LEAKS.values(), ids=LEAKS)
def test_a_secret_is_found_by_where_it_stands(text, redacted):
    """N6: only the user part and the query values of a URL were hidden, so a key anywhere else in an error (a Telegram token or a Slack webhook in the path, a token in the fragment, a Bearer header, a database password) reached the log, the model and the journal. Each is now replaced, and what surrounds it stays."""
    assert redact(text) == redacted


@pytest.mark.parametrize(
    "text",
    [
        "404 Not Found for url 'https://api.weather.example/data/2.5/weather'",
        "https://api.openai.example/v1/models/gpt-5.2-2025-12-11",
        "https://host.example/v1beta/models/gemini-3-flash:generateContent",
        "https://hub.example/meta-llama/Llama-3.3-70B-Instruct/resolve/main/config.json",
        "https://cdn.example/photos/IMG_20261226_123456789.jpg",
        "https://api.example/getUserProfileInformation/42",
        "http://localhost:8000/health",
        "http://[::1]:8000/@me/likes",
        "https://social.example/@asha/posts",
        "maximum context length is 8192 tokens; max_tokens: 4096",
        "Unexpected token < in JSON at position 0",
        "token: expected a string",
        "password: must be at least 8 characters",
        'password authentication failed for user "app"',
        "Bearer authentication required",
        'WWW-Authenticate: Bearer realm="api"',
        "the Basic plan has no refunds",
        "KeyError: 'token'",
        "Please write to asha@example.com by 10:30",
        "monkey: banana, keys=3, design: flat",
        "tests: pass=3 fail=2",
        "password=None, token=null; secret: undefined",
        "SG.config.value and re_compile_everything_in_this_module",
        "numpy r8_array_to_float_conversion_helper failed",
        "commit 0a1b2c3d0a1b2c3d0a1b2c3d0a1b2c3d0a1b2c3d, region us-east-1",
        "key-value pairs; xai-org/grok; figd_ and shpat_ are prefixes",
        '{"api_key": null, "token": "", "secret": false}',
        "connect(host='db', password='', token='None')",
        "connection failed: host=db password= dbname=shop",
        "got an unexpected signature=f(a, b)",
        "FileNotFoundError: '/repo/src/hooks/useAuth.ts'",
        "FileNotFoundError: '/repo/services/tasks/billing/run.py'",
        "https://x.test:8080/@me/likes and '/services/list'",
        '{"db":"redis://cache:6379","mail":"asha@example.com"}',
        "git clone git+https://git.example:8443/org/repo@v1.2 failed",
        "docker://registry.local:5000/team/app@sha256:abcd not found",
        "oci://registry.local:5000/charts/shop@1.2 not found",
        "InvalidURL: nonnumeric port: ''",
        """{"error": "nonnumeric port: ''", "n": 1}""",
    ],
)
def test_text_without_a_secret_stays_as_it_is(text):
    """A rule that hid ordinary text would take from the model what it needs to fix its call: a path, a model's name, a validation message."""
    assert redact(text) == text


@pytest.mark.parametrize("text", [text for text, _ in LEAKS.values()], ids=LEAKS)
def test_redacting_twice_changes_nothing_more(text):
    """A tool's error is redacted where it is made and again before it is stored."""
    assert redact(redact(text)) == redact(text)


HEX = "0a1b2c3d" * 8
MIXED = "Ab3dE6gH9jK2" * 6
# A key of each vendor, in its published form. Put together here, so that no scanner takes one for real.
VENDORS = {
    "Groq": "gsk_" + MIXED[:52],
    "xAI": "xai-" + MIXED,
    "Perplexity": "pplx-" + MIXED[:48],
    "Replicate": "r8_" + MIXED[:37],
    "ElevenLabs": "sk_" + HEX[:48],
    "Pinecone": "pcsk_" + MIXED[:60],
    "Tavily": "tvly-" + "dev-" + MIXED[:32],
    "LangSmith": "lsv2_pt_" + HEX[:32] + "_" + HEX[:10],
    "Databricks": "dapi" + HEX[:32],
    "GitLab runner": "glrt-" + MIXED[:20],
    "PyPI": "pypi-" + MIXED + MIXED,
    "Docker Hub": "dckr_pat_" + MIXED[:27],
    "Google OAuth token": "ya29." + MIXED,
    "Google OAuth secret": "GOCSPX-" + MIXED[:28],
    "DigitalOcean": "dop_v1_" + HEX,
    "Vault": "hvs." + MIXED,
    "Supabase": "sbp_" + HEX[:40],
    "SendGrid": "SG." + MIXED[:22] + "." + MIXED[:43],
    "Mailgun": "key-" + HEX[:32],
    "Mailchimp": HEX[:32] + "-us21",
    "Resend": "re_" + MIXED[:8] + "_" + MIXED[:24],
    "Shopify": "shpat_" + HEX[:32],
    "Square": "sq0atp-" + MIXED[:22],
    "Linear": "lin_api_" + MIXED[:40],
    "Notion": "ntn_" + MIXED[:46],
    "Figma": "figd_" + MIXED[:40],
    "Grafana": "glsa_" + MIXED[:32] + "_" + HEX[:8],
    "New Relic": "NRAK-" + MIXED[:27].upper(),
    "Postman": "PMAK-" + HEX[:24] + "-" + HEX[:34],
    "Sentry": "sntrys_" + MIXED,
}


@pytest.mark.parametrize("key", VENDORS.values(), ids=VENDORS)
def test_a_vendors_key_is_known_by_its_prefix(key):
    """SEC-22: a key nobody registered, quoted by a server in the middle of a sentence. Groq's own was not known, and Groq is in meshloop's examples."""
    assert redact(f"401: the key {key} was refused") == "401: the key *** was refused"
    assert redact(f'{{"k":"{key}"}}') == '{"k":"***"}'


def test_a_key_that_an_error_quotes_is_found_without_a_prefix():
    """ "Invalid API Key provided: abcd1234efgh": many vendors' keys have no prefix, and the sentence says what it is."""
    said = redact("Invalid API Key provided: abcd1234efgh5678ijkl. See the docs")
    assert said == "Invalid API Key provided: ***. See the docs"
    for harmless in ("no API key provided: sign in first", "api key provided: none"):
        assert redact(harmless) == harmless


def test_random_keys_in_a_path_are_recognised():
    """The rule for a path segment is a guess, so it is measured: of 2,000 random base64url keys of 32 characters, at most 1 in 200 may pass for a name. Seeded, so it never flickers."""
    rng = random.Random(20261226)
    alphabet = string.ascii_letters + string.digits + "-_"
    keys = ["".join(rng.choices(alphabet, k=32)) for _ in range(2_000)]
    missed = [key for key in keys if key in redact(f"https://x.test/s/{key}/run")]
    assert len(missed) <= 10, missed


def test_what_follows_a_setting_without_a_value_is_still_read():
    """ "password= token=SEKRET": the empty password must not take the next setting for its value, nor hide it from the rules."""
    assert redact("password= token=SEKRET") == "password= token=***"


@pytest.mark.proof(LINEAR)
@pytest.mark.parametrize(
    "unit",
    [
        "deadbeef", "a://", "https://u:", "eyJabcdefgh", "eyJ-", "password", 'password="', "password=",
        "Authorization: ", "Bearer ", "-----BEGIN PRIVATE KEY-----", "url: /", "token' ", "sk-", "/", "@",
        "https://x/a:b", "=", "\\", '\\"', "cookie:", "a.b", "digest ", "session", "://x?",
        "a:", ":", "Aaa", "0a", "a:b@", "%3a", "x://a:'", "x://a:'@", "&a=", "?", "/services/TA/BA/",
        "bot1", "bot123456:", "Invalid port: '", "control characters. '/", "password= a",
        ".", ")", "!)", "nonnumeric port: '\"", "nonnumeric port: ''",
        "SG.", "SG.aaaaaaaaaaaaaaaaaaaa.", "ya29.", "key-", "re_a", "pypi-", "gl", "api key provided",
    ],
)  # fmt: skip
@pytest.mark.parametrize(
    "before",
    ["", "https://h/", "db://u:", "password="],
    ids=["text", "a path", "a password", "a setting"],
)
def test_the_time_grows_with_the_length_of_the_text(before, unit):
    """The rules run on the event loop over text a stranger may have written, so a pattern that scans to the end of the text from every place it could start would stall every run. The path of a URL is one long piece of such text: a redirect to "https://evil.example/a:a:a:..." once held every run in the process for minutes. The length grows step by step, so that a slow rule fails here and does not hang. The text ends in punctuation and then a letter: a scan that looks for either at the very end finds it only after the whole run."""
    for length in (3_000, 30_000, 300_000):
        text = before + unit * (length // len(unit)) + "!a"
        began = time.process_time()  # not the wall clock: another process's load is no slow rule
        redact(text)
        took = time.process_time() - began
        limit = max(0.3, length / 100_000)
        assert took < limit, f"{took:.2f} s for {length:,} characters of {before!r} and {unit!r}"


def test_a_secret_goes_before_the_text_is_cut():
    """An error is cut to 2,000 characters. Cut first, a token that stands across that point would lose its end, and with it the shape that gives it away."""
    token = "123456789:" + "S" * 35
    shown = _exception_text(ValueError("x" * 1_980 + " " + token))
    assert shown.endswith("x ***")
    assert "SSS" not in shown


CUT_HERE = {
    "a database URL": "postgresql://app:SEKRETSEKRET99@db.internal/shop",
    "a Bearer header": "Authorization: Bearer SEKRETSEKRET99",
    "a setting": "password=SEKRETSEKRET99",
    "a quoted setting": "password='SEKRET SEKRET99'",
    "a Telegram bot's token": f"123456789:{'SEKRET_9' * 4}",
    "a private key": "-----BEGIN PRIVATE KEY-----\nSEKRET\nSEKRET\n-----END PRIVATE KEY-----",
    "a password taken for a port": "nonnumeric port: 'it's SEKRET99@db.internal'",
    "several words taken for a port": "nonnumeric port: 'it's SEKRET SEKRET SEKRET99@db.internal'",
    "several words after a quote": "Invalid port: ''SEKRET SEKRET SEKRET99@db.internal'",
    "a setting in escaped JSON": r"{\"password\": \"SEKRET SEKRET SEKRET99\"}",
    "a setting with a backslash in it": r'"password": "SEKRET SEKRET\\SEKRET SEKRET99"',
}


@pytest.mark.proof(SEARCH_END)
@pytest.mark.parametrize("secret", CUT_HERE.values(), ids=CUT_HERE)
def test_no_part_of_a_secret_at_the_search_limit_is_shown(secret):
    """Only the start of a very long text is searched. Wherever that limit falls in a secret, neither its start (whose shape needs the end) nor its end (whose shape needs the start) may be shown. The URL before it shrinks to a few characters, so what stands at the limit comes into view."""
    before = f"https://h.test/p?blob={'b' * 5_000} failed "
    for inside in range(len(secret) + 1):
        shown = redact_start(f"{before}{secret} after", len(before) + inside)
        assert shown.startswith("https://h.test/p?blob=*** failed"), (inside, shown)
        assert not any(part in shown for part in ("SEK", "KRET", "T99", "_9")), (inside, shown)


@pytest.mark.proof(SEARCH_END)
def test_no_part_of_a_registered_secret_at_the_search_limit_is_shown():
    """A registered value may hold spaces, so dropping the last word alone would leave its first words."""
    with_spaces = "correct horse battery staple"
    before = f"https://h.test/p?blob={'b' * 5_000} failed "
    registry = SecretRegistry()
    registry.add("PHRASE", with_spaces)
    try:
        for inside in range(5, len(with_spaces) + 1):
            shown = redact_start(f"{before}{with_spaces} after", len(before) + inside)
            assert "corr" not in shown and "staple" not in shown, (inside, shown)
    finally:
        registry.clear()


def test_only_the_line_at_the_search_limit_is_hidden_for_a_port_error_in_it():
    """What stands after a password that was taken for a port cannot be told from the password when its closing quote may lie past the limit. A port error on an earlier line is complete, and what follows it stays."""
    earlier = "nonnumeric port: 'SEKRET@db' (try 1)\ntry 2 failed\n"
    text = f"{earlier}nonnumeric port: 'SEKRET horse' and more"
    shown = redact_start(text + " text", len(text))
    assert shown == (
        "nonnumeric port: '***' (try 1)\ntry 2 failed\nnonnumeric port:"
        "\n[cut: the rest was not searched for secrets]"
    )


@pytest.mark.proof(LINEAR)
def test_many_port_errors_before_the_search_limit_take_no_longer():
    """Hiding up to the limit must not start again at each port error: 200,000 characters of them once took eight seconds in a trial of this rule."""
    for length in (3_000, 30_000, 300_000):
        for end in ("\nend", " end"):
            text = "nonnumeric port: 'x" * (length // 19) + end
            began = time.process_time()
            redact_start(text + " after", len(text))
            assert time.process_time() - began < max(0.3, length / 100_000), (length, end)


@pytest.mark.parametrize("end", ["", "\nnext line", "\r\nnext line"])
@pytest.mark.parametrize("quote", ["'", '"'])
def test_a_quoted_setting_that_ends_in_a_backslash_is_hidden(quote, end):
    """A shell's line continuation, or a text that someone else cut inside an escape. The value ran on to a backslash that escaped nothing, so the rule found no end and hid none of it."""
    shown = redact(f"password={quote}SEKRET horse\\{end}")
    assert "SEKRET" not in shown and "horse" not in shown
    assert shown.startswith(f"password={quote}***") and shown.endswith(end.lstrip("\r"))


def test_a_long_text_without_spaces_keeps_its_start():
    """Compact JSON or a dump may be one word from start to end. Only its last 4,096 characters are dropped, not the whole message."""
    shown = redact_start("x" * 70_000, 65_536)
    assert shown == "x" * (65_536 - 4_096) + "\n[cut: the rest was not searched for secrets]"
    assert redact_start("x" * 70_000, 70_000) == "x" * 70_000


@tool
def query() -> str:
    """Query the shop's database."""
    padding = "row\n" * 4_989
    raise ToolFailure(
        "exception", padding + "postgresql://app:SEKRETSEKRET99@db.internal/shop" + padding
    )


@pytest.mark.proof(URL_SECRET)
@pytest.mark.asyncio
async def test_a_secret_in_a_long_failure_goes_before_the_output_cap_cuts_it():
    """A ToolFailure keeps up to max_output_chars. Cut first, "postgresql://app:SEKRETSE" has lost its "@", so nothing says that it holds a password."""
    outcome = await Toolbox([query]).run(
        call("query"), ToolContext(run_id="r", call_id="c", turn=1, idempotency_key="k")
    )
    assert len(outcome.output) > 20_000 and "[truncated: showing 20000 of" in outcome.output
    assert "postgresql://***@db.inter" in outcome.output
    assert "SEK" not in outcome.output


@pytest.mark.proof(URL_SECRET)
@pytest.mark.asyncio
async def test_a_secret_past_the_first_million_characters_is_not_stored():
    """The tool runner searches at least the first million characters of a failure, and more for a tool that may return more: here a password stands across that point, and a key after it."""

    @tool(max_output_chars=2_000_000)
    def dump() -> str:
        """Dump."""
        secrets = "password=SEKRETSEKRET99 row\nhttps://x.test/?key=SEKRET"
        raise ToolFailure("exception", "x\n" * 499_993 + secrets)

    llm = FakeLLM(calls(call("dump")), reply("It failed."))
    async with asyncio.timeout(30):
        result = await Agent("fake", provider=llm, tools=[dump]).arun("Dump it")
    [finished] = [event for event in result.events if isinstance(event, ToolFinished)]
    assert finished.output.endswith("x\npassword=*** row\nhttps://x.test/?key=***")
    assert "SEKRET" not in render(llm.requests[-1]).decode()


@pytest.mark.proof(SEARCH_END)
@pytest.mark.parametrize("raised", ["an exception", "a ToolFailure"])
@pytest.mark.asyncio
async def test_a_secret_at_the_search_limit_is_not_stored(raised, caplog):
    """End to end: a URL as long as the searched part shrinks to a few characters, which moves the database URL at the limit into what is kept. Its "@" lies past the limit, so nothing says that it holds a password."""
    limit = 65_536 if raised == "an exception" else 1_000_000
    url = "https://h.test/p?blob="
    password = "postgresql://app:SEKRETSEKRET99@db.internal/shop"
    text = f"{url}{'b' * (limit - len(url) - 25)} {password} after"

    @tool
    def fetch() -> str:
        """Fetch."""
        raise RuntimeError(text) if raised == "an exception" else ToolFailure("exception", text)

    llm = FakeLLM(calls(call("fetch")), reply("It failed."))
    async with asyncio.timeout(30):
        result = await Agent("fake", provider=llm, tools=[fetch]).arun("Fetch it")
    [finished] = [event for event in result.events if isinstance(event, ToolFinished)]
    assert finished.output.endswith("?blob=***\n[cut: the rest was not searched for secrets]")
    assert "SEK" not in render(llm.requests[-1]).decode() + caplog.text


@pytest.mark.asyncio
async def test_a_secret_in_the_kind_of_a_failure_is_hidden_too(caplog):
    """A tool that passes its error's text as the kind gets a warning that quotes it."""

    @tool
    def fetch() -> str:
        """Fetch."""
        raise ToolFailure("404 for https://x.test/?key=SEKRET", "not found")  # type: ignore[arg-type]

    outcome = await Toolbox([fetch]).run(
        call("fetch"), ToolContext(run_id="r", call_id="c", turn=1, idempotency_key="k")
    )
    assert outcome.output == "Error (exception): 404 for https://x.test/?key=***: not found"
    assert "with kind" in caplog.text and "SEKRET" not in caplog.text


@pytest.mark.proof(URL_SECRET)
@pytest.mark.asyncio
async def test_the_agent_redacts_the_errors_of_any_toolbox():
    """``Agent`` takes a Toolbox of the app's own, whose ``run`` may describe a failure itself, with none of the runner's redaction. The agent redacts every error once more before it stores it."""

    class RemoteToolbox(Toolbox):
        async def run(self, call, ctx):
            text = "404 for https://x.test/?key=SEKRET"
            return ToolOutcome(output=text, error="exception", duration_ms=1.0)

    llm = FakeLLM(calls(call("query")), reply("It failed."))
    async with asyncio.timeout(10):
        result = await Agent("fake", provider=llm, tools=RemoteToolbox([query])).arun("Ask it")
    [finished] = [event for event in result.events if isinstance(event, ToolFinished)]
    assert finished.output == "404 for https://x.test/?key=***"
    assert "SEKRET" not in render(llm.requests[-1]).decode()


def as_http_client_says(path: str) -> str:
    """The error of the standard library for a path with a space in it, a common slip. It
    checks the path before it connects, so nothing is sent."""
    with pytest.raises(http.client.InvalidURL) as raised:
        http.client.HTTPSConnection("unused.example").putrequest("GET", path)
    return str(raised.value)


NOWHERE = {name: LEAKS[name][0] for name in (
    "a Telegram bot's token", "a Slack webhook", "a token in a fragment", "a sign-in code in a fragment",
    "a fragment that is only a token", "a Bearer header",
    "a database URL", "a database connection string",
)}  # fmt: skip
NOWHERE["a Telegram path http.client quotes"] = as_http_client_says(
    f"/bot1234567890:{'SEKRET_9' * 4}/sendMessage?chat_id=1&text=hi there"
)
NOWHERE["a Slack path http.client quotes"] = as_http_client_says(
    "/services/T0ABCDEF12/B0ABCDEF12/SEKRET3?x=a b"
)


@pytest.mark.proof(URL_SECRET)
@pytest.mark.parametrize(
    "raised", [RuntimeError, partial(ToolFailure, "not_found")], ids=["raised", "ToolFailure"]
)
@pytest.mark.parametrize("error", NOWHERE.values(), ids=NOWHERE)
@pytest.mark.asyncio
async def test_a_secret_in_a_tools_error_reaches_no_reader(error, raised, tmp_path, caplog):
    """N6, end to end: a tool raises an error, or its own ToolFailure, that quotes a secret outside a URL's query. Neither the process log (at DEBUG, traceback included), nor the next request, nor the journal's files hold it."""
    caplog.set_level(logging.DEBUG, logger="meshloop")

    @tool
    def notify() -> str:
        """Notify the team."""
        raise raised(error)

    llm = FakeLLM(calls(call("notify")), reply("It failed."))
    agent = Agent("fake", provider=llm, tools=[notify], journal=JsonlJournal(tmp_path))
    async with asyncio.timeout(10):
        await agent.arun("Notify the team", run_id="r")
    stored = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "***" in stored
    for where, text in {
        "the log": caplog.text,
        "the model": render(llm.requests[-1]).decode(),
        "the journal": stored,
    }.items():
        assert "SEKRET" not in text, f"{where} shows it"
    assert json.loads(stored.splitlines()[-1])["event"]["stop_reason"] == "answer"
