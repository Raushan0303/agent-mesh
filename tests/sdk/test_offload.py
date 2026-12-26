"""The offload pager (meshloop.context, ADR 0009 section 2.12): handles, previews, pages and
the read_result tool's schema.

How to read this file: a stored tool result is kept whole in the log; the model reads a
preview of it, and reads more through ``read_result`` one page at a time. Each section pins
one piece to its definition: the handle to its hash (section 1), the preview to its exact
text for long and short results (section 2), a page to its slice for every offset (section
3), and the schema to its frozen bytes (section 4). Wiring them into the agent is the
train's part (the ``tool_output_stored`` record, the built-in tool), tested where it lands.
"""

import hashlib
import inspect
import json
import random
import re

import pytest

from meshloop.context import READ_RESULT, READ_RESULT_SCHEMA, handle_for, page, preview
from meshloop.prompt import build_request, render
from meshloop.types import UserMessage

# ---------------------------------------------------------------------------------------------
# 1. The handle
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("run_id", "call_id"),
    [
        ("post-1", "c1"),
        ("r", "call_fake_1"),
        ("ünïcode-run", "日本語の呼び出し"),
        ("", ""),
        ("with space", "tab\there"),
        ("r", "toolu_01WnGFCXmnYf3wcqu1Sqnjdg"),
    ],
)
def test_the_handle_is_twelve_hex_digits_of_the_sha256_of_both_ids(run_id, call_id):
    """``"r-"`` and the first 12 hex digits of the SHA-256 of the run id, a NUL and the
    call id, as UTF-8 (ADR 0009 section 2.12)."""
    digest = hashlib.sha256(f"{run_id}\0{call_id}".encode()).hexdigest()
    assert handle_for(run_id, call_id) == "r-" + digest[:12]
    assert re.fullmatch(r"r-[0-9a-f]{12}", handle_for(run_id, call_id))


def test_the_handle_never_changes():
    """The handle comes from ids the log already holds, never from chance, so a resumed run,
    in another process or another release, looks up the same stored output. These values are
    pinned: a change to the formula would strand the outputs of every run in flight."""
    assert handle_for("post-1", "c1") == "r-288ac25d532d"
    assert handle_for("post-1", "c1") == "r-" + hashlib.sha256(b"post-1\0c1").hexdigest()[:12]
    assert handle_for("r", "c1") == "r-f78f9517f2f2"
    assert handle_for("r", "call_fake_1") == "r-f45709169407"
    assert [handle_for("r", "c1") for _ in range(3)] == ["r-f78f9517f2f2"] * 3


def test_each_call_of_a_run_gets_its_own_handle():
    """Call ids are unique within a run, so their handles are too (short of a 48-bit hash
    collision), and a stored output is only ever looked up in its own run."""
    handles = {handle_for("post-1", f"call_{n}") for n in range(10_000)}
    assert len(handles) == 10_000
    assert handle_for("post-1", "c1") != handle_for("post-2", "c1")


def test_an_id_that_utf8_cannot_encode_still_gets_a_handle():
    """A lone surrogate never reaches the log (the SDK escapes it where text enters), but if
    one slipped through, making a handle must not crash the run."""
    expected = hashlib.sha256("r\0\ud800".encode("utf-8", "surrogatepass")).hexdigest()[:12]
    assert handle_for("r", "\ud800") == "r-" + expected


# ---------------------------------------------------------------------------------------------
# 2. The preview
# ---------------------------------------------------------------------------------------------

HANDLE = "r-0123456789ab"


def line(length: str, handle: str = HANDLE) -> str:
    return (
        f"[stored as {handle}: {length} characters. "
        f'Read more: read_result("{handle}", offset=1500)]'
    )


def test_a_long_result_shows_its_start_its_end_and_the_handle_line():
    """The ADR's own example (Appendix A, M37), byte for byte."""
    text = "a" * 3000
    assert preview(text, HANDLE) == (
        "a" * 1500 + "\n[...]\n" + "a" * 500 + "\n"
        "[stored as r-0123456789ab: 3,000 characters. Read more: "
        'read_result("r-0123456789ab", offset=1500)]'
    )


def test_the_start_is_the_first_1500_characters_and_the_end_the_last_500():
    """With text whose characters differ, the cut points are visible: the first 1,500, then
    ``[...]`` for what is left out, then the last 500."""
    text = "".join(chr(65 + n % 26) for n in range(200_000))
    shown = preview(text, HANDLE)
    assert shown == text[:1500] + "\n[...]\n" + text[-500:] + "\n" + line("200,000")
    assert shown.startswith(text[:1500] + "\n[...]\n")


@pytest.mark.parametrize(
    ("text", "length"),
    [
        pytest.param("x" * 1_234_567, "1,234,567", id="thousands"),
        pytest.param("🙂" * 2_001, "2,001", id="characters, not bytes"),
        pytest.param("e\u0301" * 1_500, "3,000", id="code points, not letters"),
    ],
)
def test_the_line_counts_characters_with_thousands_separators(text, length):
    """``{length:,}``: Python characters (code points), with commas whatever the locale. A
    page offset counts the same characters, so the count and the offsets agree."""
    assert preview(text, HANDLE).endswith("\n" + line(length))


@pytest.mark.parametrize("length", [0, 1, 7, 150, 499, 500, 1_499, 1_500, 1_501, 1_998, 1_999])
def test_below_2000_characters_the_preview_is_still_the_adr_s_formula(length):
    """A tool with a small ``max_output_chars`` can store a short result. ADR 0009 gives one
    formula for every length, so it applies here too, although its first 1,500 and last
    500 characters overlap and show some characters twice. A shorter form would need an
    amendment of the ADR first (an open question there)."""
    text = "".join(chr(0x4E00 + n) for n in range(length))  # no character repeats
    adr = text[:1500] + "\n[...]\n" + text[-500:] + "\n" + line(f"{length:,}")
    assert preview(text, HANDLE) == adr
    if length:  # the last character of the start is in the end too: shown twice
        assert preview(text, HANDLE).count(text[min(1_499, length - 1)]) == 2


@pytest.mark.parametrize("length", [2_000, 2_001, 2_002, 2_500, 3_000])
def test_from_2000_characters_the_preview_is_the_adr_s_formula(length):
    """ADR 0009's formula, byte for byte, wherever it shows no character twice: at exactly
    2,000 characters its two parts meet, and every character is shown once."""
    text = "".join(chr(0x4E00 + n) for n in range(length))
    adr = text[:1500] + "\n[...]\n" + text[-500:] + "\n" + line(f"{length:,}")
    assert preview(text, HANDLE) == adr
    assert sorted(set(preview(text, HANDLE)) & set(text)) == sorted(set(text[:1500] + text[-500:]))


def test_2001_characters_leave_out_exactly_one():
    text = "".join(chr(0x4E00 + n) for n in range(2_001))
    shown = preview(text, HANDLE)
    assert shown == text[:1500] + "\n[...]\n" + text[1501:] + "\n" + line("2,001")
    assert text[1500] not in shown


@pytest.mark.proof(
    "the preview of a stored tool result is at most 2,500 characters, however long the result"
)
def test_a_preview_of_a_huge_result_stays_small():
    """The request cost behind the offload claim: a 200,000-character result costs each
    request at most 2,500 characters of preview, with a real handle."""
    text = "".join(chr(65 + n % 26) for n in range(200_000))
    assert len(preview(text, handle_for("post-1", "c1"))) <= 2_500
    assert len(preview("y" * 10**6, handle_for("post-1", "c1"))) <= 2_500


def test_the_line_names_the_tool_and_where_to_read_from():
    shown = preview("z" * 5_000, HANDLE)
    assert f'{READ_RESULT}("{HANDLE}", offset=1500)' in shown.splitlines()[-1]
    assert shown.count(HANDLE) == 2


# ---------------------------------------------------------------------------------------------
# 3. Pages
# ---------------------------------------------------------------------------------------------

MIXED = "ab😀ç\u0301日本\ud800" + "x" * 30 + '\U0010ffff\n\t"\\' + "end"


@pytest.mark.parametrize("limit", [1, 2, 7, 8_000])
def test_a_page_is_exactly_the_slice_for_every_offset_past_the_end_too(limit):
    """``page(text, offset, limit)`` is exactly ``text[offset:offset + limit]``, for every
    offset from 0 to beyond the end, with emoji, combining marks, CJK and a lone surrogate
    in the text."""
    for offset in range(len(MIXED) + 5):
        assert page(MIXED, offset, limit) == MIXED[offset : offset + limit]
    assert page(MIXED, len(MIXED), limit) == ""
    assert page(MIXED, len(MIXED) + 10**9, limit) == ""


def test_a_page_is_8000_characters_by_default():
    text = "".join(chr(65 + n % 26) for n in range(20_000))
    assert page(text) == text[:8_000]
    assert page(text, 12_000) == text[12_000:20_000]
    assert inspect.signature(page).parameters["limit"].default == 8_000
    assert READ_RESULT_SCHEMA.parameters["properties"]["limit"]["maximum"] == 8_000


def random_text(rng: random.Random, size: int) -> str:
    pool = ["a", "Z", " ", "\n", "é", "\u0301", "日", "😀", "\ud800", "\udfff", "\U0010ffff"]
    return "".join(rng.choices(pool, k=size))


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.proof("the pages of a stored tool result join to the original text exactly")
def test_the_pages_join_to_the_original_text(seed):
    """Reading a stored result from offset 0, a page at a time, gives back every character
    in order, with nothing lost or doubled at a page boundary, whatever the page size and
    whatever the text (lone surrogates included)."""
    rng = random.Random(seed)
    text = random_text(rng, rng.randint(0, 30_000))
    limit = rng.choice([1, 3, 1_500, 7_999, 8_000])
    pages = [page(text, offset, limit) for offset in range(0, len(text), limit)]
    assert "".join(pages) == text
    assert all(len(p) == limit for p in pages[:-1])


def test_the_pages_of_a_200000_character_result_join_to_it():
    """ADR 0009 Appendix A (M37): the pages from 0 in steps of 8,000 are the result."""
    text = "".join(chr(65 + n % 26) for n in range(200_000))
    assert "".join(page(text, offset) for offset in range(0, len(text), 8000)) == text


@pytest.mark.parametrize(("offset", "limit"), [(-1, 10), (-8000, 8000), (0, 0), (5, -1)])
def test_a_negative_offset_or_a_limit_below_one_is_refused(offset, limit):
    """Python would read a negative offset from the end, and hand the model the wrong part
    of the result. The schema already asks for an offset of 0 or more and a limit of 1 or
    more; the pager refuses the rest rather than guess."""
    with pytest.raises(ValueError):
        page("abc", offset, limit)


@pytest.mark.parametrize(
    ("offset", "limit"),
    [(True, 2), (False, 2), (0, True), (1.0, 2), ("1", 2), (None, 2), (0, 2.0), (0, None)],
    ids=repr,
)
def test_an_offset_or_limit_that_is_not_an_int_is_refused(offset, limit):
    """``True`` is an int to Python, so ``text[True:3]`` would quietly read from 1; a float
    or a string would fail deep in the slice. The pager refuses them by name."""
    with pytest.raises(TypeError, match=r"offset|limit"):
        page("abcdef", offset, limit)


# ---------------------------------------------------------------------------------------------
# 4. The read_result schema
# ---------------------------------------------------------------------------------------------

# ADR 0009 section 2.12, as the model receives it: keys in the order they are sent.
SCHEMA_JSON = (
    '{"name":"read_result",'
    '"description":"Read more of a long tool result that was stored instead of shown in full. '
    'Give the handle from its [stored as ...] line, and the offset to start at.",'
    '"parameters":{"type":"object",'
    '"properties":{"handle":{"type":"string"},'
    '"offset":{"type":"integer","minimum":0},'
    '"limit":{"type":"integer","minimum":1,"maximum":8000}},'
    '"required":["handle"],"additionalProperties":false}}'
)


@pytest.mark.proof("the read_result tool schema renders byte for byte as ADR 0009 fixes it")
def test_the_read_result_schema_is_byte_identical_to_the_adr():
    """The model reads this schema in every request of a run that offloads, so its bytes
    are frozen (ADR 0009 R-7): one changed byte, or a key in another order, would break the
    prompt cache and the reasoning bound to it for every run in flight."""
    sent = json.dumps(
        READ_RESULT_SCHEMA.model_dump(mode="json"), separators=(",", ":"), ensure_ascii=False
    )
    assert sent == SCHEMA_JSON
    assert READ_RESULT == READ_RESULT_SCHEMA.name == "read_result"


def test_the_schema_is_one_frozen_line_of_every_request_that_holds_it():
    request = build_request(
        model="fake", system="s", tools=[READ_RESULT_SCHEMA], messages=[UserMessage(content="go")]
    )
    assert render(request).splitlines()[1] == SCHEMA_JSON.encode()


def test_the_schema_matches_the_adr_appendix():
    """The shapes test's own form (ADR 0009 Appendix A, M37), which compares values."""
    assert READ_RESULT_SCHEMA.model_dump(mode="json") == {
        "name": "read_result",
        "description": (
            "Read more of a long tool result that was stored instead of shown in full. "
            "Give the handle from its [stored as ...] line, and the offset to start at."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "handle": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8000},
            },
            "required": ["handle"],
            "additionalProperties": False,
        },
    }
