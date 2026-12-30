"""What a check's verdict makes of a call's outcome (``Tool.verify``, ``meshloop.verify``).

A side effect whose tool has a check is asked about twice at most: right after its tool ended,
and, when a crash or a timeout cut it off, before a person is asked. These functions decide what
the log gets; ``agent.py`` asks the check and writes.

The rule behind all of it: the model may do a thing again only when nothing says it happened. So
where the tool and the check disagree, the one that says "it happened" is believed, or a person
is asked.

==================  ==============================  ===========================================
the tool            the check says                  the call's result
==================  ==============================  ===========================================
returned            happened, still_unknown         the tool's, with the verdict
returned            did_not_happen                  none: a person is asked, since they disagree
failed              happened                        the check's: the model must not do it again
failed              did_not_happen, still_unknown   the tool's error, with the verdict
was cut off         happened, did_not_happen        the check's
was cut off         still_unknown                   none: a person is asked
==================  ==============================  ===========================================
"""

from __future__ import annotations

import dataclasses
from typing import TypeVar

from .events import ToolFinished, ToolOutputStored
from .tools import ToolOutcome, cap
from .types import clean_text
from .verify import Verdict

_Result = TypeVar("_Result", ToolFinished, ToolOutputStored)

NOTE_CHARS = 500  # of a check's note, or of a tool's output quoted in a question to a person
# Failures of a call whose tool never ran: there is nothing to look for in the outside world.
_NEVER_RAN = frozenset({"bad_arguments", "unknown_tool"})


@dataclasses.dataclass(frozen=True, slots=True)
class Checked:
    """A call's outcome once its check has answered. ``verified``: the check gave the output,
    not the tool."""

    outcome: ToolOutcome
    verdict: Verdict
    verified: bool = False

    def stamp(self, event: _Result, said: str | None) -> _Result:
        """``event`` with the verdict in it. ``said``: the check's words as the log may hold
        them (after the hooks), or None where they are the result itself or a hook failed."""
        update = {
            "verdict": self.verdict.kind,
            "verdict_note": None if said is None else cap(clean_text(said), NOTE_CHARS),
            "verified": self.verified,
        }
        return event.model_copy(update=update)


def worth_checking(outcome: ToolOutcome) -> bool:
    """Whether the tool of a call that ended may have acted, so its check has a question to
    answer. A call with an unknown outcome is asked about later, as one that was cut off."""
    return not outcome.unknown and outcome.error not in _NEVER_RAN


def after_run(outcome: ToolOutcome, verdict: Verdict, max_chars: int) -> Checked | None:
    """The outcome of a call whose tool ended, or None when the tool says it succeeded and the
    check says that nothing happened: then nobody knows. A tool that stopped the run is not
    contradicted by that ("no card on file, so nothing was charged"), and its run ends: the
    verdict is stored beside the reason."""
    if outcome.error is None:
        disputed = verdict.kind == "did_not_happen" and outcome.stop is None
        return None if disputed else Checked(outcome, verdict)
    if verdict.kind != "happened":
        return Checked(outcome, verdict)
    text = cap(clean_text(verdict.text or ""), max_chars)
    happened = dataclasses.replace(outcome, output=text, error=None, full_output=None)
    return Checked(happened, verdict, verified=True)


def after_cut_off(verdict: Verdict, max_chars: int) -> Checked | None:
    """The outcome of a call that was cut off, or None when the check cannot tell it."""
    if verdict.kind == "still_unknown":
        return None
    failed = verdict.kind == "did_not_happen"
    text = clean_text(verdict.text or "")
    outcome = ToolOutcome(
        output=cap(f"Error (did_not_happen): {text}" if failed else text, max_chars),
        error="did_not_happen" if failed else None,
        duration_ms=0.0,  # nobody knows how long the call took
    )
    return Checked(outcome, verdict, verified=True)


def disagreement(found: str | None, said: str | None) -> str:
    """What a person reads when a tool returned and its check says that nothing happened.
    ``found``: the check's reason, and ``said``: the tool's output, each as the log may hold it
    (after the hooks), or None when a hook failed."""
    note = "the tool returned, but its check says that it did not happen"
    if found is not None:
        note += f": {found}"
    if said is not None:
        note += f". The tool had returned: {said}"
    return cap(clean_text(note), 2 * NOTE_CHARS)


def could_not_tell(said: str | None) -> str:
    """What a person reads when a check was asked first and could not tell. ``said``: its
    note as the log may hold it (after the hooks), if there is one."""
    why = f": {said}" if said else ""
    return cap(clean_text(f"the tool's check could not tell{why}"), NOTE_CHARS)
