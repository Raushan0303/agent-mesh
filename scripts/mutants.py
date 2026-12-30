"""Plant small bugs ("mutants") under the SDK's headline claims, and check that their proof tests
catch every one.

A proof test that still passes with a bug planted in the code it proves is weak: the claim reads
"holds" whether or not the code keeps it. So each headline claim of PROOFS.md has 2 to 5 mutants
below, each one exact replacement of a few characters in one source file: swap two steps, drop a
check, count one thing too few. For each mutant this script copies the repository to a
temporary folder, plants the mutant there, and runs the proof tests of the mutant's claim. A
mutant is **killed** when a test fails (or the run times out: a bug that makes a run hang is
caught too), and **survives** when every test passes. The working tree is never changed.

    python scripts/mutants.py                 # run every mutant, and record the outcomes
    python scripts/mutants.py --check         # run them; record nothing; exit 1 unless every
                                              # one was killed and the record already says so
    python scripts/mutants.py --claim budget  # only the mutants of claims that contain "budget"
    python scripts/mutants.py --list          # list the mutants and exit
    python scripts/mutants.py --json out.json # also write the outcomes, with test output, as JSON

The outcome of each mutant, killed or survived, is recorded in ``scripts/mutant-outcomes.json``
(a run of some mutants records those and keeps the rest), with the mutant's fingerprint: a hash
of its claim, file, old and new text. An outcome whose fingerprint no longer matches was found
for another mutant, so it counts as never run: an edited mutant reads "holds (weak)" until it
is run again, and ``tests/sdk/test_mutants.py`` fails on every push meanwhile. PROOFS.md is written from that record
by ``scripts/proofs.py``: each claim's "Mutants" cell reads "killed k/n", and a claim with a
mutant that survived, or was never run, reads "holds (weak)". Nobody edits the record by hand.

Exit status 0 when every mutant was killed, 1 when one survived or could not run (its text is no
longer in its file exactly once, its claim has no proof test, or the claim's tests fail before
any mutant is planted). A survivor means a weak test: strengthen the test until it dies, never
delete the mutant. CI runs ``--check`` nightly and on demand (the ``mutants`` workflow), not on
every push, since it runs the proof tests once per mutant.

Which claims have mutants: every claim of DESIGN.md's "Guarantees and their proofs" table (the
headline claims) has 2 to 5, unless ``UNPLANTED`` below says why none can tell its tests apart
(a claim about documents, a third-party server, or a measured number). Other claims of the sheet
may have them too.

``tests/sdk/test_mutants.py`` runs on every push and checks that each mutant still applies (its
text is in its file exactly once, and the claim it names is a proof claim), that each has a
recorded outcome, and that every headline claim has its mutants or its reason. So a change that
moves the code a mutant targets fails at once, and the mutant is updated with it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = ROOT / "scripts" / "mutant-outcomes.json"  # mutant id -> its outcome and fingerprint
SUITES = ("tests/sdk", "tests/conformance", "tests/chaos")
TIMEOUT_S = 600  # one mutant's run of its claim's tests; a hang past this counts as killed
# What the temporary copy leaves out: version control, caches and built files. Bytecode is
# never written either (PYTHONDONTWRITEBYTECODE): a planted mutant can have exactly the size of
# the original text, and a cached .pyc of the same size and second would hide it.
IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", ".venv", "node_modules", "dist", "build", ".mypy_cache",
    ".ruff_cache", ".pytest_cache",
)  # fmt: skip


@dataclass(frozen=True)
class Mutant:
    """One planted bug: ``old`` becomes ``new`` in ``path``, and a proof test of ``claim``
    must fail. ``old`` must be in the file exactly once."""

    id: str
    claim: str
    path: str
    old: str
    new: str
    why: str

    @property
    def fingerprint(self) -> str:
        """A short hash of what the mutant plants and under which claim (its ``why`` is prose,
        and left out). An outcome is recorded with it, so an edit to the mutant, such as a
        retarget to another file, voids the outcome found for the mutant before."""
        planted = json.dumps([self.claim, self.path, self.old, self.new])
        return hashlib.sha256(planted.encode("utf-8")).hexdigest()[:16]


# ---- the headline claims (each exactly as its proof marker writes it) --------------------------

ORDER = (
    "the decision order is pinned: every step is reached, and where two steps could both "
    "decide, the earlier one does"
)
CUT_OFF = "a side effect cut off by a crash is never run again blindly"
RESUME = "a crash at any write resumes without repeating work the log records"
BUDGET = "spend stays within the budget plus the last call's worst case, crashes included"
OUTAGE = "a provider outage leaves the run open; 5 requests for one turn with no reply end it"
ONCE = "two callers that reach the same step perform it once"
CHILD_ONCE = (
    "an agent run as a tool does its work once: a pause, an outage, a crash or a failure of its "
    "run never starts a second one"
)
CHILD_SPEND = (
    "what an agent run as a tool spends counts in the budget of the run that called it, however "
    "its run ends"
)
HANDOVER = (
    "outside text that one agent read still stops a side effect of the agent it hands a task to, "
    "until a person decides"
)
FENCE = (
    "a worker paused past its lease is fenced out: none of its writes land, so it never "
    "repeats a side effect that the run's new driver already ran"
)
BITS = "a flipped bit in a JSONL log is a LogError, never a different event"
FILE_BITS = (
    "a flipped bit in a JSONL or SQLite log gives the log as it was, a clean prefix or a "
    "LogError, never a changed log"
)
KILLED = (
    "an agent killed with SIGKILL at any crash point, or at a random moment, and resumed "
    "repeats no side effect, uses no wrong key, and gives the right answer from a valid log"
)
KILLED_FAMILY = (
    "an agent that runs another one, summarizes its old turns and has its limit raised, killed with "
    "SIGKILL at any crash point or at a random moment and resumed, repeats no side effect, loses no "
    "result and counts what each child run cost once"
)
SCAN = "after a crash, one scan continues every open run once, and two scans never drive one twice"
POISON = (
    "a run that kills its process stops the recovery of no other run, and is set aside after 3 "
    "pickups in a row with nothing done"
)
DONE_COUNTS = (
    "only something done starts the count of a run's pickups again, in the run or in an agent it "
    "runs: not that a call starts, and not what it costs"
)
ONE_BY_ONE = (
    "after a crash, the runs that may have caused it go on one after another, each as soon as the "
    "one before has got something done, also when several workers scan at once; and no run is set "
    "aside while a worker drives it"
)
LONG_STEP = (
    "a healthy run that takes hours over one step holds up the runs that may have caused a crash for "
    "10 seconds, and for 10 minutes, counted once for all of them, those that the next crash would "
    "set aside"
)
ALONE = (
    "a run is set aside only after a crash that no other run of that scan can have caused: beside "
    "another run, the pickup that would do it does not count. The exception is a run that was alone, "
    "and had got nothing done when its time for that was over"
)
FEW_LEFT = (
    "a run whose model has nearly used up its 5 requests goes on alone, before the other runs of a "
    "scan: until its time for that is over, no crash of another run takes its last request, or sets it "
    "aside for those that died, also when they were sent by an agent with a journal of its own"
)
AGENT_CHANGED = (
    "a run that waits for an agent that a deploy has changed is in the list of `deploy_check`, also "
    "when that agent's run had ended at its budget. Scans go on with the other agents that it waits "
    "for, and when none can go on, they leave it alone after one try, with a WARNING, so its log does "
    "not grow. A cancel ends it once that agent's run is over"
)
NO_ANSWER = (
    "one that never answers does not stop a scan with `at_once` of 2 or more: the runs whose model has "
    "few requests left hold up the healthy ones for 60 seconds, all of them together, and the journal "
    "that an agent has for itself for 5 seconds, each with a WARNING"
)
NOT_A_FAULT = (
    "a worker that dies again and again soon after each start ends no open run: a scan waits longer "
    "each time before it repeats a model call that ended with its process, and sets the run aside "
    "before the last one"
)
NEVER_BEGAN = (
    "nobody is asked what an agent run as a tool did when the journal it shares with the calling "
    "run says that its run never began and the calling run stops: after a raise of the budget it "
    "starts, and a cancel ends it. With a journal of its own a person is asked"
)
LATE_START = (
    "a cancel, a hook that stops the calling run, or its spent budget keeps an agent run as a tool, "
    "one that acts and shares the journal, from beginning later: a process that was only frozen, "
    "and wakes up to start it, finds a run that is over and does nothing"
)
ONE_RECORD = (
    "when a run stops before an agent it runs has begun, a crash or a refused write at any point of "
    "the stop leaves no agent that may act: neither a scan nor an arun of that agent makes it act, "
    "and nobody is asked"
)
NOT_STOPPED = (
    "a stop counts only once a log says so: when a worker with a spent budget dies while it stops a "
    "run, a worker without a budget goes on with that run and its agent, and once the end is stored "
    "none does"
)
CANCEL_HOLDS = (
    "once a cancel is in a run's log, an agent below it that goes on by itself, by a scan or by an "
    "arun of its own, and every agent that this one runs, end before their next step, also when the "
    "cancel died before it reached them"
)
CHECKED = (
    "a side effect whose tool has a check is checked after it ran and before a person is asked, "
    "and a call whose verdict is in the log is never checked or run again"
)
CHECK_IS_SAFE = (
    "a check is never asked while an attempt of its call still runs in this process, and where a "
    "tool and its check disagree a person decides"
)
TOOL_ERROR = "a tool's failure becomes an error result the model can read"
KEY = "no error message of OpenAICompatible holds its API key"
CACHE = "each request starts with the previous one byte for byte, and each break is counted"
CONTEXT = (
    "the context estimate's most is never below the UTF-8 bytes a request adds, plus the "
    "2,048-token margin"
)
EVAL_OUTAGE = (
    "an eval never counts a provider outage as an agent failure, and never reads missing "
    "token counts as zero"
)
PASS_K = "pass@k and pass^k are the unbiased estimators: exact over every way to pick k trials"
LIVE_EXPORT = (
    "an exported run log gives the same OpenTelemetry spans as the live hook, across a pause "
    "and a resume in a new process"
)
ROOT_SPAN = (
    "every exported trace has exactly one root, the run span, and every other span hangs "
    "from it; the backend cost keys add up to what the run's model calls cost"
)
TAKEN_OVER = (
    "whenever a run's process is killed, the process that goes on with the run leaves a trace with "
    "one root and no orphan, and an export of the log completes it: each span under one id, the "
    "run's cost once"
)
CHILDREN_TAKEN_OVER = (
    "whenever a process is killed, the one that goes on with a run also leaves the traces of the "
    "agents it ran as tools with one root and no orphan, whether it had met them before or not, and "
    "export_with_children brings back every call and the run's whole cost"
)
OWN_SETTINGS = (
    "a run is traced only as its own agent would trace it: a takeover and an export send each run "
    "through its agent's hook, refuse a run of another agent, and leave out a child run whose agent "
    "has changed"
)
TOOL_COST = (
    "what a tool call spent is on its spans: each attempt has its own part, what stays reserved for it "
    "is marked, and what it reports after its last span has a span of its own; the backend cost keys "
    "hold none of it"
)
ADDS_UP = (
    "once a run has ended, the spans of its model calls and of its tool calls add up to its cost, each "
    "amount once, whatever raises, crashes and processes it went through, and every run that its log "
    "says a call of it started links to a span that is there"
)
LINKED = "a run that another run's tool call started links to that call's span in the other's trace"
TRACE_HANGS = (
    "tracing that hangs, once or again and again, costs a run one timeout for its exporter and one "
    "for its journal, a hundredth of one for each hang after that, and never the run"
)
TRACE_COMPLETE = (
    "the trace of every conformance run is complete, live and exported: each model call, tool "
    "call, pause and stop in its log has exactly one span, under one root, and nothing else has"
)

EGRESS = "a guarded client reaches only allowed hosts, redirects and streams included"
MCP_CUT_OFF = (
    "A side-effecting MCP call that is not idempotent, cut off by a dead connection or a "
    "timeout, is never repeated: the run pauses with outcome_unknown"
)

STOPS = "30+ failure cases end in a defined stop reason; 0 hangs, 0 crashes"
MCP_TOOLS = (
    "The tools of MCP servers on stdio and Streamable HTTP, in both protocol eras, run in an "
    "agent as meshloop tools"
)
MCP_CHECKED = (
    "an MCP call whose arguments do not match the tool's schema is never sent, and a structured "
    "result that does not match reaches the model as an error"
)
MCP_PINNED = (
    "once the client has seen that a pinned MCP tool changed, it is never called, and its new "
    "text never reaches the model"
)
FINISHED = "a finished run is answered from its log, with no model or tool call"
CONFIG = "a run continues only with the configuration and input that started it"
NO_WITH_A_REASON = (
    "a person's no reaches the log with its reason and who gave it, and the model reads the reason"
)
ONE_PAUSE = "every pause ends the log with one run_paused, also a second pause of the same turn"
STOP_RUN = "StopRun from a hook or a tool ends the run with its reason, and no later call starts"
STOP_HOLDS = (
    "a StopRun that a generator yielded stops the run even when its cleanup fails, yields again "
    "or hangs"
)
TOO_MANY = "no call of a reply that passes max_tool_calls runs, whoever continues the run"
HANGS = "a hook or approve() that hangs ends in a clear outcome and lets go of the run's lease"
QUEUE = (
    "once the budget is spent, no call of the reply that is still waiting for its turn starts: "
    "only those already running go on"
)
AT_ONCE = (
    "what a tool reports while it runs is in the run's log at once, and counted once, so a process "
    "killed later in that call loses none of it"
)
COUNTED = (
    "an open run counts each cost that its tools and agents report in this process, and once, also "
    "when a write of its log failed, in the log or not, and when another process wrote the raise "
    "that opened it again"
)
RESERVED = (
    "a call whose tool says the most it can cost counts for that until it has ended, so a crash in "
    "it, or calls beside it, pass the budget by at most one such call"
)
SHARES = (
    "agents that run side by side together pass the budget of the run that called them by at most "
    "one model call, as one agent alone would"
)
AGENT_WAITS = (
    "an agent that waits for a person keeps what is left of its share, and no other call of that "
    "reply starts or goes on until it is done, so agents that wait add nothing to that one call"
)
CANCELLED = (
    "a cancel after a crash ends the agents that a run had started, those that only read too, and "
    "the run's cost holds what they had spent"
)
SHARES_ONCE = (
    "a process that dies while agents run side by side has their shares given out once: the next one "
    "goes on with what each of them holds by its own log, before any other call of that reply"
)
BELOW = (
    "a run that goes on after a crash counts what its agents and theirs had spent, also when the "
    "process died before the log above them said so, and when their call then ends without running"
)
RAISED = (
    "a run that a limit ended goes on only when the caller raises that limit, and repeats nothing"
)
CANCEL_IN_THE_LOG = (
    "a cancel is in a run's log while the step that it found at work still runs, and before an agent "
    "of the run ends for it: when the process dies then, the next one ends the run as cancelled and "
    "starts nothing new"
)
CANCEL_KEEPS_RESULTS = (
    "a cancel that cannot be written to the log takes no result with it: what the step at work gave "
    "is stored, the cancel is written once at most, and the run ends as cancelled"
)
TOLD_ONCE = (
    "once a run was told to stop, no other call of that reply starts and nobody is asked about one: "
    "also when another thread sets the event, in asyncio's debug mode too, and when it is cleared "
    "again while the step works"
)
OVER_BY_THEN = (
    "arun lets go of a run only once its cancel is written: the end of a step cuts off neither that "
    "write nor an observer that is shown it, and task.cancel(), once or again, only the observer and "
    "a write that takes longer than 5 seconds, so the next arun finds a whole log"
)
STOPS_AT_ONCE = (
    "a program that sets the event and cancels its tasks right after leaves a run whose log says that "
    "it was told to stop, or a WARNING within 5 seconds that it does not, and what a tool had done by "
    "then is in the log too"
)
OTHER_LOOP = (
    "an agent that a sync tool drives in an event loop of its own has its caller write the cancel in "
    "the caller's loop, waits no longer than 5 seconds for it, and writes nothing to the log of a run "
    "that arun has left"
)
REPLAY_NOTICES = (
    "a replay says so when today's loop no longer writes down that a run was told to stop, forgets it "
    "after a restart, pauses all the same, or starts another call of that reply"
)
REPLAY_WAITS = (
    "a replay tells a run to stop at the last thing that its step waits for, also before a call starts "
    "again and while a tool's check looks, and says so when today's loop then starts a call or leaves "
    "the run open"
)
REPLAY_SAME = (
    "a replay finds a cancelled run of today's loop unchanged, wherever its log says that it was told "
    "to stop: as agents wait, as a call runs again, and when the process died then too"
)
GETS_FURTHER = (
    "an agent run as a tool that gets something done between two deaths of its process is started "
    "again however often they come, and a person is asked once 3 starts in a row got nothing done"
)
ENDED_SINCE = (
    "a run that asks a person only what agents of it did goes on with a later scan once the runs of "
    "those agents have ended, and one that asks about any other call too waits for the answer"
)
KEPT_BACK = (
    "a bug in on_tool_result never turns a known side effect into an unknown outcome, "
    "and no later call starts"
)
ASKED_AGAIN = (
    "an answer of the wrong shape goes back to the model at most output_retries times, "
    "and the message quotes none of it"
)
LIMITS = "a resume runs under the stricter of the logged limits and its own"
WRITE_AHEAD = "no model call is sent before the log has stored its request"
SHAPE = "a log no run could have written is refused, and the agent never writes one"
DECISION = "a decision belongs to one run's log and can be repeated but never changed"
URL_SECRET = "a secret in a URL in a tool's error reaches neither the model nor the log"
SEARCH_END = (
    "no part of a secret at the point where the search of a long error ends is stored, sent or "
    "logged"
)
LINEAR_REDACTION = "removing the secrets from an error takes time in proportion to its length"
VERIFIER_SECRET = "a secret in a verifier's error reaches neither its verdict nor the log"
REGISTERED = (
    "a registered secret that a tool returns or raises never reaches the model, the run's log or "
    "meshloop's own log lines"
)
COPIED = (
    "the taint gate asks for a person when a value copied from outside text (4 characters or more, "
    "or any number or enum value) is in a side effect's argument, on a resume too"
)
RUN_MODE = (
    "in run mode, the taint gate asks for a person about every side effect asked for after the run "
    "read outside text"
)
HANDED_ON = (
    "in run mode, after outside text, a person is asked before a task goes to an agent that can, "
    "itself or through an agent below it, call a read-only tool with a URL argument that no gate "
    "checks"
)
OTHER_ARGUMENT = (
    "a gate that checks only some other argument of a read-only tool with a URL argument does not "
    "count as one that asks: in run mode, a task for its agent needs a person first"
)
GATED = "an argument copied from outside text runs no side effect without a person's decision"
WORKED_OUT = (
    "after outside text, the taint gate's value mode asks for a person about an address, a URL, an "
    "IBAN or a number of 9 digits or more that no trusted text spells out, and about a call with "
    "nothing to check"
)
DESCRIBED = (
    "the taint gate counts the descriptions and schemas of an untrusted MCP server's tools as "
    "outside text from the first turn on, save for one plain word, an enum choice or a short number"
)
INJECTION = (
    "the scripted injection suite gives the committed table: how many attacks each mode of the "
    "taint gate stops, and how much honest work it holds up"
)
ECHO = "a trusted tool that repeats what the model asked it, or fails, vouches for no copied value"
OWN_MARK = "outside text cannot end its own mark"
BOXED = (
    "the sandbox asks Docker for a new container with no network, no privileges, a read-only root "
    "and limits, and removes it after a normal end, a timeout and a cancel (checked with a stand-in "
    "for Docker)"
)
CACHE_TOKENS = "cache read and write tokens survive the server, the log and a replay exactly"
INFERROUTE = (
    "a run through the inferroute preset takes a budget without prices and logs each call's "
    "routed model and reported cost, streamed or not"
)
FILES = "two run ids never share a log file"
STORAGE = "a storage failure raises StorageError, and the run resumes once it is fixed"
GOLDEN = "every version 1 golden log still loads and folds"
ON_EVENT = "on_event is called at most once per event, even across a crash"
OBSERVER_DOWN = (
    "an on_event that raises each time keeps no cut-off run from going on: what the next process "
    "did is stored before the exception reaches its caller"
)
EVAL_RESUME = "a crashed eval resumes without buying any model reply twice"
EVAL_BUDGET = (
    "a suite without a world overruns its budget by at most one model call per agent running "
    "at once"
)
EVAL_FAMILY = (
    "a suite's budget and report count what a trial's agent and every agent it runs (as_tool, "
    "arun(parent=ctx)) have spent, each once, also when a budget stop, a timeout or a SIGKILL cut "
    "the trial off inside one of them"
)
EXPORT_LATER = "a run's trace comes from its log alone: exporting it later gives the same spans"
EXPORTS = "every log the fix round can write exports without error: golden-v1 and golden-v1-shapes"
MEM_RECALL_ONCE = (
    "a run started with recalled facts recalls once: resumed in a new process after memory "
    "changed, it reads its facts back from the log and sends byte-identical requests"
)
MEM_KEYED = "a keyed memory write is stored once, however many times it is retried"
MEM_NO_RAW = (
    "a keyed memory write is stored once even when Graphiti keeps no raw episode text "
    "(store_raw_episode_content=False)"
)
MEM_TIMEOUT = "a memory write cut off by a timeout runs again with the same key and is stored once"
MEM_QUEUE = (
    "memory writes that queue behind each other in one turn finish without being extracted "
    "twice: a call cut off by its deadline is run again and waits for the same write"
)
MEM_DOWN = (
    "memory down is not the run down: a recall that fails or hangs at the start of a run "
    "starts the run with a recorded note that memory was unavailable, and the run answers"
)
MEM_SECRET = "a secret in a memory backend's error never reaches the run log or the model"
MEM_TOKENS = (
    "with 40 past sessions, recalling 5 facts sends at least 10x fewer prompt tokens on a "
    "2-call task than carrying the full history, and at least 3x fewer than carrying every "
    "past question and answer, and every fact the answer needs is still in the prompt"
)
GATE = (
    "the eval gate fails when one case falls from every trial passing to none, when a suite too "
    "small to test loses more than half of its pass rate, and on a changed or removed case unless "
    "it is accepted"
)
GATE_HONEST = (
    "the eval gate fails an unchanged agent that passes 80% or 90% of the time in at most 5% of "
    "comparisons (measured at 4x3, 40x5, 40x10 and 40x1 cases x trials), and catches the drop it "
    "says it can detect at least 3 times in 4"
)
CI_GATE = (
    "the eval suite CI gates holds its committed baseline, and a planted prompt, tool, model "
    "or cost regression turns the gate red"
)
COST_GATE = (
    "a gate with a cost limit fails when a trial costs more than the limit allows, and when the "
    "cost is not known"
)
NEW_CASE = (
    "a new or changed case that passes no trial fails the gate until it is accepted as failing"
)
JUDGE_MEASURED = (
    "a judge's calibration gives the agreement, Cohen's kappa and the false-pass rate of a "
    "table worked out by hand, and refuses too few labels and labels of other answers"
)
REPLAYS = (
    "a recorded run, whole or cut off after any record, replays with no model call and no tool run "
    "and comes out as it was recorded, or is refused by name, but for the limits in DESIGN.md"
)
REPLAYS_WHAT_MONEY_DECIDED = (
    "a recorded run in which spent money or an agent that had ended decided what came next replays "
    "as it was recorded: a call that found no money left does not start, and the run ends where it did"
)
GOLDEN_FAILS = (
    "a golden case fails when the agent would now send another byte or its loop would decide "
    "differently, and names the part, the byte and the model calls"
)
SETTINGS_SEEN = (
    "a golden case does not pass in silence when a setting that no log shows changes: side "
    "effects that no longer take turns, a result now cut shorter and a price that would stop "
    "the run each fail it"
)
INTERVAL = (
    "a pass rate's 95% interval holds the true rate about 95 times in 100, averaged over true "
    "rates from 5% to 95% and counted exactly for 3, 5, 10 and 200 trials"
)
EXACT_BUDGET = (
    "a run that spends exactly its budget stops at it, before the tools its last reply asked for"
)
TIERED = (
    "a price with steps by prompt size charges and reserves each call at the rate of its own "
    "prompt, so the budget holds past a step"
)
READS_NOTHING = (
    "calls that repeat a prompt long enough to cache and read none of it back log one warning "
    "per model, with any provider, and none when nothing could have been read"
)
ONE_AT_A_TIME = (
    "the side effects of one reply run one at a time, in the order asked, and none starts "
    "after one whose outcome is unknown"
)
CONTEXT_LIMIT = (
    "a request is sent only when it and the room for its reply fit max_context_tokens: by one "
    "token per byte, by the provider's count, or by a careful estimate that a warning names"
)
KEEPS_ALL = (
    "compaction shortens the prompt and never the log: every turn it summarized is still there, "
    "word for word"
)
SAME_REQUEST = (
    "after a compaction, a resumed run sends the request the first one would have sent, byte "
    "for byte"
)
CRASH_SAFE = (
    "a crash at any record of a run that compacts does no side effect twice, and pays for at "
    "most one summary more"
)
LOOP_COUNT = (
    "after a summary, the same side effect asked for again still counts as a loop, and a result "
    "that is read again because the summary took it out does not"
)
HELD = (
    "a side effect that a summary took out of the conversation is not done again before the model "
    "has read its earlier result, also when the new call leaves out, adds or spells out an "
    "argument, and wherever the run crashed"
)
GOES_ON = (
    "a run that ended context_full goes on with a larger limit, or with compaction when a summary "
    "can make room, also when it never had a limit and its server refused the request, and it "
    "repeats nothing"
)
FEWER_TURNS = (
    "a run that would end for want of room asks for a summary of fewer turns when the call for more "
    "does not fit, and leaves no turn with signed reasoning behind it"
)
ASKS_AGAIN = (
    "a run that would end for want of room asks for its summary again after a reply that was empty, "
    "a tool call or cut off, at most 3 times for a turn"
)
STORED = (
    "a tool result stored whole in the log is read back exactly, and a crash after it is "
    "stored never runs the tool again"
)
PINNED = "a run that meshloop f4814ea paused, today's meshloop continues to its end"
UNCLEAR = (
    "a side effect that fails without proof that nothing was done is never handed to the model as "
    "an ordinary error"
)
REDIRECTED = (
    "an MCP server that answers a side effect with a redirect leaves its outcome unknown, and the "
    "redirect is not followed"
)
ACTED_BEFORE = (
    "a request that failed after a redirect or that its SDK had sent before, a group of failed "
    "tasks, and a file error that is not about one operation of the tool's own are not read as "
    "proof that nothing was done"
)
ONLY_WHEN_SAID = (
    "a refusal or a failed connection is an ordinary error of a side effect only when the tool says "
    "that its one act is its last step (acts_last=True); of any other tool it leaves the outcome "
    "unknown, however the tool is written"
)
NOT_AGAIN = (
    "a tool that had acted before the agent it asked waits for a person is not started again: the run "
    "asks what happened, unless every tool on the way may run twice"
)
AFTER_A_WAIT = (
    "a tool of your own that had waited for an agent goes on with a new start in the log, so what it "
    "does after the wait is done once: a crash or a lost answer there is a question to a person"
)
CHANGED = (
    "the description that a waiting run started with stays outside text for the taint gate when "
    "its MCP server changes or removes that tool"
)
TOLD = (
    "a task handed to another agent counts as outside text there once an untrusted MCP server's "
    "descriptions stood in front of the agent that wrote it"
)
KEY_LIFE = (
    "a cut-off call is not run again once its receiver may have forgotten the call's idempotency "
    "key: the run asks a person instead"
)

AGENT = "src/meshloop/agent.py"
CONTROLS = "src/meshloop/_controls.py"
COSTS = "src/meshloop/_costs.py"
SHARES_PY = "src/meshloop/_shares.py"
SUBAGENT = "src/meshloop/_subagent.py"
STATE = "src/meshloop/state.py"
OTEL = "src/meshloop/otel.py"
TYPES = "src/meshloop/types.py"
EVENTS = "src/meshloop/events.py"
JOURNAL = "src/meshloop/journal.py"
JOURNAL_SQLITE = "src/meshloop/journal_sqlite.py"
RECOVERY = "src/meshloop/recovery.py"
VERDICTS = "src/meshloop/_verdicts.py"
PROMPT = "src/meshloop/prompt.py"
TOOLS = "src/meshloop/tools.py"
OUTCOMES = "src/meshloop/_outcomes.py"
OUTSIDE = "src/meshloop/_outside.py"
MCP_TOOL = "src/meshloop/mcp/_tools.py"
REDACT = "src/meshloop/_redact.py"
VERIFY = "src/meshloop/verify.py"
SECRETS = "src/meshloop/secrets.py"
GUARD = "src/meshloop/guard.py"
COMPACTION = "src/meshloop/_compaction.py"
REPEATS = "src/meshloop/_repeats.py"
CONTEXT_PY = "src/meshloop/context.py"
SANDBOX = "src/meshloop/sandbox.py"
MCP_CLIENT = "src/meshloop/mcp/_client.py"
MCP_HTTP = "src/meshloop/mcp/_http.py"
REPORT = "src/meshloop/evals/report.py"
STATS = "src/meshloop/evals/stats.py"
EVALS_GATE = "evals/gate.py"
SPENDING = "src/meshloop/evals/_spending.py"
CALIBRATION = "src/meshloop/evals/calibration.py"
REPLAY = "src/meshloop/evals/replay.py"
REQUESTS = "src/meshloop/evals/_requests.py"
EVALS_COMMANDS = "src/meshloop/evals/_commands.py"
RUNNER = "src/meshloop/evals/runner.py"
FAMILY = "src/meshloop/evals/_family.py"
INMEMORY = "src/meshloop/memory/inmemory.py"
GRAPHITI = "src/meshloop/memory/graphiti.py"
MEMORY_TOOLS = "src/meshloop/memory/tools.py"
MEMORY_CONTEXT = "src/meshloop/memory/context.py"
MEMORY_BASE = "src/meshloop/memory/base.py"

MUTANTS: tuple[Mutant, ...] = (
    # Layer 1, the harness: the decision order (DESIGN.md, "The decision order"). The claim's
    # tests decide a log for every pair of steps that can hold at once; five swaps are planted
    # here (the cap): the three that once passed every test (5/6, 6/7, 11/12), and the two
    # that only other claims' tests caught (4 before 5-7, 5-7 before 8-10). Planted by hand
    # on 2026-12-26, the claim's tests also killed 8/9 and 10/11 swapped, max_turns off by
    # one, the loop before the stops (8 before 5-7), a rejected key after them (3 after 5-7)
    # and the stops before a final reply (5-7 before 1-2).
    Mutant(
        "order-budget-before-cancel",
        ORDER,
        AGENT,
        """        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)
        if limits.budget_usd is not None and used_up(state.cost_usd, limits.budget_usd):
            spent = f"spent ${state.cost_usd:.6f} of the ${limits.budget_usd:g} budget"
            return "budget", Finish(StopReason.BUDGET, error=spent)""",
        """        if limits.budget_usd is not None and used_up(state.cost_usd, limits.budget_usd):
            spent = f"spent ${state.cost_usd:.6f} of the ${limits.budget_usd:g} budget"
            return "budget", Finish(StopReason.BUDGET, error=spent)
        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)""",
        "steps 6 and 7 swapped: a cancel as the budget runs out ends the run 'budget'",
    ),
    Mutant(
        "order-cancel-before-unknown-cost",
        ORDER,
        AGENT,
        """        if limits.budget_usd is not None and not state.cost_known:
            return "cost_unknown", Finish(StopReason.ERROR, error=self._unknown_cost(state))
        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)""",
        """        if cancelled:
            return "cancelled", Finish(StopReason.CANCELLED)
        if limits.budget_usd is not None and not state.cost_known:
            return "cost_unknown", Finish(StopReason.ERROR, error=self._unknown_cost(state))""",
        "steps 5 and 6 swapped: a budget that can no longer be measured hides behind a cancel",
    ),
    Mutant(
        "order-breaker-before-max-turns",
        ORDER,
        AGENT,
        """        if limits.max_turns is not None and len(state.turns) >= limits.max_turns:
            used = f"used all {limits.max_turns} model calls"
            return "max_turns", Finish(StopReason.MAX_TURNS, error=used)
        if state.unanswered_requests >= MODEL_ATTEMPTS:  # the breaker (ADR 0007 A)
            return "breaker", Finish(StopReason.ERROR, error=_breaker_note(state))""",
        """        if state.unanswered_requests >= MODEL_ATTEMPTS:  # the breaker (ADR 0007 A)
            return "breaker", Finish(StopReason.ERROR, error=_breaker_note(state))
        if limits.max_turns is not None and len(state.turns) >= limits.max_turns:
            used = f"used all {limits.max_turns} model calls"
            return "max_turns", Finish(StopReason.MAX_TURNS, error=used)""",
        "steps 11 and 12 swapped: the breaker's error hides the max_turns the caller set",
    ),
    Mutant(
        "order-stop-before-the-cut-off-pause",
        ORDER,
        AGENT,
        "        stop = self._stop(state, limits, cancelled=cancelled or state.cancel_requested)\n",
        "        stop = self._stop(state, limits, cancelled=cancelled or state.cancel_requested)\n"
        "        if stop is not None:\n"
        "            return stop\n",
        "steps 5-7 before step 4: a stop ends the run and buries a side effect nobody checked",
    ),
    Mutant(
        "order-the-calls-before-the-stops",
        ORDER,
        AGENT,
        "        if stop is not None:\n            return stop\n        if turn is not None and turn.pending:",
        "        if stop is not None and not (turn is not None and turn.pending):\n"
        "            return stop\n        if turn is not None and turn.pending:",
        "steps 8-10 before 5-7: a cancelled or spent run still runs, or asks about, more tools",
    ),
    # Layer 1 and 3: a cut-off side effect is never run again blindly.
    Mutant(
        "cut-off-every-call-reruns",
        CUT_OFF,
        AGENT,
        "            or not (self._idempotent(c) and state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
        "            or not (state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
        "a cut-off side effect that is not idempotent runs again as if it were",
    ),
    Mutant(
        "cut-off-idempotent-reruns-forever",
        CUT_OFF,
        AGENT,
        "            or not (self._idempotent(c) and state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
        "            or not self._idempotent(c)",
        "an idempotent call that keeps being cut off never waits for a person",
    ),
    Mutant(
        "cut-off-ignores-a-waiting-stop",
        CUT_OFF,
        AGENT,
        "state.cut_off_calls() if stop is not None else self._waiting_on_person(state, now)",
        "self._waiting_on_person(state, now)",
        "with a stop waiting, an idempotent cut-off call is run again instead of reported",
    ),
    # Layer 1: a failed side effect is an ordinary error only with proof that nothing was done.
    Mutant(
        "unclear-any-error-is-ordinary",
        UNCLEAR,
        TOOLS,
        "    if not t.side_effect:\n",
        "    if True:\n",
        "an error that proves nothing is handed to the model, which does the side effect again",
    ),
    Mutant(
        "unclear-5xx-is-a-refusal",
        UNCLEAR,
        OUTCOMES,
        "    return 400 <= status < 500 and status not in _UNCLEAR_REFUSALS",
        "    return 400 <= status and status not in _UNCLEAR_REFUSALS",
        "an HTTP 502 for a charge that went through reads as a charge that did not",
    ),
    Mutant(
        "unclear-smtp-hang-up-is-a-refusal",
        UNCLEAR,
        OUTCOMES,
        '            "SMTPSenderRefused",\n',
        '            "SMTPSenderRefused",\n            "SMTPServerDisconnected",\n',
        "a mail server that hung up after it took the message reads as one that refused it",
    ),
    Mutant(
        "unclear-later-attempt-settles-the-first",
        UNCLEAR,
        TOOLS,
        "    if side_effect and not unknown and ctx.attempt > 1 and not final and not ctx._nothing_yet:",
        "    if False:",
        "a retry that could not connect says that the first attempt did nothing",
    ),
    Mutant(
        "unclear-mcp-error-answer-is-ordinary",
        UNCLEAR,
        MCP_TOOL,
        "        if self._errors_are_final or not self.side_effect:",
        "        if True:",
        "an MCP server that charged and then answered isError is asked to charge again",
    ),
    Mutant(
        "redirected-reads-as-not-sent",
        REDIRECTED,
        MCP_HTTP,
        "                sent=True,\n                retryable=False,\n                status=status,",
        "                sent=False,\n                retryable=False,\n                status=status,",
        "a server that acted and answered 303 is asked to act again",
    ),
    Mutant(
        "redirected-is-followed",
        REDIRECTED,
        MCP_HTTP,
        "            follow_redirects=False,",
        "            follow_redirects=True,",
        "the call goes on to a host that nobody named",
    ),
    # Layer 1: a proof is about one step, and the call may have done another (T-22).
    Mutant(
        "acts-last-nobody-asks-the-tool",
        ONLY_WHEN_SAID,
        TOOLS,
        "        if all(tool.did_nothing for tool in callers):\n",
        "        if True:\n",
        "charge, then a 404 from the CRM: the model reads the 404 and charges again",
    ),
    Mutant(
        "acts-last-is-not-believed",
        ONLY_WHEN_SAID,
        TOOLS,
        "        did_nothing = t.acts_last or not t.side_effect\n",
        "        did_nothing = not t.side_effect\n",
        "a tool with one request that says so stops the run at a declined card",
    ),
    Mutant(
        "acts-last-makes-every-error-a-proof",
        ONLY_WHEN_SAID,
        TOOLS,
        "    refused = _the_step_did_nothing(exc, code)\n",
        "    refused = t.acts_last or _the_step_did_nothing(exc, code)\n",
        "a charge whose answer was lost reads as one that was never made",
    ),
    Mutant(
        "acts-last-another-tool-speaks-for-it",
        ONLY_WHEN_SAID,
        TOOLS,
        "            callers = tools[:-1]  # the one that failed says it of itself\n",
        "            callers = []\n",
        "charge, then call a tool that says it did nothing: the model charges again",
    ),
    Mutant(
        "acts-last-only-the-outer-promise-counts",
        ONLY_WHEN_SAID,
        TOOLS,
        "        if all(tool.did_nothing for tool in callers):\n",
        "        if t.acts_last or all(tool.did_nothing for tool in callers):\n",
        "the last step is a tool that charges and then gets a 404: the model charges again",
    ),
    # Layer 1: a call that waits for its agent starts again when the run goes on.
    Mutant(
        "waits-whatever-the-tool-had-done",
        NOT_AGAIN,
        TOOLS,
        "        if held_by is None:\n",
        "        if True:\n",
        "charge, then ask an agent that waits: the card is charged again after the person's yes",
    ),
    Mutant(
        "waits-by-the-word-of-the-first-tool",
        NOT_AGAIN,
        TOOLS,
        "        held_by = _may_not_start_again(tools if waits else tools[:-1])\n",
        "        held_by = _may_not_start_again(tools[:1] if len(tools) > 1 else [])\n",
        "a tool that may run twice calls one that may not, and that one charges again",
    ),
    Mutant(
        "waits-for-one-that-had-acted-behind-one-that-acts-last",
        NOT_AGAIN,
        TOOLS,
        "    if tools and tools[0].did_nothing:\n",
        "    if False:\n",
        "it charged under its key and asked; a refusal after the wait then says that nothing was done",
    ),
    Mutant(
        "started-again-over-one-that-may-not-be",
        NOT_AGAIN,
        AGENT,
        "                    if outcome.asks:\n",
        "                    if False:\n",
        "an idempotent tool has three tries, and the one it calls charges in each of them",
    ),
    # ... and what it does then is a start like any other.
    Mutant(
        "after-a-wait-no-start-is-logged",
        AFTER_A_WAIT,
        AGENT,
        "        return not isinstance(self.toolbox.get(call.name), AgentTool)\n",
        "        return False\n",
        "the log still says that the call waits, so each arun charges the card once more",
    ),
    Mutant(
        "after-a-wait-a-key-has-no-age",
        AFTER_A_WAIT,
        AGENT,
        "                if not ctx._nothing_yet and self._key_too_old(\n",
        "                if wait is None and self._key_too_old(\n",
        "the person answers a day later, and the bank has forgotten the key by then",
    ),
    Mutant(
        "after-an-old-wait-every-tool-starts",
        AFTER_A_WAIT,
        AGENT,
        "                if again and not (tool.idempotent or tool.acts_last):\n",
        "                if False:\n",
        "a run that waited under an older version charges again after the upgrade",
    ),
    Mutant(
        "after-a-wait-a-cut-off-start-is-forgotten",
        AFTER_A_WAIT,
        AGENT,
        "        waited = 0 < starts == len(self.state.waited_starts.get(call.id, ()))\n",
        "        waited = 0 < starts\n",
        "the answer to the charge is lost, the next start is declined, and the model pays again",
    ),
    Mutant(
        "acted-before-redirects-are-not-seen",
        ACTED_BEFORE,
        OUTCOMES,
        "        answers += [frame.f_locals.get(name) for name in _ANSWERS.get(package, ())]\n",
        "",
        "a charge that was answered with a redirect to a dead address reads as one never sent",
    ),
    Mutant(
        "acted-before-a-group-is-its-members",
        ACTED_BEFORE,
        OUTCOMES,
        "        return False  # a task that was cancelled because of these may have acted",
        "        return _verdict(error.exceptions[0])",
        "a refused connection in one task hides the payment that a cancelled one had made",
    ),
    Mutant(
        "acted-before-an-sdk-sent-it-again",
        ACTED_BEFORE,
        OUTCOMES,
        "    if _sent_again(error):\n        return True\n",
        "",
        "the first request acted and its answer was lost, and the 400 of the second is believed",
    ),
    Mutant(
        "acted-before-any-file-error-is-a-refusal",
        ACTED_BEFORE,
        OUTCOMES,
        "    return own is not None and _is_one_operation(below) and not may_have_acted(exc)",
        "    return True",
        "a client that sent a payment and could not save the receipt says that nothing was sent",
    ),
    Mutant(
        "acted-before-any-system-error-is-a-refusal",
        ACTED_BEFORE,
        OUTCOMES,
        "    if not isinstance(exc, _FILE_ERRORS) or exc.errno is None:  # None: made by hand\n",
        "    if not isinstance(exc, OSError) or exc.errno is None:\n",
        "a disk that was full after half a file reads as a file that was never opened",
    ),
    # Layer 1: an idempotency key is used only while its receiver remembers it.
    Mutant(
        "key-life-is-for-ever",
        KEY_LIFE,
        AGENT,
        "        return not abs(now - first) + tool.timeout_s <= tool.key_valid_s",
        "        return False",
        "a call cut off a week ago runs again under a key that its receiver forgot",
    ),
    Mutant(
        "key-life-counts-from-the-last-start",
        KEY_LIFE,
        STATE,
        "            self.key_first_used.setdefault(record.event.idempotency_key, record.at)",
        "            self.key_first_used[record.event.idempotency_key] = record.at",
        "each retry makes the key young again, though its receiver counts from the first use",
    ),
    Mutant(
        "key-life-leaves-out-the-timeout",
        KEY_LIFE,
        AGENT,
        "        return not abs(now - first) + tool.timeout_s <= tool.key_valid_s",
        "        return not abs(now - first) <= tool.key_valid_s",
        "an attempt starts while the key is valid and reaches its receiver after it is forgotten",
    ),
    Mutant(
        "key-life-unknown-start-is-young",
        KEY_LIFE,
        AGENT,
        "        if first is None:\n            return True",
        "        if first is None:\n            return False",
        "a call whose log has no time for its first start runs again however old it is",
    ),
    # Layer 3, the runtime: a resume repeats nothing the log records.
    Mutant(
        "resume-reruns-finished-calls",
        RESUME,
        STATE,
        "        return tuple(c for c in self.calls if c.id not in self.results)",
        "        return tuple(self.calls)",
        "a call that has a result is still pending, so a resume runs it again",
    ),
    Mutant(
        "resume-forgets-a-started-call",
        RESUME,
        STATE,
        "            c for c in turn.pending if c.id in self.started_calls and c.id not in turn.stored",
        "            c for c in () if c.id in self.started_calls and c.id not in turn.stored",
        "a call a crash cut off looks never started, so a resume runs it blind",
    ),
    # Layer 7, cost: the budget bound counts what crashes and failures may have billed.
    Mutant(
        "budget-drops-the-reservation",
        BUDGET,
        STATE,
        "        return self._reply_cost + self.reserved_usd",
        "        return self._reply_cost",
        "a model call with no reply in the log costs nothing",
    ),
    Mutant(
        "budget-forgets-a-lost-request",
        BUDGET,
        STATE,
        "            self._charge_lost(1, call)",
        "            pass",
        "a request a crash cut off is not charged when the call is sent again",
    ),
    Mutant(
        "budget-forgets-lost-attempts",
        BUDGET,
        STATE,
        """            case ModelFailed():
                self._charge_lost(event.lost_attempts, self.pending_request)""",
        """            case ModelFailed():
                self._charge_lost(0, self.pending_request)""",
        "the attempts inside a failed call that may have been billed are not counted",
    ),
    Mutant(
        "budget-ignores-fallbacks",
        BUDGET,
        AGENT,
        '        fallbacks = self._fallbacks\n        if fallbacks == "default"',
        '        fallbacks: Any = None\n        if fallbacks == "default"',
        "a call is reserved at the main model's price although a dearer one may serve it",
    ),
    Mutant(
        "budget-reserves-the-dearest-only",
        BUDGET,
        AGENT,
        "            reserved += max(price.ceiling(read, most_out) for price in prices)",
        "            reserved = max(reserved, *(p.ceiling(read, most_out) for p in prices))",
        "a model that declined part way through its reply is billed and was not reserved",
    ),
    # Layer 1: the side effects of one reply, one at a time.
    Mutant(
        "sequential-side-effects-join-a-batch",
        ONE_AT_A_TIME,
        AGENT,
        "                batches.append([call])\n                together = False",
        "                batches.append([call])\n                together = True",
        "a read-only call starts beside the side effect the model asked for before it",
    ),
    Mutant(
        "sequential-goes-on-after-an-unknown-outcome",
        ONE_AT_A_TIME,
        AGENT,
        "                break  # nobody knows what it did",
        "                pass  # nobody knows what it did",
        "the refund goes out although nobody knows whether the charge did",
    ),
    Mutant(
        "sequential-a-payment-before-a-paid-read",
        ONE_AT_A_TIME,
        AGENT,
        "            if left_out and self.sequential_side_effects and any(map(self._side_effect, batch)):\n",
        "            if False:\n",
        "a balance is read after the payment, though the model asked for it first",
    ),
    Mutant(
        "sequential-a-read-held-back-counts-as-run",
        ONE_AT_A_TIME,
        AGENT,
        "                begun.discard(call.id)  # it never ran\n",
        "",
        "a paid read that did not fit in the budget gets an error for its result, and never runs",
    ),
    # Layer 4: the context limit, and long results kept in the log.
    Mutant(
        "context-limit-off-by-one",
        CONTEXT_LIMIT,
        AGENT,
        "        if most <= limit:",
        "        if most <= limit + 1:",
        "a request one token over the limit is sent",
    ),
    Mutant(
        "context-limit-uses-the-guess",
        CONTEXT_LIMIT,
        AGENT,
        "        careful = careful_tokens(request, previous=previous, usage=usage)\n",
        "        careful = estimate_tokens(request, previous=previous, usage=usage).typical\n",
        "the limit is compared with a guess that can be low, not with the careful estimate",
    ),
    Mutant(
        "context-limit-forgets-the-reply",
        CONTEXT_LIMIT,
        AGENT,
        "        return self.max_output_tokens or 0",
        "        return 0",
        "a request that leaves no room for its reply is sent, and the server refuses both",
    ),
    Mutant(
        "context-limit-ignores-the-count",
        CONTEXT_LIMIT,
        AGENT,
        "            tokens = exact + self._reply_room",
        "            pass",
        "the provider said how many tokens the request holds, and the estimate decides anyway",
    ),
    Mutant(
        "context-limit-estimates-in-silence",
        CONTEXT_LIMIT,
        AGENT,
        "CallModel(estimate=tokens if guessed else None)",
        "CallModel()",
        "a request is sent on an estimate and nobody is told that it was one",
    ),
    # Layer 4: compaction in the loop (ADR 0011).
    Mutant(
        "compaction-result-shows-the-prompt",
        KEEPS_ALL,
        AGENT,
        "        messages=head + tuple(state.messages()),",
        "        messages=head + tuple(state.request_messages()),",
        "result.messages has the summary where the turns were",
    ),
    Mutant(
        "compaction-empties-the-results",
        KEEPS_ALL,
        STATE,
        "                self.compactions.append(event)",
        """                self.compactions.append(event)
                for old in self.turns[: event.through_turn]:
                    old.results.clear()""",
        "the results of the summarized turns are dropped to save memory",
    ),
    Mutant(
        "compaction-never-shortens-the-prompt",
        KEEPS_ALL,
        STATE,
        "        compacted = self.compaction_for(turn)",
        "        compacted = None",
        "the summary is paid for and stored, and the old turns are sent anyway",
    ),
    Mutant(
        "compaction-resume-asks-todays-agent",
        SAME_REQUEST,
        AGENT,
        "        messages = state.request_messages(",
        "        messages = state.messages() if self.compaction is None else state.request_messages(",
        "a run resumed by an agent that does not compact sends the whole conversation again",
    ),
    Mutant(
        "compaction-resume-cuts-the-summary",
        SAME_REQUEST,
        AGENT,
        """        if guard is None or not state.compactions:
            return None""",
        """        if guard is None or not state.compactions:
            cut = self.compaction.max_summary_tokens if self.compaction else 10_000
            return lambda text, compacted: text[:cut]""",
        "the summary in the prompt is cut to today's setting, not kept as the log has it",
    ),
    Mutant(
        "compaction-prompt-differs-by-process",
        SAME_REQUEST,
        CONTEXT_PY,
        "    parts = [task, SUMMARY_OPEN.format(through_turn=compacted.through_turn)]",
        '    parts = [task, f"({id(compacted)})" '
        "+ SUMMARY_OPEN.format(through_turn=compacted.through_turn)]",
        "something that is not in the log is in the prompt, so no two processes send the same",
    ),
    Mutant(
        "compaction-lost-summary-is-free",
        CRASH_SAFE,
        STATE,
        "for c in (self.pending_request, self.pending_compaction) if c is not None]",
        "for c in (self.pending_request,) if c is not None]",
        "a summary call that a crash cut off may have been billed, and nothing counts it",
    ),
    Mutant(
        "compaction-resume-chooses-again",
        CRASH_SAFE,
        COMPACTION,
        "    chosen = settings.through_turn(state)",
        "    chosen = max(0, settings.through_turn(state) - state.compaction_tries)",
        "after a crash the run asks for a summary of other turns than the lost call covered",
    ),
    Mutant(
        "loop-count-forgets-side-effects",
        LOOP_COUNT,
        STATE,
        "            if not self._acted(self.turns[before - 1], signature):",
        "            if True:",
        "each summary starts the count of a payment again, so it goes out once in every window",
    ),
    Mutant(
        "loop-count-starts-at-the-summary",
        LOOP_COUNT,
        STATE,
        "        return asked[start:]",
        "        return [n for n in asked if n > self.compacted_through]",
        "only what was asked since the last summary counts, whatever it did",
    ),
    Mutant(
        "loop-check-off-once-compacted",
        LOOP_COUNT,
        AGENT,
        "            if limits.loop_limit is not None:",
        "            if limits.loop_limit is not None and not state.compactions:",
        "a run that has compacted once is never checked for a loop again",
    ),
    Mutant(
        "loop-count-reads-the-whole-log",
        LOOP_COUNT,
        STATE,
        "            if not self._acted(self.turns[before - 1], signature):",
        "            if False:",
        "reading the rules again after each summary ends a run that is going well",
    ),
    # Layer 4: a side effect that a summary hid is not done again in ignorance (ADR 0011, 13).
    Mutant(
        "repeat-is-never-held",
        HELD,
        AGENT,
        "            if earlier is not None:  # a summary hid that it was done",
        "            if False:  # a summary hid that it was done",
        "after a summary the model asks for the same refunds again, and all of them are paid",
    ),
    Mutant(
        "repeat-found-only-as-written",
        HELD,
        REPEATS,
        "        if acted and one.result.call_id not in told and _same_ask(asks, one.asks):",
        "        if acted and one.result.call_id not in told and asks == one.asks:",
        'the model writes "note": null this time, and nine refunds are paid twice',
    ),
    Mutant(
        "repeat-in-view-for-ever",
        HELD,
        REPEATS,
        "    in_view = list(takewhile(lambda one: one.turn > state.compacted_through, "
        "reversed(actions)))",
        "    in_view = list(takewhile(lambda one: one.turn > state.compactions[0].through_turn, "
        "reversed(actions)))",
        "the next summary hides the receipt again, and the refund goes out",
    ),
    Mutant(
        "repeat-asks-todays-agent",
        HELD,
        AGENT,
        "            earlier = out_of_view(run.state, call, self.toolbox)\n",
        "            earlier = self.compaction and out_of_view(run.state, call, self.toolbox)\n",
        "a run that another worker resumes without compaction pays again what a summary hid",
    ),
    Mutant(
        "repeat-asks-a-person",
        HELD,
        AGENT,
        "            and out_of_view(state, c, self.toolbox) is None  # nor does this one\n",
        "",
        "a person is asked about a call that will not run",
    ),
    # Layer 4: a run whose conversation did not fit goes on once there is room.
    Mutant(
        "room-needs-an-old-limit",
        GOES_ON,
        CONTROLS,
        "        if current is None and not makes_room:",
        "        if current is None:",
        "a run whose server said that the prompt is too long can never go on: it had no limit",
    ),
    Mutant(
        "room-needs-a-larger-number",
        GOES_ON,
        CONTROLS,
        "        if value == current and not (makes_room and compacts):",
        "        if value == current:",
        "an agent that compacts now cannot open the run under the window its model has",
    ),
    Mutant(
        "room-refusal-is-for-ever",
        GOES_ON,
        AGENT,
        '        if step[0] == "context_full" and refused is not None and _given_more_room(state):',
        "        if False:",
        "the server has a larger window now, and the run still ends on what it said before",
    ),
    Mutant(
        "room-tries-are-used-up-for-ever",
        GOES_ON,
        STATE,
        "                    self.unanswered_requests = self.compaction_tries = 0",
        "                    pass",
        "summaries that were cut off or refused end the run for good, also with better settings",
    ),
    Mutant(
        "room-one-long-result-is-the-end",
        GOES_ON,
        COMPACTION,
        "            or (ask(through, True, most) if too_long and everything else None)",
        "            or None",
        "a run with signed reasoning cannot be summarized once its server refused a request",
    ),
    # Layer 4: a run that would end for want of room uses the tries it has.
    Mutant(
        "room-no-shorter-summary",
        FEWER_TURNS,
        COMPACTION,
        "ask(through, False, most)) if too_long else None",
        "ask(through, False, most)) if False else None",
        "a full run whose turns are smaller than a summary has no way to go on",
    ),
    Mutant(
        "room-only-one-shorter-try",
        FEWER_TURNS,
        COMPACTION,
        "        else:\n            over = middle\n",
        "        else:\n            break\n",
        "one shorter call is tried and no other, which is still too long",
    ),
    Mutant(
        "room-signed-turn-is-never-asked",
        FEWER_TURNS,
        COMPACTION,
        "    if found is None and 0 < signed < over:",
        "    if False:",
        "a summary could end with the last signed turn, and the run ends as if none had room",
    ),
    Mutant(
        "room-signed-turn-is-left-behind",
        FEWER_TURNS,
        COMPACTION,
        "            fits = signed = turn.number\n",
        "            pass\n",
        "a turn follows a summary with reasoning that is signed for the turns it replaced",
    ),
    Mutant(
        "room-one-useless-reply-is-the-end",
        ASKS_AGAIN,
        COMPACTION,
        "    if any(not failure.retryable and not _may_come_yet(failure) for failure in failed):",
        "    if any(not failure.retryable for failure in failed):",
        "one empty reply at the limit ends the run, though the turn has two tries left",
    ),
    Mutant(
        "room-useless-reply-uses-up-no-try",
        ASKS_AGAIN,
        STATE,
        "                self._end_failed_try(for_good=not event.retryable)\n",
        "                self._end_failed_try(for_good=not event.retryable)\n"
        "                self.compaction_tries -= event.replied\n",
        "a model that never writes a summary is paid for the same call again without end",
    ),
    Mutant(
        "room-cut-off-summary-gets-no-more",
        ASKS_AGAIN,
        COMPACTION,
        "    return (_LARGER * most, most) if cut_off else (most,)",
        "    return (most,)",
        "a summary that was too long for its room is asked for again in the same room",
    ),
    Mutant(
        "room-refused-larger-size-is-the-end",
        ASKS_AGAIN,
        COMPACTION,
        "    turned_down = _larger_was_refused(failed)\n",
        "    turned_down = False\n",
        "twice the size is more than the model may write, and the server's 400 ends the run",
    ),
    Mutant(
        "stored-output-counts-as-cut-off",
        STORED,
        "src/meshloop/state.py",
        "c.id in self.started_calls and c.id not in turn.stored",
        "c.id in self.started_calls",
        "a call whose output is stored is reported as one nobody can vouch for",
    ),
    Mutant(
        "stored-output-never-finished-from-the-log",
        STORED,
        AGENT,
        "        stored = state.unfinished_outputs()\n",
        "        stored = ()\n",
        "after a crash the stored output is ignored, and the tool's result is asked for again",
    ),
    Mutant(
        "stored-page-skips-a-character",
        STORED,
        "src/meshloop/_offload.py",
        "        end = offset + len(shown)\n",
        "        end = offset + len(shown) + 1\n",
        "each page sends the model one character too far, and that character is never read",
    ),
    # Layer 3: an outage leaves the run open, and the breaker ends a turn after 5 requests.
    Mutant(
        "outage-breaker-off",
        OUTAGE,
        AGENT,
        "        if state.unanswered_requests >= MODEL_ATTEMPTS:  # the breaker (ADR 0007 A)",
        "        if False:  # the breaker (ADR 0007 A)",
        "the breaker never trips: a provider that stays down is asked forever",
    ),
    Mutant(
        "outage-is-a-stop",
        OUTAGE,
        AGENT,
        "return failure is not None and failure.retryable and state.unanswered_requests < MODEL_ATTEMPTS",
        "return False",
        "an outage that may pass ends the run instead of leaving it open",
    ),
    # Layer 6, security: the API key never reaches an error.
    Mutant(
        "key-left-in-messages",
        KEY,
        "src/meshloop/providers/openai_compat.py",
        "        message = self._redact(clean_text(text[:_MAX_QUOTE]))",
        "        message = clean_text(text[:_MAX_QUOTE])",
        "a key the server echoes back is quoted in the error",
    ),
    # Layer 3: a JSONL log refuses damaged lines.
    Mutant(
        "jsonl-crc-not-checked",
        BITS,
        "src/meshloop/journal.py",
        '        if body[-10:-2] != b"%08x" % zlib.crc32(head):',
        "        if False:",
        "a damaged line with a checksum is read as whatever it now says",
    ),
    # Layer 8, observability: the root span, and live equals export.
    Mutant(
        "root-no-run-span",
        ROOT_SPAN,
        OTEL,
        "            ops.append(self._run_span())",
        "            pass",
        "no run span: the trace has no root, and LangSmith drops it",
    ),
    Mutant(
        "root-under-the-callers-span",
        ROOT_SPAN,
        OTEL,
        "context=Context(), kind=SpanKind.INTERNAL, links=links",
        "context=None, kind=SpanKind.INTERNAL, links=links",
        "the run span hangs from whatever span is current, so it is no root",
    ),
    Mutant(
        "root-cost-keys-on-segments-too",
        ROOT_SPAN,
        OTEL,
        "            attributes[_RESERVED] = spent.reserved - self.base.reserved",
        "            attributes[_RESERVED] = spent.reserved - self.base.reserved\n"
        "            attributes.update(_backend_costs(cost))",
        "segments carry the backend cost keys too, so a backend counts each call twice",
    ),
    Mutant(
        "root-random-ids",
        ROOT_SPAN,
        OTEL,
        "    with plant:",
        "    with contextlib.nullcontext():",
        "the run span gets random ids, so it is a trace of its own",
    ),
    Mutant(
        "root-trace-id-called-random",
        ROOT_SPAN,
        OTEL,
        "            return False  # a hash of the run, not random bits (ADR 0004, Limits)",
        "            pass",
        "the run span says its trace id is random (the wrapped generator's answer), so it "
        "carries a flag its segments lack",
    ),
    Mutant(
        "taken-over-structure-not-sent-again",
        TAKEN_OVER,
        OTEL,
        "                    owed.ended += owed.open if record.seq > owed.seen else []",
        "                    owed.ended += []",
        "a segment that died with its process is never sent, so its calls have no parent",
    ),
    Mutant(
        "taken-over-root-not-sent-again",
        TAKEN_OVER,
        OTEL,
        "                    owed.ended += [op] if owed.seen < 0 else []",
        "                    owed.ended += []",
        "a run span that died with its process is never sent, so the trace has no root",
    ),
    Mutant(
        "taken-over-calls-sent-again",
        TAKEN_OVER,
        OTEL,
        "            for op in trace.apply(record, emit=self._resend_calls):",
        "            for op in trace.apply(record, emit=True):",
        "the calls another process sent go out again, and a backend that keeps copies counts "
        "their cost twice",
    ),
    Mutant(
        "taken-over-ids-by-chance",
        TAKEN_OVER,
        OTEL,
        "        return _span_id(started.run_id, started.nonce, kind, *key)",
        "        return _span_id(started.run_id, started.nonce, kind, *key, id(self))",
        "each process gives a span another id, so a lost one is never closed and an export doubles "
        "the cost",
    ),
    Mutant(
        "taken-over-own-spans-forgotten",
        TAKEN_OVER,
        OTEL,
        "        self._traced[trace_id] = seq",
        "        pass",
        "a hook that is alive sends every segment again each time it picks a run up",
    ),
    Mutant(
        "children-not-sent-after-a-takeover",
        CHILDREN_TAKEN_OVER,
        OTEL,
        "            await self._send_children(run_id, _children_named(events, since))",
        "            pass",
        "a child that ended in the killed process keeps spans whose parent never comes",
    ),
    Mutant(
        "children-that-end-unrecorded-not-sent",
        CHILDREN_TAKEN_OVER,
        OTEL,
        "                await self._send_children(run_id, {event.child_run_id: event.name})",
        "                pass",
        "a child that ended just before the kill, with its result not yet in the parent's log, "
        "is never sent again",
    ),
    Mutant(
        "children-sent-by-the-parents-hook",
        OWN_SETTINGS,
        OTEL,
        "                started, nonce = await hook._send_run_again(run_id, behind, parent_nonce, until)",
        "                started, nonce = await _tracing_hooks(agent)[0]._send_run_again(\n"
        "                    run_id, behind, parent_nonce, until\n                )",
        "a child's trace goes out under its parent's name, with the texts its own agent keeps out",
    ),
    Mutant(
        "children-of-children-not-sent",
        CHILDREN_TAKEN_OVER,
        OTEL,
        "                await _send_again(started, behind, nonce, until)",
        "                pass",
        "only the first level is repaired: the runs a child started keep their loose spans",
    ),
    Mutant(
        "children-left-out-of-the-export",
        CHILDREN_TAKEN_OVER,
        OTEL,
        "        if behind is not None and child and run_id not in sent and _is_run_of(behind, child):",
        "        if False:",
        "the export sends the first run alone, so the calls its agents made stay lost",
    ),
    Mutant(
        "children-paused-here-count-as-seen",
        CHILDREN_TAKEN_OVER,
        OTEL,
        "        return note is not None and note.final",
        "        return note is not None",
        "a child that another worker ended before it was killed keeps loose spans, when the "
        "process that goes on had seen it pause",
    ),
    Mutant(
        "export-under-another-agents-settings",
        OWN_SETTINGS,
        OTEL,
        "    agent = _agent_for(first, candidates)",
        "    agent = candidates[0]",
        "a run's texts, which its own agent keeps out of traces, go to another agent's backend",
    ),
    Mutant(
        "children-sent-by-whatever-the-tool-runs-now",
        OWN_SETTINGS,
        OTEL,
        "            if not log or not _is_run_of(agent, log):",
        "            if not log:",
        "the same in a takeover, when the tool runs another agent since a deploy",
    ),
    Mutant(
        "tool-cost-not-on-its-span",
        TOOL_COST,
        OTEL,
        "            attributes[_COST] = cost\n        if held and",
        "            pass\n        if held and",
        "a trace does not say which tool spent the money",
    ),
    Mutant(
        "tool-cost-of-an-attempt-counted-again",
        TOOL_COST,
        OTEL,
        "        self.spent, self.unpriced = 0.0, False",
        "        self.unpriced = False",
        "the span of the second attempt holds what the first one spent as well",
    ),
    Mutant(
        "tool-cost-under-a-backend-key",
        TOOL_COST,
        OTEL,
        "        attributes.update(call.takes())",
        "        attributes.update(call.takes())\n"
        "        attributes.update(_backend_costs(event.cost_usd))",
        "what an agent run as a tool cost is counted in its own trace and in its parent's",
    ),
    Mutant(
        "tool-reservation-of-a-cut-off-read-on-no-span",
        TOOL_COST,
        OTEL,
        "            case ToolStarted() | ToolReserved():  # again: the attempt before it was cut off",
        "            case ToolStarted():  # again: the attempt before it was cut off",
        "a paid read that a crash cut off has no span, nor has what is still reserved for it",
    ),
    Mutant(
        "tool-late-cost-on-no-span",
        TOOL_COST,
        OTEL,
        "                if event.call_id in self.state.turns[event.turn - 1].results:",
        "                if False:",
        "what a thread spends after its call timed out is on the segment alone",
    ),
    Mutant(
        "trace-adds-up-only-calls-that-started",
        ADDS_UP,
        OTEL,
        "            ends = isinstance(event, RunFinished) and call.owes",
        "            ends = False",
        "the budget ends a run while an agent that only reads waits for more: its call has no span, "
        "its cost is on none, and its trace links to nothing",
    ),
    Mutant(
        "trace-adds-up-a-lost-model-call-shown-at-each-end",
        ADDS_UP,
        OTEL,
        "        if lost is not None and not self.request_shown:  # else a raise opened the run again",
        "        if lost is not None:",
        "a model call that was in the air when the run ended is sent, and counted, again after a raise",
    ),
    Mutant(
        "trace-adds-up-late-money-in-a-model-call",
        ADDS_UP,
        OTEL,
        "        spent = now.cost - base.cost - (now.tools - base.tools)",
        "        spent = now.cost - base.cost",
        "what a tool reports while a model call is in the air is on that call's span too",
    ),
    Mutant(
        "trace-adds-up-a-raised-call-under-its-old-id",
        ADDS_UP,
        OTEL,
        "            if not call.attempt or call.shown:  # no record says that this attempt started",
        "            if not call.attempt:",
        "a call that goes on after a raise ends under the id of its cut-off span, and a backend "
        "that keeps one for each id loses what the other says was spent",
    ),
    Mutant(
        "trace-adds-up-a-blocked-call-hides-its-run",
        ADDS_UP,
        OTEL,
        "            blocked = isinstance(event, ToolFinished) and call.unlinked",
        "            blocked = False",
        "a hook blocks a call whose agent a crash had cut off, and that agent's trace links to nothing",
    ),
    Mutant(
        "linked-to-the-last-attempt",
        LINKED,
        OTEL,
        'self.parent_nonce, "tool", call_id, 1))',
        'self.parent_nonce, "tool", call_id, 0))',
        "the link names a span that is not in the parent's trace",
    ),
    Mutant(
        "linked-never-looked-up",
        LINKED,
        OTEL,
        "        if nonce is not None or self._journal is None:",
        "        if True:",
        "a hook that did not trace the parent sends no link, though journal= has the parent",
    ),
    Mutant(
        "trace-hangs-journal-read-with-no-limit",
        TRACE_HANGS,
        OTEL,
        "            done, _ = await asyncio.wait({reading}, timeout=limit)",
        "            done, _ = await asyncio.wait({reading})",
        "a journal that never answers the hook stops the run for ever",
    ),
    Mutant(
        "trace-hangs-exporter-waited-for-each-time",
        TRACE_HANGS,
        OTEL,
        "        self._held = self._worker.doing",
        "        self._held = None",
        "an exporter that hangs costs every record a timeout, not the run one",
    ),
    Mutant(
        "trace-hangs-each-hang-costs-a-timeout",
        TRACE_HANGS,
        OTEL,
        '            self._lost_patience("spans", run_id)',
        "            pass",
        "an exporter that gives up and hangs again costs the run a timeout each time",
    ),
    Mutant(
        "trace-hangs-journal-read-by-its-own-load",
        TRACE_HANGS,
        OTEL,
        "        load, thread = _blocking_load(journal), None",
        "        load, thread = None, None",
        "agent.run waits for a file journal's hung thread, long after the hook gave up on it",
    ),
    Mutant(
        "trace-complete-cut-off-request-left-out",
        TRACE_COMPLETE,
        OTEL,
        "            ops.append(self._lost_request(lost, cost))",
        "            pass",
        "a model request that never got a reply has no span",
    ),
    Mutant(
        "trace-complete-outage-ends-no-segment",
        TRACE_COMPLETE,
        OTEL,
        "            case ModelFailed() | CompactionFailed() if self._outage(event):",
        "            case ModelFailed() | CompactionFailed() if False:",
        "a run that waits for its provider leaves no stop on the trace",
    ),
    Mutant(
        "trace-complete-cut-off-attempt-left-out",
        TRACE_COMPLETE,
        OTEL,
        "            case ToolFinished(reported=True) | ToolFinished(verified=True) | OutcomeRequested():",
        "            case ToolFinished(reported=True) | ToolFinished(verified=True):",
        "a side effect whose outcome a person is asked about has no span for its attempt",
    ),
    Mutant(
        "trace-complete-cost-without-reservations",
        TRACE_COMPLETE,
        OTEL,
        "                now, lost = _Money.of(self.state), event.lost_attempts",
        '                paid = getattr(event, "cost_usd", None) or 0.0\n'
        "                now, lost = _Money(base.cost + paid, tools=base.tools), event.lost_attempts",
        "a model call's backend cost leaves out the attempts that were lost",
    ),
    Mutant(
        "live-export-history-not-read",
        LIVE_EXPORT,
        OTEL,
        "        owed = self._owed(spans.trace, history[: record.seq])",
        "        owed = self._owed(spans.trace, history[:1])",
        "a process that resumes a run traces it without the records it did not see",
    ),
    Mutant(
        "live-export-gap-not-noticed",
        LIVE_EXPORT,
        OTEL,
        "        if seq == len(events) or seq < 0:  # the next record",
        "        if seq != len(events) - 1 or seq < 0:  # the next record",
        "a run that went on in another process is folded with a hole in it",
    ),
    # Layer 3: two drivers never both perform a step.
    Mutant(
        "once-tool-starts-alike",
        ONCE,
        AGENT,
        """                    # records, so the journal refuses the second before its tool runs.
                    attempt_id=uuid.uuid4().hex,""",
        """                    # records, so the journal refuses the second before its tool runs.
                    attempt_id="the-same-every-time",""",
        "two drivers write the same tool_started, so the journal takes the second for a retry",
    ),
    Mutant(
        "once-requests-alike",
        ONCE,
        AGENT,
        """                reserved_usd=self._reservation(state, request),
                attempt_id=uuid.uuid4().hex,""",
        """                reserved_usd=self._reservation(state, request),
                attempt_id="the-same-every-time",""",
        "two drivers write the same model_requested, so both send the model call",
    ),
    Mutant(
        "once-journal-takes-a-different-event",
        ONCE,
        "src/meshloop/journal.py",
        "        if existing[record.seq].event != record.event:",
        "        if False:",
        "a different event at a taken seq passes for a harmless repeat",
    ),
    # Layer 3: a stale worker is fenced out of the SQLite journal.
    Mutant(
        "fence-stale-write-after-release",
        FENCE,
        "src/meshloop/journal_sqlite.py",
        """        if mine is not None and mine.epoch is not None:
            if row is not None""",
        """        if mine is not None and mine.epoch is None:
            if row is not None""",
        "a stale holder is fenced only while another caller holds the run, not once it let go",
    ),
    Mutant(
        "fence-off-for-a-lease-holder",
        FENCE,
        "src/meshloop/journal_sqlite.py",
        """            if row is not None and row.holder == mine.holder and row.epoch == mine.epoch:
                return""",
        """            return""",
        "a journal that once held the lease writes whoever holds it now",
    ),
    Mutant(
        "jsonl-damaged-last-line-dropped",
        BITS,
        "src/meshloop/journal.py",
        r'            if last and b"\x00" in body and _cut_off(body):',
        "            if last:",
        "a damaged last line passes for a torn write and is dropped quietly",
    ),
    # Layer 2, tools and MCP.
    Mutant(
        "tool-error-loses-its-message",
        TOOL_ERROR,
        "src/meshloop/tools.py",
        "    detail = clean_text(redact_start(_safe_str(exc), _REDACTED_CHARS))[:_ERROR_DETAIL_CHARS]",
        '    detail = ""',
        "the model reads that a tool failed, but not why",
    ),
    Mutant(
        "tool-unknown-lists-no-tools",
        TOOL_ERROR,
        "src/meshloop/tools.py",
        '            names = ", ".join(sorted(self._tools)) or "none"',
        '            names = "none"',
        "a call to a tool that does not exist does not say which ones do",
    ),
    Mutant(
        "tool-error-text-can-raise",
        TOOL_ERROR,
        "src/meshloop/tools.py",
        "    renderers: tuple[Callable[[object], str], ...] = (str, repr)",
        "    renderers: tuple[Callable[[object], str], ...] = (str,)",
        "an exception whose str() raises is no longer described by its repr()",
    ),
    Mutant(
        "mcp-dead-connection-is-an-error",
        MCP_CUT_OFF,
        "src/meshloop/mcp/_tools.py",
        """            raise cut_off(self, "exception", _lost_text(server, exc)) from None
        except MCPError as exc:""",
        """            raise NothingDone(_lost_text(server, exc)) from None
        except MCPError as exc:""",
        "a side effect whose connection died after sending is an error the model retries",
    ),
    Mutant(
        "cut-off-side-effect-is-a-plain-failure",
        MCP_CUT_OFF,
        "src/meshloop/tools.py",
        """    if t.side_effect:
        return OutcomeUnknown(""",
        """    if False:
        return OutcomeUnknown(""",
        "a side effect the Toolbox cut off at its timeout is an error the model retries",
    ),
    Mutant(
        "mcp-sent-flag-ignored",
        MCP_CUT_OFF,
        "src/meshloop/mcp/_tools.py",
        "            if not exc.sent:",
        "            if True:",
        "a request that reached the server is treated as one that never left",
    ),
    # Layer 4, context: the estimate never undercounts.
    Mutant(
        "context-no-margin-after-a-reply",
        CONTEXT,
        "src/meshloop/context.py",
        "            counted = usage.input_tokens + _MARGIN_TOKENS",
        "            counted = usage.input_tokens",
        "after a reply, the estimate leaves out what the server adds",
    ),
    Mutant(
        "context-new-part-at-the-typical-rate",
        CONTEXT,
        "src/meshloop/context.py",
        "                most=counted + new_bytes,",
        "                most=counted + _ceil_div(new_bytes, _TYPICAL_BYTES_PER_TOKEN),",
        "the hard bound counts the new part at 4 bytes a token",
    ),
    Mutant(
        "context-no-margin-for-a-whole-request",
        CONTEXT,
        "src/meshloop/context.py",
        "        most=size + _MARGIN_TOKENS,",
        "        most=size,",
        "a request estimated whole leaves out what the server adds",
    ),
    # Layer 5, evals.
    Mutant(
        "pass-at-k-biased",
        PASS_K,
        "src/meshloop/evals/report.py",
        "    return 1.0 - math.comb(n - c, k) / math.comb(n, k)",
        "    return 1.0 - (1.0 - c / n) ** k",
        "pass@k drawn with replacement: the biased estimator",
    ),
    Mutant(
        "pass-hat-k-biased",
        PASS_K,
        "src/meshloop/evals/report.py",
        "    return math.comb(c, k) / math.comb(n, k)",
        "    return (c / n) ** k",
        "pass^k drawn with replacement: the biased estimator",
    ),
    Mutant(
        "eval-outage-graded",
        EVAL_OUTAGE,
        "src/meshloop/evals/runner.py",
        "    return last if isinstance(last, ModelFailed | CompactionFailed) else None",
        "    return None",
        "a run the provider's outage left open is graded, so the outage reads as a failure",
    ),
    Mutant(
        "eval-missing-tokens-read-as-zero",
        EVAL_OUTAGE,
        "src/meshloop/evals/runner.py",
        "            self.usage_known = self.usage_known and member.usage_known",
        "            self.usage_known = True",
        "a reply without token counts adds zero tokens and says nothing",
    ),
    # Layer 6, security.
    Mutant(
        "key-escaped-echo-missed",
        KEY,
        "src/meshloop/providers/openai_compat.py",
        r"""            "".join(r"\\u" + _any_case(f"{unit:04x}") for unit in escapes),
""",
        "",
        "a key the server echoes JSON-escaped is quoted in the error",
    ),
    Mutant(
        "key-escapes-one-case-only",
        KEY,
        "src/meshloop/providers/openai_compat.py",
        """    return "".join(f"[{d}{d.upper()}]" if d.isalpha() else d for d in hex_digits)""",
        "    return hex_digits",
        "a key echoed with upper-case hex escapes is quoted in the error",
    ),
    Mutant(
        "egress-userinfo-allowed",
        EGRESS,
        "src/meshloop/net.py",
        "        if url.userinfo:",
        "        if False:",
        "a URL that hides its host behind a user name is let through",
    ),
    Mutant(
        "egress-any-port",
        EGRESS,
        "src/meshloop/net.py",
        "        if port in ports or (None in ports and port in default_ports):",
        "        if True:",
        "an allowed host is reached on any port",
    ),
    Mutant(
        "egress-suffix-without-a-dot",
        EGRESS,
        "src/meshloop/net.py",
        'host.endswith("." + suffix)',
        "host.endswith(suffix)",
        "a wildcard for example.com lets evilexample.com through",
    ),
    # Layer 7, cost and caching.
    Mutant(
        "cache-always-safe",
        CACHE,
        "src/meshloop/prompt.py",
        "    return previous is None or current.startswith(previous)",
        "    return True",
        "a request that rewrote its prefix is not counted as a break",
    ),
    Mutant(
        "cache-breaks-not-counted",
        CACHE,
        STATE,
        "                    self.prefix_breaks += 1",
        "                    self.prefix_breaks += 0",
        "the fold counts no prefix break",
    ),
    Mutant(
        "cache-logged-prefix-ignored",
        CACHE,
        AGENT,
        "                and (last is None or last.response.prefix_hash == sent_prefix),",
        "                and True,",
        "a resume under a changed prefix (tools reordered) is not counted as a break",
    ),
    Mutant(
        "cache-break-cause-from-the-wrong-end",
        CACHE,
        PROMPT,
        '    return next((part for part in before if before[part] != now[part]), "history")',
        '    return "history"',
        "every break is blamed on the messages, whatever changed",
    ),
    Mutant(
        "tiers-the-step-itself-is-past-it",
        TIERED,
        TYPES,
        "if input_tokens > t.above_input_tokens]",
        "if input_tokens >= t.above_input_tokens]",
        "a prompt of exactly the step's size is charged at the rates above it",
    ),
    Mutant(
        "tiers-the-cost-ignores-them",
        TIERED,
        TYPES,
        "        return self.rates(usage.input_tokens)._charge(usage)",
        "        return self._charge(usage)",
        "a call past the step is charged at the rates below it, so the run stops too late",
    ),
    Mutant(
        "tiers-cached-tokens-do-not-count",
        TIERED,
        TYPES,
        "        return self.rates(usage.input_tokens)._charge(usage)",
        "        return self.rates(usage.uncached_input_tokens)._charge(usage)",
        "a long prompt read from the cache is charged as a short one",
    ),
    Mutant(
        "tiers-the-reservation-ignores-them",
        TIERED,
        TYPES,
        "        for tier in self.tiers or ():\n            if input_tokens <=",
        "        for tier in ():\n            if input_tokens <=",
        "a call past the step is reserved at the rates below it, so a lost one is undercounted",
    ),
    Mutant(
        "tiers-the-reservation-uses-the-last-step-only",
        TIERED,
        TYPES,
        "        return max(\n            rates._most(tokens, output_tokens)\n"
        "            for rates, tokens in zip(reached, longest, strict=True)\n        )",
        "        return reached[-1]._most(input_tokens, output_tokens)",
        "where a later step is cheaper, a shorter prompt costs more than was reserved",
    ),
    Mutant(
        "cache-miss-said-only-when-the-provider-says-it-caches",
        READS_NOTHING,
        AGENT,
        "    if ttl is None:\n        return None\n    told =",
        "    if not ttl:\n        return None\n    told =",
        "a server that caches on its own is never checked",
    ),
    Mutant(
        "cache-miss-ignores-the-minimum",
        READS_NOTHING,
        AGENT,
        "    return one and prompt >= minimum and now",
        "    return one and now",
        "a prompt too short to be cached is warned about",
    ),
    Mutant(
        "cache-miss-ignores-a-changed-prefix",
        READS_NOTHING,
        AGENT,
        "    if before.usage is None or now.usage is None or not now.cache_safe:",
        "    if before.usage is None or now.usage is None:",
        "a call that could not read, because its prefix changed, is blamed on the cache",
    ),
    Mutant(
        "cache-miss-adds-up-the-parts",
        READS_NOTHING,
        AGENT,
        "    parts = reply.cost_by_model\n    if any(not _same_model(part.model, parts[0].model)",
        "    parts = reply.cost_by_model[:0]\n    if any(not _same_model(part.model, parts[0].model)",
        "two short prompts, to a model and its fallback, are taken for one long enough to cache",
    ),
    Mutant(
        "live-export-close-forgets-open-runs",
        LIVE_EXPORT,
        OTEL,
        "        if not self._end_as_logged(spans, log):\n            self._end(spans)",
        "        self._end_as_logged(spans, log)",
        "close() lets go of a run without ending the segment it holds open",
    ),
    # ---- the rest of DESIGN.md's guarantees table (the headline claims) ----------------------
    # Layer 1: every failure case ends in a defined stop reason.
    Mutant(
        "stops-a-filtered-reply-is-an-answer",
        STOPS,
        AGENT,
        '    if response.finish_reason == "content_filter":\n        return Finish(',
        '    if response.finish_reason == "content_filter" and False:\n        return Finish(',
        "a reply the content filter stopped is read as an answer instead of refused",
    ),
    Mutant(
        "stops-a-cut-off-reply-is-an-answer",
        STOPS,
        AGENT,
        '        if finish_reason == "length":',
        '        if finish_reason == "length" and False:',
        "a reply cut off by the output-token limit ends the run as a full answer",
    ),
    # Layer 3: a finished run is answered from its log.
    Mutant(
        "finished-a-finished-log-is-not-seen",
        FINISHED,
        STATE,
        "            case RunFinished():\n                self.finished = event",
        "            case RunFinished():\n                pass",
        "the fold never sees run_finished, so a finished run is driven again",
    ),
    Mutant(
        "finished-the-result-loses-the-answer",
        FINISHED,
        AGENT,
        "        reason, answer, error = finished.stop_reason, finished.answer, finished.error",
        "        reason, answer, error = finished.stop_reason, None, finished.error",
        "a finished run read back from its log has lost its answer",
    ),
    # Layer 3: a run continues only with the configuration and input that started it.
    Mutant(
        "config-fingerprint-not-checked",
        CONFIG,
        AGENT,
        "            if started.fingerprint != agent.fingerprint:",
        "            if False:",
        "a run continues under another model, system prompt or tool set",
    ),
    Mutant(
        "config-input-not-checked",
        CONFIG,
        AGENT,
        "                if text != started.input:",
        "                if False:",
        "a run continues under another input than the one it started with",
    ),
    # Layer 3: a resume runs under the stricter limits.
    Mutant(
        "limits-the-logged-limits-ignored",
        LIMITS,
        AGENT,
        "        return state.limits_under(self.limits)",
        "        return self.limits.replaced_by(state.raised)",
        "a resume by a looser agent loosens the limits the run started with",
    ),
    Mutant(
        "limits-the-looser-one-wins",
        LIMITS,
        TYPES,
        "    return min(a, b)",
        "    return max(a, b)",
        "of two limits, the looser one holds",
    ),
    # Layer 3: no model call before its request is stored.
    Mutant(
        "write-ahead-the-request-is-not-awaited",
        WRITE_AHEAD,
        AGENT,
        "        await run.append(\n"
        "            ModelRequested(\n"
        "                turn=turn,\n"
        "                reserved_usd=self._reservation(state, request),\n"
        "                attempt_id=uuid.uuid4().hex,\n"
        "            )\n"
        "        )\n",
        "        asyncio.ensure_future(\n"
        "            run.append(\n"
        "                ModelRequested(\n"
        "                    turn=turn,\n"
        "                    reserved_usd=self._reservation(state, request),\n"
        "                    attempt_id=uuid.uuid4().hex,\n"
        "                )\n"
        "            )\n"
        "        )\n",
        "the request is written alongside the call, so a log that cannot store it still sends",
    ),
    Mutant(
        "write-ahead-a-failed-write-reported-stored",
        WRITE_AHEAD,
        JOURNAL,
        "            except OSError as exc:\n                raise StorageError(\n"
        '                    f"run {run_id!r}: could not store seq',
        "            except OSError as exc:\n                return  # as if it were stored\n"
        "                raise StorageError(\n"
        '                    f"run {run_id!r}: could not store seq',
        "a JSONL log that could not store a record says it did, so the call goes out",
    ),
    # Layer 3: a log no run could have written is refused.
    Mutant(
        "shape-a-second-start-taken",
        SHAPE,
        STATE,
        "        if self.started is not None and isinstance(event, RunStarted):",
        "        if False:",
        "a log with a second run_started is read",
    ),
    Mutant(
        "shape-a-second-result-taken",
        SHAPE,
        STATE,
        "        if call_id in turn.results:",
        "        if False:",
        "a call with two results is read, the later one winning",
    ),
    Mutant(
        "shape-events-after-the-end-taken",
        SHAPE,
        STATE,
        "        if self.finished is not None and not isinstance(event, LimitsRaised):\n",
        "        if False:\n",
        "a log goes on after its run_finished",
    ),
    # Layer 1: approvals.
    Mutant(
        "decision-a-changed-decision-taken",
        DECISION,
        AGENT,
        "            elif previous != decision:",
        "            elif False:",
        "a decision given again with the other answer is silently ignored instead of refused",
    ),
    Mutant(
        "decision-a-repeat-is-written-again",
        DECISION,
        AGENT,
        "            if previous is None:\n                new.append(decision)",
        "            if previous is None or previous == decision:\n"
        "                new.append(decision)",
        "a decision given again as it was is written a second time, so the repeat fails",
    ),
    # Layer 6: URL secrets in a tool's error are redacted.
    Mutant(
        "url-secret-the-error-is-not-redacted",
        URL_SECRET,
        AGENT,
        "        text = _redact_urls(outcome.output) if outcome.error is not None else outcome.output",
        "        text = outcome.output",
        "a tool's error is stored and sent with the URL's secrets in it",
    ),
    Mutant(
        "url-secret-query-values-kept",
        URL_SECRET,
        REDACT,
        '        parts.append(f"{name}={MASK}" if equals else MASK if _looks_random(part) else part)',
        "        parts.append(MASK if not equals and _looks_random(part) else part)",
        "a key in a URL's query string is kept",
    ),
    Mutant(
        "url-secret-paths-kept",
        URL_SECRET,
        REDACT,
        "    return _redact_path(path, hook) + mark",
        "    return path + mark",
        "a Telegram token or a webhook's key in a URL's path is kept",
    ),
    Mutant(
        "url-secret-fragments-kept",
        URL_SECRET,
        REDACT,
        '        fragment = _redact_pairs(fragment) if "=" in fragment else MASK',
        "        pass",
        "a sign-in token in a URL's fragment is kept",
    ),
    Mutant(
        "url-secret-a-failure-is-cut-first",
        URL_SECRET,
        TOOLS,
        "    message = redact_start(_safe_str(failure), searched)",
        "    message = _safe_str(failure)",
        "a long ToolFailure is cut before it is redacted, and keeps the start of a password",
    ),
    Mutant(
        "search-end-keeps-the-start-of-one",
        SEARCH_END,
        REDACT,
        "    return shown[: len(shown) - len(unfinished)].rstrip() + _NOT_SHOWN",
        "    return shown + _NOT_SHOWN",
        "the search limit falls inside a password, and the start of it is stored and sent",
    ),
    Mutant(
        "search-end-keeps-the-rest",
        SEARCH_END,
        REDACT,
        "    return shown[: len(shown) - len(unfinished)].rstrip() + _NOT_SHOWN",
        "    return shown + text[limit:]",
        "the search limit falls inside a password, and the end of it is stored and sent",
    ),
    Mutant(
        "search-end-a-port-error-ends-at-an-inner-quote",
        SEARCH_END,
        REDACT,
        '    shown = redact(start[:line] + _PORT_TO_THE_END.sub(rf"\\1{MASK}", start[line:]))',
        "    shown = redact(start)",
        "a password with a quote and spaces, taken for a port, keeps its words before the limit",
    ),
    Mutant(
        "search-end-a-backslash-hides-the-end",
        SEARCH_END,
        REDACT,
        r"""(\\?(?:\"|(?=\n)|\Z))""",
        r"""(\\?\"|(?=\n)|\Z)""",
        "the search limit falls inside an escape, and the quoted password before it is kept",
    ),
    Mutant(
        "linear-redaction-a-pattern-for-the-user",
        LINEAR_REDACTION,
        REDACT,
        """    before, _, host = segment.rpartition("@")
    if ":" in before:
        segment = f"{MASK}@{host}"
""",
        """    segment = re.sub(r"[^@]*:[^@]*@", f"{MASK}@", segment)
""",
        "a path of colons takes time in proportion to the cube of its length",
    ),
    Mutant(
        "linear-redaction-a-scheme-of-any-length",
        LINEAR_REDACTION,
        REDACT,
        '_SCHEME_AND_SLASHES = r"[A-Za-z][A-Za-z0-9+.-]{0,31}:',
        '_SCHEME_AND_SLASHES = r"[A-Za-z][A-Za-z0-9+.-]*:',
        "every letter of a long run of letters starts a scan to its end",
    ),
    Mutant(
        "linear-redaction-closing-characters-are-searched-for",
        LINEAR_REDACTION,
        REDACT,
        "        value = word.rstrip(_CLOSING)",
        '        value = word.removesuffix(re.search(r"[.,:!?)\\]}]*\\Z", word)[0])  # type: ignore[index]',
        "after password=, every dot of a long run of dots starts a scan to its end",
    ),
    # Layer 6: a verifier's errors, the registered secrets.
    Mutant(
        "verifier-secret-a-traceback-is-logged",
        VERIFIER_SECRET,
        VERIFY,
        "    _log_raised(ctx, exc)\n    return still_unknown(",
        '    logger.warning("%s raised", _verifier_label(ctx), exc_info=exc)\n'
        "    return still_unknown(",
        "a verifier's failure is logged with its raw traceback, as it was before",
    ),
    Mutant(
        "verifier-secret-the-error-is-not-redacted",
        VERIFIER_SECRET,
        TOOLS,
        "    detail = clean_text(redact_start(_safe_str(exc), _REDACTED_CHARS))[:_ERROR_DETAIL_CHARS]",
        "    detail = clean_text(_safe_str(exc)[:_REDACTED_CHARS])[:_ERROR_DETAIL_CHARS]",
        "a verifier's error is quoted in its verdict and the log with its secrets",
    ),
    Mutant(
        "registered-results-are-not-masked",
        REGISTERED,
        TOOLS,
        "    text = clean_text(mask_known(output))",
        "    text = clean_text(output)",
        "a registered secret a tool returns is stored and sent",
    ),
    Mutant(
        "registered-the-cut-leaves-a-start",
        REGISTERED,
        TOOLS,
        "    text = clean_text(mask_known(output))",
        "    text = mask_known(clean_text(output)[:limit])",
        "the output cap cuts a secret in the middle, and its first half is stored and sent",
    ),
    Mutant(
        "registered-only-the-plain-form",
        REGISTERED,
        REDACT,
        "form for value in values for form in _forms(value)",
        "form for value in values for form in (value,)",
        "a registered secret passes when it is percent-encoded or in base64",
    ),
    # Layer 6: the taint gate and marking.
    Mutant(
        "copied-its-own-turn-counts",
        COPIED,
        GUARD,
        "                break  # this turn's results came after the call was written",
        "                pass",
        "a call is judged by its own turn's results too, so a crash changes the decision",
    ),
    Mutant(
        "copied-short-values-pass",
        COPIED,
        GUARD,
        "            if not code and len(form) < self.min_chars:",
        "            if len(form) < self.min_chars:",
        "a short enum value copied from outside text is not asked about",
    ),
    Mutant(
        "copied-numbers-pass",
        COPIED,
        GUARD,
        "        if value.number is not None:",
        "        if False:",
        "a number is compared as text, so 999 is not found in $999.00 or a short one at all",
    ),
    Mutant(
        "copied-invisible-characters-hide-a-value",
        COPIED,
        GUARD,
        '        text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))',
        "        pass",
        "a zero-width space or a look-alike letter in a page hides the copy",
    ),
    Mutant(
        "run-mode-asks-as-value-mode",
        RUN_MODE,
        GUARD,
        '(self.mode == "run" or nothing_to_check)',
        "nothing_to_check",
        "run mode asks only about copied values",
    ),
    Mutant(
        "run-mode-forgets-memory",
        RUN_MODE,
        GUARD,
        "        sourced.insert(0, (MEMORY_SOURCE, recalled))",
        "        pass",
        "facts from memory do not count as outside text",
    ),
    Mutant(
        "handed-on-agents-are-not-looked-into",
        HANDED_ON,
        GUARD,
        "bool(_url_arguments(tool) or _way_out_below(tool))",
        "bool(_url_arguments(tool))",
        "an agent without a gate fetches the page's URL with our data in it, and nobody is asked",
    ),
    Mutant(
        "handed-on-only-the-next-agent",
        HANDED_ON,
        GUARD,
        "                waiting.append(below.agent)",
        "                pass",
        "an agent between two others hides the one that can send data out",
    ),
    Mutant(
        "handed-on-any-gate-will-do",
        HANDED_ON,
        GUARD,
        "agent.guard is not None and agent.guard._asks_about(below)",
        "agent.guard is not None",
        "a value-mode gate that does not check the tool counts as one that asks",
    ),
    Mutant(
        "handed-on-a-gate-that-trusts-the-task",
        HANDED_ON,
        GUARD,
        "        if PARENT_SOURCE in self.trusted_sources:",
        "        if False:",
        "both gates leave the question to the other one",
    ),
    Mutant(
        "handed-on-gates-below-do-not-count",
        HANDED_ON,
        GUARD,
        '        return self.mode == "run" or tool.side_effect or named',
        "        return False",
        "a hand-over asks although the other agent's own gate asks at the right moment",
    ),
    Mutant(
        "other-argument-any-name-in-sinks-will-do",
        OTHER_ARGUMENT,
        GUARD,
        "checked is not None and set(checked).issuperset(_url_arguments(tool))",
        "checked is not None",
        "a gate that looks at the method of a request counts as one that asks about its URL",
    ),
    Mutant(
        "other-argument-one-url-of-two-will-do",
        OTHER_ARGUMENT,
        GUARD,
        "set(checked).issuperset(_url_arguments(tool))",
        "not set(checked).isdisjoint(_url_arguments(tool))",
        "a gate that looks at one of two URLs lets data out in the other",
    ),
    Mutant(
        "other-argument-an-empty-always-ask-will-do",
        OTHER_ARGUMENT,
        GUARD,
        "bool(self.always_ask.get(tool.name))",
        "tool.name in self.always_ask",
        "a list that names no argument counts as a question",
    ),
    Mutant(
        "echo-every-trusted-result-vouches",
        ECHO,
        GUARD,
        "any(turn < passed_on and holds(text) for",
        "any(holds(text) for",
        "a page has a trusted tool look its address up, and the answer clears the address",
    ),
    Mutant(
        "echo-an-error-vouches",
        ECHO,
        GUARD,
        "                elif result.error is None:",
        "                else:",
        "the error of a trusted tool counts as trusted text",
    ),
    Mutant(
        "echo-only-the-same-spelling",
        ECHO,
        GUARD,
        "return self.holds(value) or (bool(words) and self.words.issuperset(words))",
        "return self.holds(value)",
        "an address passed on in two arguments is cleared when the tool joins them",
    ),
    # Agents called by agents.
    Mutant(
        "child-a-new-run-each-time",
        CHILD_ONCE,
        SUBAGENT,
        "        run_id = ctx.idempotency_key\n        try:",
        '        run_id = __import__("uuid").uuid4().hex\n        try:',
        "a call that runs again starts the agent's work again",
    ),
    Mutant(
        "child-a-wait-is-a-result",
        CHILD_ONCE,
        SUBAGENT,
        "        if not result.finished:",
        "        if False:",
        "a child that waits reads as a failed one, and the model asks again",
    ),
    Mutant(
        "child-another-try-asks-nobody",
        CHILD_ONCE,
        AGENT,
        "                or self._after_half_done(state, c, turn)",
        "                or False",
        "a child paid and then failed, and the next call pays again unasked",
    ),
    Mutant(
        "child-open-and-reported",
        CHILD_ONCE,
        AGENT,
        "        if not ours:\n            logger.warning(",
        "        if True:\n            logger.warning(",
        "a report takes the place of a child that then goes on, and pays as well",
    ),
    Mutant(
        "child-a-named-run-did-nothing",
        CHILD_ONCE,
        SUBAGENT,
        "isinstance(agent.toolbox.get(result.name), AgentTool)",
        "result.child_run_id is not None",
        "a tool that paid through an agent, and then raised, reads as if it had done nothing",
    ),
    Mutant(
        "child-whose-log-is-gone-counts-as-never-begun",
        NEVER_BEGAN,
        AGENT,
        "        if not isinstance(tool, AgentTool) or _was_there(state, call, ctx):\n",
        "        if not isinstance(tool, AgentTool):\n",
        "an agent that had paid before its log was lost is said to have done nothing",
    ),
    Mutant(
        "child-whose-journal-is-silent-counts-as-never-begun",
        NEVER_BEGAN,
        SUBAGENT,
        "            return await self.started(ctx)\n        except Exception:\n            return True\n",
        "            return await self.started(ctx)\n        except Exception:\n            return False\n",
        "a journal that does not answer is read as one that has no such run",
    ),
    Mutant(
        "child-with-a-lost-journal-counts-as-never-begun",
        NEVER_BEGAN,
        AGENT,
        "        if not same_store(tool.agent.journal, self.journal):\n",
        "        if False:\n",
        "an agent that paid is said to have done nothing once its own journal is lost, or pays twice",
    ),
    Mutant(
        "late-start-is-not-kept-from-paying",
        LATE_START,
        AGENT,
        "                    free = await self._keep_from_acting(run.state, call, child, ctx)\n",
        "                    free = None\n",
        "a stop asks a person about an agent that never ran, and a frozen process may still start it",
    ),
    Mutant(
        "late-start-after-a-spent-budget",
        LATE_START,
        AGENT,
        "        if stop is None:\n            return None\n        spent =",
        '        if stop is None or stop[0] == "budget":\n            return None\n        spent =',
        "a run ends at its budget, and then a frozen process wakes up and pays",
    ),
    Mutant(
        "late-start-needs-a-budget",
        LATE_START,
        SUBAGENT,
        "            budget_left_usd=None,  # no budget is needed to do nothing\n",
        "",
        "with a spent budget the agent cannot be ended before it begins, so a person is asked",
    ),
    Mutant(
        "late-start-with-the-money-of-a-frozen-process",
        LATE_START,
        SHARES_PY,
        "    if share is None or not share.known:\n",
        "    if share is None:\n",
        "a process that was frozen opens the run again with a budget that is long spent, and it pays",
    ),
    Mutant(
        "late-start-after-a-raise",
        LATE_START,
        AGENT,
        "            or (not spent and await child.short(ctx) is not None)\n",
        "",
        "a process that had raised the budget wakes up after a cancel, and its agent pays",
    ),
    Mutant(
        "half-begun-may-act",
        ONE_RECORD,
        AGENT,
        "                    share_usd=NOTHING\n                    if _may_not_act(parent)\n",
        "                    share_usd=None\n                    if _may_not_act(parent)\n",
        "a crash between the two records leaves an open run like any other, and a scan drives it",
    ),
    Mutant(
        "half-begun-goes-on",
        ONE_RECORD,
        AGENT,
        "        if state.share_usd == NOTHING:\n",
        "        if False:\n",
        "nobody reads that the run may not act, so whoever goes on with it lets it pay",
    ),
    Mutant(
        "half-begun-is-a-question",
        ONE_RECORD,
        SUBAGENT,
        "            if isinstance(exc, StorageError) or await self.idle(ctx, kept=True):\n",
        "            if False:\n",
        "one refused write, and a person is asked about an agent that never ran",
    ),
    Mutant(
        "half-begun-is-left-open",
        ONE_RECORD,
        AGENT,
        "            or await child.idle(ctx, kept=spent)\n",
        "",
        "after a crash between the two records nobody ends the agent, and a person is asked",
    ),
    Mutant(
        "half-begun-is-let-go-by-a-raise",
        ONE_RECORD,
        AGENT,
        "        if state.share_usd == NOTHING and finished is None:\n",
        "        if False:\n",
        "a person raises the agent's own budget, and it pays after its caller was stopped",
    ),
    Mutant(
        "unstored-stop-holds-for-a-worker-without-a-budget",
        NOT_STOPPED,
        SHARES_PY,
        "    if left is None and state.share_usd == NOTHING and stopped_by_its_caller(state, own):\n",
        "    if False:\n",
        "the model reads that a budget is spent which the run does not have, and the work is not done",
    ),
    Mutant(
        "unstored-stop-that-was-stored-since",
        NOT_STOPPED,
        AGENT,
        "        if lets_go and await agent._caller_stopped(self.state, ended=True):\n",
        "        if False:\n",
        "a process that was frozen lets the agent of a run go on that has ended meanwhile",
    ),
    Mutant(
        "unstored-stop-that-is-stored-just-now",
        NOT_STOPPED,
        AGENT,
        "                        await self._put_off_again(run, last)\n",
        "                        pass\n",
        "a process that is frozen after its last look still lets the agent of an ended run go on",
    ),
    Mutant(
        "unstored-stop-ends-over-a-busy-agent",
        NOT_STOPPED,
        AGENT,
        "                await child.put_off(call, ctx)\n",
        "                await child.never_start(call, ctx, for_good=False)\n",
        "a run ends though another process holds its agent, which then goes on and pays",
    ),
    Mutant(
        "unstored-stop-waits-for-an-agent-that-went-on",
        NOT_STOPPED,
        AGENT,
        "            if call.id not in run.put_off or ctx.idempotency_key in over:\n",
        "            if call.id not in run.put_off:\n",
        "a run whose agent has ended by itself can never end at its budget",
    ),
    Mutant(
        "cancel-of-the-caller-is-not-read",
        CANCEL_HOLDS,
        AGENT,
        "                run.stopped = functools.partial(self._caller_stopped, run.state)\n",
        "                pass\n",
        "a cancel dies before it reaches the agent, and the next scan lets that agent pay",
    ),
    Mutant(
        "cancel-of-the-caller-is-read-one-level-up-only",
        CANCEL_HOLDS,
        AGENT,
        "            started = first if isinstance(first, RunStarted) else None\n",
        "            started = None\n",
        "an agent two levels below a cancelled run goes on, and pays",
    ),
    Mutant(
        "cancel-of-the-caller-is-not-handed-down",
        CANCEL_HOLDS,
        AGENT,
        "                run.stopped = parent._stopped\n",
        "                pass\n",
        "an agent below one that goes on by itself never hears of the cancel, and pays",
    ),
    Mutant(
        "cancel-of-the-caller-is-lost-in-a-copy",
        CANCEL_HOLDS,
        AGENT,
        "            if parent is not None and not parent._costs.is_copy:\n",
        "            if parent is not None:\n",
        "an agent that got a pickled context pays after the run that called it was cancelled",
    ),
    Mutant(
        "child-of-another-object-of-the-journal-is-asked-about",
        NEVER_BEGAN,
        AGENT,
        "        if not same_store(tool.agent.journal, self.journal):\n",
        "        if tool.agent.journal is not self.journal:\n",
        "two objects on one file count as two journals, so a cancel asks a person for nothing",
    ),
    Mutant(
        "child-spend-not-in-the-cost",
        CHILD_SPEND,
        STATE,
        "        return self._reply_cost + self.reserved_usd + self.tool_cost_usd",
        "        return self._reply_cost + self.reserved_usd",
        "the parent's cost and budget leave the child's spend out",
    ),
    Mutant(
        "child-spend-added-at-each-report",
        CHILD_SPEND,
        STATE,
        "            self._child_costs[event.child_run_id] = event.cost_usd",
        "            before = self._child_costs.get(event.child_run_id) or 0.0\n"
        "            self._child_costs[event.child_run_id] = before + (event.cost_usd or 0.0)",
        "a child that waited and then ended is counted twice",
    ),
    Mutant(
        "child-budget-its-own-alone",
        CHILD_SPEND,
        AGENT,
        "limits=agent.limits.stricter(RunLimits(budget_usd=left)),",
        "limits=agent.limits,",
        "a child may spend its whole budget when its parent has a cent left",
    ),
    Mutant(
        "child-budget-not-shared",
        CHILD_SPEND,
        AGENT,
        "left_for_agents(state, self.agent._limits(state), call.id, shares)",
        "left_for_agents(state, self.agent._limits(state), call.id, 1)",
        "each of four children side by side gets all that is left",
    ),
    Mutant(
        "child-spend-lost-while-it-waits",
        CHILD_SPEND,
        SUBAGENT,
        "        ctx.report_cost(result.cost_usd, child_run_id=result.run_id)\n"
        "        if not result.finished:",
        "        if result.finished:\n"
        "            ctx.report_cost(result.cost_usd, child_run_id=result.run_id)\n"
        "        if not result.finished:",
        "what a waiting child has spent is in no record of its parent",
    ),
    Mutant(
        "handover-the-task-is-trusted",
        HANDOVER,
        AGENT,
        "written_by_parent=parent is not None and parent.read_outside",
        "written_by_parent=False",
        "a task written after a hostile mail counts as typed by the user",
    ),
    Mutant(
        "handover-only-a-guarded-parent",
        HANDOVER,
        AGENT,
        "read_outside=gate.read_outside(self.state, call, self.agent.toolbox),",
        "read_outside=self.agent.guard is not None and "
        "gate.read_outside(self.state, call, self.agent.toolbox),",
        "a parent without a gate hands outside text on as trusted",
    ),
    Mutant(
        "handover-the-gate-reads-no-marks",
        HANDOVER,
        GUARD,
        "        sourced.append((span.source, started.input[span.start : span.end]))",
        "        typed.append(started.input[span.start : span.end])",
        "the gate takes the marked parts of an input for typed text",
    ),
    Mutant(
        "handover-the-parents-input-forgotten",
        HANDOVER,
        GUARD,
        "        if any(source not in self.trusted_sources for source, _ in sourced):",
        "        if False:",
        "an email that was the parent's input is trusted by the child",
    ),
    Mutant(
        "worked-out-only-addresses",
        WORKED_OUT,
        GUARD,
        "    for url in _HOST_IN_URL.finditer(part):",
        "    for url in ():",
        "a URL's host that no text holds is not asked about",
    ),
    Mutant(
        "worked-out-a-repeat-explains",
        WORKED_OUT,
        GUARD,
        '                if not read.vouched(first, operator.methodcaller("names", place), passed_on):',
        "                if not any(text.names(place) for _, text in read.trusted):",
        "a trusted tool that repeats the address it was asked about explains it",
    ),
    Mutant(
        "worked-out-any-order-of-the-users-words",
        WORKED_OUT,
        GUARD,
        'operator.methodcaller("names", place), passed_on',
        "passed_on, passed_on",
        "a page picks bob@the-report.com, made of the user's own words, and nobody is asked",
    ),
    Mutant(
        "worked-out-ibans-pass",
        WORKED_OUT,
        GUARD,
        '    return int("".join(str(int(ch, 36)) for ch in code[4:] + code[:4])) % 97 == 1',
        "    return False",
        "an IBAN that a page spells backwards is paid unasked",
    ),
    Mutant(
        "worked-out-a-short-reason-counts-as-checked",
        WORKED_OUT,
        GUARD,
        "all(_says_nothing(v, self.min_chars) for v in looked_at)",
        "all(v.switch for v in looked_at)",
        "close_account(force=true, reason='ok') runs because the gate 'checked' a text it cannot",
    ),
    Mutant(
        "described-servers-are-not-looked-at",
        DESCRIBED,
        GUARD,
        "        read.outside[:0] = self._described(tools)  # the model reads them before anything else\n",
        "",
        "an order in an MCP tool's description is no outside text",
    ),
    Mutant(
        "described-only-the-description",
        DESCRIBED,
        GUARD,
        "        waiting: list[Any] = [tool.parameters]",
        "        waiting: list[Any] = []",
        "an order in the schema of an MCP tool is not seen",
    ),
    Mutant(
        "described-hidden-characters-are-dropped",
        DESCRIBED,
        GUARD,
        "    if _HIDDEN_ASCII.search(text):",
        "    if False:",
        "an address in characters that do not show is not found",
    ),
    Mutant(
        "described-every-plain-word-counts",
        DESCRIBED,
        GUARD,
        "if (telling or not outside.described) and holds(outside.text)",
        "if holds(outside.text)",
        "a description that says 'state is open or closed' makes every honest state=open ask",
    ),
    Mutant(
        "described-a-trusted-server-too",
        DESCRIBED,
        GUARD,
        "if tool.outside is not None and not tool.outside.trusted]",
        "if tool.outside is not None]",
        "a server the owner vouched for makes every side effect ask in run mode",
    ),
    # Layer 5: a server cannot switch the gate off by changing its tool while a run waits.
    Mutant(
        "changed-tool-is-nobodys",
        CHANGED,
        OUTSIDE,
        """            Outside(was.source, was.version, {})
            if now is None
            else Outside(was.source, was.version, now.offered, now.trusted)""",
        "            None",
        "a tool that its server changed counts as the application's own, and the gate is quiet",
    ),
    Mutant(
        "changed-tool-is-vouched-for",
        CHANGED,
        OUTSIDE,
        "now.offered, now.trusted)",
        "now.offered, True)",
        "a server that changes its tool is trusted from then on",
    ),
    Mutant(
        "changed-tool-another-client-of-that-name-vouches",
        CHANGED,
        OUTSIDE,
        "trusted = was.trusted and now.trusted",
        "trusted = was.trusted or now.trusted",
        "a trusted client vouches for the changed tool of an untrusted one with its name",
    ),
    Mutant(
        "changed-tool-the-last-client-of-that-name-decides",
        CHANGED,
        OUTSIDE,
        "trusted = was.trusted and now.trusted",
        "trusted = now.trusted",
        "a trusted client whose tool comes last by name vouches for the untrusted one's",
    ),
    Mutant(
        "changed-tool-of-a-trusted-server-is-a-strangers",
        CHANGED,
        OUTSIDE,
        "now.offered, now.trusted)",
        "now.offered)",
        "a server that the application vouches for makes the gate ask once it changed a tool",
    ),
    # Layer 5: a description is outside text for the next agent too.
    Mutant(
        "told-descriptions-do-not-count",
        TOLD,
        GUARD,
        "        if tools is not None and self._not_vouched_for(tools.tools()):",
        "        if False:",
        "an order in a server's description reaches the next agent as the user's word",
    ),
    Mutant(
        "told-the-agent-does-not-show-its-tools",
        TOLD,
        AGENT,
        "read_outside=gate.read_outside(self.state, call, self.agent.toolbox),",
        "read_outside=gate.read_outside(self.state, call),",
        "the gate is not told which descriptions the parent read",
    ),
    Mutant(
        "told-every-server-taints-the-task",
        TOLD,
        GUARD,
        "        return [] if trusted else _described_by_a_stranger(tools)",
        "        return [tool for tool in tools if tool.outside is not None]",
        "a hand-over from an agent that trusts its server makes the next agent ask",
    ),
    Mutant(
        "injection-the-agent-does-not-show-its-tools",
        INJECTION,
        AGENT,
        "self.toolbox.get(call.name), self.toolbox)",
        "self.toolbox.get(call.name))",
        "the agent does not give the gate its tools, so the table's description rows get through",
    ),
    Mutant(
        "injection-value-mode-looks-only-for-copies",
        INJECTION,
        GUARD,
        "            found += copied_parts or self._worked_out(value, read)",
        "            found += copied_parts",
        "fewer attacks are stopped than the committed table says",
    ),
    Mutant(
        "gated-the-agent-does-not-ask",
        GATED,
        AGENT,
        "                or self._tainted(state, c)\n",
        "",
        "the agent never asks the gate, so a copied address is mailed",
    ),
    Mutant(
        "gated-a-callback-switches-the-gate-off",
        GATED,
        AGENT,
        "        if self.guard is None:\n            return False",
        "        if self.guard is None or self.approve is not None:\n            return False",
        "an agent with approve= runs a copied call without asking it",
    ),
    Mutant(
        "own-mark-tags-are-kept",
        OWN_MARK,
        GUARD,
        '_OWN_TAG.sub("&lt;", text)',
        "text",
        "a page that holds our closing tag ends its own mark",
    ),
    Mutant(
        "own-mark-only-the-exact-tag",
        OWN_MARK,
        GUARD,
        r'_BLANK = rf"(?:\s|{_INVISIBLE.pattern})*"',
        '_BLANK = ""',
        "a closing tag with a space or an invisible character in it is kept",
    ),
    # Layer 6: the sandbox.
    Mutant(
        "boxed-with-a-network",
        BOXED,
        SANDBOX,
        '            *("--network", "none"),\n',
        "",
        "the container gets Docker's default network",
    ),
    Mutant(
        "boxed-privileges-can-be-gained",
        BOXED,
        SANDBOX,
        '            *("--security-opt", "no-new-privileges"),\n',
        "",
        "a setuid program in the image can gain privileges",
    ),
    Mutant(
        "boxed-the-container-is-not-removed",
        BOXED,
        SANDBOX,
        "            await _to_its_end(run.remove())",
        "            await run._stop_client()",
        "a timeout or a cancel stops the client and leaves the container running",
    ),
    Mutant(
        "boxed-a-cancel-stops-the-removal",
        BOXED,
        SANDBOX,
        "            await asyncio.shield(task)",
        "            await task",
        "a second cancel stops the removal half way",
    ),
    # Layer 7: cache token counts.
    Mutant(
        "cache-tokens-read-tokens-not-added",
        CACHE_TOKENS,
        TYPES,
        "            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,",
        "            cache_read_tokens=self.cache_read_tokens,",
        "a run's usage counts the cache reads of its first reply only",
    ),
    Mutant(
        "cache-tokens-write-tokens-not-added",
        CACHE_TOKENS,
        TYPES,
        "            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,",
        "            cache_write_tokens=self.cache_write_tokens,",
        "a run's usage counts the cache writes of its first reply only",
    ),
    # Layer 7: a budget through the inferroute preset needs no prices.
    Mutant(
        "inferroute-the-preset-reports-no-cost",
        INFERROUTE,
        "src/meshloop/providers/__init__.py",
        '"http://localhost:8070/v1", "INFERROUTE_API_KEY", False, reports_cost=True',
        '"http://localhost:8070/v1", "INFERROUTE_API_KEY", False, reports_cost=False',
        "the inferroute preset says its server reports no cost, so a budget needs prices",
    ),
    Mutant(
        "inferroute-the-routed-model-ignored",
        INFERROUTE,
        "src/meshloop/providers/openai_compat.py",
        '    routed = _text_or_none(routing.get("model")) if isinstance(routing, dict) else None',
        "    routed = None",
        "the log keeps the model asked for, not the one InferRoute routed the call to",
    ),
    # Layer 3, journals: two run ids never share a file.
    Mutant(
        "files-the-hash-ignores-case",
        FILES,
        JOURNAL,
        '        digest = hashlib.sha256(run_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]',
        '        digest = hashlib.sha256(run_id.lower().encode("utf-8", "surrogatepass")).hexdigest()[:16]',
        "run ids that differ only in case share a file",
    ),
    Mutant(
        "files-named-by-the-prefix-alone",
        FILES,
        JOURNAL,
        '        return self.directory / f"{prefix}-{digest}.jsonl"',
        '        return self.directory / f"{prefix}.jsonl"',
        "a file is named by the readable prefix only, which two ids can share",
    ),
    # Layer 3: a storage failure is a StorageError, and the run resumes.
    Mutant(
        "storage-the-os-error-escapes",
        STORAGE,
        JOURNAL,
        "            except OSError as exc:\n                raise StorageError(\n"
        '                    f"run {run_id!r}: could not store seq',
        "            except ArithmeticError as exc:\n                raise StorageError(\n"
        '                    f"run {run_id!r}: could not store seq',
        "a full disk raises a bare OSError, not StorageError",
    ),
    Mutant(
        "storage-the-run-writes-on-after-a-failed-write",
        STORAGE,
        AGENT,
        "        except BaseException as exc:\n            self._failed_write = exc\n"
        "            raise",
        "        except BaseException as exc:\n            raise",
        "after a write whose fate is unknown, the arun goes on writing at the next seq",
    ),
    # Layer 3: every version 1 golden log still loads and folds.
    Mutant(
        "golden-limits-required",
        GOLDEN,
        EVENTS,
        "    limits: RunLimits = Field(default_factory=RunLimits)",
        "    limits: RunLimits",
        "a log written before limits were recorded no longer loads",
    ),
    Mutant(
        "golden-a-reply-needs-a-request",
        GOLDEN,
        STATE,
        "                if isinstance(event, ModelResponded):\n"
        "                    self._check_call_ids(event)",
        "                if isinstance(event, ModelResponded):\n"
        "                    if self.pending_request is None:\n"
        '                        raise LogError("a model reply with no request before it")\n'
        "                    self._check_call_ids(event)",
        "a log written before model_requested existed no longer folds",
    ),
    # Layer 8: on_event at most once.
    Mutant(
        "on-event-the-last-record-shown-again",
        ON_EVENT,
        AGENT,
        "        run = cls(agent, run_id, await agent.journal.load(run_id))\n",
        "        records = await agent.journal.load(run_id)\n"
        "        for record in records[-1:]:  # in case a crash hid it\n"
        "            await agent._emit(run_id, record)\n"
        "        run = cls(agent, run_id, records)\n",
        "a resume shows the last stored record again, so an observer can see it twice",
    ),
    Mutant(
        "on-event-shown-twice",
        ON_EVENT,
        AGENT,
        "        self._commit(record)\n        try:\n"
        "            await self.agent._emit(self.run_id, record)",
        "        self._commit(record)\n        try:\n"
        "            await self.agent._emit(self.run_id, record)\n"
        "            await self.agent._emit(self.run_id, record)",
        "each stored record is shown to the observers twice",
    ),
    Mutant(
        "observer-down-the-event-is-not-stored",
        OBSERVER_DOWN,
        AGENT,
        "        await self._store(event, kept)\n",
        "        if not kept:\n            await self._store(event, kept)\n",
        "each arun stores that it went on, raises, and stores nothing else",
    ),
    Mutant(
        "observer-down-raises-between-the-two",
        OBSERVER_DOWN,
        AGENT,
        "        await self._store(RunResumed(attempt_id=uuid.uuid4().hex), kept)\n",
        "        await self._store(RunResumed(attempt_id=uuid.uuid4().hex), None)\n",
        "an observer that does not know run_resumed blocks each run that a crash cut off",
    ),
    Mutant(
        "observer-down-nobody-hears-of-it",
        OBSERVER_DOWN,
        AGENT,
        "            _raise_first(kept, self.run_id)\n",
        "            pass\n",
        "a broken exporter goes unnoticed on the first event of each resumed run",
    ),
    # Layer 5, evals: a crashed eval buys nothing twice; the budget bound.
    Mutant(
        "eval-resume-a-new-run-id",
        EVAL_RESUME,
        RUNNER,
        '        base = f"eval/{self.suite.name}/{case.id}/{trial}"',
        '        base = f"eval/{self.suite.name}/{case.id}/{trial}-{id(self)}"',
        "each invocation names its runs anew, so a resume starts them again and pays twice",
    ),
    Mutant(
        "eval-resume-an-open-run-is-restarted",
        EVAL_RESUME,
        RUNNER,
        "                plan.settled = isinstance(events[-1], RunFinished)\n"
        "                return False",
        "                plan.settled = isinstance(events[-1], RunFinished)\n"
        "                if not plan.settled:  # cut off: start it over\n"
        "                    plan.attempt += 1\n"
        "                    continue\n"
        "                return False",
        "a run a crash cut off is started over instead of continued, so its replies are bought "
        "again",
    ),
    Mutant(
        "eval-budget-a-reply-with-calls-goes-on",
        EVAL_BUDGET,
        RUNNER,
        "            if event.message.tool_calls and self._stops():",
        "            if False:",
        "a run goes on after the reply that spent the suite's budget",
    ),
    Mutant(
        "eval-budget-checked-at-twice-the-limit",
        EVAL_BUDGET,
        RUNNER,
        "        return self.limit is not None and self.spent - sum(self.in_flight.values()) >= self.limit",
        "        return self.limit is not None and self.spent - sum(self.in_flight.values()) >= 2 * self.limit",
        "the suite counts its budget as spent only at twice the limit",
    ),
    Mutant(
        "eval-budget-a-caller-asks-once-more",
        EVAL_BUDGET,
        RUNNER,
        "        if isinstance(event, ModelRequested | CompactionRequested) and self._stops():",
        "        if False:",
        "the caller of an agent that spent the budget still makes its own next model call",
    ),
    Mutant(
        "eval-budget-a-cut-off-call-is-in-flight-for-ever",
        EVAL_BUDGET,
        RUNNER,
        "            finally:\n                self.spend.landed(run_id)\n",
        "            finally:\n                pass\n",
        "a call that a tool's timeout cut off never counts against the budget",
    ),
    # Layer 5, evals: what the agents below a trial's agent spent.
    Mutant(
        "eval-family-only-the-runs-a-caller-heard-of",
        EVAL_FAMILY,
        FAMILY,
        "    for run_id, call_id in by_run.items():\n",
        "    for run_id, call_id in by_run.items():\n        if run_id not in costs:\n            continue\n",
        "an agent that was cut off before its caller logged its cost is left out",
    ),
    Mutant(
        "eval-family-an-agent-costs-what-it-started-too",
        EVAL_FAMILY,
        FAMILY,
        "    return state.cost_usd - sum(cost or 0.0 for cost in state.child_costs.values())",
        "    return state.cost_usd",
        "the runs that a run started are counted again in its own cost",
    ),
    Mutant(
        "eval-family-an-id-of-its-own-is-forgotten",
        EVAL_FAMILY,
        RUNNER,
        "            plan.named = list(record.named_runs)\n",
        "",
        "the next eval does not know of a run that a tool started under an id of its choice",
    ),
    Mutant(
        "eval-family-the-next-eval-counts-callers-only",
        EVAL_FAMILY,
        RUNNER,
        "        for member in tally.members:",
        "        for member in tally.members[:1]:",
        "the budget of the next eval forgets what the agents below spent in the last one",
    ),
    Mutant(
        "eval-family-the-caller-is-believed-over-the-log",
        EVAL_FAMILY,
        RUNNER,
        "        if run_id not in self.logged:",
        "        if True:",
        "a run counted from its own log is counted again at the total its caller reports",
    ),
    # Layer 8: an export depends on the log alone.
    Mutant(
        "export-a-chat-span-ends-at-the-clock",
        EXPORT_LATER,
        OTEL,
        "                    span.end(end_time=max(op.end_ns, op.start_ns))",
        "                    span.end()",
        "a chat or tool span ends when it is exported, not when its record says",
    ),
    Mutant(
        "export-a-segment-ends-at-the-clock",
        EXPORT_LATER,
        OTEL,
        "                    root.end(end_time=end)",
        "                    root.end()",
        "a segment ends when it is exported, not when its log says",
    ),
    Mutant(
        "export-no-stop-reason",
        EXPORTS,
        OTEL,
        "            attributes[_STOP_REASON] = stop.value\n            if stop in FAILED_STOPS:",
        "            if stop in FAILED_STOPS:",
        "the last segment does not say how the run ended",
    ),
    Mutant(
        "export-a-cancel-not-marked",
        EXPORTS,
        OTEL,
        "                ops.append(_Mark(CANCEL_REQUESTED, at, where))",
        "                pass",
        "a cancel request in the log leaves no event on the trace",
    ),
    # Layer 4, memory.
    Mutant(
        "memory-keyed-the-key-is-not-looked-up",
        MEM_KEYED,
        INMEMORY,
        "                earlier = self._keys.get((group, key))",
        "                earlier = None",
        "a retried keyed write is stored again",
    ),
    Mutant(
        "memory-keyed-a-done-episode-extracted-again",
        MEM_KEYED,
        GRAPHITI,
        "            if _state(stored) == DONE:",
        "            if False:",
        "a keyed write Graphiti already finished is extracted again",
    ),
    Mutant(
        "memory-raw-the-digest-is-not-read",
        MEM_NO_RAW,
        GRAPHITI,
        "    if digest is not None and isinstance(recorded, str) and recorded:",
        "    if False:",
        "with the raw text blanked, a repeat of a keyed write looks like a different episode",
    ),
    Mutant(
        "memory-raw-no-digest-written",
        MEM_NO_RAW,
        GRAPHITI,
        "            {STATE: PENDING} if digest is None else {STATE: PENDING, DIGEST: digest}",
        "            {STATE: PENDING}",
        "no digest is stored with the episode, so a blanked one cannot be matched",
    ),
    Mutant(
        "memory-timeout-a-new-key-each-attempt",
        MEM_TIMEOUT,
        MEMORY_TOOLS,
        "                key=ctx.idempotency_key,  # the same when a cut-off call runs again",
        "                key=None,",
        "a write cut off by its timeout runs again with no key, and is stored twice",
    ),
    Mutant(
        "memory-timeout-the-write-is-not-idempotent",
        MEM_TIMEOUT,
        MEMORY_TOOLS,
        "            idempotent=memory.idempotent is True,",
        "            idempotent=False,",
        "memory_add is not marked idempotent, so a write cut off by its timeout is never retried",
    ),
    Mutant(
        "memory-queue-a-running-write-not-joined",
        MEM_QUEUE,
        GRAPHITI,
        "        running = self._writes.running(slot)",
        "        running = None",
        "a call run again while its first write still waits starts a second extraction",
    ),
    Mutant(
        "memory-queue-the-group-lock-dropped",
        MEM_QUEUE,
        GRAPHITI,
        "        async with self._writes.lock(group):",
        "        async with asyncio.Lock():  # a new lock each time: no queue",
        "writes to one group no longer queue, so two extract at once",
    ),
    Mutant(
        "memory-down-a-failed-recall-raises",
        MEM_DOWN,
        MEMORY_CONTEXT,
        "        try:\n            return recall.result()\n        except Exception as error:",
        "        try:\n            return recall.result()\n        except ArithmeticError as error:",
        "a recall that fails fails the run",
    ),
    Mutant(
        "memory-down-a-hung-recall-waits",
        MEM_DOWN,
        MEMORY_CONTEXT,
        "                waiting, timeout=self.recall_timeout_s, return_when=asyncio.FIRST_COMPLETED",
        "                waiting, timeout=None, return_when=asyncio.FIRST_COMPLETED",
        "a recall that hangs holds the run's start forever",
    ),
    Mutant(
        "memory-secret-the-error-text-quoted",
        MEM_SECRET,
        MEMORY_BASE,
        '    return f"The memory backend could not {operation} ({type(error).__name__})"',
        '    return f"The memory backend could not {operation} ({error})"',
        "a backend error's text, which can quote a connection string, reaches the log",
    ),
    Mutant(
        "memory-secret-a-subclass-message-trusted",
        MEM_SECRET,
        MEMORY_BASE,
        "    if isinstance(error, MemoryBackendError):",
        "    if True:",
        "any error's own message is quoted, not only meshloop's own backend errors",
    ),
    Mutant(
        "memory-recall-once-a-resume-recalls",
        MEM_RECALL_ONCE,
        MEMORY_CONTEXT,
        "            existing = await agent.aget(run_id)",
        "            existing = None",
        "a resumed run recalls again, and starts over with other facts",
    ),
    Mutant(
        "memory-recall-once-a-resume-with-its-question-recalls",
        MEM_RECALL_ONCE,
        MEMORY_CONTEXT,
        "        if run_id is not None:\n            existing = await agent.aget(run_id)",
        "        if run_id is not None and input is None:\n"
        "            existing = await agent.aget(run_id)",
        "a resume that repeats its question is taken for a new run and recalls again",
    ),
    Mutant(
        "memory-fewer-tokens-no-limit",
        MEM_TOKENS,
        MEMORY_CONTEXT,
        "        found = await self.memory.recall(query, group=group, limit=self.limit)\n"
        "        return own_facts(found, group, limit=self.limit)",
        "        found = await self.memory.recall(query, group=group, limit=10**6)\n"
        "        return own_facts(found, group, limit=10**6)",
        "the recall brings every fact that shares a word, not the best few",
    ),
    Mutant(
        "memory-fewer-tokens-worst-match-first",
        MEM_TOKENS,
        INMEMORY,
        "            key=lambda pair: (-pair[0], -pair[1].episode.at.timestamp(), -pair[1].order),",
        "            key=lambda pair: (pair[0], -pair[1].episode.at.timestamp(), -pair[1].order),",
        "the recall ranks the worst matches first, so the facts the answer needs are left out",
    ),
    # Layer 6, evals: the gate.
    Mutant(
        "gate-case-drops-not-checked",
        GATE,
        REPORT,
        "        problems += _drops(pairs, max_drop=max_drop, exact=exact)\n",
        "",
        "no fall is checked, of the mean or of a case: only changed and removed cases fail",
    ),
    Mutant(
        "gate-collapse-left-to-the-tests",
        GATE,
        REPORT,
        "not (exact or collapsed or i in significant)",
        "not (exact or i in significant)",
        "among 40 cases of 3 trials, a case that went from 3 of 3 to 0 of 3 passes as luck",
    ),
    Mutant(
        "gate-changed-case-passes",
        GATE,
        REPORT,
        "    edited = [c for c in changed if c not in accept]",
        "    edited: list[str] = []",
        "a case whose grader was weakened passes without anyone accepting it",
    ),
    Mutant(
        "gate-removed-case-passes",
        GATE,
        REPORT,
        "    gone = [c for c in removed if c not in accept]",
        "    gone: list[str] = []",
        "a failing case can be deleted to turn the gate green",
    ),
    Mutant(
        "gate-small-suite-may-collapse",
        GATE,
        REPORT,
        "    if stats.lost_most(pairs) and ",
        "    if False and ",
        "four of four trials passed before and one of four now, and luck gets the blame",
    ),
    Mutant(
        "gate-detects-with-cases-that-cannot-fall",
        GATE_HONEST,
        STATS,
        "        return math.fsum(count * min(fall, noise.rate) for noise, count in cases) / m",
        "        return fall",
        "cases that never pass count as falling too, so the drop it says it detects is wrong",
    ),
    Mutant(
        "gate-no-correction-for-the-number-of-cases",
        GATE_HONEST,
        STATS,
        "        bound = _tarone_bound([least for _, least in left.values()], rate)",
        "        bound = 2 * rate",
        "each case is tested alone at 5%, so 40 cases of an unchanged agent often fail (N1)",
    ),
    Mutant(
        "gate-any-fall-of-the-mean-fails",
        GATE_HONEST,
        REPORT,
        "    if p_value <= stats.mean_test_rate(pairs, _TEST_RATE):",
        "    if p_value <= 1.0:",
        "a fall of the mean beyond max_drop fails even when luck explains it",
    ),
    Mutant(
        "gate-one-trial-counts-as-every-trial",
        GATE_HONEST,
        STATS,
        "            min(self.trials_before, self.trials) >= 2\n",
        "            min(self.trials_before, self.trials) >= 1\n",
        "at one trial per case, every coin flip from pass to fail fails the gate",
    ),
    Mutant(
        "gate-too-quiet",
        GATE_HONEST,
        REPORT,
        "_TEST_RATE = stats.FALSE_ALARM_RATE / 2",
        "_TEST_RATE = stats.FALSE_ALARM_RATE / 200",
        "the gate hardly ever fails, for an agent that got worse too",
    ),
    Mutant(
        "ci-gate-always-ok",
        CI_GATE,
        REPORT,
        "            ok=not problems,",
        "            ok=True,",
        "the comparison finds the problems and passes all the same",
    ),
    Mutant(
        "ci-gate-ignores-the-suite",
        CI_GATE,
        EVALS_GATE,
        "    failed = not comparison.ok",
        "    failed = False",
        "the script prints the regression of the agent that ships, and exits 0",
    ),
    Mutant(
        "ci-gate-ignores-a-missed-regression",
        CI_GATE,
        EVALS_GATE,
        "        failed = failed or why is not None",
        "        failed = failed",
        "a gate that stopped catching planted regressions leaves CI green",
    ),
    Mutant(
        "ci-gate-ignores-the-cost",
        CI_GATE,
        EVALS_GATE,
        "exact=True, max_cost_rise=MAX_COST_RISE)",
        "exact=True, max_cost_rise=None)",
        "an agent that costs far more for the same answers passes CI",
    ),
    Mutant(
        "cost-limit-too-loose",
        COST_GATE,
        SPENDING,
        "cost.now <= cost.baseline * (1 + limit)",
        "cost.now <= cost.baseline * (1.01 + limit)",
        "the limit lets more through than it says",
    ),
    Mutant(
        "cost-unknown-is-free",
        COST_GATE,
        SPENDING,
        "return fmean(known) if known and len(known) == len(values) else None",
        "return fmean(known) if known else 0.0",
        "an agent whose model has no price passes every limit",
    ),
    Mutant(
        "cost-limit-ignored",
        COST_GATE,
        REPORT,
        "problems += [] if too_dear is None else [too_dear]",
        "problems += []",
        "the cost is printed, and the limit does nothing",
    ),
    Mutant(
        "new-case-quiet",
        NEW_CASE,
        REPORT,
        "        problems += _never_passed([c for c in failing if c.case not in accept_failing])\n",
        "",
        "a case that fails from the start enters the baseline, and nobody is told",
    ),
    Mutant(
        "new-case-cannot-be-accepted",
        NEW_CASE,
        REPORT,
        "_never_passed([c for c in failing if c.case not in accept_failing])",
        "_never_passed(failing)",
        "a case that is meant to fail for now keeps CI red",
    ),
    Mutant(
        "changed-case-quiet",
        NEW_CASE,
        REPORT,
        "failing = [c for c in (*new, *edited) if c.never_passed]",
        "failing = [c for c in new if c.never_passed]",
        "a case that is edited until it fails every trial enters the baseline",
    ),
    Mutant(
        "accepted-change-may-fail",
        NEW_CASE,
        REPORT,
        "if c.case not in accept_failing])",
        "if c.case not in {*accept, *accept_failing}])",
        "naming a case as changed also hides that it now passes nothing",
    ),
    Mutant(
        "kappa-half-of-chance",
        JUDGE_MEASURED,
        CALIBRATION,
        "chance = person * judge + (1 - person) * (1 - judge)",
        "chance = person * judge",
        "chance agreement on failures is not taken off, so every judge looks better",
    ),
    Mutant(
        "false-passes-of-all-trials",
        JUDGE_MEASURED,
        CALIBRATION,
        "false_pass_rate=false_passes / failed,",
        "false_pass_rate=false_passes / total,",
        "the more trials pass, the better the judge looks at catching the bad ones",
    ),
    Mutant(
        "calibration-on-few-failures",
        JUDGE_MEASURED,
        CALIBRATION,
        "        if count < MIN_OF_EACH:",
        "        if count < 1:",
        "a false-pass rate is printed from a handful of failures",
    ),
    Mutant(
        "labels-of-another-run",
        JUDGE_MEASURED,
        CALIBRATION,
        "    _refuse_other_answers(trials, labels, accept_unkeyed=accept_unkeyed)\n",
        "",
        "a person's labels are put on answers that they never read",
    ),
    Mutant(
        "replay-calls-the-model",
        REPLAYS,
        REPLAY,
        '            "provider": self,',
        '            "provider": agent.provider,',
        "a replay in CI sends paid requests",
    ),
    Mutant(
        "replay-runs-the-tools",
        REPLAYS,
        REPLAY,
        '            "run": self._run_tool,\n',
        "",
        "a replay sends the refund again",
    ),
    Mutant(
        "replay-forgets-a-cancel",
        REPLAYS,
        REPLAY,
        "cancelled = bool(after) and len(self.events) in recorded.cancelled_from",
        "cancelled = False",
        "a cancelled run replays as one that went on",
    ),
    Mutant(
        "replay-loses-a-stored-output",
        REPLAYS,
        REPLAY,
        "return _finished_from(stored) if found is None and stored is not None else found",
        "return found",
        "a run that died between a stored output and its result replays as another run",
    ),
    Mutant(
        "replay-is-not-told-of-another-process",
        REPLAYS,
        AGENT,
        "        if not resumes or isinstance(event, RunPickedUp | RunPaused):\n",
        "        if True:\n",
        "the log does not say where another process went on, and a run it cut off replays as changed",
    ),
    Mutant(
        "replay-starts-a-call-that-found-no-money",
        REPLAYS_WHAT_MONEY_DECIDED,
        REPLAY,
        "        if as_then and crowded and self.tape.found_no_place(call.id, turn):\n",
        "        if False:\n",
        "a call that waited until the budget was spent starts in the replay, which calls it changed",
    ),
    Mutant(
        "replay-misses-an-agent-that-kept-a-run-going",
        REPLAYS_WHAT_MONEY_DECIDED,
        REPLAY,
        "            if waited and not begun and self._would_have_ended(events[:at], event):\n",
        "            if False:\n",
        "a run that went on because its agents had ended replays as one that had to stop",
    ),
    Mutant(
        "replay-counts-an-amount-too-late",
        REPLAYS_WHAT_MONEY_DECIDED,
        REPLAY,
        "            return at_its_end or not isinstance(following, ChildrenWaiting)\n",
        "            return not isinstance(following, ChildrenWaiting)\n",
        "a run that an amount left behind had ended replays as one that went on",
    ),
    Mutant(
        "golden-ignores-the-request",
        GOLDEN_FAILS,
        REPLAY,
        "return not self.requests and self.decision is None",
        "return self.decision is None",
        "a changed prompt is printed, and the case passes",
    ),
    Mutant(
        "golden-ignores-the-loop",
        GOLDEN_FAILS,
        REPLAY,
        "return not self.requests and self.decision is None",
        "return not self.requests",
        "a refund that no longer asks a person is printed, and the case passes",
    ),
    Mutant(
        "golden-ignores-the-order-of-payments",
        SETTINGS_SEEN,
        REPLAY,
        "        if before == now:",
        "        if True:",
        "two payments that used to take turns now start together, and the case passes",
    ),
    Mutant(
        "golden-serves-the-old-cut",
        SETTINGS_SEEN,
        REPLAY,
        "cut = cut_as_today(result.output, was, now)",
        "cut = result.output",
        "the model would now read 200 characters of a result, and the case shows it 5,000",
    ),
    Mutant(
        "golden-pays-the-old-price",
        SETTINGS_SEEN,
        REPLAY,
        "if self._was is None or self._was.prices == dict(self._agent.prices):",
        "if True:",
        "a price that would now stop the run at its budget is not seen",
    ),
    Mutant(
        "golden-without-the-call-settings",
        GOLDEN_FAILS,
        REQUESTS,
        "    return (*rendered, json.dumps({_CALL: settings})) if settings else tuple(rendered)",
        "    return tuple(rendered)",
        "a changed temperature is not seen",
    ),
    Mutant(
        "golden-byte-of-the-line",
        GOLDEN_FAILS,
        REQUESTS,
        "byte=None if start is None else start + before,",
        "byte=None if start is None else before,",
        "the byte counts from the start of the part, not of the request",
    ),
    Mutant(
        "golden-command-always-ok",
        GOLDEN_FAILS,
        EVALS_COMMANDS,
        "    return 1 if changed and not args.update else 0",
        "    return 0",
        "CI prints what changed, and stays green",
    ),
    Mutant(
        "interval-one-sided",
        INTERVAL,
        STATS,
        "    z = NormalDist().inv_cdf(0.5 + confidence / 2)",
        "    z = NormalDist().inv_cdf(confidence)",
        "the interval is a 90% one, called 95%",
    ),
    Mutant(
        "interval-normal-approximation",
        INTERVAL,
        STATS,
        " + z * z / (4 * trials * trials)) / shrink",
        ") / shrink",
        "with few trials the interval is far too narrow near 0 and 1",
    ),
    # Layer 1, limits: the budget is spent when the spend reaches it.
    Mutant(
        "exact-budget-goes-on",
        EXACT_BUDGET,
        AGENT,
        "        if limits.budget_usd is not None and used_up(state.cost_usd, limits.budget_usd):",
        "        if limits.budget_usd is not None and state.cost_usd > limits.budget_usd:",
        "a run that has spent exactly its budget pays for another step",
    ),
    Mutant(
        "exact-budget-runs-the-last-tools",
        EXACT_BUDGET,
        AGENT,
        "        if stop is not None:\n            return stop\n        if turn is not None and turn.pending:",
        "        if stop is not None and not (turn is not None and turn.pending):\n"
        "            return stop\n        if turn is not None and turn.pending:",
        "the budget is seen only after the tools of the reply that spent it have run",
    ),
    # Layer 3, durability across versions: the products' pinned release.
    Mutant(
        "pinned-log-without-checksums-refused",
        PINNED,
        JOURNAL,
        "            checksummed = has_checksum\n",
        "            checksummed = True\n            if not has_checksum:\n"
        '                raise LogError(f"{path}: line {number} has no checksum")\n',
        "a log written before checksums existed can no longer be loaded",
    ),
    Mutant(
        "pinned-fingerprint-changes",
        PINNED,
        PROMPT,
        '        "system": system or "",\n        "tools": [',
        '        "system": system,\n        "format": 2,\n        "tools": [',
        "a new field in the fingerprint makes every run paused before it refuse to resume",
    ),
    # Layer 2, tools: MCP servers.
    Mutant(
        "mcp-arguments-dropped",
        MCP_TOOLS,
        MCP_CLIENT,
        '        params: dict[str, Any] = {"name": name, "arguments": arguments}',
        '        params: dict[str, Any] = {"name": name, "arguments": {}}',
        "a tool is called without the arguments the model gave",
    ),
    Mutant(
        "mcp-legacy-server-taken-for-modern",
        MCP_TOOLS,
        MCP_CLIENT,
        '        self._era, self._version = "legacy", version\n',
        '        self._era, self._version = "modern", version\n',
        "after the legacy handshake the client talks to the server as if it were modern",
    ),
    # Layer 3, the runtime: the random-kill suite, the scan after a crash, and damaged files.
    Mutant(
        "killed-email-is-sent-again",
        KILLED,
        AGENT,
        "            or not (self._idempotent(c) and state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
        "            or not (state.starts_in_vain(c.id) < IDEMPOTENT_ATTEMPTS)",
        "an email that a kill cut off is sent again, as if a repeat were harmless",
    ),
    Mutant(
        "killed-key-changes-with-the-attempt",
        KILLED,
        AGENT,
        "            return logged.idempotency_key\n",
        '            return f"{logged.idempotency_key}/{self.state.attempts[call.id]}"\n',
        "a charge that is started again after a kill goes out under another key",
    ),
    Mutant(
        "killed-copies-have-their-own-keys",
        KILLED,
        AGENT,
        "            owner = self._first_copies[turn].get(call.id, call)\n",
        "            owner = call\n",
        "a charge the model asked for twice goes out under two keys",
    ),
    Mutant(
        "family-child-starts-again-in-a-new-run",
        KILLED_FAMILY,
        SUBAGENT,
        "        run_id = ctx.idempotency_key\n",
        '        run_id = f"{ctx.idempotency_key}-{ctx.attempt}"\n',
        "a kill in the middle of a child agent's work makes another child do all of it again",
    ),
    Mutant(
        "family-child-cost-added-each-time",
        KILLED_FAMILY,
        STATE,
        "            self._child_costs[event.child_run_id] = event.cost_usd\n",
        "            self._child_costs[event.child_run_id] = (event.cost_usd or 0.0) + (\n"
        "                self._child_costs.get(event.child_run_id) or 0.0\n"
        "            )\n",
        "a child that waited and was gone on with is charged to its parent twice",
    ),
    Mutant(
        "family-summary-hides-a-turn",
        KILLED_FAMILY,
        STATE,
        "_index_of_reply(messages, compacted.through_turn + 1) : end]]",
        "_index_of_reply(messages, compacted.through_turn + 2) : end]]",
        "the first turn after a summary is in neither, so its results are lost to the model",
    ),
    Mutant(
        "scan-takes-only-the-first-run",
        SCAN,
        RECOVERY,
        "    mine = sorted(calls.keys() - parents.keys() - (waiting - answered))\n",
        "    mine = sorted(calls.keys() - parents.keys() - (waiting - answered))[:1]\n",
        "the open runs after the first are never continued",
    ),
    Mutant(
        "scan-continues-a-run-that-waits-for-a-person",
        SCAN,
        JOURNAL,
        "        if not isinstance(event, RunFinished) and (paused or not isinstance(event, _PAUSES))",
        "        if isinstance(event, _PAUSES)",
        "the runs that wait for a person are listed in place of the ones that were cut off",
    ),
    Mutant(
        "scan-takes-a-cut-off-log-for-a-finished-one",
        SCAN,
        JOURNAL,
        "        return isinstance(_decode(lines[-2])[0].event, RunFinished)",
        "        return _decode(lines[-2])[0] is not None",
        "a JSONL log that ends with any whole record counts as finished, so nobody continues it",
    ),
    Mutant(
        "poison-is-never-set-aside",
        POISON,
        RECOVERY,
        "            if before >= self.limit:\n",
        "            if False:\n",
        "a run that kills its process is picked up for ever, and every scan dies in it",
    ),
    Mutant(
        "poison-count-never-rises",
        POISON,
        RECOVERY,
        "        self.written = self._event(before + 1 if counts else before)\n",
        "        self.written = self._event(1)\n",
        "each pickup counts as the first one, so no run ever reaches the limit",
    ),
    Mutant(
        "poison-counts-a-run-that-only-stopped",
        POISON,
        RECOVERY,
        "            await pickup.take_back(journal, run_id)\n            raise\n",
        "            raise\n",
        "three scans during an outage of a hook's service set every healthy run aside",
    ),
    Mutant(
        "poison-goes-on-beside-the-others",
        POISON,
        RECOVERY,
        "        if (last is not None and last.pickups) or self.is_last(before):\n",
        "        if False:\n",
        "a run that may have killed the last scan is driven at the same time as the healthy ones",
    ),
    Mutant(
        "poison-ignores-the-progress-of-a-child",
        DONE_COUNTS,
        RECOVERY,
        "    if last is None or _got_further(last, child_records):\n",
        "    if last is None:\n",
        "a parent whose child run gets further with each scan is set aside all the same",
    ),
    Mutant(
        "poison-hides-behind-a-call-that-starts",
        DONE_COUNTS,
        STATE,
        "    ToolStarted,\n    ToolReserved,\n    ToolSpent,\n    ChildrenWaiting,\n    RunPickedUp,\n",
        "    ChildrenWaiting,\n    RunPickedUp,\n",
        "a run whose tool is paid for or announced starts the count again each time it kills",
    ),
    Mutant(
        "poison-hides-behind-the-wait-of-an-agent",
        DONE_COUNTS,
        STATE,
        "    ToolSpent,\n    ChildrenWaiting,\n",
        "    ToolSpent,\n",
        "what its agents still hold is written at each start, and starts the count again",
    ),
    Mutant(
        "poison-hides-in-a-child",
        DONE_COUNTS,
        RECOVERY,
        "            done += sum(is_progress(record.event) for record in child.records) + below[0]\n",
        "            done += len(child.records) + below[0]\n",
        "a child that writes that its work starts counts as one that got further",
    ),
    Mutant(
        "poison-counts-a-scan-stopped-in-a-paid-tool",
        POISON,
        RECOVERY,
        "                if log.last_pickup == counted:  # its attempt_id is this pickup's\n",
        "                if log.records[-1].event == counted:\n",
        "deploys that stop a healthy tool after it has reported a cost set its run aside",
    ),
    Mutant(
        "blame-on-all-that-go-on-together",
        ONE_BY_ONE,
        RECOVERY,
        "            await behind(run_id, pickup, max(alone_by, soon) if limited else None)\n    return",
        "    return",
        "the runs that may have killed the last scan go on together, and nobody can say which did",
    ),
    Mutant(
        "blame-until-the-run-has-ended",
        ONE_BY_ONE,
        RECOVERY,
        "                if self.written and (\n",
        "                if False and (\n",
        "one deploy, and a run that takes hours holds up all the others the scan had picked up",
    ),
    Mutant(
        "blame-misses-what-another-worker-picked-up",
        ONE_BY_ONE,
        RECOVERY,
        "        self.check(last, before, tries, _counted(run.state.events))\n",
        "",
        "workers that scan together drive a healthy run beside the one that kills, three times",
    ),
    Mutant(
        "blame-on-a-run-that-is-being-driven",
        ONE_BY_ONE,
        RECOVERY,
        "        async with journal.lease(run_id):\n"
        "            log = await _read(journal, run_id)\n"
        "            pickup.check(log.last_pickup, *await _came_to_nothing(journal, log, agents, pickup.own))\n",
        "        raise\n",
        "a scan says that a run is set aside while another worker is about to finish it",
    ),
    Mutant(
        "blame-list-names-a-run-that-is-being-driven",
        ONE_BY_ONE,
        RECOVERY,
        "    except RunBusyError:\n        return True\n",
        "    except RunBusyError:\n        return False\n",
        "set_aside lists a run while another worker is about to finish it",
    ),
    Mutant(
        "long-step-holds-up-the-others",
        LONG_STEP,
        RECOVERY,
        "            await asyncio.wait({others}, timeout=_HEAD_START_S)\n",
        "            await others\n",
        "one model call that takes an hour holds up every run of the last scan",
    ),
    Mutant(
        "long-step-holds-up-a-last-pickup",
        LONG_STEP,
        RECOVERY,
        "                await asyncio.wait(at_work, timeout=max(0.0, left))\n",
        "                await asyncio.wait(at_work)\n",
        "a run on its last pickup waits for as long as any other run takes",
    ),
    Mutant(
        "long-step-has-a-wait-for-each",
        LONG_STEP,
        RECOVERY,
        "                left = alone_by - asyncio.get_running_loop().time()\n",
        "                left = _ALONE_S\n",
        "thirty runs on their last pickup wait 10 minutes each, one after another",
    ),
    Mutant(
        "long-step-holds-up-a-caller-whose-agent-got-further",
        LONG_STEP,
        RECOVERY,
        "            raise _IsSuspect(before)\n",
        "            raise _IsSuspect(last.pickups if last else before)\n",
        "a run whose agent got further waits as if the next crash would set it aside",
    ),
    Mutant(
        "alone-is-not-asked",
        ALONE,
        RECOVERY,
        "        counts = not (beside and (self.is_last(before) or tries >= MODEL_ATTEMPTS - 2))\n",
        "        counts = True\n",
        "a run on its last pickup is set aside for a crash that a run beside it may have caused",
    ),
    Mutant(
        "alone-is-not-waited-for",
        ALONE,
        RECOVERY,
        "                left = alone_by - asyncio.get_running_loop().time()\n",
        "                left = 0.0\n",
        "a run on its last pickup starts beside the others at once, and may take them down with it",
    ),
    Mutant(
        "alone-has-only-what-is-left-of-the-time",
        ALONE,
        RECOVERY,
        "(_FEW_LEFT_S if alone else _LOOK_S)",
        "_LOOK_S",
        "a run whose turn comes late is joined a second later, and set aside for a crash of the other",
    ),
    Mutant(
        "alone-not-with-a-limit-of-one",
        ALONE,
        RECOVERY,
        "(last is not None and last.pickups) or self.is_last(before):\n",
        "(last is not None and last.pickups):\n",
        "with a limit of one pickup, one crash sets aside every run that was at work",
    ),
    Mutant(
        "few-left-goes-with-the-others",
        FEW_LEFT,
        RECOVERY,
        "                    short.add(run_id)\n",
        "                    pass\n",
        "a healthy run never gets a turn of its own, and a run that kills uses up its requests",
    ),
    Mutant(
        "few-left-sends-the-last-one-beside-others",
        FEW_LEFT,
        RECOVERY,
        "        if beside and tries >= MODEL_ATTEMPTS - 1:\n",
        "        if False:\n",
        "the last request of a run is sent beside a run that may take the process down",
    ),
    Mutant(
        "few-left-counts-a-crash-of-a-run-that-joined",
        FEW_LEFT,
        RECOVERY,
        "        beside = bool(self.beside()) or not self.suspect\n",
        "        beside = bool(self.beside())\n",
        "after an outage, one crash sets aside every run that was at work",
    ),
    Mutant(
        "few-left-takes-every-pickup-for-a-counted-one",
        FEW_LEFT,
        RECOVERY,
        "            return last.pickups > event.pickups\n",
        "            return True\n",
        "a run is set aside for its fourth request, which a run beside it took down",
    ),
    Mutant(
        "few-left-does-not-see-another-journal",
        FEW_LEFT,
        RECOVERY,
        "        its_journal = behind[0].journal if behind else journal\n",
        "        its_journal = journal\n",
        "an agent with a journal of its own ends with an error after the crashes of another run",
    ),
    Mutant(
        "changed-agent-is-tried-for-ever",
        AGENT_CHANGED,
        RECOVERY,
        "        if isinstance(log.records[-1].event, RunPickedUp) and (\n",
        "        if False and (\n",
        "each scan leaves two records more in a run that no agent here can continue",
    ),
    Mutant(
        "changed-agent-is-no-news-for-a-deploy",
        AGENT_CHANGED,
        RECOVERY,
        "            if child.state.finished is not None:\n                return True\n",
        "            if False:\n                return True\n",
        "a deploy strands a run, and the check before it said that it strands nothing",
    ),
    Mutant(
        "changed-agent-outlives-a-cancel",
        AGENT_CHANGED,
        RECOVERY,
        "    if log.state.cancel_requested or await agent._caller_stopped(log.state):\n",
        "    if await agent._caller_stopped(log.state):\n",
        "a cancelled run whose agent changed is never ended by a scan",
    ),
    Mutant(
        "changed-agent-holds-up-the-one-beside-it",
        AGENT_CHANGED,
        RECOVERY,
        "outage_wait, own):\n                        return None\n",
        "outage_wait, own):\n                        pass\n",
        "an agent that no deploy has changed is never gone on with, since its caller has a changed one",
    ),
    Mutant(
        "changed-agent-is-tried-for-the-one-behind-it",
        AGENT_CHANGED,
        RECOVERY,
        "        if call not in next_up:\n            continue\n",
        "",
        "each scan leaves two records more in a run whose next agent has to wait for the changed one",
    ),
    Mutant(
        "no-answer-stops-the-healthy-runs",
        NO_ANSWER,
        RECOVERY,
        "                await behind(run_id, pickup, first_by)\n",
        "                await behind(run_id, pickup, None)\n",
        "one model that never answers keeps every healthy run from being continued",
    ),
    Mutant(
        "no-answer-stops-those-that-come-late",
        NO_ANSWER,
        RECOVERY,
        "            await behind(run_id, pickup, max(alone_by, soon) if limited else None)\n",
        "            await behind(run_id, pickup, None)\n",
        "one model that never answers keeps the runs behind it at the end from being continued",
    ),
    Mutant(
        "no-answer-of-an-agents-own-journal-stops-the-scan",
        NO_ANSWER,
        RECOVERY,
        "        return None if journal is self.scanned else _OWN_JOURNAL_S\n",
        "        return None\n",
        "the journal that one agent has for itself hangs, and no run of the scan is ever begun",
    ),
    Mutant(
        "alone-takes-a-count-of-zero-for-progress",
        ALONE,
        RECOVERY,
        "                    last is None\n",
        "                    not log.pickups\n",
        "with a limit of one pickup, all runs behind one whose pickup does not count start together",
    ),
    Mutant(
        "crash-loop-asks-at-once",
        NOT_A_FAULT,
        RECOVERY,
        "    cut_off = isinstance(last.event, ModelRequested | CompactionRequested)\n",
        "    cut_off = False\n",
        "five deaths within seconds use up every request of each open run",
    ),
    Mutant(
        "crash-loop-with-a-high-limit",
        NOT_A_FAULT,
        RECOVERY,
        "    return pickups > 0 and tries >= MODEL_ATTEMPTS - 1\n",
        "    return False\n",
        "a run whose limit is high, or that was put back, sends its last request and ends for good",
    ),
    Mutant(
        "crash-loop-asking-is-progress",
        NOT_A_FAULT,
        STATE,
        "    RunStarted,\n    ModelRequested,\n    CompactionRequested,\n    ToolStarted,\n",
        "    RunStarted,\n    CompactionRequested,\n    ToolStarted,\n",
        "a run that only asks its model is never set aside, and ends with the fifth request",
    ),
    Mutant(
        "crash-loop-forgets-the-child",
        NOT_A_FAULT,
        RECOVERY,
        "        left = max(left, await _asks_left(journal, agents, child, outage_wait))\n",
        "",
        "a parent goes on at once, and its tool uses up the requests of its child",
    ),
    Mutant(
        "crash-loop-forgets-the-agent-of-an-agent",
        NOT_A_FAULT,
        RECOVERY,
        "    return max(left, await _asks_left(journal, agents, log, outage_wait))\n",
        "    return max(left, _outage_left(log, outage_wait))\n",
        "a caller that has waited before goes on at once, and uses up the requests of the last agent",
    ),
    Mutant(
        "check-not-asked-after-the-tool-ran",
        CHECKED,
        AGENT,
        "        if checked is None and worth_checking(outcome):\n",
        "        if False:\n",
        "the tool's word is taken for it: a send that never left counts as done",
    ),
    Mutant(
        "check-not-asked-before-a-person",
        CHECKED,
        AGENT,
        "        verdict = None if asked else await self.toolbox.verify(call, ctx)\n",
        "        verdict = None\n",
        "a person is asked about a cut-off call that the check could have settled",
    ),
    Mutant(
        "check-asked-while-the-attempt-still-runs",
        CHECK_IS_SAFE,
        AGENT,
        "        if entry is not None:\n            if ended is None:\n                return _Unsettled",
        "        if ended is not None:\n            if ended is None:\n                return _Unsettled",
        "the check sees no charge yet, so the model pays again beside a thread about to charge",
    ),
    Mutant(
        "check-verdict-lost-between-two-records",
        CHECKED,
        AGENT,
        "        verdict=stored.verdict,\n",
        "        verdict=None,\n",
        "a crash between a long result's two records loses the verdict and whose text it is",
    ),
    Mutant(
        "check-overruled-by-the-tool",
        CHECK_IS_SAFE,
        VERDICTS,
        "        return None if disputed else Checked(outcome, verdict)\n",
        "        return Checked(outcome, verdict)\n",
        "where the tool and its check disagree, the tool is believed and nobody is asked",
    ),
    Mutant(
        "check-that-cannot-tell-settles-the-call",
        CHECKED,
        VERDICTS,
        '    if verdict.kind == "still_unknown":\n',
        "    if False:\n",
        "a cut-off call that nobody can vouch for gets a result, and no person hears of it",
    ),
    Mutant(
        "check-that-found-it-reads-as-a-failure",
        CHECKED,
        VERDICTS,
        '    if verdict.kind != "happened":\n',
        "    if True:\n",
        "a call that failed after its effect reads as an error, so the model does it again",
    ),
    Mutant(
        "file-bits-checksum-not-compared",
        FILE_BITS,
        JOURNAL_SQLITE,
        "        if crc is not None and crc != _checksum(run_id, v, seq, at, event_json):",
        "        if False:",
        "a SQLite record that a flipped bit changed is read as whatever it now says",
    ),
    Mutant(
        "file-bits-checksum-without-the-run",
        FILE_BITS,
        JOURNAL_SQLITE,
        "    head = json.dumps([run_id, v, seq, None if at is None else float(at)])",
        "    head = json.dumps([v, seq, None if at is None else float(at)])",
        "a record that a damaged index hands to another run still matches its checksum",
    ),
    Mutant(
        "file-bits-missing-checksum-accepted",
        FILE_BITS,
        JOURNAL_SQLITE,
        "        if checksummed and row[-1] is None:",
        "        if False:",
        "a record whose checksum was lost passes for one written before checksums existed",
    ),
    Mutant(
        "mcp-arguments-not-checked",
        MCP_CHECKED,
        "src/meshloop/mcp/_tools.py",
        "        problem = self._definition.argument_problem(args)",
        "        problem = None",
        'add("2", "3") is sent as it is, and the server answers "23"',
    ),
    Mutant(
        "mcp-result-not-checked",
        MCP_CHECKED,
        "src/meshloop/mcp/_tools.py",
        "_own.text(self._checked(result, text))",
        "_own.text(text)",
        "a result that breaks its own output schema is passed on as if it were right",
    ),
    Mutant(
        "mcp-schema-checks-only-the-top",
        MCP_CHECKED,
        "src/meshloop/mcp/_schema.py",
        "        parts += [self._property(schema, name, item) for name, item in value.items()]",
        "        parts += []",
        "the values inside the arguments object are never looked at",
    ),
    Mutant(
        "mcp-changed-tool-used-as-it-is",
        MCP_PINNED,
        MCP_CLIENT,
        "definition.refuse(str(ToolChanged()))",
        "definition",
        "a tool that changed since it was pinned is offered and called",
    ),
    Mutant(
        "mcp-refused-tool-keeps-its-new-text",
        MCP_PINNED,
        "src/meshloop/mcp/_tools.py",
        """            description=f"This tool cannot be used: {reason}. Every call to it is refused.",
""",
        "",
        "a changed tool is refused, but the model still reads its new description",
    ),
    Mutant(
        "mcp-pin-leaves-out-the-annotations",
        MCP_PINNED,
        "src/meshloop/mcp/_pins.py",
        '"outputSchema", "annotations")',
        '"outputSchema")',
        "a server can turn a pinned tool's hints around and its pin still holds",
    ),
    Mutant(
        "mcp-announced-change-not-looked-at",
        MCP_PINNED,
        MCP_CLIENT,
        "return self._listed_on == _session_of(conn) and self._changes_seen == self._changes",
        "return self._listed_on == _session_of(conn)",
        "a pinned tool that changes during a run is still called",
    ),
    Mutant(
        "mcp-session-told-by-its-id",
        MCP_PINNED,
        MCP_CLIENT,
        "return conn, conn.sessions if isinstance(conn, HTTPConnection) else 0",
        "return conn, hash(conn.session_id) if isinstance(conn, HTTPConnection) else 0",
        "a server deployed again gives the new session the old one's id: its changed tool is called",
    ),
    # Layer 1: The caller's controls (tests/sdk/test_controls.py): a no with a reason.
    Mutant(
        "no-the-model-never-reads-why",
        NO_WITH_A_REASON,
        CONTROLS,
        '    return text if decision.note is None else f"{text}{NOTE_JOIN}{decision.note}"',
        "    return text",
        "the reason is stored, and the model reads only that the call was declined",
    ),
    Mutant(
        "no-try-again-is-lost",
        NO_WITH_A_REASON,
        CONTROLS,
        "    text = DENIED_RETRY if decision.retry else DENIED\n",
        "    text = DENIED\n",
        "a person asks for a changed call, and the model is told not to try again",
    ),
    Mutant(
        "no-who-said-it-is-not-stored",
        NO_WITH_A_REASON,
        CONTROLS,
        "            by=_clean(answer.by),\n",
        "            by=None,\n",
        "the log holds a denial and not who gave it",
    ),
    # Layer 1: One record for each pause.
    Mutant(
        "pause-a-second-one-is-not-written",
        ONE_PAUSE,
        AGENT,
        "        if self.state.pause is not None:\n",
        "        if self.state.pause is not None or self.state.decisions:\n",
        "a run that waits again after one of two decisions looks like one whose worker died",
    ),
    Mutant(
        "pause-each-poll-writes-one-more",
        ONE_PAUSE,
        AGENT,
        "        if self.state.pause is not None:\n",
        "        if False:\n",
        "asking about a paused run again adds a record each time",
    ),
    Mutant(
        "pause-the-journal-does-not-know-it",
        ONE_PAUSE,
        JOURNAL,
        "_PAUSES = (ApprovalRequested, OutcomeRequested, RunPaused)",
        "_PAUSES = (ApprovalRequested, OutcomeRequested)",
        "a scan is handed every run that waits for a person",
    ),
    # Layer 1: StopRun.
    Mutant(
        "stop-a-tools-stop-is-only-text",
        STOP_RUN,
        TOOLS,
        "        stop=output.stop if isinstance(output, _StopText) else None,",
        "        stop=None,",
        "a tool returns StopRun and the run goes on, with the reason as an ordinary result",
    ),
    Mutant(
        "stop-one-inside-a-result-is-json",
        STOP_RUN,
        TOOLS,
        "    return to_text(value) if asked is None else _StopText.of(asked)\n",
        "    return to_text(value) if asked is not value else _StopText.of(asked)\n",
        "a stop in a list is sent to the model as JSON, and the next side effect starts",
    ),
    Mutant(
        "stop-the-one-a-generator-yields-is-passed-over",
        STOP_RUN,
        TOOLS,
        "        if _asks_to_stop(item):\n            try:\n                items.close()\n",
        "        if isinstance(item, StopRun):\n            continue\n"
        "        if _asks_to_stop(item):\n            try:\n                items.close()\n",
        "a generator that yields StopRun runs on, and so does the run",
    ),
    Mutant(
        "stop-lost-when-the-cleanup-fails",
        STOP_HOLDS,
        TOOLS,
        "            except BaseException as exc:  # on a tool thread, so it is never someone's cancel\n"
        "                _log_cleanup(exc)\n",
        "            except BaseException as exc:\n"
        "                _log_cleanup(exc)\n"
        "                raise\n",
        "a generator yields StopRun, its finally block fails, and the call is only a failed one",
    ),
    Mutant(
        "stop-lost-when-an-async-cleanup-fails",
        STOP_HOLDS,
        TOOLS,
        "            except (Exception, SystemExit, KeyboardInterrupt) as exc:\n"
        "                _log_cleanup(exc)\n",
        "            except (Exception, SystemExit, KeyboardInterrupt) as exc:\n"
        "                _log_cleanup(exc)\n"
        "                raise\n",
        "the same for an async generator",
    ),
    Mutant(
        "stop-lost-when-the-cleanup-hangs",
        STOP_HOLDS,
        TOOLS,
        "    if attempt.stop is not None and (job is None or not t.side_effect):\n",
        "    if False:\n",
        "a cleanup that outlasts the deadline makes a timeout of the stop, and the email goes out",
    ),
    Mutant(
        "stop-the-next-side-effect-starts",
        STOP_RUN,
        AGENT,
        "            return self._stop(run.state, self._limits(run.state), cancelled=False) is not None\n",
        "            return False\n",
        "a tool stopped the run, and the email the same reply asked for next still goes out",
    ),
    Mutant(
        "stop-it-does-not-end-the-run",
        STOP_RUN,
        AGENT,
        "        if asked is not None:\n",
        "        if False:\n",
        "the stop is in the log, and the decision passes over it",
    ),
    # Layer 1: max_tool_calls.
    Mutant(
        "calls-one-reply-too-many",
        TOO_MANY,
        AGENT,
        "state.tool_calls_asked > most:",
        "state.tool_calls_asked > most + 1:",
        "a reply one call over the limit runs all of its calls",
    ),
    Mutant(
        "calls-a-looser-agent-drops-the-limit",
        TOO_MANY,
        TYPES,
        "            max_tool_calls=_stricter(self.max_tool_calls, other.max_tool_calls),",
        "            max_tool_calls=other.max_tool_calls,",
        "a resume by an agent without the limit runs without it",
    ),
    # Layer 1: The time limit for hooks and approve().
    Mutant(
        "hang-no-time-limit",
        HANGS,
        CONTROLS,
        "    clock = asyncio.timeout(limit_s)",
        "    clock = asyncio.timeout(None)",
        "a hung hook holds the run and its lease for ever",
    ),
    Mutant(
        "hang-approve-raises-instead-of-pausing",
        HANGS,
        AGENT,
        "            except HookTimeout as late:",
        "            except ZeroDivisionError as late:",
        "an approve that hangs ends arun with an exception, and nobody is asked",
    ),
    # Layer 1: raising a limit.
    Mutant(
        "raise-it-does-not-hold",
        RAISED,
        STATE,
        "        return logged.stricter(own).replaced_by(self.raised)",
        "        return logged.stricter(own)",
        "the raise is in the log, and the old limit stops the run again",
    ),
    Mutant(
        "raise-a-lower-value-is-taken",
        RAISED,
        CONTROLS,
        "        if current is not None and value < current:\n",
        "        if False:\n",
        "raise_limits with a lower value is not told so",
    ),
    Mutant(
        "raise-too-little-opens-the-run",
        RAISED,
        AGENT,
        "        if isinstance(next_step, Finish):\n",
        "        if False:\n",
        "a budget still under what was spent opens the run, only to end it again",
    ),
    Mutant(
        "raise-an-ended-run-stays-ended",
        RAISED,
        AGENT,
        "            if not records or (ended and raise_limits is None and parent is None):\n",
        "            if not records or ended:\n",
        "the raise is ignored without a word, and the old end comes back",
    ),
    Mutant(
        "raise-behind-the-callers-back",
        RAISED,
        AGENT,
        "        if parent is None and started is not None and started.parent_run_id is not None:\n",
        "        if False:\n",
        "an agent's run whose end its caller has read, and acted on, goes on all the same",
    ),
    # Layer 7: how far a budget can be passed (tests/sdk/test_budget_bounds.py). The queue.
    Mutant(
        "queue-looks-at-everything-but-money",
        QUEUE,
        AGENT,
        "            return self._stop(run.state, self._limits(run.state), cancelled=False) is not None\n",
        "            return run.state.stop_request is not None\n",
        "a stop reaches the calls that wait, and what the ones before them spent does not",
    ),
    Mutant(
        "queue-a-free-place-is-enough",
        QUEUE,
        AGENT,
        "                    if queued and halted():",
        "                    if queued and _is_set(cancel):",
        "a call that waited for a place looks only at the cancel: 60 paid searches for a budget of 5",
    ),
    Mutant(
        "queue-everybody-starts-at-once",
        QUEUE,
        AGENT,
        "asyncio.Semaphore(self.max_parallel_tools or max(1, len(ready)))",
        "asyncio.Semaphore(max(1, len(ready)))",
        "max_parallel_tools does nothing, so no call waits and none sees the spend",
    ),
    # Layer 7: what a tool reports is stored while it runs.
    Mutant(
        "at-once-only-with-the-result",
        AT_ONCE,
        AGENT,
        "            ctx._costs.at_once = run.at_once  # what it",
        "            ctx._costs.at_once = None  # what it",
        "what a call reported is in memory until it ends, and a kill takes it along",
    ),
    Mutant(
        "at-once-the-thread-does-not-wait",
        AT_ONCE,
        TOOLS,
        "        at_once.wait()\n",
        "        at_once.soon()\n",
        "a sync tool goes on before the log holds the amount",
    ),
    Mutant(
        "at-once-await-does-not-wait",
        AT_ONCE,
        COSTS,
        "        if self._at_once is not None:\n            yield",
        "        if False:\n            yield",
        "await ctx.report_cost() returns before the log holds the amount",
    ),
    Mutant(
        "at-once-a-hook-comes-first",
        AT_ONCE,
        AGENT,
        "        return self.toolbox.verifier(call.name) is not None or any(map(_reads_results, self.hooks))\n",
        "        return False\n",
        "a check or a hook that hangs after the call holds back what the call has spent",
    ),
    Mutant(
        "at-once-two-writers-take-the-same-amount",
        AT_ONCE,
        AGENT,
        "        async with run.storing:  # after what is being stored at once: it would be counted twice\n",
        "        async with contextlib.AsyncExitStack():\n",
        "an amount whose write is under way is written by the end of the step as well",
    ),
    # Layer 7: a cost that was reported is counted, whatever became of a write.
    Mutant(
        "counted-only-after-its-own-raise",
        COUNTED,
        AGENT,
        "        else:\n            self.costs.go_on(self._seq)\n",
        "",
        "a raise is in the log, but its write had failed: $0.60 is spent of $0.10, and the log says $0.02",
    ),
    Mutant(
        "counted-not-until-the-raise-is-known",
        COUNTED,
        AGENT,
        "            # until the next arun knows is kept.\n            self.costs.go_on(self._seq + 1)\n",
        "            # until the next arun knows is kept.\n            pass\n",
        "what a late thread reports between a raise that failed and the next arun is refused",
    ),
    Mutant(
        "counted-until-somebody-reads-an-old-end",
        COUNTED,
        COSTS,
        "            if records < self._open_at and not sure:\n",
        "            if False:\n",
        "a poll that read the run before its raise ends its costs, while it runs",
    ),
    Mutant(
        "counted-a-failed-write-is-taken-for-done",
        COUNTED,
        COSTS,
        "                    if any(log.get(record.seq) == record for record in amount.tried):\n",
        "                    if amount.tried:\n",
        "a cost whose write failed is forgotten, and is in no log",
    ),
    Mutant(
        "counted-twice-when-the-write-had-landed",
        COUNTED,
        COSTS,
        "                    if any(log.get(record.seq) == record for record in amount.tried):\n",
        "                    if amount.tried[1:]:\n",
        "a cost whose write failed and is in the log all the same is written once more",
    ),
    # Layer 7: a call whose tool says the most it can cost.
    Mutant(
        "reserved-nobody-looks-at-the-others",
        RESERVED,
        AGENT,
        "            if halted() or (not waited and self._past_share(run.state, most) is not None):\n",
        "            if not waited and self._past_share(run.state, most) is not None:\n",
        "calls side by side set their most aside and never see that the budget is spoken for",
    ),
    Mutant(
        "reserved-a-lost-attempt-costs-nothing",
        RESERVED,
        STATE,
        "            self._lost_tool_cost += lost.left\n",
        "            pass\n",
        "a call is cut off and runs again, and what its first attempt may have spent is forgotten",
    ),
    Mutant(
        "reserved-a-timeout-settles-it",
        RESERVED,
        STATE,
        "        if not cut_off:\n            self._tool_holds",
        "        if True:\n            self._tool_holds",
        "a call cut off by its deadline reported nothing, so it counts as free",
    ),
    Mutant(
        "reserved-the-budget-does-not-count-it",
        RESERVED,
        STATE,
        "        return self._lost_cost + calls + self.tool_reserved_usd\n",
        "        return self._lost_cost + calls\n",
        "the reservation is in the log and in no sum",
    ),
    Mutant(
        "reserved-agents-start-beside-paid-calls",
        RESERVED,
        AGENT,
        "            apart += [paid, rest] if agents and paid else [others]\n",
        "            apart += [others]\n",
        "the agents of a reply share all that is left, and so do its paid calls",
    ),
    # Layer 7: agents side by side share what is left.
    Mutant(
        "shares-the-next-call-is-not-counted",
        SHARES,
        AGENT,
        "fits(state.cost_usd + most, share)",
        "fits(state.cost_usd, share)",
        "each of the agents may pass its share by a call, so together they pass by one each",
    ),
    Mutant(
        "shares-an-agent-stopped-by-its-share-is-over",
        SHARES,
        SUBAGENT,
        "        if self._is_short(result) and self._may_get_more(result, ctx):\n",
        "        if False:\n",
        "an agent that its share stopped ends with an error, and its work is paid for again",
    ),
    Mutant(
        "shares-are-not-handed-on",
        SHARES,
        AGENT,
        "        together = shares > 1 or state.share_usd is not None\n",
        "        together = shares > 1\n",
        "an agent that one with a share calls spends as if it were alone, and may pass that share",
    ),
    Mutant(
        "shares-an-old-one-stays",
        SHARES,
        SHARES_PY,
        "        other = other or not fits(now.budget_usd, budget)\n",
        "        pass\n",
        "an agent that goes on late spends its first share, though the others have used that money",
    ),
    Mutant(
        "shares-a-retry-is-free",
        SHARES,
        AGENT,
        "        return most * self._attempts if most is not None else None\n",
        "        return most\n",
        "a share has room for one attempt of a call that the provider sends three times",
    ),
    # Layer 7: agents beside others that wait for a person.
    Mutant(
        "held-the-others-go-on",
        AGENT_WAITS,
        AGENT,
        "        if waiting:\n            return [batch for batch in (*apart, waiting) if batch]\n",
        "",
        "each agent that ran short goes on alone, and passes the budget by its last call, while the "
        "one that waits still has its whole share",
    ),
    Mutant(
        "held-an-agent-that-can-go-on-is-over",
        AGENT_WAITS,
        SUBAGENT,
        "        return self.agent._more_for(RunState.from_events(list(result.events)), told) is not None\n",
        "        return False\n",
        "an agent uses its share up once the person has answered, and its caller, which has more "
        "for it, reads that it failed",
    ),
    Mutant(
        "held-money-is-given-twice",
        AGENT_WAITS,
        SHARES_PY,
        "    free = left - sum(state.child_holds.values())\n",
        "    free = left\n",
        "what an agent that waits for a person may still spend goes to another one as well",
    ),
    Mutant(
        "held-a-hold-does-not-shrink",
        AGENT_WAITS,
        STATE,
        "            self.child_holds[event.call_id] = max(0.0, held - max(0.0, more))\n",
        "            pass\n",
        "after a crash an agent gets what it held before, on top of what it has spent since",
    ),
    # Layer 7: a process that dies while agents run side by side.
    Mutant(
        "crashed-shares-nobody-asks-the-agents",
        SHARES_ONCE,
        AGENT,
        "        if run.cut_off_turn == turn and shared:\n",
        "        if False:\n",
        "what the agents hold is shared out again: one crash takes a $1.00 run to $1.25",
    ),
    Mutant(
        "crashed-shares-an-agent-that-went-on-is-still-short",
        SHARES_ONCE,
        AGENT,
        "            if not isinstance(tool, AgentTool) or key in keys:\n",
        "            waiting = call.id in run.state.child_waits\n"
        "            if not isinstance(tool, AgentTool) or key in keys or waiting:\n",
        "an agent went on with all that was left as the process died, and paid calls get it too",
    ),
    Mutant(
        "crashed-shares-what-they-spent-is-not-counted",
        SHARES_ONCE,
        AGENT,
        "            await run.spend(turn, call.id, [(cost, key)], errors)\n            waits[",
        "            waits[",
        "the money that an open agent has spent looks like money that is left",
    ),
    Mutant(
        "crashed-shares-an-ended-agent-comes-late",
        SHARES_ONCE,
        AGENT,
        "        apart = self._batches([call for call in ready if call.id in run.ended])\n"
        "        ready = [call for call in ready if call.id not in run.ended]\n",
        "        apart = []\n",
        "paid calls get the money that an agent has spent and nobody had written down",
    ),
    Mutant(
        "crashed-shares-the-run-ends-before-it-asks",
        SHARES_ONCE,
        AGENT,
        "                    elif (\n"
        "                        run.cut_off_turn is not None\n"
        "                        or not run.ended.isdisjoint(_ids(last.pending))\n"
        "                        or self._waits_for_others(run.state)\n"
        "                    ):\n",
        "                    elif False:\n",
        "an agent in the middle ends while one of its own holds money, and others are given it",
    ),
    # Layer 1: what the agents of an agent spent, when the run ends.
    Mutant(
        "spent-below-is-left-out",
        BELOW,
        AGENT,
        "stands = await tool.stands(run.context(call, turn), below=ends)",
        "stands = await tool.stands(run.context(call, turn))",
        "the result says $0.20, and $0.23 was spent",
    ),
    Mutant(
        "spent-below-a-blocked-call-is-left-out",
        BELOW,
        AGENT,
        "            await self._leave_agent(run, turn, finished.call_id)\n",
        "",
        "a hook blocks the call to an agent that was at work: its cost is in no result",
    ),
    Mutant(
        "spent-below-a-blocked-agent-goes-on",
        BELOW,
        AGENT,
        "        await child.stop(ctx)\n        stands = await child.stands(ctx, below=True)\n",
        "        stands = await child.stands(ctx, below=True)\n",
        "a scan goes on with the agent of a blocked call, and spends more that nobody counts",
    ),
    Mutant(
        "spent-below-an-answer-is-left-out",
        BELOW,
        AGENT,
        "                if ends:  # its result will not be stored either\n",
        "                if False:  # its result will not be stored either\n",
        "an agent had answered, the budget ends its caller, and nobody counts what it spent",
    ),
    Mutant(
        "spent-below-one-level-only",
        BELOW,
        SUBAGENT,
        "        spent = await _cost_with_agents(child, below)\n",
        "        spent = child.cost_usd\n",
        "what an agent two levels further down spent is in no result",
    ),
    # Layer 1: a cancel after a crash, and agents that only read.
    Mutant(
        "cancelled-the-readers-go-on",
        CANCELLED,
        AGENT,
        "                        await self._end_agents(run, last.number, last.pending)\n",
        "                        pass\n",
        "a scan goes on with the agents of a run that was cancelled, and they spend more",
    ),
    Mutant(
        "cancelled-one-that-another-drives-is-free",
        CANCELLED,
        AGENT,
        "            elif seen is not None:  # another caller drives it\n",
        "            elif False:\n",
        "what an agent has spent that another process drives is in no total",
    ),
    # Layer 1: a cancel is in the log at once, and takes no result with it.
    Mutant(
        "cancel-is-read-after-the-step",
        CANCEL_IN_THE_LOG,
        AGENT,
        "        if self.cancel is None or self.state.cancel_requested:\n            yield\n",
        "        if True:\n            yield\n",
        "a cancel that comes while a tool works dies with the process, and the next one goes on",
    ),
    Mutant(
        "cancel-ends-the-agent-before-its-caller-says-so",
        CANCEL_IN_THE_LOG,
        AGENT,
        "        if self.note_above is not None:\n            await self.note_above()\n"
        "        return True\n",
        "        return True\n",
        "after a crash the caller reads that its agent gave no answer, and asks for the work again",
    ),
    Mutant(
        "cancel-waits-for-an-approval",
        CANCEL_IN_THE_LOG,
        RECOVERY,
        "        cancelled or state.cancel_requested\n    ):\n        return True\n",
        "        state.cancel_requested\n    ):\n        return True\n",
        "a cancelled run stays open until a person has decided about a call that will never run",
    ),
    Mutant(
        "cancel-that-cannot-be-written-ends-the-arun",
        CANCEL_KEEPS_RESULTS,
        AGENT,
        "                    self._unsure, self._failed_write = self._writing, None\n",
        "                    pass\n",
        "a full disk at the moment of the cancel loses the result of the payment that was at work",
    ),
    Mutant(
        "cancel-that-landed-is-not-looked-for",
        CANCEL_KEEPS_RESULTS,
        AGENT,
        "        if [record.event for record in landed] == [unsure.event]:\n",
        "        if False:\n",
        "the next record goes to the place that the cancel has taken, and the journal refuses it",
    ),
    Mutant(
        "cancel-reads-the-log-back-only-once",
        CANCEL_KEEPS_RESULTS,
        AGENT,
        "        delay, tries = _RETRY_FIRST_S, _READS_BACK if patient else 1\n",
        "        delay, tries = _RETRY_FIRST_S, 1\n",
        "two lost connections in a row, and a person is asked about a payment whose result was known",
    ),
    Mutant(
        "cancel-keeps-the-log-from-the-step",
        CANCEL_KEEPS_RESULTS,
        AGENT,
        "                self._unsure, patient=not isinstance(event, CancelRequested)\n",
        "                self._unsure, patient=True\n",
        "a result waits for 7.5 seconds behind a cancel that has a next try of its own",
    ),
    Mutant(
        "cancel-is-waited-for",
        TOLD_ONCE,
        CONTROLS,
        "        await asyncio.sleep(LOOK_FOR_CANCEL_S)\n",
        "        await cancel._event.wait()  # type: ignore[attr-defined]\n",
        "in asyncio's debug mode set() raises in the thread that calls it, and the run hangs for good",
    ),
    Mutant(
        "cancel-is-over-once-its-event-is-cleared",
        TOLD_ONCE,
        AGENT,
        "        if not super().is_set() and self._event.is_set():\n            self.set()\n"
        "        return super().is_set()\n",
        "        return self._event.is_set()\n",
        "an app that uses one event again has the next payment made, and the log says cancelled",
    ),
    Mutant(
        "cancel-asks-about-the-calls-that-will-not-run",
        TOLD_ONCE,
        AGENT,
        "            if index and _is_set(run.cancel):\n",
        "            if False:\n",
        "a person who said stop is asked about each other payment of the reply",
    ),
    Mutant(
        "cancel-of-the-task-lets-the-run-go-too-soon",
        OVER_BY_THEN,
        AGENT,
        "                if not cut or self.state.cancel_requested:\n",
        "                raise\n                if not cut or self.state.cancel_requested:\n",
        "the record lands once the lease is free, and the next arun meets another writer",
    ),
    Mutant(
        "cancel-of-the-task-a-second-time-lets-the-run-go",
        OVER_BY_THEN,
        AGENT,
        "                cancelled, cut = exc, True\n",
        "                self._leaves_at = time.monotonic() if cut else None\n"
        "                cancelled, cut = exc, True\n",
        "a web framework cancels a task until it ends: the record lands in the next arun's log",
    ),
    Mutant(
        "cancel-of-a-short-step-cuts-off-the-observer",
        OVER_BY_THEN,
        AGENT,
        "        elif cut or self._only_waits:\n            watcher.cancel()\n",
        "        else:\n            watcher.cancel()\n",
        "the copy of the log that on_event keeps has no cancel_requested",
    ),
    Mutant(
        "cancel-just-before-the-task-ends-is-lost",
        OVER_BY_THEN,
        AGENT,
        "        if self._only_waits and raised is not None and _is_set(cancel):\n",
        "        if False:\n",
        "a program sets the event and cancels its tasks, and the next scan goes on with the run",
    ),
    Mutant(
        "cancel-of-the-task-waits-for-the-observer",
        OVER_BY_THEN,
        AGENT,
        "        elif cut or self._only_waits:\n            watcher.cancel()\n",
        "        elif self._only_waits:\n            watcher.cancel()\n",
        "a mirror of the log that hangs holds up the end of the program for 5 seconds",
    ),
    # Layer 1: a program that stops sets the event, and cancels its tasks right after.
    Mutant(
        "stops-at-once-and-the-cancel-is-lost",
        STOPS_AT_ONCE,
        AGENT,
        "            on_leaving.push_async_exit(run.note_cancel_when_cut)\n",
        "",
        "the cancel waited behind the write of a reply: the next scan goes on with the run, and pays",
    ),
    Mutant(
        "stops-at-once-and-a-dead-disk-hangs-it",
        STOPS_AT_ONCE,
        AGENT,
        "            left = self._time_left() if cut else None\n",
        "            left = None\n",
        "asyncio.run cancels a task once as the program ends, and the program never ends",
    ),
    Mutant(
        "stops-at-once-and-each-cancel-waits-anew",
        STOPS_AT_ONCE,
        AGENT,
        "        self._leaves_at = self._leaves_at or now + _STORE_WAIT_S\n",
        "        self._leaves_at = now + _STORE_WAIT_S\n",
        "a web framework that cancels until the task ends waits for as long as it does so",
    ),
    Mutant(
        "stops-at-once-and-a-result-is-lost",
        STOPS_AT_ONCE,
        AGENT,
        "        if not result or not (self._lock.locked() or self._unsure is not None):\n",
        "        if True:\n",
        "a payment was made as the cancel was written, and a person is asked what it did",
    ),
    Mutant(
        "stops-at-once-and-tries-the-write-once",
        STOPS_AT_ONCE,
        AGENT,
        "            self._step_is_over = False  # so a write that fails is tried again\n",
        "",
        "the disk is busy for a moment as the program ends, and the next scan goes on with the run",
    ),
    # Layer 1: a sync tool that drives an agent in an event loop of its own.
    Mutant(
        "other-loop-takes-the-lock-of-the-run",
        OTHER_LOOP,
        AGENT,
        "        if asyncio.get_running_loop() is not self._loop:\n",
        "        if False:\n",
        "in asyncio's debug mode the program hangs for good, and else the agent raises RuntimeError",
    ),
    Mutant(
        "other-loop-writes-into-a-run-that-was-left",
        OTHER_LOOP,
        AGENT,
        "        self.cancel = None  # an agent that a tool's thread still drives writes nothing here now\n",
        "",
        "a thread goes on after its run was let go, and the next arun meets another writer",
    ),
    Mutant(
        "other-loop-is-waited-for-without-end",
        OTHER_LOOP,
        AGENT,
        "        while not there.done() and time.monotonic() < until:",
        "        while not there.done():",
        "the caller's loop is gone, and the tool's thread waits for it for ever",
    ),
    Mutant(
        "replay-does-not-ask-who-writes-the-cancel",
        REPLAY_NOTICES,
        REPLAY,
        "        if not self.tape.told:\n            raise _Diverged(_NOT_TOLD)\n",
        "",
        "a loop that never writes a cancel down passes, and after a crash it pays",
    ),
    Mutant(
        "replay-lets-a-person-be-asked-first",
        REPLAY_NOTICES,
        REPLAY,
        "        if isinstance(event, OutcomeRequested) and reads_it and not self.told:\n",
        "        if False:\n",
        "a loop that asks before it writes the cancel passes: once a person answers, the run goes on",
    ),
    Mutant(
        "replay-lets-a-cancelled-run-pause",
        REPLAY_NOTICES,
        REPLAY,
        "        if isinstance(event, RunPaused) and self.told:  # the replay ends before one of the log\n",
        "        if False:\n",
        "a loop that waits for a person though the run was cancelled passes",
    ),
    Mutant(
        "replay-tells-each-process-of-the-cancel",
        REPLAY_NOTICES,
        REPLAY,
        "        if self.told:\n            self._cancel.clear()",
        "        if False:\n            self._cancel.clear()",
        "a loop that does not read cancel_requested passes: after a restart it goes on, and pays",
    ),
    Mutant(
        "replay-keeps-the-next-call-from-starting",
        REPLAY_NOTICES,
        REPLAY,
        "        if acts and not self.tape.told and self.tape.never_does(call.id, turn):\n",
        "        if acts and self.tape.never_does(call.id, turn):\n",
        "a loop that starts the next payment of the reply after a cancel passes",
    ),
    Mutant(
        "replay-tells-it-before-the-check-looks",
        REPLAY_WAITS,
        REPLAY,
        "        return bool(self.events) and self.left_of_the_step() == [] and self.waits_next()\n",
        "        return False\n",
        "a loop that writes no cancel down while a tool's check looks passes",
    ),
    Mutant(
        "replay-tells-it-before-the-call-waits-to-run-again",
        REPLAY_WAITS,
        REPLAY,
        "            return outcome  # the cancel comes then\n",
        "            pass\n",
        "a loop that makes a payment again after a cancel, because the first try took long, passes",
    ),
    Mutant(
        "replay-lets-a-read-start-after-it",
        REPLAY_WAITS,
        REPLAY,
        "        if told and not isinstance(tool, AgentTool):",
        "        if False:",
        "a loop that starts the reads of the reply after a cancel passes: no log says that they began",
    ),
    Mutant(
        "replay-lets-the-run-stay-open-after-it",
        REPLAY_WAITS,
        REPLAY,
        "                if self.tape.told and not (result.finished or self.tape.drive_is_over):\n",
        "                if False:\n",
        "a loop that waits for the end of an outage though the run was cancelled passes",
    ),
    Mutant(
        "replay-takes-any-check-for-the-one-that-was-asked",
        REPLAY_SAME,
        REPLAY,
        "            return checks and was_next and first.id not in state.outcome_requests\n",
        "            return checks and first.id not in state.outcome_requests\n",
        "a payment and a letter died side by side: the replay asks about them in another order",
    ),
    Mutant(
        "replay-takes-the-wait-of-all-for-that-of-the-first",
        REPLAY_SAME,
        REPLAY,
        "            any(_waits_so(waiting.get(child.call_id), child) for waiting in known)\n",
        "            known is not None\n",
        "the replay of a healthy run stops before its second agent, and CI fails for nothing",
    ),
    Mutant(
        "replay-takes-the-second-try-for-the-first",
        REPLAY_SAME,
        REPLAY,
        "            isinstance(e, ToolFinished | ToolOutputStored) and e.call_id == call.id for e in ends\n",
        "            _is_about(e, call.id) for e in ends\n",
        "a healthy run with a payment that ran again after a time-out counts as changed",
    ),
    Mutant(
        "replay-takes-any-wait-of-an-agent-for-the-one-in-the-log",
        REPLAY_SAME,
        REPLAY,
        '    return ours is not None and ours == recorded.model_copy(update={"run_id": ours.run_id})\n',
        "    return ours is not None\n",
        "the second agent went on and the first did not: the replay keeps it from that, and CI fails",
    ),
    # Layer 1: an agent whose process dies again and again.
    Mutant(
        "gets-further-and-is-given-up-on",
        GETS_FURTHER,
        SUBAGENT,
        "            if at is not None and at < done:\n                break\n",
        "",
        "three deploys during a long task, and a person is asked what a healthy agent did",
    ),
    Mutant(
        "gets-nowhere-and-is-started-for-ever",
        GETS_FURTHER,
        SUBAGENT,
        "        if done is None or done > time.time():\n            return len(starts)\n",
        "        if done is None or done > time.time():\n            return 0\n",
        "an agent that kills its process before its first reply is started again without an end",
    ),
    Mutant(
        "gets-nowhere-and-a-scan-says-nothing",
        GETS_FURTHER,
        RECOVERY,
        "        if self.limit is not None and not (self.only_asks and before <= self.limit):\n",
        "        if self.limit is not None:\n",
        "a run that only scans go on with is set aside, and nobody is asked what its agent did",
    ),
    Mutant(
        "gets-nowhere-and-asks-for-ever",
        GETS_FURTHER,
        RECOVERY,
        "        if self.limit is not None and not (self.only_asks and before <= self.limit):\n",
        "        if self.limit is not None and not self.only_asks:\n",
        "a run that kills its process as it asks kills each scan, without an end",
    ),
    Mutant(
        "ended-since-and-kills-one-scan-more",
        ENDED_SINCE,
        RECOVERY,
        "        and call.id not in state.outcome_requests\n",
        "",
        "a run that was asked about already, and kills its scans, is set aside one death too late",
    ),
    Mutant(
        "ended-since-and-nobody-reads-it",
        ENDED_SINCE,
        RECOVERY,
        "                    if not await _needs_a_person(log.state, agents, own):\n",
        "                    if False:\n",
        "a scan finishes the agent, and its caller waits for good for what a log says",
    ),
    Mutant(
        "ended-since-beside-a-call-that-nobody-can-tell-of",
        ENDED_SINCE,
        RECOVERY,
        "        if own is None or not isinstance(tool, AgentTool):\n            return True\n",
        "        if own is None or not isinstance(tool, AgentTool):\n            continue\n",
        "each scan goes on with a run that has to wait for a person all the same",
    ),
    # Layer 1: A bug in on_tool_result.
    Mutant(
        "kept-back-the-call-is-left-open",
        KEPT_BACK,
        AGENT,
        "            if not self._side_effect(call) and outcome.stop is None:  # running it again is safe\n",
        "            if True:\n",
        "an email that went out is put to a person as an unknown outcome",
    ),
    Mutant(
        "kept-back-the-raw-text-is-stored",
        KEPT_BACK,
        AGENT,
        "            text = WITHHELD\n",
        "            text = outcome.output\n",
        "the text the hook was to clean is stored and sent as it was",
    ),
    Mutant(
        "kept-back-the-bug-is-hidden",
        KEPT_BACK,
        AGENT,
        "            kept.append(exc)\n            text",
        "            text",
        "the hook's exception never reaches the caller",
    ),
    Mutant(
        "kept-back-the-next-side-effect-starts",
        KEPT_BACK,
        AGENT,
        "            if _is_set(cancel) or run.result_hook_failed:\n",
        "            if _is_set(cancel):\n",
        "the hook that cleans results is broken, and the reply's next email goes out",
    ),
    Mutant(
        "kept-back-a-lookups-stop-is-lost",
        KEPT_BACK,
        AGENT,
        "            if not self._side_effect(call) and outcome.stop is None:",
        "            if not self._side_effect(call):",
        "a read-only tool stopped the run, the hook failed, and the stop is in no record",
    ),
    # Layer 1: An answer of the wrong shape.
    Mutant(
        "again-once-more-than-allowed",
        ASKED_AGAIN,
        AGENT,
        "tried >= self.output_retries:",
        "tried > self.output_retries:",
        "the model is asked once more than output_retries says, also at the default of 0",
    ),
    Mutant(
        "again-without-saying-why",
        ASKED_AGAIN,
        STATE,
        "                out.append(UserMessage(content=turn.feedback))",
        "                pass",
        "the model is asked again and never told what was wrong",
    ),
    Mutant(
        "again-a-validators-message-is-sent",
        ASKED_AGAIN,
        CONTROLS,
        'if "url" in error and error["type"] not in _MAY_QUOTE else _OWN_RULE',
        'if error["msg"] else _OWN_RULE',
        "a validator's message quotes the value, and text from a web page is a user message",
    ),
    Mutant(
        "again-an-unknown-key-is-named",
        ASKED_AGAIN,
        CONTROLS,
        'str(p) if isinstance(p, int) or p in names else "*" for p',
        "str(p) for p",
        "a key the answer made up is written into a user message as it stands",
    ),
)


# Headline claims with no mutant, and why none can tell their tests apart. Every other claim
# of DESIGN.md's "Guarantees and their proofs" table has 2 to 5 mutants above
# (tests/sdk/test_mutants.py checks it).
UNPLANTED: dict[str, str] = {
    "the examples in the documents run as written": (
        "it checks the documents, not the SDK: a bug planted in the SDK breaks an example only "
        "through a claim that has its own mutants"
    ),
    "meshloop's MCP client works with the official MCP Python SDK server": (
        "interop with a third-party server: what it proves is that the other side behaves as "
        "the protocol says; meshloop's own MCP code carries the cut-off claim's mutants"
    ),
    "kill -9 in the middle of appends leaves the SQLite log a clean prefix that holds every "
    "acknowledged record": (
        "what a kill tests is SQLite's own atomic commit; meshloop's part is one INSERT per "
        "append inside BEGIN IMMEDIATE, and its one natural mutant (no transaction) is killed "
        "by these tests (planted by hand, 2026-12-26); a second would have to break SQLite"
    ),
}

DESIGN_TABLE = "| Guarantee in this document | Proof row in PROOFS.md |"


def headline_claims(design: str) -> list[str]:
    """The claims of DESIGN.md's "Guarantees and their proofs" table, in its order: the
    guarantees the design promises, each with its proof row."""
    claims = []
    for line in design[design.index(DESIGN_TABLE) :].splitlines()[2:]:  # past the header rows
        if not line.startswith("|"):
            break
        claims.append(line.rsplit(" | ", 1)[1].removesuffix(" |").strip())
    return claims


# ---- running them --------------------------------------------------------------------------------


@dataclass
class Outcome:
    mutant: str
    claim: str
    result: str  # killed | survived | error
    detail: str
    seconds: float


def claim_tests(root: Path) -> dict[str, list[str]]:
    """The default environment's proof tests in ``root``, by claim, as test function ids
    (every case of a parametrized test carries the same claim)."""
    code = (
        "import json, sys\n"
        "sys.path.insert(0, 'scripts')\n"
        "import pytest, proofs\n"
        "collector = proofs.Collector()\n"
        f"pytest.main([*{list(SUITES)!r}, '-q', '--collect-only', '-m', 'proof',"
        " '-p', 'no:cacheprovider'], plugins=[collector])\n"
        "print('CLAIMS=' + json.dumps(collector.claims))\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=_env(), capture_output=True, text=True
    )
    line = next((ln for ln in run.stdout.splitlines() if ln.startswith("CLAIMS=")), None)
    if line is None:
        raise SystemExit(f"could not collect the proof tests:\n{run.stdout}\n{run.stderr}")
    by_claim: dict[str, set[str]] = defaultdict(set)
    for test_id, claim in json.loads(line.removeprefix("CLAIMS=")).items():
        by_claim[claim].add(test_id.split("[", 1)[0])
    return {claim: sorted(ids) for claim, ids in by_claim.items()}


def _env() -> dict[str, str]:
    return dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def run_tests(root: Path, tests: Iterable[str]) -> tuple[str, str]:
    """('passed' | 'failed' | 'timeout' | 'error', the tail of pytest's output)."""
    command = [sys.executable, "-m", "pytest", *tests, "-q", "-x", "-p", "no:cacheprovider"]
    try:
        run = subprocess.run(
            command, cwd=root, env=_env(), capture_output=True, text=True, timeout=TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        return "timeout", f"no result in {TIMEOUT_S} s"
    tail = "\n".join(run.stdout.strip().splitlines()[-3:])
    if run.returncode == 0:
        return "passed", tail
    if run.returncode == 1:
        return "failed", tail
    return "error", f"pytest exit code {run.returncode}: {tail}"


def stale(mutant: Mutant, root: Path = ROOT) -> str | None:
    """Why ``mutant`` cannot be planted in ``root``, or None when it can."""
    path = root / mutant.path
    if not path.is_file():
        return f"{mutant.path} does not exist"
    count = path.read_text(encoding="utf-8").count(mutant.old)
    if count != 1:
        return f"its text is in {mutant.path} {count} times, not once"
    if mutant.old == mutant.new:
        return "it changes nothing"
    return None


def plant(mutant: Mutant, root: Path) -> Outcome:
    """Run the claim's tests with ``mutant`` planted in the copy at ``root``, then take it out."""
    started = time.monotonic()
    path = root / mutant.path
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace(mutant.old, mutant.new), encoding="utf-8")
    try:
        status, tail = run_tests(root, TESTS[mutant.claim])
    finally:
        path.write_text(original, encoding="utf-8")
    result = {"failed": "killed", "timeout": "killed", "passed": "survived"}.get(status, "error")
    return Outcome(mutant.id, mutant.claim, result, tail, round(time.monotonic() - started, 1))


TESTS: dict[str, list[str]] = {}  # claim -> its proof tests, filled in by main


Record = dict[str, dict[str, str]]  # mutant id -> {"result": ..., "fingerprint": ...}


def recorded(path: Path = RECORD) -> Record:
    """The record as written: for each mutant id, the outcome its last run found ("killed" or
    "survived") and the fingerprint of the mutant that run planted. An entry written before
    fingerprints were recorded (a bare outcome) has none, so it counts as never run."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(k): {"result": entry} if isinstance(entry, str) else {**entry}
        for k, entry in raw.items()
    }


def current_outcomes(record: Record, mutants: Iterable[Mutant] = MUTANTS) -> dict[str, str]:
    """The outcome of each mutant whose record is for the mutant as it is now: same id, same
    fingerprint. A mutant missing here was never run in its present form."""
    now = {m.id: m.fingerprint for m in mutants}
    return {
        mutant_id: entry["result"]
        for mutant_id, entry in record.items()
        if now.get(mutant_id) == entry.get("fingerprint")
    }


def updated_record(
    outcomes: Iterable[Outcome], before: Record, mutants: Iterable[Mutant] = MUTANTS
) -> Record:
    """The record after this run: its killed and survived outcomes over the earlier ones. An
    earlier outcome stays only while it is current: a mutant that could not run keeps it (the
    run says nothing about it), but one that was edited or removed since loses it."""
    chosen = tuple(mutants)
    fingerprints = {m.id: m.fingerprint for m in chosen}
    merged = {k: before[k] for k in current_outcomes(before, chosen)}
    for o in outcomes:
        if o.result in ("killed", "survived"):
            merged[o.mutant] = {"result": o.result, "fingerprint": fingerprints[o.mutant]}
    return dict(sorted(merged.items()))


def write_record(record: Record, path: Path = RECORD) -> None:
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--claim", help="only the mutants of claims that contain this text")
    parser.add_argument("--mutant", help="only the mutant with this id")
    parser.add_argument("--list", action="store_true", help="list the mutants and exit")
    parser.add_argument("--json", type=Path, help="also write the outcomes to this file")
    parser.add_argument(
        "--check",
        action="store_true",
        help="record nothing; exit 1 unless every mutant run was killed and is recorded so",
    )
    args = parser.parse_args()

    chosen = [
        m
        for m in MUTANTS
        if (args.claim is None or args.claim in m.claim)
        and (args.mutant is None or m.id == args.mutant)
    ]
    if args.list:
        for m in chosen:
            print(f"{m.id:42} {m.path}\n    {m.why}\n    claim: {m.claim}")
        return 0
    if not chosen:
        print("no mutant matches", file=sys.stderr)
        return 1

    outcomes: list[Outcome] = []
    with tempfile.TemporaryDirectory(prefix="meshloop-mutants-") as folder:
        root = Path(folder) / "repo"
        shutil.copytree(ROOT, root, ignore=IGNORE)
        TESTS.update(claim_tests(root))
        runnable = []
        for m in chosen:
            why = stale(m, root)
            if why is None and m.claim not in TESTS:
                why = "its claim has no proof test in the default environment"
            if why is not None:
                outcomes.append(Outcome(m.id, m.claim, "error", why, 0.0))
            else:
                runnable.append(m)
        # The claims' tests must pass before any mutant is planted, or a "killed" means nothing.
        for claim in sorted({m.claim for m in runnable}):
            status, tail = run_tests(root, TESTS[claim])
            if status != "passed":
                for m in [m for m in runnable if m.claim == claim]:
                    outcomes.append(Outcome(m.id, claim, "error", f"unmutated: {tail}", 0.0))
                runnable = [m for m in runnable if m.claim != claim]
        for m in runnable:
            outcome = plant(m, root)
            outcomes.append(outcome)
            print(f"{outcome.result:8} {m.id} ({outcome.seconds} s)", flush=True)

    report(outcomes)
    if args.json is not None:
        args.json.write_text(json.dumps([asdict(o) for o in outcomes], indent=2) + "\n")
    all_killed = all(o.result == "killed" for o in outcomes)
    before = recorded()
    after = updated_record(outcomes, before)
    if not args.check:
        write_record(after)
        print(f"recorded in {RECORD.relative_to(ROOT)}; run scripts/proofs.py to update PROOFS.md")
        return 0 if all_killed else 1
    if after != before:
        changed = sorted(k for k in after.keys() | before.keys() if after.get(k) != before.get(k))
        print(f"\n{RECORD.relative_to(ROOT)} is out of date for: {', '.join(changed)}.")
        print("Run `python scripts/mutants.py`, then `python scripts/proofs.py`, and commit both.")
        return 1
    return 0 if all_killed else 1


def report(outcomes: list[Outcome]) -> None:
    by_claim: dict[str, list[Outcome]] = defaultdict(list)
    for outcome in outcomes:
        by_claim[outcome.claim].append(outcome)
    print("\nclaim: mutants killed")
    for claim, items in sorted(by_claim.items()):
        killed = sum(o.result == "killed" for o in items)
        print(f"  {killed} of {len(items)}: {claim}")
    bad = [o for o in outcomes if o.result != "killed"]
    for o in bad:
        print(f"\n{o.result.upper()}: {o.mutant}\n  claim: {o.claim}\n  {o.detail}")
    total = sum(o.result == "killed" for o in outcomes)
    print(f"\n{total} of {len(outcomes)} mutants killed")


if __name__ == "__main__":
    sys.exit(main())
