"""Cases and suites: what an eval asks of an agent, and how it gets a fresh one per trial.

A ``Case`` is one task: the input, optional settings for the agent factory, and the graders
that decide whether a run passed. A ``Suite`` is a list of cases, an agent factory, and,
when graders inspect the outside world, a world factory. Both check everything when they
are made (``ConfigError``) and cannot be changed afterwards, because what they hold is the
identity of every stored trial: the case's key (its input and settings), the grading key
(all of its graders), and one key per grader, so that a trial whose world is gone can keep
the verdicts of the graders that did not change.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any

from ..agent import Agent
from ..errors import ConfigError
from ._util import check_id, digest, json_copy
from .graders import Grader
from .report import Report
from .runner import Runner, Settings, Setup
from .store import TrialStore, as_store

AgentFactory = Callable[[Setup], "Agent | Awaitable[Agent]"]
WorldFactory = Callable[["Case"], Any]


class Case:
    """One task for the agent, and what a good run of it looks like.

    Args:
        id: unique in its suite; part of every run id, so a stored trial is found again.
        input: the user's message.
        expect: the graders. A trial passes when every one of them passes, the suite's own
            graders (``Suite(expect=...)``) included.
        settings: JSON values for the agent factory to read (``setup.case.settings``), such
            as ``{"max_turns": 3}``. They are copied, and part of the case's identity.
    """

    def __init__(
        self,
        id: str,
        input: str,
        *,
        expect: Grader | Iterable[Grader] = (),
        settings: Mapping[str, Any] | None = None,
    ) -> None:
        check_id("case id", id)
        if not isinstance(input, str):
            raise ConfigError(f"case {id!r}: input must be a string, not {type(input).__name__}")
        if settings is not None and not isinstance(settings, Mapping):
            raise ConfigError(f"case {id!r}: settings must be a mapping of JSON values")
        copied = json_copy(dict(settings or {}), f"case {id!r}: settings")
        self.id = id
        self.input = input
        self.expect = _graders(expect, f"case {id!r}")
        self.settings: Mapping[str, Any] = MappingProxyType(copied)
        # What the agent is asked, as opposed to how it is graded (the suite's grading key).
        self.key = digest({"id": id, "input": input, "settings": copied})
        self._frozen = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"cannot set {name!r}: a Case is fixed once it is made")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return f"Case({self.id!r})"


class Suite:
    """Cases, and how to make the agent (and its world) for each trial.

    Args:
        name: the suite's name; part of every run id.
        cases: one or more cases with unique ids.
        agent: called with a ``Setup``; returns the ``Agent`` (sync or async). It must
            pass ``journal=setup.journal``. It is called for every trial while the store
            is checked, before anything runs, with ``setup.world`` None, and again right
            before a trial runs, with its world. Both calls must make the same agent (the
            eval checks): build it from the case and the trial, and only bind its tools to
            the world, without using it. Keep it cheap: it should build objects, not do
            work.
        world: called with the case for each attempt of a trial that runs, right before it
            runs (so at most ``concurrency`` at a time), and never for a trial that is read
            back. It returns a fresh outside world (a fake inbox, a sandbox) that the
            agent's tools act on and ``final_state`` graders inspect. Each trial gets its
            own, so trials cannot see each other. Nothing tears a world down: give it no
            resource that outlives the process, or clean up after ``arun`` returns.
        expect: graders for every case, run after each case's own.
    """

    def __init__(
        self,
        name: str,
        cases: Iterable[Case],
        *,
        agent: AgentFactory,
        world: WorldFactory | None = None,
        expect: Grader | Iterable[Grader] = (),
    ) -> None:
        check_id("suite name", name)
        cases = tuple(cases)
        if not cases:
            raise ConfigError(f"suite {name!r} has no cases")
        seen: set[str] = set()
        for case in cases:
            if not isinstance(case, Case):
                raise ConfigError(f"suite {name!r}: {case!r} is not a Case")
            if case.id in seen:
                raise ConfigError(f"suite {name!r} has two cases with id {case.id!r}")
            seen.add(case.id)
        if not callable(agent):
            raise ConfigError(f"suite {name!r}: agent= must be a function of a Setup")
        if world is not None and not callable(world):
            raise ConfigError(f"suite {name!r}: world= must be a function of a Case")
        shared = _graders(expect, f"suite {name!r}")
        grading: dict[str, tuple[tuple[Grader, ...], str, dict[str, str]]] = {}
        for case in cases:
            graders = case.expect + shared
            if not graders:
                raise ConfigError(
                    f"suite {name!r}: case {case.id!r} has no graders, so it would pass "
                    "whatever the agent did. Give it expect=[...], or give the suite some."
                )
            names = [g.name for g in graders]
            twice = sorted({n for n in names if names.count(n) > 1})
            if twice:
                raise ConfigError(
                    f"suite {name!r}: case {case.id!r} has two graders named "
                    f"{', '.join(map(repr, twice))}. Give one of them name=."
                )
            specs = json_copy(
                sorted(([g.name, g.spec()] for g in graders), key=lambda pair: str(pair[0])),
                f"the graders of case {case.id!r}",
            )
            grading[case.id] = (graders, digest(specs), {n: digest([n, s]) for n, s in specs})
        self.name = name
        self.cases = cases
        self.agent = agent
        self.world = world
        self.expect = shared
        self._grading = grading
        self._frozen = True

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"cannot set {name!r}: a Suite is fixed once it is made")
        object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return f"Suite({self.name!r}, {len(self.cases)} cases)"

    def graders(self, case: Case) -> tuple[Grader, ...]:
        """The case's graders, then the suite's."""
        return self._grading[case.id][0]

    def grading_key(self, case: Case) -> str:
        """A digest of every grader's spec: a stored trial graded under another one is graded
        again."""
        return self._grading[case.id][1]

    def grader_keys(self, case: Case) -> dict[str, str]:
        """Each grader's own key, by name: a digest of its name and spec. A stored verdict
        whose grader has the same key was given under the same terms."""
        return dict(self._grading[case.id][2])

    async def arun(
        self,
        *,
        trials: int = 1,
        k: int | None = None,
        concurrency: int = 4,
        budget_usd: float | None = None,
        timeout_s: float | None = 300.0,
        store: TrialStore | str | os.PathLike[str] | None = None,
    ) -> Report:
        """Run every case ``trials`` times and report (see ``runner.py`` for the guarantees).

        Args:
            trials: runs per case. More than one gives pass@k and pass^k.
            k: the k of pass@k and pass^k, from 1 to ``trials``. Default: ``trials``.
            concurrency: most trials running at once.
            budget_usd: most the suite may cost, the judges included, across invocations on
                the same store. None: no limit.
            timeout_s: most wall-clock time for each run, each grader, and each call of
                the world and agent factories. None: no limit.
            store: a directory (resumable: run again after a crash and nothing paid for is
                bought again), a ``TrialStore``, or None for memory (nothing to resume).

        Raises, before any model call: ``ConfigError`` for settings that cannot work (an
        agent factory that breaks its contract, or an Agent setting it refuses, for any
        case); ``ReplayError`` when the store holds another version of the suite (a changed
        case input or settings, or another agent configuration); ``RunBusyError`` when
        another eval of the suite runs on the store. Once trials run, a ``ConfigError``
        can still end the eval: a call whose cost is unknown while a budget is set, or an
        agent factory that makes another agent once it is given the trial's world.
        """
        return await self._run(
            Settings.check(
                trials=trials,
                k=k,
                concurrency=concurrency,
                budget_usd=budget_usd,
                timeout_s=timeout_s,
            ),
            store,
            close=False,
        )

    def run(
        self,
        *,
        trials: int = 1,
        k: int | None = None,
        concurrency: int = 4,
        budget_usd: float | None = None,
        timeout_s: float | None = 300.0,
        store: TrialStore | str | os.PathLike[str] | None = None,
    ) -> Report:
        """Blocking version of ``arun``, for scripts and CI. It also closes the providers of
        the agents and judges it used, since their clients belong to its event loop. Inside a
        running event loop, use ``await suite.arun(...)``."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Suite.run() was called inside a running event loop. "
                "Use `await suite.arun(...)` instead."
            )
        settings = Settings.check(
            trials=trials, k=k, concurrency=concurrency, budget_usd=budget_usd, timeout_s=timeout_s
        )
        return asyncio.run(self._run(settings, store, close=True))

    async def _run(
        self,
        settings: Settings,
        store: TrialStore | str | os.PathLike[str] | None,
        *,
        close: bool,
    ) -> Report:
        trial_store, owned = as_store(store)
        runner = Runner(self, settings, trial_store)
        try:
            async with trial_store.lock(self.name):
                return await runner.run()
        finally:
            if close:
                await runner.aclose()
            closer = getattr(trial_store, "close", None)
            if owned and closer is not None:
                closer()


def _graders(expect: Grader | Iterable[Grader], where: str) -> tuple[Grader, ...]:
    """``expect`` as a tuple of graders. One grader alone is accepted too."""
    items = (expect,) if isinstance(expect, Grader) else tuple(expect)
    for item in items:
        if not isinstance(item, Grader):
            raise ConfigError(
                f"{where}: {item!r} is not a grader. Use one of meshloop.evals' graders, or "
                "wrap a function with grader()."
            )
    return items
