"""What a failure says about a side effect: that nothing was done, or that it may have been.

Once a side effect has started, only a failure that is known to mean "nothing was done" may
reach the model as an ordinary error: the model answers an error by trying again, as a new call
under a new idempotency key. Every other failure leaves the outcome unknown, and then a person,
or a retry under the same key, decides. So the list here is a list of proofs, and an error that
is not on it proves nothing. The other side is taken at its word: a server that acts and then
answers 400 is believed.

**Nothing was done** (``did_nothing``), because the request never left:

* ``ConnectionRefusedError``; ``socket.gaierror`` (the name was not found);
  ``ssl.SSLCertVerificationError`` (the client hung up in the handshake, before its request);
  any ``OSError`` out of the function that makes the connection (``_CONNECTS``): when a host has
  several addresses, asyncio and anyio raise a plain one after trying them all;
* httpx, httpx2, httpcore: ``ConnectError``, ``ConnectTimeout``, ``PoolTimeout``, ``ProxyError``,
  ``UnsupportedProtocol``, ``InvalidURL``; the same moments in requests, urllib3, aiohttp and
  http.client (``_NOT_SENT``). The two timeouts count for a sync client only (see below);
* ``EgressDenied`` (meshloop.net refused the request), an ``MCPConnectionError`` that was not
  ``sent``, and a ``ConfigError`` (raised when an object is made, before it does anything);

or because the other side, or the operating system, answered that it did not do it:

* an HTTP 4xx, on any exception that carries the status, except 408, 409, 423, 425 and 499. The
  first may come from a gateway that gave up waiting, the next three from a receiver that is still
  busy with an earlier attempt, and the last says only that somebody hung up. A 5xx or a 3xx
  proves nothing: a gateway sends 502 to 504 for a request it passed on, and a form is answered
  with a 303 once it has been processed;
* smtplib: every SMTP reply that refuses the message, also the one after its text
  (``SMTPDataError``): a server that has not said 250 has not taken it. ``SMTPServerDisconnected``
  is not one of them: the server may have taken the message and failed to say so;
* an ``MCPRemoteError`` whose code says that the server refused the call.

An error that says nothing itself (a tool's own ``PaymentError``) is what it was raised *from*
(``raise PaymentError(...) from exc``).

**Not on the list**, though each looks like a proof:

* a request that failed after a redirect, whatever the error (``_answered_before``): the first
  server answered, so it may have done the work. The same goes for one that urllib3 (also under
  requests) sent again by itself, as it does with a PUT or a DELETE whose answer was lost, and for
  one that the SDK of OpenAI or Anthropic did, which send twice more unless told not to;
* a connect or pool timeout of an async client (``httpx.AsyncClient``, aiohttp). It ends the wait
  by cancelling it, and Python does not always link an exception that is thrown into a coroutine
  to the one that was being handled there. So when a tool posts again by hand in its
  ``except TimeoutError`` and that request cannot connect in time, nothing in the error may tell
  that there was a first one. A sync client's timeout keeps the link, and is a proof;
* an exception group, whatever is in it: ``asyncio.TaskGroup`` cancels the other tasks when one
  fails and leaves them out of the group, so a task that had just paid is not named;
* a file error (``FileNotFoundError``, ``PermissionError``), but for the one that the system gives
  the tool's own function for one file operation (``file_refused``). A library may write a file
  after it has sent something.

**Not here.** A proof is about the operation that failed, not about another one in the same tool:
one that charges a card and then cannot connect to the mail server fails with
``ConnectionRefusedError``, and the card is charged. Nothing in the error tells the two apart, and
reading the tool's code cannot either (ADR 0007, J). So a proof counts for the whole call only when
the tool says that its one act is its last step (``acts_last=True``). A client that sends again by
itself and keeps no record of it is not seen here: aiohttp does so with a PUT or a DELETE when a
connection it had kept open breaks, and a retry library such as tenacity does so with any call.

HTTP and mail errors are matched by class name and module, so no client is ever imported.
"""

from __future__ import annotations

import contextlib
import itertools
import socket
import ssl
from collections.abc import Iterator
from types import CodeType, FrameType

from .errors import ConfigError, EgressDenied, MCPConnectionError, MCPError, MCPRemoteError

_CAUSE_DEPTH = 10  # how far back __cause__ and __context__ are followed

_HTTPX_NOT_SENT = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "InvalidURL",
        "PoolTimeout",
        "ProxyError",
        "UnsupportedProtocol",
    }
)
_HTTPX_MAYBE_SENT = frozenset({"TimeoutException", "NetworkError", "RemoteProtocolError"})
# By the package that defines the class, or a base of it. The first table wins: requests'
# ConnectTimeout is a ConnectionError too.
_NOT_SENT: dict[str, frozenset[str]] = {
    "httpx": _HTTPX_NOT_SENT,
    "httpx2": _HTTPX_NOT_SENT,
    "httpcore": _HTTPX_NOT_SENT,
    "httpcore2": _HTTPX_NOT_SENT,
    "requests": frozenset({"ConnectTimeout", "InvalidSchema", "InvalidURL", "MissingSchema"}),
    "urllib3": frozenset({"ConnectTimeoutError", "LocationValueError", "NewConnectionError"}),
    "aiohttp": frozenset({"ClientConnectorError", "InvalidURL"}),
    "http": frozenset({"InvalidURL"}),  # http.client
    "smtplib": frozenset(
        {
            "SMTPAuthenticationError",
            "SMTPConnectError",
            "SMTPDataError",
            "SMTPHeloError",
            "SMTPNotSupportedError",
            "SMTPRecipientsRefused",
            "SMTPSenderRefused",
        }
    ),
}
_MAYBE_SENT: dict[str, frozenset[str]] = {
    "httpx": _HTTPX_MAYBE_SENT,
    "httpx2": _HTTPX_MAYBE_SENT,
    "httpcore": _HTTPX_MAYBE_SENT,
    "httpcore2": _HTTPX_MAYBE_SENT,
    "requests": frozenset({"RequestException"}),
    "urllib3": frozenset({"HTTPError"}),
    "aiohttp": frozenset({"ClientError"}),
    "http": frozenset({"HTTPException"}),
    "smtplib": frozenset({"SMTPException"}),
    "subprocess": frozenset({"TimeoutExpired"}),
}
# Errors that carry the real one: urllib's URLError and urllib3's MaxRetryError in ``reason``,
# requests' ConnectionError as its first argument.
_CARRIERS: dict[str, frozenset[str]] = {
    "urllib": frozenset({"URLError"}),
    "urllib3": frozenset({"MaxRetryError"}),
    "requests": frozenset({"ConnectionError"}),
}
_UNCLEAR_REFUSALS = frozenset({408, 409, 423, 425, 499})
# Where requests and urllib send the request that a redirect asks for.
_REDIRECTS = frozenset({"resolve_redirects", "http_error_302"})
# Functions that make a connection, by package: nothing is sent before they return.
_CONNECTS = {"anyio": "connect_tcp", "asyncio": "create_connection", "socket": "create_connection"}
# How many times the SDKs of OpenAI and Anthropic had sent the request before.
_SENT_BEFORE = "x-stainless-retry-count"
# The errors with which the system refuses a file operation.
_FILE_ERRORS = (
    FileNotFoundError,
    PermissionError,
    FileExistsError,
    NotADirectoryError,
    IsADirectoryError,
)
# Clients that send it from the function that holds the answers so far, and its names for them.
_ANSWERS = {
    "httpx": ("history", "response"),
    "httpx2": ("history", "response"),
    "aiohttp": ("history", "resp"),
    "urllib3": ("response",),
}


def did_nothing(exc: BaseException) -> bool:
    """Whether ``exc`` proves that the side effect that raised it was not done (see the module
    docstring for the list)."""
    return _proves_it(exc, 0) and not may_have_acted(exc)


def file_refused(exc: BaseException, code: CodeType | None) -> bool:
    """Whether the system refused one file operation that the function of ``code`` asked for itself:
    ``open``, ``os.remove``, ``Path.write_text``, ``subprocess.run``. An error out of any other
    code, a helper's or a library's, proves nothing: ``shutil.copytree``, ``os.makedirs`` and
    ``Path.mkdir(parents=True)`` stop in the middle. Neither does the function when it calls itself."""
    if not isinstance(exc, _FILE_ERRORS) or exc.errno is None:  # None: made by hand
        return False
    frames = itertools.dropwhile(lambda frame: frame.f_code is not code, frames_of(exc))
    own = next(frames, None)
    # It may be there twice, when it caught the error and raised it again.
    below = [frame for frame in frames if frame is not own]
    return own is not None and _is_one_operation(below) and not may_have_acted(exc)


def _is_one_operation(below: list[FrameType]) -> bool:
    """Whether an error with these frames below the tool's own came straight from the system, or
    through one function of pathlib or subprocess. One that comes twice is
    ``Path.mkdir(parents=True)``, which had perhaps made some of the parents. (Two functions of
    one name are not: Python 3.13 has a ``write_text`` that calls its base class's.)"""
    functions = [frame.f_code for frame in below]
    packages = {_package(frame) for frame in below}
    return packages <= {"pathlib", "subprocess"} and len(set(functions)) == len(functions)


def refused(status: int) -> bool:
    """Whether an HTTP status says that the server did not do what the request asked for."""
    return 400 <= status < 500 and status not in _UNCLEAR_REFUSALS


def may_have_acted(exc: BaseException) -> bool:
    """Whether a request that may have reached the other side lies in or behind ``exc``: an
    unclear error that it is, or was caused by, through ``__cause__`` and ``__context__``, ten
    levels back. An exception group is an unclear error.

    What caused an error that proves nothing was sent is that same failure seen from lower
    down (the socket's TimeoutError behind a ConnectTimeout), so it is not judged again. An
    exception that such an error was raised while handling is another failure, and it is:
    a retry made by hand inside ``except ReadTimeout`` that cannot connect leaves the first
    request's outcome open.
    """
    # Each entry: an error, how far back it is, and whether its own kind counts.
    todo: list[tuple[BaseException, int, bool]] = [(exc, 0, True)]
    seen: set[tuple[int, bool]] = set()
    while todo:
        error, depth, judged = todo.pop()
        if (id(error), judged) in seen:
            continue
        seen.add((id(error), judged))
        if judged:
            nothing_done = _verdict(error)
            if nothing_done is False:
                return True
            judged = nothing_done is None  # True: what lies behind it is the same failure
        if depth < _CAUSE_DEPTH:
            todo.extend((behind, depth + 1, j) for behind, j in _behind(error, judged))
    return False


def _behind(error: BaseException, judged: bool) -> Iterator[tuple[BaseException, bool]]:
    """The exceptions behind ``error``, each with whether its own kind counts. Its cause is part
    of the same failure, so it counts as ``error`` does. An exception it was raised while
    handling, other than its cause, always counts."""
    cause, context = error.__cause__, error.__context__
    if cause is not None:
        yield cause, judged
    if context is not None and context is not cause:
        yield context, True


def _proves_it(error: BaseException, depth: int) -> bool:
    """``error`` is on the list of proofs, or says nothing itself and was raised from one that
    is."""
    verdict = _verdict(error)
    if verdict is not None or depth == _CAUSE_DEPTH:
        return verdict is True
    return error.__cause__ is not None and _proves_it(error.__cause__, depth + 1)


def _verdict(error: BaseException) -> bool | None:
    """What ``error`` itself says. True: nothing was done. False: it may have been. None: this
    error does not say."""
    if isinstance(error, MCPError):
        return _mcp_verdict(error)
    if isinstance(error, BaseExceptionGroup):
        return False  # a task that was cancelled because of these may have acted
    status = _status(error)
    if status is not None:
        return refused(status) and not _answered_before(error)
    carried = _carried(error)
    if carried is not None:
        return _verdict(carried) is True and not _answered_before(error)
    if _never_left(error):
        return not _answered_before(error)
    if isinstance(error, (TimeoutError, ConnectionError)) or _is_one_of(error, _MAYBE_SENT):
        return False
    return None


def _never_left(error: BaseException) -> bool:
    kinds = (
        ConnectionRefusedError,
        socket.gaierror,
        ssl.SSLCertVerificationError,
        EgressDenied,
        ConfigError,
    )
    return isinstance(error, kinds) or _is_one_of(error, _NOT_SENT) or _while_connecting(error)


def _while_connecting(error: BaseException) -> bool:
    return isinstance(error, OSError) and any(
        _CONNECTS.get(_package(frame)) == frame.f_code.co_name for frame in frames_of(error)
    )


def _mcp_verdict(error: MCPError) -> bool:
    """For a tool that uses an ``MCPClient`` itself: a call that never left, or was refused."""
    if isinstance(error, MCPConnectionError):
        return not error.sent
    return isinstance(error, MCPRemoteError) and error.refused


def _is_one_of(error: BaseException, table: dict[str, frozenset[str]]) -> bool:
    return any(
        cls.__name__ in table.get(str(getattr(cls, "__module__", "")).partition(".")[0], ())
        for cls in type(error).__mro__
    )


def _status(error: BaseException) -> int | None:
    """The HTTP status an error carries, on itself (urllib, aiohttp, most vendors' SDKs) or on
    its ``response`` (httpx, requests)."""
    own = _status_of(error)
    return own if own is not None else _status_of(_attribute(error, "response"))


def _status_of(owner: object) -> int | None:
    for name in ("status_code", "http_status", "status"):
        value = _attribute(owner, name)
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value < 600:
            return int(value)
    return None


def _answered_before(error: BaseException) -> bool:
    """Whether the request that failed was the one a redirect asked for, or came after another
    answer of the same call: the first request was answered, so it may have been processed. Not
    when that answer was a refusal, such as the 401 that asks for a digest."""
    if _sent_again(error):
        return True
    answers = [_attribute(_attribute(error, "response"), "history"), _attribute(error, "history")]
    for frame in frames_of(error):
        if frame.f_code.co_name in _REDIRECTS:
            return True
        package = _package(frame)
        answers += [frame.f_locals.get(name) for name in _ANSWERS.get(package, ())]
        if package == "urllib3" and _sent_before(frame.f_locals.get("retries")):
            return True
    return _sent_before(_urllib3_retries(error)) or any(map(_may_have_processed, answers))


def _sent_again(error: BaseException) -> bool:
    """Whether the SDK that made the request had sent it before, as its header says. Whatever the
    first answer was: the header does not say."""
    for owner in (error, _attribute(error, "response")):
        headers = _attribute(_attribute(owner, "request"), "headers")
        with contextlib.suppress(Exception):
            if headers is not None and int(headers.get(_SENT_BEFORE, 0)) > 0:  # type: ignore[attr-defined]
                return True
    return False


def _urllib3_retries(error: BaseException) -> object:
    """The record that came with the answer which requests made ``error`` of."""
    return _attribute(_attribute(_attribute(error, "response"), "raw"), "retries")


def _sent_before(retries: object) -> bool:
    """Whether urllib3's ``Retry`` lists an attempt that may have been processed: one that was
    answered, other than with a refusal, or that failed after it may have left."""
    history = _attribute(retries, "history")
    return isinstance(history, tuple) and any(map(_attempt_may_have_acted, history))


def _attempt_may_have_acted(attempt: object) -> bool:
    error = _attribute(attempt, "error")
    if isinstance(error, BaseException):
        # Its kind alone: the frames it came through hold the list that it is in.
        return not _never_left(error)
    return _may_have_processed(_attribute(attempt, "status"))


def _may_have_processed(answer: object) -> bool:
    """``answer``: a response, its status, several of them, or None."""
    if isinstance(answer, list | tuple):
        return any(map(_may_have_processed, answer))
    status = answer if isinstance(answer, int) else _status_of(answer)
    return answer is not None and (status is None or not refused(status))


def _carried(error: BaseException) -> BaseException | None:
    if not _is_one_of(error, _CARRIERS) or _is_one_of(error, _NOT_SENT):
        return None
    for value in (_attribute(error, "reason"), *error.args[:1]):
        if isinstance(value, BaseException):
            return value
    return None


def _attribute(owner: object, name: str) -> object:
    """``owner.name``, or None: some errors have properties that raise."""
    with contextlib.suppress(Exception):
        return getattr(owner, name, None)
    return None


def causes_of(error: BaseException) -> Iterator[BaseException]:
    """``error`` and what it was raised from, as far back as a proof is looked for."""
    cause: BaseException | None = error
    for _ in range(_CAUSE_DEPTH + 1):
        if cause is None:
            return
        yield cause
        cause = cause.__cause__


def frames_of(error: BaseException) -> Iterator[FrameType]:
    """The frames that ``error`` came through, the innermost last."""
    step = error.__traceback__
    while step is not None:
        yield step.tb_frame
        step = step.tb_next


def _package(frame: FrameType) -> str:
    return str(frame.f_globals.get("__name__", "")).partition(".")[0]
