"""What a failure says about a side effect: that nothing was done, or that it may have been.

Once a side effect has started, only a failure that is known to mean "nothing was done" may
reach the model as an ordinary error: the model answers an error by trying again, as a new call
under a new idempotency key. Every other failure leaves the outcome unknown, and then a person,
or a retry under the same key, decides. So the list here is a list of proofs, and an error that
is not on it proves nothing.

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
  requests) sent again by itself, as it does with a PUT or a DELETE whose answer was lost;
* a connect or pool timeout of an async client (``httpx.AsyncClient``, aiohttp). It ends the wait
  by cancelling it, and Python does not always link an exception that is thrown into a coroutine
  to the one that was being handled there. So when a tool posts again by hand in its
  ``except TimeoutError`` and that request cannot connect in time, nothing in the error may tell
  that there was a first one. A sync client's timeout keeps the link, and is a proof;
* an exception group, whatever is in it: ``asyncio.TaskGroup`` cancels the other tasks when one
  fails and leaves them out of the group, so a task that had just paid is not named;
* a file error (``FileNotFoundError``, ``PermissionError``): most come from the bookkeeping after
  an effect. ``_first_checks`` takes one as a proof where it can see that the file operation was
  the first thing the tool did.

**Not here.** A proof is about the operation that failed, not about another one in the same tool:
one that charges a card and then cannot connect to the mail server fails with
``ConnectionRefusedError``, and the card is charged. ``_first_step`` looks at what the tool did
before. Neither sees a client that sends again by itself and keeps no record of it: aiohttp does
so with a PUT or a DELETE when a connection it had kept open breaks.

HTTP and mail errors are matched by class name and module, so no client is ever imported.
"""

from __future__ import annotations

import contextlib
import socket
import ssl
from collections.abc import Iterator
from types import FrameType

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


def says_so_itself(error: BaseException) -> bool:
    """Whether the kind of ``error`` tells what was done; if not, what it was raised from may."""
    return _verdict(error) is not None


def proves_it(error: BaseException) -> bool:
    """Whether ``error``, or what it was raised from, is on the list of proofs."""
    return _proves_it(error, 0)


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
        _CONNECTS.get(_package(frame)) == frame.f_code.co_name for frame in _frames(error)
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
    answers = [_attribute(_attribute(error, "response"), "history"), _attribute(error, "history")]
    for frame in _frames(error):
        if frame.f_code.co_name in _REDIRECTS:
            return True
        package = _package(frame)
        answers += [frame.f_locals.get(name) for name in _ANSWERS.get(package, ())]
        if package == "urllib3" and _sent_before(frame.f_locals.get("retries")):
            return True
    return _sent_before(_urllib3_retries(error)) or any(map(_may_have_processed, answers))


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


def _frames(error: BaseException) -> Iterator[FrameType]:
    """The frames that ``error`` came through."""
    step = error.__traceback__
    while step is not None:
        yield step.tb_frame
        step = step.tb_next


def _package(frame: FrameType) -> str:
    return str(frame.f_globals.get("__name__", "")).partition(".")[0]
