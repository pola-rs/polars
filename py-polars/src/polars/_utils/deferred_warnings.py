"""
Warnings raised while a scan resolver runs, re-issued on the calling thread.

Resolvers run on a worker thread while the caller waits. CPython 3.14 calls a
warnings hook with the warnings lock held, so a hook that collects another scan
whose resolver warns waits for that lock on a second worker, forever. Resolver
warnings are queued instead and issued by `flush_deferred_warnings` on the calling
thread: before the query executes (`flush_current_query_warnings`, called by the Delta
resolver's `_after_resolve` once the planner has run the resolvers: an exception there
stops the query before it has any effect, such as writing a sink) and again after it
returned or failed.

An asynchronous query plans and executes on one worker, which must not issue them: once
planned, a worker with queued warnings hands them to the caller's event loop
(`polars._utils.async_._hand_off_warnings`), which issues them in the caller's context,
and executes only if none raised.

Each query has its own queue. The entry point makes it the current one in a context
variable, the planner runs the resolvers in a copy of the caller's context
(`polars._utils.threading.bind_context`), and a resolver's warning joins the queue it
finds there: concurrent queries on other threads or asyncio tasks neither issue nor
receive each other's. A warning raised outside any entry point (a resolver on a
worker of a background query, or of `collect_batches` iterated on a thread that
never started it) joins a shared queue that any flush also issues.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from polars._warnings import issue_warning

if TYPE_CHECKING:
    from collections.abc import Iterator

_Queue = list[tuple[str, type[Warning]]]

_shared: _Queue = []
_lock = threading.Lock()
_state = threading.local()
_current: ContextVar[_Queue | None] = ContextVar("deferred_warnings", default=None)


def new_warning_queue() -> _Queue:
    """A queue for the warnings of one query, see `flush_deferred_warnings_on_exit`."""
    return []


@contextmanager
def defer_warnings() -> Iterator[None]:
    """Queue the warnings of `issue_deferrable_warning` in this block."""
    depth = getattr(_state, "depth", 0)
    _state.depth = depth + 1
    try:
        yield
    finally:
        _state.depth = depth


def issue_deferrable_warning(message: str, category: type[Warning]) -> None:
    """Issue a warning, or queue it inside `defer_warnings`."""
    if getattr(_state, "depth", 0) > 0:
        queue = _current.get()
        with _lock:
            (_shared if queue is None else queue).append((message, category))
    else:
        issue_warning(message, category)


@contextmanager
def collect_warnings_into(queue: _Queue) -> Iterator[None]:
    """Make `queue` the one that resolvers planned in this block queue warnings in."""
    token = _current.set(queue)
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def flush_deferred_warnings_on_exit(queue: _Queue | None = None) -> Iterator[None]:
    """
    Run a block, then flush the queued warnings, also if it failed.

    Without `queue` the block is a query of its own: it gets a queue that the
    resolvers it plans see as current. With the `queue` of a query started earlier
    (an asynchronous one) only that queue is flushed.
    """
    token = None
    if queue is None:
        queue = new_warning_queue()
        token = _current.set(queue)
    try:
        yield
    except BaseException:
        if token is not None:
            _current.reset(token)
        flush_deferred_warnings(failed=True, queue=queue)
        raise
    if token is not None:
        _current.reset(token)
    flush_deferred_warnings(queue=queue)


def flush_current_query_warnings() -> None:
    """Flush the current query's warnings, if called on its planning thread."""
    queue = _current.get()
    # A worker (an asynchronous query) has none: it must not issue on its thread.
    if queue is not None:
        flush_deferred_warnings(queue=queue)


def flush_deferred_warnings(
    *, failed: bool = False, queue: _Queue | None = None
) -> None:
    """
    Issue the queued warnings of a query (default: the current one) on this thread.

    Inside `defer_warnings` nothing is issued: a resolver that collects a schema on
    its worker must not warn there, and the warnings join the enclosing query's queue.
    Every queued warning is issued. A warning turned into an exception is raised after
    the last one, unless the operation `failed`, whose exception it must not replace.
    An exception being handled by the caller does not count: the operation did not
    fail.
    """
    if queue is None:
        queue = _current.get()
    if getattr(_state, "depth", 0) > 0:
        outer = _current.get()
        if queue is not None and queue is not outer:
            with _lock:
                (_shared if outer is None else outer).extend(queue)
                queue.clear()
        return
    with _lock:
        queued = _shared[:]
        _shared.clear()
        if queue is not None:
            queued = queue[:] + queued
            queue.clear()
    first: Exception | None = None
    # Not under the lock: a hook may collect again.
    for message, category in queued:
        try:
            issue_warning(message, category)
        except Exception as e:
            first = first or e
    if first is not None and not failed:
        raise first
