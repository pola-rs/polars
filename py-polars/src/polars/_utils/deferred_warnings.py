"""
Warnings raised while a scan resolver runs, re-issued on the calling thread.

Resolvers run on a worker thread while the caller waits. CPython 3.14 calls a
warnings hook with the warnings lock held, so a hook that collects another scan
whose resolver warns waits for that lock on a second worker, forever. Resolver
warnings are queued instead and issued by `flush_deferred_warnings` on the calling
thread, after resolution returned or failed.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING

from polars._warnings import issue_warning

if TYPE_CHECKING:
    from collections.abc import Iterator

_pending: list[tuple[str, type[Warning]]] = []
_lock = threading.Lock()
_state = threading.local()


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
        with _lock:
            _pending.append((message, category))
    else:
        issue_warning(message, category)


@contextmanager
def flush_deferred_warnings_on_exit() -> Iterator[None]:
    """Run a block, then flush the queued warnings, also if it failed."""
    try:
        yield
    except BaseException:
        flush_deferred_warnings(failed=True)
        raise
    flush_deferred_warnings()


def flush_deferred_warnings(*, failed: bool = False) -> None:
    """
    Issue the queued warnings on this thread.

    Does nothing inside `defer_warnings`: a resolver that collects a schema on its
    worker must not warn there. Every queued warning is issued. A warning turned into
    an exception is raised after the last one, unless the operation `failed`, whose
    exception it must not replace. An exception being handled by the caller does not
    count: the operation did not fail.
    """
    if not _pending or getattr(_state, "depth", 0) > 0:
        return
    with _lock:
        queued = _pending[:]
        _pending.clear()
    first: Exception | None = None
    # Not under the lock: a hook may collect again.
    for message, category in queued:
        try:
            issue_warning(message, category)
        except Exception as e:
            first = first or e
    if first is not None and not failed:
        raise first
