from __future__ import annotations

import contextvars
import threading
import time
import weakref
from collections.abc import Awaitable
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from polars._dependencies import _GEVENT_AVAILABLE
from polars._utils.deferred_warnings import (
    flush_deferred_warnings,
    flush_deferred_warnings_on_exit,
    new_warning_queue,
)
from polars._utils.wrap import wrap_df

if TYPE_CHECKING:
    from asyncio.futures import Future
    from collections.abc import Callable, Generator

    from polars._plr import PyDataFrame


T = TypeVar("T")

# How long a gevent query waits for the hub to issue its warnings before giving up.
_GEVENT_HANDOFF_TIMEOUT = 60.0


def _gone() -> RuntimeError:
    return RuntimeError(
        "the caller stopped waiting before the query's warnings were issued"
    )


def _hand_off_warnings(
    queue: list[tuple[str, type[Warning]]],
    post: Callable[[Callable[[], None]], None],
    abandoned: Callable[[], bool],
    timeout: float | None = None,
    seen: set[tuple[str, type[Warning]]] | None = None,
) -> None:
    """
    Worker side of an asynchronous query that planned with queued warnings.

    The worker must not issue them (warning filters are process-wide before Python 3.14,
    and a hook may deadlock against the worker's own resolvers). `post` runs `issue` in
    the caller's context on its event loop; this waits for the outcome and raises a
    warning that became an exception, so that the query does not execute. It also
    raises when the caller gave up (`abandoned`) or `timeout` passed, before `issue`
    started: the query must not run for a caller who is gone. Warnings already issued
    by an earlier hand-off of the same query (`seen`: a replan queues them again) are
    dropped.
    """
    if abandoned():
        raise _gone()
    if not queue:
        return
    lock = threading.Lock()
    finished = threading.Event()
    state = {"started": False, "gave_up": False}
    errors: list[BaseException] = []

    gone = _gone()

    def issue() -> None:
        with lock:
            if state["gave_up"]:
                return
            state["started"] = True
        if abandoned():
            errors.append(gone)
            finished.set()
            return
        try:
            if seen is not None:
                fresh = [w for w in queue if w not in seen]
                seen.update(queue)
                queue[:] = fresh
            flush_deferred_warnings(queue=queue)
        except BaseException as e:
            errors.append(e)
        finally:
            finished.set()

    post(issue)
    deadline = None if timeout is None else time.monotonic() + timeout
    while not finished.wait(0.05):
        if abandoned() or (deadline is not None and time.monotonic() > deadline):
            with lock:
                if not state["started"]:
                    state["gave_up"] = True
                    raise gone
    if errors:
        raise errors[0]


class _GeventDataFrameResult(Generic[T]):
    __slots__ = (
        "_context",
        "_post_watcher",
        "_posted",
        "_result",
        "_seen",
        "_value",
        "_watcher",
        "warnings",
    )

    def __init__(self) -> None:
        if not _GEVENT_AVAILABLE:
            msg = (
                "gevent is required for using LazyFrame.collect_async(gevent=True) or"
                "polars.collect_all_async(gevent=True)"
            )
            raise ImportError(msg)

        from gevent.event import AsyncResult  # type: ignore[import-untyped]
        from gevent.hub import get_hub  # type: ignore[import-untyped]

        self.warnings = new_warning_queue()
        self._value: None | Exception | PyDataFrame | list[PyDataFrame] = None
        self._result = AsyncResult()

        self._watcher = get_hub().loop.async_()
        self._watcher.start(self._watcher_callback)
        # The caller's context: the hub issues the warnings in it (`_before_execute`).
        self._context = contextvars.copy_context()
        self._posted: list[Callable[[], None]] = []
        self._seen: set[tuple[str, type[Warning]]] = set()
        self._post_watcher = get_hub().loop.async_()
        self._post_watcher.start(self._post_callback)

    def _before_execute(self) -> None:
        # On the worker, once planned: see `_hand_off_warnings`.
        _hand_off_warnings(
            self.warnings,
            self._post_warnings,
            lambda: False,
            timeout=_GEVENT_HANDOFF_TIMEOUT,
            seen=self._seen,
        )

    def _post_warnings(self, issue: Callable[[], None]) -> None:
        self._posted.append(issue)
        self._post_watcher.send()

    def _post_callback(self) -> None:
        # In the hub: issue in the caller's context.
        while self._posted:
            try:
                issue = self._posted.pop()
            except IndexError:  # drained by the other of the hub and a polling caller
                return
            self._context.run(issue)

    def get(
        self,
        block: bool = True,  # noqa: FBT001
        timeout: float | int | None = None,
    ) -> T:
        try:
            out = self.result.get(block=block, timeout=timeout)
        except BaseException:
            # Not finished (a timeout): the queue still belongs to the worker's
            # hand-off, which issues it before the query executes.
            if self._result.ready():
                flush_deferred_warnings(failed=True, queue=self.warnings)
            raise
        flush_deferred_warnings(queue=self.warnings)
        return out  # type: ignore[no-any-return]

    @property
    def result(self) -> Any:
        # required if we did not make any switches and just want results later
        # with block=False and possibly without timeout. Such a caller never lets the
        # hub run, so issue the warnings the worker waits for here.
        self._post_callback()
        if self._value is not None and not self._result.ready():
            self._watcher_callback()
        return self._result

    def _watcher_callback(self) -> None:
        if isinstance(self._value, Exception):
            self._result.set_exception(self._value)
        else:
            self._result.set(self._value)
        self._watcher.close()
        self._post_watcher.close()

    def _callback(self, obj: PyDataFrame | Exception) -> None:
        if not isinstance(obj, Exception):
            obj = wrap_df(obj)  # type: ignore[assignment]
        self._value = obj
        self._watcher.send()

    def _callback_all(self, obj: list[PyDataFrame] | Exception) -> None:
        if not isinstance(obj, Exception):
            obj = [wrap_df(pydf) for pydf in obj]  # type: ignore[misc]
        self._value = obj
        self._watcher.send()


class _AioHandle:
    """
    What the worker of an asynchronous query holds.

    The future, and the result object only weakly.

    A caller that dropped its result on a loop nobody runs leaves the worker nothing to
    wait for, and it stops before executing. On a running loop the query always runs
    (a result nobody awaits, a task kept only by the loop): only a cancelled future or a
    closed loop stops it.
    """

    __slots__ = ("_context", "_future", "_loop", "_owner", "_seen", "_warnings")

    def __init__(
        self,
        loop: Any,
        future: Future[Any],
        warnings: list[tuple[str, type[Warning]]],
        owner: object,
    ) -> None:
        self._loop = loop
        self._future = future
        self._owner = weakref.ref(owner)
        self._warnings = warnings
        self._seen: set[tuple[str, type[Warning]]] = set()
        # The caller's context: the loop issues the warnings in it.
        self._context = contextvars.copy_context()

    def _abandoned(self) -> bool:
        return (
            self._future.done()
            or self._loop.is_closed()
            or (not self._loop.is_running() and self._owner() is None)
        )

    def _before_execute(self) -> None:
        # On the worker, once planned: see `_hand_off_warnings`.
        _hand_off_warnings(
            self._warnings, self._post_warnings, self._abandoned, seen=self._seen
        )

    def _post_warnings(self, issue: Callable[[], None]) -> None:
        try:
            self._loop.call_soon_threadsafe(issue, context=self._context)
        except RuntimeError:  # the loop is closed
            msg = "the event loop closed before the query's warnings were issued"
            raise RuntimeError(msg) from None

    def _resolve(self, value: Any) -> None:
        # A cancelled caller leaves nothing to resolve.
        if not self._future.done():
            if isinstance(value, Exception):
                self._future.set_exception(value)
            else:
                self._future.set_result(value)

    def _post_result(self, value: Any) -> None:
        self._loop.call_soon_threadsafe(self._resolve, value)

    def _callback(self, obj: PyDataFrame | Exception) -> None:
        self._post_result(obj if isinstance(obj, Exception) else wrap_df(obj))

    def _callback_all(self, obj: list[PyDataFrame] | Exception) -> None:
        self._post_result(
            obj if isinstance(obj, Exception) else [wrap_df(pydf) for pydf in obj]
        )


class _AioDataFrameResult(Awaitable[T], Generic[T]):
    __slots__ = ("__weakref__", "_handle", "loop", "result", "warnings")

    def __init__(self) -> None:
        from asyncio import get_event_loop

        self.warnings = new_warning_queue()
        self.loop = get_event_loop()
        self.result: Future[T] = self.loop.create_future()
        self._handle = _AioHandle(self.loop, self.result, self.warnings, self)

    # The worker's callbacks belong to the handle, which does not keep `self` alive.
    @property
    def _callback(self) -> Callable[[Any], None]:
        return self._handle._callback

    @property
    def _callback_all(self) -> Callable[[Any], None]:
        return self._handle._callback_all

    @property
    def _before_execute(self) -> Callable[[], None]:
        return self._handle._before_execute

    def __await__(self) -> Generator[Any, None, T]:
        with flush_deferred_warnings_on_exit(self.warnings):
            return (yield from self.result.__await__())
