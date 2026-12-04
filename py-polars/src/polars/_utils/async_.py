from __future__ import annotations

import contextvars
import threading
import time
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

    from polars import DataFrame
    from polars._plr import PyDataFrame


T = TypeVar("T")

# How long a gevent query waits for the hub to issue its warnings before giving up.
_GEVENT_HANDOFF_TIMEOUT = 60.0


def _hand_off_warnings(
    queue: list[tuple[str, type[Warning]]],
    post: Callable[[Callable[[], None]], None],
    abandoned: Callable[[], bool],
    timeout: float | None = None,
) -> None:
    """
    Worker side of an asynchronous query that planned with queued warnings.

    The worker must not issue them (warning filters are process-wide before Python 3.14,
    and a hook may deadlock against the worker's own resolvers). `post` runs `issue` in
    the caller's context on its event loop; this waits for the outcome and raises a
    warning that became an exception, so that the query does not execute. It also
    raises when the caller gave up (`abandoned`) or `timeout` passed, before `issue`
    started: the query must not run for a caller who is gone.
    """
    if not queue:
        return
    lock = threading.Lock()
    finished = threading.Event()
    state = {"started": False, "gave_up": False}
    errors: list[BaseException] = []

    gone = RuntimeError(
        "the caller stopped waiting before the query's warnings were issued"
    )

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
            flush_deferred_warnings(queue=queue)
        except BaseException as e:
            errors.append(e)
        finally:
            finished.set()

    if abandoned():
        raise gone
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
        self._post_watcher = get_hub().loop.async_()
        self._post_watcher.start(self._post_callback)

    def _before_execute(self) -> None:
        # On the worker, once planned: see `_hand_off_warnings`.
        _hand_off_warnings(
            self.warnings,
            self._post_warnings,
            lambda: False,
            timeout=_GEVENT_HANDOFF_TIMEOUT,
        )

    def _post_warnings(self, issue: Callable[[], None]) -> None:
        self._posted.append(issue)
        self._post_watcher.send()

    def _post_callback(self) -> None:
        # In the hub: issue in the caller's context.
        while self._posted:
            self._context.run(self._posted.pop())

    def get(
        self,
        block: bool = True,  # noqa: FBT001
        timeout: float | int | None = None,
    ) -> T:
        with flush_deferred_warnings_on_exit(self.warnings):
            return self.result.get(block=block, timeout=timeout)

    @property
    def result(self) -> Any:
        # required if we did not make any switches and just want results later
        # with block=False and possibly without timeout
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


class _AioDataFrameResult(Awaitable[T], Generic[T]):
    __slots__ = ("_context", "loop", "result", "warnings")

    def __init__(self) -> None:
        from asyncio import get_event_loop

        self.warnings = new_warning_queue()
        self.loop = get_event_loop()
        self.result: Future[T] = self.loop.create_future()
        # The caller's context: the loop issues the warnings in it (`_before_execute`).
        self._context = contextvars.copy_context()

    def _before_execute(self) -> None:
        # On the worker, once planned: see `_hand_off_warnings`.
        _hand_off_warnings(
            self.warnings,
            self._post_warnings,
            lambda: self.result.done() or self.loop.is_closed(),
        )

    def _post_warnings(self, issue: Callable[[], None]) -> None:
        try:
            self.loop.call_soon_threadsafe(issue, context=self._context)
        except RuntimeError:  # the loop is closed
            msg = "the event loop closed before the query's warnings were issued"
            raise RuntimeError(msg) from None

    def _set(self, setter: Callable[[Any], None], value: Any) -> None:
        # A cancelled caller leaves nothing to resolve.
        if not self.result.done():
            setter(value)

    def __await__(self) -> Generator[Any, None, T]:
        with flush_deferred_warnings_on_exit(self.warnings):
            return (yield from self.result.__await__())

    def _callback(
        self: _AioDataFrameResult[DataFrame], obj: PyDataFrame | Exception
    ) -> None:
        if isinstance(obj, Exception):
            self.loop.call_soon_threadsafe(self._set, self.result.set_exception, obj)
        else:
            self.loop.call_soon_threadsafe(
                self._set, self.result.set_result, wrap_df(obj)
            )

    def _callback_all(
        self: _AioDataFrameResult[list[DataFrame]], obj: list[PyDataFrame] | Exception
    ) -> None:
        if isinstance(obj, Exception):
            self.loop.call_soon_threadsafe(self._set, self.result.set_exception, obj)
        else:
            self.loop.call_soon_threadsafe(
                self._set, self.result.set_result, [wrap_df(pydf) for pydf in obj]
            )
