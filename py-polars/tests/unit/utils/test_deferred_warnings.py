from __future__ import annotations

import asyncio
import threading
import warnings
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars._utils.deferred_warnings import (
    defer_warnings,
    flush_current_query_warnings,
    flush_deferred_warnings,
    flush_deferred_warnings_on_exit,
    issue_deferrable_warning,
)
from polars.exceptions import PerformanceWarning
from polars.lazyframe.resolver import LazyFrameResolver

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import SchemaDict


def test_deferred_warnings_flush_not_inside_defer() -> None:
    with defer_warnings():
        issue_deferrable_warning("first", PerformanceWarning)
        # A resolver that collects a schema on its worker flushes: nothing is issued.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            flush_deferred_warnings()
    with pytest.warns(PerformanceWarning, match="first"):
        flush_deferred_warnings()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        flush_deferred_warnings()


def test_deferred_warnings_all_issued_when_one_is_an_error() -> None:
    seen: list[str] = []

    def hook(message: object, *_: object, **__: object) -> None:
        seen.append(str(message))

    with defer_warnings():
        issue_deferrable_warning("one", PerformanceWarning)
        issue_deferrable_warning("two", UserWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.simplefilter("error", PerformanceWarning)
        warnings.showwarning = hook  # type: ignore[assignment]
        with pytest.raises(PerformanceWarning, match="one"):
            flush_deferred_warnings()
    assert seen == ["two"]


def test_deferred_warning_error_does_not_replace_an_exception_in_flight() -> None:
    with defer_warnings():
        issue_deferrable_warning("one", PerformanceWarning)

    def fail() -> None:
        with flush_deferred_warnings_on_exit():
            raise KeyError

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(KeyError):
            fail()


def test_deferred_warning_error_raises_inside_an_exception_handler() -> None:
    with defer_warnings():
        issue_deferrable_warning("one", PerformanceWarning)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            raise KeyError  # noqa: TRY301
        except KeyError:
            # This operation succeeded: its warning-as-error must not be swallowed.
            with (
                pytest.raises(PerformanceWarning, match="one"),
                flush_deferred_warnings_on_exit(),
            ):
                pass


class _WarningResolver(LazyFrameResolver):
    """Resolves to two rows, queueing a warning while it does (as the Delta ones do)."""

    def __init__(
        self, message: str, rendezvous: threading.Barrier | None = None
    ) -> None:
        self.message = message
        self.rendezvous = rendezvous

    def _after_resolve(self) -> None:
        flush_current_query_warnings()

    def schema(self) -> SchemaDict:
        return {"a": pl.Int64}

    def resolve_lazyframe(self, **_: Any) -> pl.LazyFrame:
        if self.rendezvous is not None:
            self.rendezvous.wait(timeout=30)
        with defer_warnings():
            issue_deferrable_warning(self.message, PerformanceWarning)
        return pl.LazyFrame({"a": [1, 2]})


def test_warning_error_stops_a_sink_before_it_writes(tmp_path: Path) -> None:
    path = tmp_path / "out.parquet"
    seen: list[int] = []

    def collect_a(df: pl.DataFrame) -> bool:
        seen.extend(df["a"])
        return False

    # A fresh resolver per call: an unversioned resolver's plan is cached.
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        with pytest.raises(PerformanceWarning, match="planning"):
            _WarningResolver("planning").lazy().sink_parquet(path)
        with pytest.raises(PerformanceWarning, match="planning"):
            _WarningResolver("planning").lazy().sink_batches(collect_a)
        # The raised warning was consumed, not left for the next query.
        assert pl.LazyFrame({"a": [1]}).collect().height == 1
    assert not path.exists()
    assert seen == []


def test_deferred_warnings_are_issued_before_execution_and_once() -> None:
    order: list[str] = []

    def side_effect(df: pl.DataFrame) -> bool:
        order.append("executed")
        return False

    def hook(message: object, *_: object, **__: object) -> None:
        order.append(str(message))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = hook  # type: ignore[assignment]
        _WarningResolver("planning").lazy().sink_batches(side_effect)
    assert order[0] == "planning"
    assert set(order[1:]) == {"executed"}


def test_deferred_warnings_belong_to_their_own_query() -> None:
    issued: list[tuple[int, str]] = []

    def hook(message: object, *_: object, **__: object) -> None:
        issued.append((threading.get_ident(), str(message)))

    # Both resolvers run at the same time, each queueing before either query flushes.
    rendezvous = threading.Barrier(2)
    idents: dict[str, int] = {}

    def collect(name: str) -> None:
        idents[name] = threading.get_ident()
        _WarningResolver(name, rendezvous).lazy().collect()

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = hook  # type: ignore[assignment]
        threads = [threading.Thread(target=collect, args=(n,)) for n in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert sorted(issued) == sorted([(idents["a"], "a"), (idents["b"], "b")]), (
        "each warning is issued on its own query's thread, once"
    )


def test_deferred_warnings_belong_to_their_own_async_query() -> None:
    async def run() -> None:
        issued: list[str] = []
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.showwarning = lambda m, *_, **__: issued.append(str(m))  # type: ignore[assignment]
            a = _WarningResolver("a").lazy().collect_async()
            b = _WarningResolver("b").lazy().collect_async()
            await b
            await a
            # Each is issued once, before its own query executes (so possibly while the
            # other is awaited), and neither is queued for the other.
            assert sorted(issued) == ["a", "b"]

    asyncio.run(run())


def test_deferred_warnings_of_collect_batches_stop_it_before_the_first_batch() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        for lazy in (False, True):
            with pytest.raises(PerformanceWarning, match="planning"):
                list(_WarningResolver("planning").lazy().collect_batches(lazy=lazy))
        assert pl.LazyFrame({"a": [1]}).collect().height == 1


def test_deferred_warnings_of_collect_batches_execute_nothing_and_leave_no_queue() -> (
    None
):
    pa = pytest.importorskip("pyarrow")
    from polars._utils import deferred_warnings

    executed: list[str] = []

    def execute(s: pl.Series) -> pl.Series:
        executed.append("execute")
        return s

    def query() -> pl.LazyFrame:
        return (
            _WarningResolver("planning")
            .lazy()
            .select(pl.col("a").map_batches(execute, return_dtype=pl.Int64))
        )

    runs: dict[str, Callable[[], object]] = {
        "iterate": lambda: list(query().collect_batches()),
        "lazy": lambda: list(query().collect_batches(lazy=True)),
        "stream": lambda: pa.RecordBatchReader.from_stream(
            query().collect_batches(lazy=True)
        ),
    }
    for name, run in runs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerformanceWarning)
            with pytest.raises(PerformanceWarning, match="planning"):
                run()
        assert executed == [], name
        # Nothing was left in the queue that any later flush would issue.
        assert deferred_warnings._shared == [], name


def test_deferred_warnings_of_collect_batches_keep_the_pulled_batch() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        batches = _WarningResolver("planning").lazy().collect_batches(lazy=True)
        assert pl.concat(batches)["a"].to_list() == [1, 2]
    assert [str(w.message) for w in record] == ["planning"]


def test_deferred_warnings_of_a_background_collect_belong_to_it() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pl.exceptions.UnstableWarning)
        warnings.simplefilter("error", PerformanceWarning)
        with pytest.raises(PerformanceWarning, match="planning"):
            _WarningResolver("planning").lazy().collect(background=True)
        # Raised with the handle's creation, not left for the next query.
        assert pl.LazyFrame({"a": [1]}).collect().height == 1
