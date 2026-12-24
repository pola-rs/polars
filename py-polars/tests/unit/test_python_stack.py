"""Python code that Polars calls from another stack than that of the thread."""

from __future__ import annotations

import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
import polars._plr as plr

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


pytestmark = [
    pytest.mark.skipif(
        sys.version_info[:3] == (3, 14, 0), reason="this version of Python can abort"
    ),
    pytest.mark.skipif(
        bool(sysconfig.get_config_var("Py_GIL_DISABLED")),
        reason="free-threaded Python can destroy objects later",
    ),
]


class Probe:
    """Counts how many of its objects are destroyed."""

    destroyed = 0

    def __del__(self) -> None:
        Probe.destroyed += 1


def destroys_at_once() -> bool:
    before = Probe.destroyed
    Probe()
    return Probe.destroyed == before + 1


@pytest.fixture
def small_stack() -> Iterator[Callable[[Callable[[], Any]], Any]]:
    """Runs a function on a thread where SQL has to switch to a larger stack."""
    old = threading.stack_size(1 << 20)
    try:
        with ThreadPoolExecutor(1) as pool:
            yield lambda f: pool.submit(f).result()
    finally:
        threading.stack_size(old)


def test_callback_destroys_objects_at_once_31814(
    small_stack: Callable[[Callable[[], Any]], Any],
) -> None:
    seen: list[bool] = []

    def query(depth: int) -> pl.DataFrame:
        def callback(lf: pl.LazyFrame, _: pl.Schema) -> pl.LazyFrame:
            seen.append(destroys_at_once())
            if depth > 0:
                query(depth - 1)
                # Also after the inner query.
                seen.append(destroys_at_once())
            return lf

        lf = pl.LazyFrame({"x": [1]}).pipe_with_schema(callback)
        return pl.SQLContext(t=lf).execute("SELECT * FROM t", eager=True)

    # Deep enough to need a second new stack.
    assert small_stack(lambda: query(30)).item() == 1
    assert len(seen) >= 61
    assert all(seen)
    assert small_stack(destroys_at_once)


def test_error_text_destroys_objects_at_once_31814(
    small_stack: Callable[[Callable[[], Any]], Any],
) -> None:
    seen: list[bool] = []

    class CallbackError(Exception):
        def __str__(self) -> str:
            seen.append(destroys_at_once())
            return "text"

    def callback(lf: pl.LazyFrame, _: pl.Schema) -> pl.LazyFrame:
        raise CallbackError

    lf = pl.LazyFrame({"x": [1]}).pipe_with_schema(callback)
    ctx = pl.SQLContext(t=lf)
    with pytest.raises(CallbackError):
        small_stack(lambda: ctx.execute("SELECT * FROM t", eager=True))
    assert seen
    assert all(seen)


def test_object_dropped_on_new_stack_is_destroyed_31814() -> None:
    before = Probe.destroyed
    plr._drop_on_new_stack_for_testing(Probe)
    assert Probe.destroyed == before + 1
