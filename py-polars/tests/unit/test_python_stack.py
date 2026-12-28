"""Python code that Polars calls from another stack than that of the thread."""

from __future__ import annotations

import ctypes
import platform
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
    destroyed = plr._drop_on_new_stack_for_testing(Probe)
    if destroyed is None:
        pytest.skip("no lower stack")
    assert destroyed == before + 1


@pytest.mark.skipif(
    platform.libc_ver()[0] != "glibc"
    or platform.machine() not in ("x86_64", "aarch64")
    or sys.version_info < (3, 14),
    reason="needs `makecontext` and a Python that knows its stack",
)
def test_stack_of_another_library_is_kept_31814(
    small_stack: Callable[[Callable[[], Any]], Any],
) -> None:
    libc = ctypes.PyDLL(None)
    size = 8 << 20
    seen: list[bool] = []

    def on_other_stack(start: int) -> None:
        state = ctypes.c_void_p(libc.PyThreadState_Get())
        libc.PyUnstable_ThreadState_SetStackProtection(
            state, ctypes.c_void_p(start), ctypes.c_size_t(size)
        )
        lf = pl.LazyFrame({"x": [1]}).pipe_with_schema(lambda lf, _: lf)
        lf.collect_schema()
        # Polars did not reset what Python knows.
        seen.append(destroys_at_once())
        pl.col("x").map_batches(lambda s: s).meta.serialize()
        seen.append(destroys_at_once())
        libc.PyUnstable_ThreadState_ResetStackProtection(state)

    def switch() -> None:
        stack = ctypes.create_string_buffer(size)
        start = ctypes.addressof(stack)
        attr = ctypes.create_string_buffer(256)
        end, unused = ctypes.c_size_t(), ctypes.c_size_t()
        libc.pthread_getattr_np(ctypes.c_size_t(threading.get_ident()), attr)
        libc.pthread_attr_getstack(attr, ctypes.byref(end), ctypes.byref(unused))
        libc.pthread_attr_destroy(attr)
        if start > end.value:
            pytest.skip("no lower stack")
        caller, other = (ctypes.create_string_buffer(8192) for _ in range(2))
        libc.getcontext(other)
        # The fields `uc_link` and `uc_stack` of `ucontext_t`.
        fields = (ctypes.c_size_t * 5).from_buffer(other)
        fields[1], fields[2], fields[4] = ctypes.addressof(caller), start, size
        entry = ctypes.PYFUNCTYPE(None)(lambda: on_other_stack(start))
        libc.makecontext(other, entry, 0)
        libc.swapcontext(caller, other)

    libc.PyThreadState_Get.restype = ctypes.c_void_p
    small_stack(switch)
    assert seen == [True, True]
