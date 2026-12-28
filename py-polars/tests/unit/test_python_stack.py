"""Python code that Polars calls from another stack than that of the thread."""

from __future__ import annotations

import ctypes
import mmap
import pickle
import platform
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
import polars._plr as plr
from polars.io.plugins import register_io_source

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

    def inner_callback(lf: pl.LazyFrame, _: pl.Schema) -> pl.LazyFrame:
        raise CallbackError

    def outer_callback(lf: pl.LazyFrame, _: pl.Schema) -> pl.LazyFrame:
        inner = pl.LazyFrame({"x": [1]}).pipe_with_schema(inner_callback)
        pl.SQLContext(t=inner).execute("SELECT * FROM t", eager=True)
        return lf

    def query() -> None:
        outer = pl.LazyFrame({"x": [1]}).pipe_with_schema(outer_callback)
        with pytest.raises(CallbackError):
            pl.SQLContext(t=outer).execute("SELECT * FROM t", eager=True)
        assert destroys_at_once()

    small_stack(query)
    assert seen
    assert all(seen)


def test_object_dropped_on_new_stack_is_destroyed_31814() -> None:
    before = Probe.destroyed
    destroyed = plr._drop_on_new_stack_for_testing(Probe)
    if destroyed is None:
        pytest.skip("no lower stack")
    assert destroyed == before + 1


def knows_the_stack() -> bool:
    nested: list[Any] = []
    for _ in range(10_000):
        nested = [nested]
    try:
        repr(nested)
    except RecursionError:
        return destroys_at_once()
    return False


@pytest.mark.skipif(
    platform.libc_ver()[0] != "glibc"
    or platform.machine() not in ("x86_64", "aarch64")
    or sys.version_info < (3, 14),
    reason="needs `makecontext` and a Python that knows its stack",
)
@pytest.mark.parametrize("lower", [True, False])
def test_stack_of_another_library_is_kept_31814(
    small_stack: Callable[[Callable[[], Any]], Any], lower: bool
) -> None:
    libc = ctypes.PyDLL(None)
    size = 16 << 20
    # Less than there is, so that a failure cannot overflow the stack.
    told = 512 << 10
    seen: list[bool] = []

    def on_other_stack(start: int) -> None:
        state = ctypes.c_void_p(libc.PyThreadState_Get())
        libc.PyUnstable_ThreadState_SetStackProtection(
            state, ctypes.c_void_p(start + size - told), ctypes.c_size_t(told)
        )
        seen.append(knows_the_stack())
        lf = pl.LazyFrame({"x": [1]}).pipe_with_schema(lambda lf, _: lf)
        lf.collect_schema()
        seen.append(knows_the_stack())
        expr = pl.col("x").map_batches(lambda s: s)
        pickle.dumps(expr)
        expr.meta.serialize()
        seen.append(knows_the_stack())
        # Copies the plan, with the Python function.
        register_io_source(lambda *_: iter(()), schema={"x": pl.Int64}).filter(True)
        seen.append(knows_the_stack())
        libc.PyUnstable_ThreadState_ResetStackProtection(state)

    def switch() -> None:
        attr = ctypes.create_string_buffer(256)
        end, unused = ctypes.c_size_t(), ctypes.c_size_t()
        libc.pthread_getattr_np(ctypes.c_size_t(threading.get_ident()), attr)
        libc.pthread_attr_getstack(attr, ctypes.byref(end), ctypes.byref(unused))
        libc.pthread_attr_destroy(attr)
        # Linux uses the address that is asked for, if it is free.
        for i in range(1, 10_000):
            hint = end.value + (-i if lower else i) * size
            flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            access = mmap.PROT_READ | mmap.PROT_WRITE
            start = libc.mmap(hint, size, access, flags, -1, 0)
            if start == hint:
                break
            libc.munmap(start, size)
        else:
            pytest.skip("no such stack")
        caller, other = (ctypes.create_string_buffer(8192) for _ in range(2))
        libc.getcontext(other)
        # The fields `uc_link` and `uc_stack` of `ucontext_t`.
        fields = (ctypes.c_size_t * 5).from_buffer(other)
        fields[1], fields[2], fields[4] = ctypes.addressof(caller), start, size
        entry = ctypes.PYFUNCTYPE(None)(lambda: on_other_stack(start))
        libc.makecontext(other, entry, 0)
        libc.swapcontext(caller, other)
        libc.munmap(start, size)

    address, length, number = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    libc.mmap.argtypes = [address, length, number, number, number, ctypes.c_long]
    libc.mmap.restype = ctypes.c_size_t
    libc.munmap.argtypes = [address, length]
    libc.PyThreadState_Get.restype = ctypes.c_void_p
    small_stack(switch)
    assert seen == [True] * 4
