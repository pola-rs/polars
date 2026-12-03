from __future__ import annotations

import warnings

import pytest

from polars._utils.deferred_warnings import (
    defer_warnings,
    flush_deferred_warnings,
    flush_deferred_warnings_on_exit,
    issue_deferrable_warning,
)
from polars.exceptions import PerformanceWarning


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
