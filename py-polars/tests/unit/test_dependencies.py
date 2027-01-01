from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from types import ModuleType

import pytest

from polars._dependencies import _LazyModule


@pytest.fixture
def fake_module() -> Iterator[ModuleType]:
    module = ModuleType("fake_lazy_module")
    # Attributes that collide with the proxy's own state, as
    # ``numpy._globals`` does for the real numpy proxy.
    module._globals = "not a dict"  # type: ignore[attr-defined]
    module._module_name = "clobbered"  # type: ignore[attr-defined]
    module.answer = 42  # type: ignore[attr-defined]
    sys.modules[module.__name__] = module
    try:
        yield module
    finally:
        del sys.modules[module.__name__]


def test_lazy_module_import_does_not_clobber_proxy_state(
    fake_module: ModuleType,
) -> None:
    proxy = _LazyModule(fake_module.__name__, module_available=True)

    assert proxy.answer == 42
    assert isinstance(proxy._globals, dict)
    assert proxy._module_name == fake_module.__name__
    # A second import is a no-op rather than raising ``TypeError``.
    assert proxy._import() is fake_module
    assert hasattr(proxy, "answer")


def test_lazy_module_concurrent_first_use(fake_module: ModuleType) -> None:
    proxy = _LazyModule(fake_module.__name__, module_available=True)
    barrier = threading.Barrier(16)
    results: list[int] = []
    errors: list[BaseException] = []

    def use_proxy() -> None:
        try:
            barrier.wait()
            results.append(proxy.answer)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=use_proxy) for _ in range(16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert results == [42] * 16
    assert proxy._import() is fake_module
